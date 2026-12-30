//! `EngineWorld`: the headless simulation core.
//!
//! Built on `bevy_app::App` + `bevy_asset` + `bevy_scene` so that BSN scene
//! spawning (`world.spawn_scene`) has the asset stack it expects. No renderer,
//! no windower: this crate compiles for wasm / CI / host builds alike.

use std::collections::{BTreeMap, BTreeSet};

use bevy_app::prelude::*;
use bevy_asset::AssetPlugin;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::SingleThreadedExecutor;
use bevy_scene::{prelude::*, ScenePlugin};
use glam::{Mat2, Vec2};

use crate::anim::{animate, ClipTable};
use crate::assets::{SpriteKeyTable, SpriteTexture};
use crate::component::{ComponentRegistry, FieldValue};
use crate::components::*;
use crate::data::{TableStore, TileSetStore};
use crate::edit::{EditError, NewNode};
use crate::identity::{AssetGuid, EntityHandle, OrderSerial, OrderSerialAllocator};
use crate::layers::{layer_mask_of, layer_visible, LayerMask, VisibilityLayer};
use crate::ordering::RenderOrder;
use crate::pick::{resolve_handle, resolve_handle_in};
use crate::prefabs;
use crate::rng::{mix, to_unit_f32, to_unit_f64, RngDomain, SimRng, SimTick, DEFAULT_SEED};
use crate::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, ResolvedScene, SceneError, SceneFile, SceneKind,
    SceneNode,
};
use crate::scene_runtime::{SceneAsset, SceneLoadReport, SceneNodeMeta};
use crate::script::{ScriptApi, ScriptEvent, ScriptEvents, ScriptLog, ScriptWarnings};
use crate::script_state::ScriptState;
use crate::sim::*;
use crate::sim_order::{
    audit_schedule, Sim, SimOrderReport, SimOrderViolation, SystemPin, SIM_SYSTEM_NAMES,
};
use crate::soa::{
    bump_structure_on_add, bump_structure_on_remove, BindingsDirty, SpriteSoa, StructureDelta,
    StructureRev,
};
use crate::state_hash::StateDigest;
use crate::swarm::{
    swarm, SwarmEventLog, SwarmEvents, SwarmMeters, SwarmProfileLives, SwarmScratch,
    SwarmStatusDefs, SwarmTeamLive,
};
use crate::tile_plane::{TileCols, TileSoa};
use crate::transform::{propagate_transforms, GlobalTransform, LocalTransform};
use crate::ui::{
    UiCommand, UiCommands, UiEvents, UiHover, UiPointerEvent, UiPointerKind, UiScroll,
};

/// Live entity counters maintained by lifecycle observers (no query needed).
#[derive(Resource, Default, Clone, Copy)]
pub struct SpawnCounter {
    pub monsters: u64,
    pub players: u64,
}

/// The panel layer viewport in UI pixels: display-only data the host writes
/// once per frame before the simulation step. Never hashed, saved or copied
/// into a play snapshot; its default is `(0, 0)` until the first host frame.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct UiViewport {
    pub w: f32,
    pub h: f32,
}

/// Marks the lifecycle observers the engine installs itself; `engine.kill`
/// refuses these entities (and resource entities) so a script cannot tear
/// down the bookkeeping the world runs on.
#[derive(Component)]
pub(crate) struct EngineObserver;

/// High-water mark for generated node ids (`local:` handles). Only ever grows:
/// an id handed out once is never reused.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalIdAllocator {
    pub next: u32,
}

impl Default for LocalIdAllocator {
    fn default() -> Self {
        Self { next: 1 }
    }
}

/// Observer on `Add<Monster>` — runs top-down for every monster ever spawned.
pub fn count_monster_spawns(_trigger: On<Add<Monster>>, mut counter: ResMut<SpawnCounter>) {
    counter.monsters += 1;
}

pub fn count_player_spawns(_trigger: On<Add<Player>>, mut counter: ResMut<SpawnCounter>) {
    counter.players += 1;
}

/// Observer on `Remove<Monster>` — keeps the counter honest on despawns.
pub fn count_monster_removals(_trigger: On<Remove<Monster>>, mut counter: ResMut<SpawnCounter>) {
    counter.monsters = counter.monsters.saturating_sub(1);
}

pub fn count_player_removals(_trigger: On<Remove<Player>>, mut counter: ResMut<SpawnCounter>) {
    counter.players = counter.players.saturating_sub(1);
}

/// Give freshly spawned scene nodes the simulation metadata every renderer /
/// SoA consumer expects: a global cache, a unique order serial, a default
/// render order for nodes that have a local transform and the default
/// visibility-layer slot. Walked recursively along `Children` so nested
/// prefabs are covered.
fn ensure_spawn_metadata(world: &mut World, entity: Entity) {
    let children: Vec<Entity> = world
        .get::<Children>(entity)
        .map(|children| children.to_vec())
        .unwrap_or_default();
    // Visibility is not inherited from a parent: every entity starts on the
    // default slot and an authored value is set explicitly.
    if world.get::<VisibilityLayer>(entity).is_none() {
        world.entity_mut(entity).insert(VisibilityLayer::default());
    }
    if let Some(local) = world.get::<LocalTransform>(entity).copied() {
        if world.get::<GlobalTransform>(entity).is_none() {
            world
                .entity_mut(entity)
                .insert(GlobalTransform::from_local(local));
        }
        if world.get::<OrderSerial>(entity).is_none() {
            let serial = world.resource_mut::<OrderSerialAllocator>().alloc();
            world.entity_mut(entity).insert(serial);
        }
        if world.get::<RenderOrder>(entity).is_none() {
            world.entity_mut(entity).insert(RenderOrder::default());
        }
    }
    // Team is what marks a node as a sprite; a textured sprite without one
    // still reaches the SoA query, so the default keeps it visible.
    if world.get::<Team>(entity).is_none() && world.get::<SpriteTexture>(entity).is_some() {
        world.entity_mut(entity).insert(Team::default());
    }
    for child in children {
        ensure_spawn_metadata(world, child);
    }
}

/// Builds, audits and installs the simulation schedule. The schedule is only
/// installed when the audit passes: running an unaudited or unbuildable schedule
/// would panic inside bevy on first run (fail-soft: never let data kill the engine).
fn install_sim_schedule(app: &mut App) -> Result<SimOrderReport, SimOrderViolation> {
    let mut schedule = Schedule::new(Sim);
    schedule.set_executor(SingleThreadedExecutor::new());
    schedule.add_systems(
        (
            movement,
            wrap_bounds,
            propagate_transforms,
            animate,
            swarm,
            despawn_dead,
        )
            .chain(),
    );
    let pins = [
        SystemPin::new(movement, SIM_SYSTEM_NAMES[0]),
        SystemPin::new(wrap_bounds, SIM_SYSTEM_NAMES[1]),
        SystemPin::new(propagate_transforms, SIM_SYSTEM_NAMES[2]),
        SystemPin::new(animate, SIM_SYSTEM_NAMES[3]),
        SystemPin::new(swarm, SIM_SYSTEM_NAMES[4]),
        SystemPin::new(despawn_dead, SIM_SYSTEM_NAMES[5]),
    ];
    let report = audit_schedule(&mut schedule, app.world_mut(), &pins);
    if report.is_ok() {
        app.add_schedule(schedule);
    }
    report
}

/// Placement of one source row when it was despawned, kept so an undo can put
/// it back under the live structure it had then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tombstone {
    order: u32,
    /// Source id of the live parent when that parent was a row declared by the
    /// open scene file; `None` for a root (or a non-scene parent).
    live_parent: Option<u32>,
}

pub struct EngineWorld {
    app: App,
    sprites: SpriteSoa,
    sim_order: Result<SimOrderReport, SimOrderViolation>,
    /// Document the world was last loaded from; `None` until a file loads.
    scene_source: Option<SceneFile>,
    /// Asset that declares the rows of `scene_source`. A prefab-expanded child
    /// carries its prefab's guid instead, so a tombstone matches on both the id
    /// and this asset.
    scene_asset: AssetGuid,
    /// Source-node ids despawned by an authoring edit, with the placement they
    /// held then: exported documents drop their rows until `restore_node`
    /// clears them.
    deleted: BTreeMap<u32, Tombstone>,
    /// Table paths whose missing-table log line was already written in this
    /// session. Ordinary bookkeeping, not ECS state: never hashed or saved.
    pub(crate) table_miss_logged: BTreeSet<String>,
    /// Project-relative path of the scene a script asked to switch to at the
    /// next tick head. Ordinary bookkeeping like `table_miss_logged`: never
    /// hashed or saved.
    pub(crate) pending_scene: Option<String>,
}

/// Nearest ancestor `Tilemap` on `entity`'s `ChildOf` chain; cycle guarded.
fn nearest_tilemap_ancestor(world: &World, entity: Entity) -> Option<Entity> {
    let mut current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    let mut seen = BTreeSet::new();
    while let Some(ancestor) = current {
        if !seen.insert(ancestor) {
            return None;
        }
        if world.get::<Tilemap>(ancestor).is_some() {
            return Some(ancestor);
        }
        current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
    }
    None
}

/// Whether the in-range cell at `index` of the map with `expected` cells is
/// blocked: a collision-enabled bound `TileLayer` tile solid in the world's
/// [`TileSetStore`], a collision-enabled bound `TerrainLayer` whose cell holds
/// a blocking terrain of that tile set, or a `CollisionLayer` cell equal to 1.
fn tilemap_cell_blocks(world: &World, tilemap: Entity, expected: usize, index: usize) -> bool {
    let store = world.get_resource::<TileSetStore>();
    let layer_blocks = |entity: Entity| -> bool {
        if entity == tilemap || nearest_tilemap_ancestor(world, entity) != Some(tilemap) {
            return false;
        }
        if let Some(layer) = world.get::<TileLayer>(entity) {
            if layer.collision && layer.is_bound() {
                if let Some(cells) = world.get::<TileCells>(entity) {
                    if cells.0.len() == expected {
                        if let Some(&key) = cells.0.get(index) {
                            if key != 0 {
                                if let Some(entry) =
                                    store.and_then(|store| store.lookup_text(&layer.tileset))
                                {
                                    if entry.is_solid(key) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(layer) = world.get::<TerrainLayer>(entity) {
            if layer.collision && layer.is_bound() {
                if let Some(cells) = world.get::<TerrainCells>(entity) {
                    if cells.0.len() == expected {
                        if let Some(&id) = cells.0.get(index) {
                            if id != 0 {
                                if let Some(entry) =
                                    store.and_then(|store| store.lookup_text(&layer.tileset))
                                {
                                    if entry.is_terrain_blocking(id) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if world.get::<CollisionLayer>(entity).is_some() {
            if let Some(cells) = world.get::<CollisionCells>(entity) {
                if cells.0.len() == expected && cells.0.get(index) == Some(&1) {
                    return true;
                }
            }
        }
        false
    };
    // Hordes call this per monster per tick: visit only the layer entities
    // rather than every entity in the world.
    if let Some(query) = QueryState::<Entity, With<TileLayer>>::try_new(world) {
        for entity in query.iter_manual(world) {
            if layer_blocks(entity) {
                return true;
            }
        }
    }
    if let Some(query) = QueryState::<Entity, With<TerrainLayer>>::try_new(world) {
        for entity in query.iter_manual(world) {
            if layer_blocks(entity) {
                return true;
            }
        }
    }
    if let Some(query) = QueryState::<Entity, With<CollisionLayer>>::try_new(world) {
        for entity in query.iter_manual(world) {
            if layer_blocks(entity) {
                return true;
            }
        }
    }
    false
}

impl Default for EngineWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineWorld {
    /// Default world: `DEFAULT_SEED` as the simulation RNG seed.
    pub fn new() -> Self {
        Self::with_seed(DEFAULT_SEED)
    }

    /// World whose simulation RNG is addressed by `seed`.
    pub fn with_seed(seed: u64) -> Self {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            AssetPlugin::default(),
            ScenePlugin,
        ));
        app.insert_resource(SimTime::default());
        app.init_resource::<SpawnCounter>();
        app.init_resource::<StructureRev>();
        app.init_resource::<StructureDelta>();
        app.init_resource::<BindingsDirty>();
        app.init_resource::<ScriptLog>();
        app.init_resource::<ScriptWarnings>();
        app.init_resource::<ScriptEvents>();
        app.init_resource::<ScriptState>();
        app.init_resource::<UiViewport>();
        app.init_resource::<crate::user::UserSchemas>();
        app.init_resource::<crate::input::InputState>();
        app.init_resource::<crate::camera::ScriptCamera>();
        app.init_resource::<ClipTable>();
        app.init_resource::<SpriteKeyTable>();
        app.init_resource::<UiCommands>();
        app.init_resource::<UiEvents>();
        app.init_resource::<LayerMask>();
        app.init_resource::<TileSoa>();
        app.init_resource::<crate::collision::CollisionMeters>();
        app.init_resource::<SwarmScratch>();
        app.init_resource::<SwarmEvents>();
        app.init_resource::<SwarmEventLog>();
        app.init_resource::<SwarmMeters>();
        app.init_resource::<SwarmTeamLive>();
        app.init_resource::<SwarmProfileLives>();
        app.init_resource::<SwarmStatusDefs>();
        app.init_resource::<OrderSerialAllocator>();
        app.init_resource::<LocalIdAllocator>();
        app.insert_resource(SceneAsset(AssetGuid::nil()));
        app.insert_resource(SimRng { seed });
        app.init_resource::<SimTick>();
        {
            let world = app.world_mut();
            world.register_component::<SwarmStatus>();
            world
                .add_observer(count_monster_spawns)
                .insert(EngineObserver);
            world
                .add_observer(count_monster_removals)
                .insert(EngineObserver);
            world
                .add_observer(count_player_spawns)
                .insert(EngineObserver);
            world
                .add_observer(count_player_removals)
                .insert(EngineObserver);
            world
                .add_observer(bump_structure_on_add)
                .insert(EngineObserver);
            world
                .add_observer(bump_structure_on_remove)
                .insert(EngineObserver);
        }
        app.finish();
        let sim_order = install_sim_schedule(&mut app);
        Self {
            app,
            sprites: SpriteSoa::default(),
            sim_order,
            scene_source: None,
            scene_asset: AssetGuid::nil(),
            deleted: BTreeMap::new(),
            table_miss_logged: BTreeSet::new(),
            pending_scene: None,
        }
    }

    pub fn world(&self) -> &World {
        self.app.world()
    }

    pub fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    /// Spawn a BSN scene immediately (asset dependencies must be resolved;
    /// our prefabs are pure data so this always succeeds).
    pub fn spawn_scene<S: Scene>(&mut self, scene: S) -> Entity {
        let entity = self
            .world_mut()
            .spawn_scene(scene)
            .expect("bsn scene spawn")
            .id();
        ensure_spawn_metadata(self.world_mut(), entity);
        entity
    }

    pub fn spawn_monster(&mut self, x: f32, y: f32) -> Entity {
        self.spawn_scene(prefabs::monster(x, y))
    }

    pub fn spawn_player(&mut self, x: f32, y: f32) -> Entity {
        self.spawn_scene(prefabs::player(x, y))
    }

    /// Generate one static textured sprite from a project-relative texture
    /// path and region name.
    ///
    /// The entity carries [`LocalTransform`] (translation `(x, y)`, scale 1),
    /// [`SpriteTexture`] and `Team(1)`; the usual spawn metadata (global
    /// transform, order serial, render order, visibility slot) is filled in by
    /// the same pass every scene spawn goes through. It is not an authoring
    /// node: it carries no `Player` / `Monster` marker and never enters
    /// [`SceneNodeMeta`], the export base or a save. It reaches the sprite
    /// columns on the next refresh, exactly like `engine.spawn`.
    ///
    /// A non-finite position, a path or region [`SpriteKeyTable::resolve`]
    /// refuses, or a world without the host's key table answers an English
    /// reason and leaves the world untouched.
    pub fn spawn_sprite(
        &mut self,
        path: &str,
        region: &str,
        x: f32,
        y: f32,
    ) -> Result<Entity, String> {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("the position ({x}, {y}) must be finite"));
        }
        let texture = {
            let table = self
                .world()
                .get_resource::<SpriteKeyTable>()
                .ok_or_else(|| "the world has no sprite key table".to_owned())?;
            table.resolve(path, region)?
        };
        let entity = self
            .world_mut()
            .spawn((
                LocalTransform::from_translation(Vec2::new(x, y)),
                texture,
                Team(1),
            ))
            .id();
        ensure_spawn_metadata(self.world_mut(), entity);
        Ok(entity)
    }

    pub fn spawn_duel_arena(&mut self) -> Vec<Entity> {
        let roots = prefabs::spawn_duel_arena(self.world_mut());
        for entity in roots.iter().copied() {
            ensure_spawn_metadata(self.world_mut(), entity);
        }
        roots
    }

    /// Spawn every resolved scene node into the ECS (scene runtime mapping).
    /// The report carries the entity handles plus resolve/spawn warnings.
    pub fn spawn_resolved_scene(
        &mut self,
        resolved: &ResolvedScene,
    ) -> crate::scene_runtime::SpawnedScene {
        self.spawn_resolved_scene_under(resolved, None)
    }

    /// Spawn a resolved scene with a live parent context for its root, so a
    /// restored or pasted layer under an existing Tilemap resolves the map
    /// for its cell count and layer cap.
    fn spawn_resolved_scene_under(
        &mut self,
        resolved: &ResolvedScene,
        root_parent: Option<Entity>,
    ) -> crate::scene_runtime::SpawnedScene {
        // The allocator resource is taken out so the free function can borrow
        // the world mutably while still handing out unique serials.
        let mut serials =
            std::mem::take(&mut *self.world_mut().resource_mut::<OrderSerialAllocator>());
        let report = crate::scene_runtime::spawn_resolved_scene_with_parent(
            self.world_mut(),
            resolved,
            &mut serials,
            root_parent,
        );
        *self.world_mut().resource_mut::<OrderSerialAllocator>() = serials;
        report
    }

    /// Parse, expand and spawn one scene file; authoring metadata stays on the
    /// spawned entities.
    ///
    /// Parse or expansion failure returns the first error before anything is
    /// spawned, so the world is left untouched.
    pub fn spawn_scene_file(
        &mut self,
        json: &str,
        scene_guid: AssetGuid,
        prefabs: &PrefabLibrary,
    ) -> Result<SceneLoadReport, SceneError> {
        self.spawn_scene_document(SceneFile::from_json_str(json)?, scene_guid, prefabs)
    }

    /// Spawn one already parsed scene document: the in-memory form of
    /// [`spawn_scene_file`](Self::spawn_scene_file), for a host that holds the
    /// [`SceneFile`] and must not round-trip it through JSON text.
    ///
    /// A resolution failure leaves the world untouched, the same rule as the
    /// text entry point.
    pub fn spawn_scene_document(
        &mut self,
        file: SceneFile,
        scene_guid: AssetGuid,
        prefabs: &PrefabLibrary,
    ) -> Result<SceneLoadReport, SceneError> {
        let next_local_id = file.next_local_id;
        let resolved = match file.resolve(scene_guid, prefabs) {
            Ok(resolved) => resolved,
            Err(errors) => {
                return Err(errors.into_iter().next().unwrap_or_else(|| {
                    SceneError::Json("scene expansion failed without a reported error".to_owned())
                }))
            }
        };
        let spawned = self.spawn_resolved_scene(&resolved);
        self.observe_local_id(next_local_id);
        // The parsed document is the export base, edits and generated nodes
        // included; a failed load never replaces the previous source.
        self.scene_source = Some(file);
        self.scene_asset = scene_guid;
        self.world_mut().insert_resource(SceneAsset(scene_guid));
        self.deleted.clear();
        Ok(SceneLoadReport {
            nodes: spawned.by_local_id.len(),
            warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
        })
    }

    /// A world assembled from one scene document: `seed` seeds the simulation
    /// RNG and `mask` is the visibility mask. The one way a host, a sandbox or
    /// a test builds a world from a document; no script context is created.
    ///
    /// A resolution failure is the error: the world returned either holds the
    /// whole document or is not returned at all.
    pub fn from_scene_document(
        file: SceneFile,
        seed: u64,
        mask: u32,
        prefabs: &PrefabLibrary,
    ) -> Result<(Self, SceneLoadReport), SceneError> {
        let mut world = Self::with_seed(seed);
        let report = world.spawn_scene_document(file, AssetGuid::nil(), prefabs)?;
        // The mask follows the spawn, the order a host load has always used;
        // it is read at column refresh and picking, not during the spawn.
        world.set_layer_mask(mask);
        Ok((world, report))
    }

    /// The current world as an authoring document: the source document with
    /// live edits applied, plus every authoring node the source does not hold.
    ///
    /// The in-memory form of [`export_scene_text`](Self::export_scene_text):
    /// the same export, without the JSON text round trip. Pure; the source
    /// and its tombstones move only through [`commit_scene_text`](Self::commit_scene_text).
    pub fn export_scene_file(&self, registry: &ComponentRegistry) -> Result<SceneFile, SceneError> {
        let deleted: BTreeSet<u32> = self.deleted.keys().copied().collect();
        crate::scene_export::export_scene_file_with_deleted(
            self.world(),
            registry,
            self.scene_source.as_ref(),
            self.scene_asset,
            &deleted,
        )
    }

    /// [`Self::export_scene_file`] plus the export's English warnings (a
    /// prefab instance whose GUID is missing from the world's [`PrefabStore`]
    /// keeps its source overrides and reports one warning).
    pub fn export_scene_file_with_warnings(
        &self,
        registry: &ComponentRegistry,
    ) -> Result<(SceneFile, Vec<String>), SceneError> {
        let deleted: BTreeSet<u32> = self.deleted.keys().copied().collect();
        crate::scene_export::export_scene_file_with_report(
            self.world(),
            registry,
            self.scene_source.as_ref(),
            self.scene_asset,
            &deleted,
        )
    }

    /// Authoring text of the current world: the document it was loaded from
    /// (an empty scene when it never loaded one) with live edits applied.
    /// Pretty JSON plus one trailing newline.
    ///
    /// The export is pure: the source document and its tombstones move only
    /// when the host commits the written text through [`Self::commit_scene_text`].
    /// A failed write therefore leaves the previous base and undo intact.
    pub fn export_scene_text(&self, registry: &ComponentRegistry) -> Result<String, SceneError> {
        self.export_scene_text_with_warnings(registry)
            .map(|(text, _warnings)| text)
    }

    /// [`Self::export_scene_text`] plus the export's English warnings.
    pub fn export_scene_text_with_warnings(
        &self,
        registry: &ComponentRegistry,
    ) -> Result<(String, Vec<String>), SceneError> {
        let (file, warnings) = self.export_scene_file_with_warnings(registry)?;
        let mut text = file.to_json_string_pretty()?;
        text.push('\n');
        Ok((text, warnings))
    }

    /// Make one exported document the new export base: the file the user just
    /// wrote is what later edits and deletes apply to, and the tombstones go
    /// with the rows they removed. A malformed or invalid text is an error
    /// that keeps the previous source and tombstones untouched.
    pub fn commit_scene_text(&mut self, text: &str) -> Result<(), SceneError> {
        let file = SceneFile::from_json_str(text)?;
        self.scene_source = Some(file);
        self.deleted.clear();
        Ok(())
    }

    /// Re-spawn one deleted authoring subtree from the export base, keeping its
    /// node ids, component values, prefab reference and sibling order. The id
    /// must exist in the source document and be free in the live world.
    /// `prefabs` expands the rows' prefab references; a missing target degrades
    /// to a placeholder like a scene load does.
    ///
    /// Source rows still live (for example a child moved out before the parent
    /// was deleted) are left untouched; a tombstoned node moved in under the
    /// restored parent in its live lifetime comes back under it.
    pub fn restore_node(
        &mut self,
        handle: EntityHandle,
        prefabs: &PrefabLibrary,
    ) -> Result<SceneLoadReport, EditError> {
        let EntityHandle::Local(root_id) = handle else {
            return Err(EditError::NoLiveEntity(handle));
        };
        if resolve_handle_in(self.world(), self.scene_asset, handle).is_some() {
            return Err(EditError::NodeIdInUse(root_id));
        }
        let source = self.scene_source.as_ref().ok_or_else(|| {
            EditError::Scene(SceneError::Json(
                "no scene source is loaded; the node cannot be restored".to_owned(),
            ))
        })?;
        if source.node(root_id).is_none() {
            let Some((owner_row_id, siblings)) = source_added_nodes_list(source, root_id) else {
                return Err(EditError::Scene(SceneError::Json(format!(
                    "node {root_id} is not in the scene source"
                ))));
            };
            return self.restore_added_node(owner_row_id, siblings, root_id, prefabs);
        }

        // Source rows that vanished come back; live ones (moved-out children)
        // stay exactly where they are. A tombstoned row whose recorded live
        // parent is coming back joins the restore even outside the source
        // subtree, so a moved-in child returns under its parent.
        let mut restore_ids: BTreeSet<u32> = source_subtree_ids(source, root_id)
            .into_iter()
            .filter(|id| {
                *id == root_id
                    || resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(*id))
                        .is_none()
            })
            .collect();
        loop {
            let mut added = false;
            for (&id, tombstone) in &self.deleted {
                if restore_ids.contains(&id) || source.node(id).is_none() {
                    continue;
                }
                if resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(id))
                    .is_some()
                {
                    continue;
                }
                if tombstone
                    .live_parent
                    .is_some_and(|parent| restore_ids.contains(&parent))
                {
                    restore_ids.insert(id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let root_parent_id = match self.deleted.get(&root_id) {
            Some(tombstone) => tombstone.live_parent,
            None => source.node(root_id).and_then(|node| node.parent),
        };
        let mut file = SceneFile::new(SceneKind::Scene);
        let max_id = restore_ids.iter().next_back().copied().unwrap_or(root_id);
        file.next_local_id = self.next_node_id().max(max_id.saturating_add(1));
        let mut desired_orders: Vec<(u32, u32)> = Vec::with_capacity(restore_ids.len());
        for &id in &restore_ids {
            let mut row = source
                .node(id)
                .cloned()
                .ok_or_else(|| EditError::Scene(SceneError::Json(format!("node {id} vanished"))))?;
            let tombstone = self.deleted.get(&id).copied();
            let desired = tombstone
                .map(|tombstone| tombstone.order)
                .unwrap_or(row.order);
            desired_orders.push((id, desired));
            row.order = desired;
            if id == root_id {
                row.parent = None;
            } else {
                let live_parent = tombstone
                    .and_then(|tombstone| tombstone.live_parent)
                    .filter(|parent| *parent != id && restore_ids.contains(parent));
                let source_parent = row
                    .parent
                    .filter(|parent| *parent != id && restore_ids.contains(parent));
                row.parent = live_parent.or(source_parent);
            }
            file.nodes.push(row);
        }
        file.validate()
            .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;

        let resolved = file
            .resolve(self.scene_asset, prefabs)
            .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
        // Resolve the live parent before spawning so a restored layer under an
        // existing Tilemap resolves the map for its cells and layer cap.
        let root_parent = root_parent_id.and_then(|parent_id| {
            resolve_handle_in(
                self.world(),
                self.scene_asset,
                EntityHandle::Local(parent_id),
            )
        });
        let spawned = self.spawn_resolved_scene_under(&resolved, root_parent);
        self.observe_local_id(max_id.saturating_add(1));

        if let Some(parent) = root_parent {
            // The restored subtree was spawned from the scene document, so its
            // rows are the ones this file declares, not a colliding prefab node.
            let root =
                resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(root_id));
            if let Some(root) = root {
                self.world_mut().entity_mut(root).insert(ChildOf(parent));
                crate::edit::refresh_node_visibility(self.world_mut(), root);
            }
        }

        let placed: Vec<(Entity, u32, u32)> = desired_orders
            .iter()
            .filter_map(|&(id, desired)| {
                let entity =
                    resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(id))?;
                Some((entity, id, desired))
            })
            .collect();
        place_restored_orders(self.world_mut(), &placed);
        // The subtree spawned as a root; reattaching it to the live parent
        // must recompute every descendant's global transform.
        propagate_transforms(self.world_mut());
        for &(id, _) in &desired_orders {
            self.deleted.remove(&id);
        }

        Ok(SceneLoadReport {
            nodes: spawned.by_local_id.len(),
            warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
        })
    }

    /// Re-spawn one deleted scene-declared node that lived inside a prefab
    /// instance's structural `addedNodes` list, under its owning instance
    /// (and its internal or added parent) exactly where it was.
    fn restore_added_node(
        &mut self,
        owner_row_id: u32,
        siblings: Vec<SceneNode>,
        root_id: u32,
        prefabs: &PrefabLibrary,
    ) -> Result<SceneLoadReport, EditError> {
        let Some(root_row) = siblings.iter().find(|node| node.id == root_id).cloned() else {
            return Err(EditError::Scene(SceneError::Json(format!(
                "node {root_id} is not in the scene source"
            ))));
        };
        let Some(owner) = resolve_handle_in(
            self.world(),
            self.scene_asset,
            EntityHandle::Local(owner_row_id),
        ) else {
            return Err(EditError::Write(format!(
                "the owning instance row {owner_row_id} is not live"
            )));
        };
        let owner_guid = self
            .world()
            .get::<SceneNodeMeta>(owner)
            .and_then(|meta| meta.instance_of);
        let Some(owner_guid) = owner_guid else {
            return Err(EditError::Write(format!(
                "the owning row {owner_row_id} is not a prefab instance"
            )));
        };

        // Collect the added-node subtree by parent links inside its list.
        let mut ids = vec![root_id];
        let mut index = 0;
        while index < ids.len() {
            let parent = ids[index];
            for node in &siblings {
                if node.parent == Some(parent) && !ids.contains(&node.id) {
                    ids.push(node.id);
                }
            }
            index += 1;
        }
        let tombstone = self.deleted.get(&root_id).copied();
        let mut file = SceneFile::new(SceneKind::Scene);
        let max_id = ids.iter().copied().max().unwrap_or(root_id);
        file.next_local_id = self.next_node_id().max(max_id.saturating_add(1));
        let mut desired_orders: Vec<(u32, u32)> = Vec::with_capacity(ids.len());
        for id in &ids {
            let Some(mut row) = siblings.iter().find(|node| node.id == *id).cloned() else {
                continue;
            };
            let desired = if *id == root_id {
                tombstone
                    .map(|tombstone| tombstone.order)
                    .unwrap_or(row.order)
            } else {
                row.order
            };
            desired_orders.push((*id, desired));
            row.order = desired;
            row.parent = if *id == root_id {
                None
            } else {
                row.parent.filter(|parent| ids.contains(parent))
            };
            file.nodes.push(row);
        }
        file.validate()
            .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;

        // Resolve the live parent from the source row's parent key: another
        // added node id first, then a prefab-local node id, else the root.
        let parent_entity = root_row.parent.and_then(|parent_key| {
            let added_parent = siblings
                .iter()
                .any(|node| node.id == parent_key)
                .then_some(parent_key);
            if let Some(added_id) = added_parent {
                self.find_scene_descendant(owner, added_id)
            } else {
                self.find_instance_internal(owner, owner_guid, parent_key)
            }
        });
        let attach_parent = parent_entity.unwrap_or(owner);
        let resolved = file
            .resolve(self.scene_asset, prefabs)
            .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
        let spawned = self.spawn_resolved_scene_under(&resolved, Some(attach_parent));
        self.observe_local_id(max_id.saturating_add(1));
        let restored_root =
            resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(root_id))
                .ok_or_else(|| EditError::Write("restore produced no root node".to_owned()))?;
        if self
            .world()
            .get::<ChildOf>(restored_root)
            .map(ChildOf::parent)
            != Some(attach_parent)
        {
            self.world_mut()
                .entity_mut(restored_root)
                .insert(ChildOf(attach_parent));
            crate::edit::refresh_node_visibility(self.world_mut(), restored_root);
        }
        let placed: Vec<(Entity, u32, u32)> = desired_orders
            .iter()
            .filter_map(|&(id, desired)| {
                let entity =
                    resolve_handle_in(self.world(), self.scene_asset, EntityHandle::Local(id))?;
                Some((entity, id, desired))
            })
            .collect();
        place_restored_orders(self.world_mut(), &placed);
        propagate_transforms(self.world_mut());
        for (id, _) in &desired_orders {
            self.deleted.remove(id);
        }
        Ok(SceneLoadReport {
            nodes: spawned.by_local_id.len(),
            warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
        })
    }

    fn find_scene_descendant(&self, root: Entity, source_id: u32) -> Option<Entity> {
        let mut stack: Vec<Entity> = self
            .world()
            .get::<Children>(root)
            .map(|children| children.to_vec())
            .unwrap_or_default();
        let mut seen = BTreeSet::new();
        while let Some(entity) = stack.pop() {
            if !seen.insert(entity) {
                continue;
            }
            if let Some(meta) = self.world().get::<SceneNodeMeta>(entity) {
                if meta.source_asset == self.scene_asset && meta.source_id == source_id {
                    return Some(entity);
                }
            }
            if let Some(children) = self.world().get::<Children>(entity) {
                stack.extend(children.iter());
            }
        }
        None
    }

    fn find_instance_internal(
        &self,
        root: Entity,
        guid: AssetGuid,
        source_id: u32,
    ) -> Option<Entity> {
        let mut stack: Vec<Entity> = self
            .world()
            .get::<Children>(root)
            .map(|children| children.to_vec())
            .unwrap_or_default();
        let mut seen = BTreeSet::new();
        while let Some(entity) = stack.pop() {
            if !seen.insert(entity) {
                continue;
            }
            if let Some(meta) = self.world().get::<SceneNodeMeta>(entity) {
                if meta.source_asset == guid && meta.source_id == source_id {
                    return Some(entity);
                }
                if meta.instance_of.is_some() && entity != root {
                    continue;
                }
            }
            if let Some(children) = self.world().get::<Children>(entity) {
                stack.extend(children.iter());
            }
        }
        None
    }

    /// Raise the generated-node high-water mark to at least `used`.
    fn observe_local_id(&mut self, used: u32) {
        let next = self.next_node_id().max(used);
        self.world_mut().insert_resource(LocalIdAllocator { next });
    }

    /// Export-base document of this world: the last scene file that loaded
    /// successfully, edits and generated nodes included.
    pub(crate) fn scene_source(&self) -> Option<&SceneFile> {
        self.scene_source.as_ref()
    }

    /// Asset that declares the rows of [`Self::scene_source`].
    pub(crate) fn scene_asset(&self) -> AssetGuid {
        self.scene_asset
    }

    /// Replace the export-base document and its declaring asset; a world
    /// snapshot carries both over so the copy exports and tombstones the same.
    pub(crate) fn set_scene_source(&mut self, source: Option<SceneFile>, asset: AssetGuid) {
        self.scene_source = source;
        self.scene_asset = asset;
        self.world_mut().insert_resource(SceneAsset(asset));
    }

    /// Next generated node id; the host uses it for one spawn's `local:` handle.
    pub fn next_node_id(&self) -> u32 {
        self.world()
            .get_resource::<LocalIdAllocator>()
            .copied()
            .unwrap_or_default()
            .next
    }

    /// Whether the map cell `(x, y)` under `tilemap` is blocked.
    ///
    /// The sources present today are OR-ed: a collision-enabled `TileLayer`
    /// with a bound tile set whose tile key is solid in the world's
    /// [`TileSetStore`], a collision-enabled `TerrainLayer` whose cell holds a
    /// blocking terrain of that tile set, and a `CollisionLayer` cell equal to
    /// one. A degraded or unbound layer contributes nothing, and so does a
    /// layer whose dense cells length differs from the map's cell count; a
    /// cell outside the map is blocked. A non-Tilemap entity has no map and
    /// answers `false`.
    pub fn blocked(&self, tilemap: Entity, x: i64, y: i64) -> bool {
        let world = self.world();
        let Ok(tilemap_ref) = world.get_entity(tilemap) else {
            return false;
        };
        let Some(map) = tilemap_ref.get::<Tilemap>() else {
            return false;
        };
        if x < 0 || y < 0 || x >= i64::from(map.width) || y >= i64::from(map.height) {
            return true;
        }
        let index = y as usize * map.width as usize + x as usize;
        tilemap_cell_blocks(world, tilemap, map.cell_count(), index)
    }

    /// Whether the map cell containing world point `(world_x, world_y)` under
    /// `tilemap` is blocked.
    ///
    /// The Tilemap's own [`GlobalTransform`] maps cell-local pixels to world;
    /// the offset of any layer entity is not applied, matching the renderer.
    /// The point is mapped back through the inverse transform and floor-divided
    /// by `tile_size` to a cell, then answered like [`Self::blocked`]. A
    /// non-finite point, a missing transform, or a transform whose linear part
    /// is non-finite or has a determinant magnitude below `1e-9` answers
    /// `false`, as does a non-Tilemap entity.
    pub fn blocked_at(&self, tilemap: Entity, world_x: f32, world_y: f32) -> bool {
        if !world_x.is_finite() || !world_y.is_finite() {
            return false;
        }
        let world = self.world();
        let Ok(tilemap_ref) = world.get_entity(tilemap) else {
            return false;
        };
        let Some(map) = tilemap_ref.get::<Tilemap>().copied() else {
            return false;
        };
        let Some(global) = tilemap_ref.get::<GlobalTransform>().copied() else {
            return false;
        };
        let linear = global.linear();
        let translation = global.translation();
        let finite = linear.x_axis.x.is_finite()
            && linear.x_axis.y.is_finite()
            && linear.y_axis.x.is_finite()
            && linear.y_axis.y.is_finite()
            && translation.x.is_finite()
            && translation.y.is_finite();
        if !finite {
            return false;
        }
        let determinant = linear.determinant();
        if !determinant.is_finite() || determinant.abs() < 1e-9 {
            return false;
        }
        let Some(inverse) = crate::transform::try_invert(global.affine()) else {
            return false;
        };
        if map.tile_size == 0 {
            return false;
        }
        let size = map.tile_size as f32;
        let local = inverse.transform_point2(Vec2::new(world_x, world_y));
        let cell_x = (local.x / size).floor();
        let cell_y = (local.y / size).floor();
        if !cell_x.is_finite() || !cell_y.is_finite() {
            return false;
        }
        self.blocked(tilemap, cell_x as i64, cell_y as i64)
    }

    /// Write one writable component leaf; globals are recomputed on success.
    pub fn set_field(
        &mut self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
        component: &str,
        field: &str,
        value: FieldValue,
    ) -> Result<(), EditError> {
        crate::edit::set_field(self.world_mut(), registry, handle, component, field, value)
    }

    /// Move one entity so its world translation becomes `(x, y)`: the parent
    /// chain's inverse is computed in the engine, so a scaled or rotated
    /// parent lands the entity where the caller asked. A missing entity or a
    /// non-invertible parent answers an English error and leaves the world
    /// untouched.
    pub fn set_world_position(
        &mut self,
        handle: EntityHandle,
        x: f32,
        y: f32,
    ) -> Result<(), EditError> {
        if !x.is_finite() || !y.is_finite() {
            return Err(EditError::Write("world position must be finite".to_owned()));
        }
        let entity = resolve_handle(self.world(), handle).ok_or(EditError::NoLiveEntity(handle))?;
        crate::transform::set_world_position(self.world_mut(), entity, Vec2::new(x, y))
            .map_err(|error| EditError::Write(error.to_string()))
    }

    /// Add one attachable component from its registry default.
    pub fn add_component(
        &mut self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
        component: &str,
    ) -> Result<(), EditError> {
        crate::edit::add_component(self.world_mut(), registry, handle, component)
    }

    /// Remove one attachable component.
    pub fn remove_component(
        &mut self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
        component: &str,
    ) -> Result<(), EditError> {
        crate::edit::remove_component(self.world_mut(), registry, handle, component)
    }

    /// Spawn one generated root node; expansion goes through the scene resolver.
    pub fn spawn_node(
        &mut self,
        node: NewNode,
        prefabs: &PrefabLibrary,
    ) -> Result<SceneLoadReport, EditError> {
        let id = node.id;
        let outcome = crate::edit::spawn_node(self.world_mut(), node, prefabs);
        if outcome.is_ok() {
            self.deleted.remove(&id);
        }
        outcome
    }

    /// Move one authored node under `parent` (`None` is a root) at `index`
    /// among its new siblings, keeping the node's world transform.
    pub fn move_node(
        &mut self,
        handle: EntityHandle,
        parent: Option<EntityHandle>,
        index: u32,
    ) -> Result<(), EditError> {
        crate::edit::move_node(self.world_mut(), handle, parent, index)
    }

    /// Despawn one live node and its descendants; source rows are tombstoned
    /// with their live placement so the next export drops them and an undo can
    /// put them back where they were.
    pub fn despawn_node(&mut self, handle: EntityHandle) -> Result<(), EditError> {
        let records = self.subtree_tombstones(handle);
        let outcome = crate::edit::despawn_node(self.world_mut(), handle);
        if outcome.is_ok() {
            self.deleted.extend(records);
        }
        outcome
    }

    /// Duplicate one live scene row and its scene-declared descendants under
    /// the same parent; the copy takes `root_id..root_id + rows` and returns
    /// the fresh ids.
    ///
    /// A prefab instance row is copied as an instance row carrying the current
    /// difference against its prefab library; internal prefab nodes are never
    /// copied into the scene rows.
    pub fn duplicate_node(
        &mut self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
        root_id: u32,
    ) -> Result<SceneLoadReport, EditError> {
        let source_nodes: BTreeMap<u32, crate::scene::SceneNode> = self
            .scene_source
            .as_ref()
            .map(|file| {
                file.nodes
                    .iter()
                    .map(|node| (node.id, node.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let library = self
            .world()
            .get_resource::<PrefabStore>()
            .map(|store| std::sync::Arc::clone(&store.library))
            .unwrap_or_else(|| std::sync::Arc::new(PrefabLibrary::new()));
        let outcome = crate::edit::duplicate_node(
            self.world_mut(),
            registry,
            handle,
            root_id,
            &library,
            &source_nodes,
        );
        match outcome {
            Ok((report, new_ids)) => {
                for id in &new_ids {
                    self.deleted.remove(id);
                }
                Ok(report)
            }
            Err(error) => Err(error),
        }
    }

    /// Paste the single-root document text `document` under `parent` at
    /// `index` among its new siblings, giving its rows the ids
    /// `root_id..root_id + n - 1` in depth-first pre-order.
    ///
    /// The text must parse as a valid scene document; a parse or validation
    /// failure is [`EditError::Scene`]. Prefab instance rows expand through the
    /// world's [`PrefabStore`] library (an empty library when the world has no
    /// store), so a missing prefab degrades to a placeholder plus a warning.
    pub fn paste_nodes(
        &mut self,
        registry: &ComponentRegistry,
        document: &str,
        parent: Option<EntityHandle>,
        index: u32,
        root_id: u32,
    ) -> Result<SceneLoadReport, EditError> {
        let file = SceneFile::from_json_str(document).map_err(EditError::Scene)?;
        let id_count = u32::try_from(file.nodes.len()).unwrap_or(u32::MAX);
        let library = {
            let world = self.world();
            world
                .get_resource::<PrefabStore>()
                .map(|store| std::sync::Arc::clone(&store.library))
                .unwrap_or_else(|| std::sync::Arc::new(PrefabLibrary::new()))
        };
        let outcome = crate::edit::paste_nodes(
            self.world_mut(),
            registry,
            &file,
            parent,
            index,
            root_id,
            &library,
        );
        if outcome.is_ok() {
            for offset in 0..id_count {
                self.deleted.remove(&root_id.saturating_add(offset));
            }
        }
        outcome
    }

    /// Export one live authoring node subtree as a single-root scene document
    /// against the current scene source (the base for source row extras and
    /// instance components). Dead handles and prefab-internal nodes are
    /// refused; the world is never changed.
    pub fn export_subtree(
        &self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
    ) -> Result<SceneFile, EditError> {
        crate::scene_export::export_subtree(
            self.world(),
            registry,
            handle,
            self.scene_source.as_ref(),
        )
    }

    /// Source rows in one live node subtree with the placement they hold now:
    /// only ids the export base declares are tombstone material (a
    /// prefab-expanded child has no row of its own), and a parent outside the
    /// scene rows records no live parent.
    fn subtree_tombstones(&self, handle: EntityHandle) -> Vec<(u32, Tombstone)> {
        let Some(root) = resolve_handle(self.world(), handle) else {
            return Vec::new();
        };
        let Some(source) = self.scene_source.as_ref() else {
            return Vec::new();
        };
        crate::edit::node_subtree(self.world(), root)
            .into_iter()
            .filter_map(|entity| {
                let meta = self.world().get::<SceneNodeMeta>(entity)?;
                if meta.source_asset != self.scene_asset
                    || source_find_node(source, meta.source_id).is_none()
                {
                    return None;
                }
                let live_parent = self
                    .world()
                    .get::<ChildOf>(entity)
                    .map(ChildOf::parent)
                    .filter(|parent| *parent != entity)
                    .and_then(|parent| self.world().get::<SceneNodeMeta>(parent))
                    .filter(|parent| {
                        parent.source_asset == self.scene_asset
                            && source.node(parent.source_id).is_some()
                    })
                    .map(|parent| parent.source_id);
                Some((
                    meta.source_id,
                    Tombstone {
                        order: meta.order,
                        live_parent,
                    },
                ))
            })
            .collect()
    }

    pub fn clear_monsters(&mut self) {
        crate::sim::despawn_all_with::<Monster>(self.world_mut());
    }

    /// The declared script-state table, if the world was built through
    /// [`EngineWorld`] (it always is; the `Option` keeps a hand-built world
    /// from panicking on a read).
    pub fn script_state(&self) -> Option<&ScriptState> {
        self.world().get_resource::<ScriptState>()
    }

    /// Advance the simulation by `dt` seconds (one main-loop iteration).
    ///
    /// The tick counter advances first, so every addressed RNG draw in this tick
    /// sees the new counter. Only the audited `Sim` schedule runs — never bevy's
    /// `Main` family, which carries plugin systems outside the deterministic
    /// path. Change trackers are cleared and the sprite columns refreshed
    /// afterwards. When the schedule audit failed, the simulation is skipped and
    /// only the refresh runs (report, never panic).
    ///
    /// A non-finite or non-positive `dt` skips the whole tick and returns a
    /// steady refresh: the first-party caller always passes the fixed `STEP`,
    /// but this is public API and a bad `dt` must not poison `elapsed` or run
    /// the simulation backwards.
    pub fn tick(&mut self, dt: f32) -> crate::soa::Refresh {
        if !dt.is_finite() || dt <= 0.0 {
            return crate::soa::Refresh::Steady(self.sprites().generation());
        }
        self.world_mut().resource_mut::<SimTick>().advance();
        {
            let mut time = self.world_mut().resource_mut::<SimTime>();
            time.dt = dt;
            time.elapsed += dt;
        }
        if self.sim_order.is_ok() {
            if let Err(err) = self.world_mut().try_run_schedule(Sim) {
                self.sim_order = Err(SimOrderViolation::Run(err.to_string()));
            }
        }
        let pending_logs = self
            .world_mut()
            .get_resource_mut::<SwarmStatusDefs>()
            .map(|mut defs| defs.take_pending())
            .unwrap_or_default();
        for line in pending_logs {
            self.api_log(&line);
        }
        self.world_mut().clear_trackers();
        self.refresh_sprites()
    }

    /// Advance only the animation clock by `dt` seconds (the authoring
    /// world's tick): a valid `dt` moves `SimTick`/`SimTime` and steps every
    /// [`Animator`] exactly as the `animate` system does, while movement,
    /// wrap, swarm and despawn never run. Trackers are cleared and the sprite
    /// columns refreshed afterwards. A non-finite or non-positive `dt` skips
    /// the whole tick and returns a steady refresh, the same rule as
    /// [`tick`](Self::tick).
    pub fn tick_anim(&mut self, dt: f32) -> crate::soa::Refresh {
        if !dt.is_finite() || dt <= 0.0 {
            return crate::soa::Refresh::Steady(self.sprites().generation());
        }
        self.world_mut().resource_mut::<SimTick>().advance();
        {
            let mut time = self.world_mut().resource_mut::<SimTime>();
            time.dt = dt;
            time.elapsed += dt;
        }
        if self.sim_order.is_ok() {
            crate::anim::animate_world(self.world_mut());
        }
        self.world_mut().clear_trackers();
        self.refresh_sprites()
    }

    /// The violation found by the schedule audit, if any (reported, never panics).
    pub fn sim_order_violation(&self) -> Option<&SimOrderViolation> {
        self.sim_order.as_ref().err()
    }

    /// Audited execution order of the simulation systems (empty when the audit failed).
    pub fn sim_system_order(&self) -> &[String] {
        match &self.sim_order {
            Ok(report) => &report.systems,
            Err(_) => &[],
        }
    }

    /// Refresh the column store without running systems (budget accounting / borrower structural reconcile).
    /// A binding written outside the engine tick is read here and the marker
    /// goes away.
    pub fn refresh_sprites(&mut self) -> crate::soa::Refresh {
        let Self { app, sprites, .. } = self;
        let world = app.world_mut();
        world.remove_resource::<BindingsDirty>();
        let rev = world.resource::<StructureRev>().0;
        sprites.refresh(world, rev)
    }

    /// Advance the tile chunk plane by one frame's rebuild budget and merge its
    /// draw index with the sprite rows, without running systems. The host frame
    /// path calls this after the sprite columns are current; scene assembly
    /// installs its tile set snapshot before the first frame, so loading a
    /// valid map never warns about a missing store.
    pub fn refresh_tiles(&mut self) {
        let Self { app, sprites, .. } = self;
        refresh_tile_plane(app.world_mut(), sprites);
    }

    /// Whether a script rebound a sprite since the last column refresh: the
    /// columns do not show that binding yet.
    pub fn bindings_dirty(&self) -> bool {
        self.world().contains_resource::<BindingsDirty>()
    }

    /// Set the visibility-layer mask and refresh the sprite columns right
    /// away, so a paused world repaints the new slot set without waiting for
    /// a tick (the host's per-frame refresh is a no-op once columns are
    /// current).
    pub fn set_layer_mask(&mut self, mask: u32) {
        self.world_mut().insert_resource(LayerMask(mask));
        self.refresh_sprites();
    }

    /// Current visibility-layer mask (bit `i` = slot `i` visible, LSB first).
    pub fn layer_mask(&self) -> u32 {
        layer_mask_of(self.world())
    }

    /// Whether the entity's visibility-layer slot is visible under the current
    /// mask. An entity without `VisibilityLayer` belongs to the default slot;
    /// a slot number outside the fixed slot range is always visible.
    pub fn entity_layer_visible(&self, entity: Entity) -> bool {
        let mask = self.layer_mask();
        let layer = self
            .world()
            .get::<VisibilityLayer>(entity)
            .copied()
            .unwrap_or_default();
        layer_visible(layer.0, mask)
    }

    /// Whether the sprite columns are behind the ECS: the sprite set changed
    /// since the last refresh and no tick has caught up yet.
    pub fn columns_stale(&self) -> bool {
        self.sprites.is_behind(self.structure_rev())
    }

    /// Lent-state write window (the binding's no-JS window path): ECS -> caller slices.
    pub fn sprites_write_xy(&mut self, x: &mut [f64], y: &mut [f64]) -> Result<usize, usize> {
        let world = self.app.world_mut();
        self.sprites.write_xy(world, x, y)
    }

    /// Structural rebuild (borrower called after detaching old buffers): fresh columns, no re-bumped generation.
    pub fn sprites_rebuild(&mut self) -> u64 {
        let world = self.app.world_mut();
        self.sprites.rebuild(world)
    }

    pub fn spawn_counter(&self) -> SpawnCounter {
        *self.world().resource::<SpawnCounter>()
    }

    pub fn count_monsters(&self) -> u64 {
        self.spawn_counter().monsters
    }

    pub fn count_players(&self) -> u64 {
        self.spawn_counter().players
    }

    pub fn entity_count(&self) -> usize {
        self.world().iter_entities().count()
    }

    pub fn elapsed(&self) -> f32 {
        self.world().resource::<SimTime>().elapsed
    }

    /// Master seed of the simulation RNG.
    pub fn seed(&self) -> u64 {
        self.world().resource::<SimRng>().seed
    }

    /// Current tick counter (the RNG `counter`) plus its overflow epoch.
    pub fn sim_tick(&self) -> SimTick {
        *self.world().resource::<SimTick>()
    }

    /// Addressed draw at the current tick (f64 in `[0, 1)`); pure, no hidden state.
    pub fn rand(&self, domain: RngDomain, key: u64) -> f64 {
        let tick = self.sim_tick();
        to_unit_f64(mix(self.seed(), domain, tick.resolve_key(key), tick.tick))
    }

    /// Same address, f32 in `[0, 1)`.
    pub fn rand_f32(&self, domain: RngDomain, key: u64) -> f32 {
        let tick = self.sim_tick();
        to_unit_f32(mix(self.seed(), domain, tick.resolve_key(key), tick.tick))
    }

    /// Column-store access (render/lending channel; lent-state semantics in `soa::SpriteSoa`).
    pub fn sprites(&self) -> &SpriteSoa {
        &self.sprites
    }

    pub fn sprites_mut(&mut self) -> &mut SpriteSoa {
        &mut self.sprites
    }

    /// Current structure version (observer counter; changes whenever the sprite entity set changes).
    pub fn structure_rev(&self) -> u64 {
        self.world().resource::<StructureRev>().0
    }

    /// Current render permutation: the visible rows in draw order (rows whose
    /// visibility-layer slot is hidden are absent; rows themselves never move).
    pub fn render_index(&self) -> &[u32] {
        self.sprites.render_index()
    }

    /// The world's tile chunk plane, when the world was built through
    /// [`EngineWorld`] (it always is; the `Option` keeps a hand-built world
    /// from panicking on a read).
    pub fn tiles(&self) -> Option<&TileSoa> {
        self.world().get_resource::<TileSoa>()
    }

    /// Latest tile-plane meters for the host statistics page (display data;
    /// never part of the world hash).
    pub fn tile_meters(&self) -> crate::tile_plane::TileMeters {
        self.world()
            .get_resource::<TileSoa>()
            .map(TileSoa::meters)
            .unwrap_or_default()
    }

    /// Hand the sprite columns and the tile plane (where the draw index is
    /// already merged with the sprite rows) to a render callback. A lent
    /// sprite column passes its JS-owned x/y slices as `lent_xy`.
    pub fn with_render_columns<'a, R>(
        &'a self,
        alpha: f32,
        lent_xy: Option<(&'a [f64], &'a [f64])>,
        f: impl FnOnce(crate::soa::SpriteCols<'a>, Option<TileCols<'a>>) -> R,
    ) -> R {
        let cols = self.sprites.cols();
        let tiles = self.world().get_resource::<TileSoa>().map(TileSoa::cols);
        let (x, y) = match lent_xy {
            Some((x, y)) => (x, y),
            None => (cols.x, cols.y),
        };
        f(
            crate::soa::SpriteCols {
                x,
                y,
                alpha,
                ..cols
            },
            tiles,
        )
    }

    /// Host picking: topmost sprite under a world-space point.
    pub fn pick(&mut self, x: f32, y: f32) -> Option<Entity> {
        crate::pick::pick(self.world_mut(), x, y)
    }

    /// Details payload for one entity (`None` once it is despawned).
    pub fn snapshot(&self, entity: Entity) -> Option<crate::pick::EntitySnapshot> {
        crate::pick::snapshot(self.world(), entity)
    }

    /// Linear part of one entity's global transform — what its sprite's
    /// corners are placed by. `None` without a global transform.
    pub fn global_linear(&self, entity: Entity) -> Option<Mat2> {
        self.world()
            .get::<GlobalTransform>(entity)
            .map(|global| global.linear())
    }

    /// Take the `engine.log` lines buffered since the last call, oldest first.
    pub fn drain_script_log(&mut self) -> Vec<String> {
        self.world_mut()
            .get_resource_mut::<ScriptLog>()
            .map(|mut log| log.drain())
            .unwrap_or_default()
    }

    /// Take the `engine.warn` lines buffered since the last call, oldest first.
    pub fn drain_script_warnings(&mut self) -> Vec<String> {
        self.world_mut()
            .get_resource_mut::<ScriptWarnings>()
            .map(|mut warnings| warnings.drain())
            .unwrap_or_default()
    }

    /// Digest of the tables a save of this world pins: `Some` only when the
    /// world carries a non-empty [`TableStore`], `None` when it carries none
    /// or an empty one.
    pub fn table_snapshot_digest(&self) -> Option<StateDigest> {
        self.world()
            .get_resource::<TableStore>()
            .filter(|store| !store.is_empty())
            .map(|store| store.digest)
    }

    /// Copy the per-session missing-table log set from another world, so a
    /// loaded world keeps answering one red line per missing path.
    pub fn copy_table_miss_log_from(&mut self, other: &EngineWorld) {
        self.table_miss_logged = other.table_miss_logged.clone();
    }

    /// Take the scene switch a script requested since the last tick head.
    pub fn take_pending_scene(&mut self) -> Option<String> {
        self.pending_scene.take()
    }

    /// Enqueue one `engine.log` line without printing it: a world swap moves
    /// the replaced context's untaken lines into the new world this way.
    pub fn push_script_log(&mut self, line: &str) {
        if let Some(mut log) = self.world_mut().get_resource_mut::<ScriptLog>() {
            log.push(line);
        }
    }

    /// Enqueue one `engine.warn` line without printing it: the world-swap
    /// counterpart of [`Self::push_script_log`].
    pub fn push_script_warning(&mut self, line: &str) {
        if let Some(mut warnings) = self.world_mut().get_resource_mut::<ScriptWarnings>() {
            warnings.push(line);
        }
    }

    /// Take the host events `engine.emit` queued since the last drain, oldest
    /// first, plus the number dropped since then. Display/host data: never
    /// part of the simulation digest or a snapshot.
    pub fn drain_script_events(&mut self) -> (Vec<ScriptEvent>, u64) {
        self.world_mut()
            .get_resource_mut::<ScriptEvents>()
            .map(|mut events| events.drain())
            .unwrap_or_default()
    }

    /// Take the `engine.ui.*` commands queued since the last drain, oldest
    /// first, plus the number dropped since then. Host display data, like the
    /// events: never part of the simulation digest or a snapshot.
    pub fn drain_ui_commands(&mut self) -> (Vec<UiCommand>, u64) {
        self.world_mut()
            .get_resource_mut::<UiCommands>()
            .map(|mut ui| ui.drain())
            .unwrap_or_default()
    }

    /// The current tick and its overflow epoch as one number: the stamp a
    /// pointer action carries when the host queues it.
    pub fn ui_tick(&self) -> u64 {
        let tick = self.sim_tick();
        (u64::from(tick.epoch) << 32) | u64::from(tick.tick)
    }

    /// Queue one discrete pointer action for the script, stamped with the
    /// current tick. Called by a host that hit-tests its panel layer; host
    /// display data, never part of the digest or a snapshot.
    pub fn push_ui_pointer(
        &mut self,
        kind: UiPointerKind,
        node: u32,
        path: Vec<u32>,
        x: f32,
        y: f32,
        button: u8,
    ) {
        let tick = self.ui_tick();
        if let Some(mut events) = self.world_mut().get_resource_mut::<UiEvents>() {
            events.push_pointer(UiPointerEvent {
                kind,
                node,
                path,
                x,
                y,
                tick,
                button,
            });
        }
    }

    /// Replace the hover state a script diffs against.
    pub fn set_ui_hover(&mut self, hover: Option<UiHover>) {
        if let Some(mut events) = self.world_mut().get_resource_mut::<UiEvents>() {
            events.set_hover(hover);
        }
    }

    /// Record one scroll container's net offset.
    pub fn set_ui_scroll(&mut self, scroll: UiScroll) {
        if let Some(mut events) = self.world_mut().get_resource_mut::<UiEvents>() {
            events.set_scroll(scroll);
        }
    }

    /// Forget queued actions and both sides of the state diff (a UI context
    /// swap: a new scene, script or play session).
    pub fn clear_ui_events(&mut self) {
        if let Some(mut events) = self.world_mut().get_resource_mut::<UiEvents>() {
            events.clear();
        }
    }

    /// Queued actions and drops since the last clear.
    pub fn ui_event_counts(&self) -> (usize, u64) {
        self.world()
            .get_resource::<UiEvents>()
            .map(|events| events.counts())
            .unwrap_or((0, 0))
    }

    pub fn kill(&mut self, id: i64) {
        let Some(entity) = Entity::try_from_bits(id as u64) else {
            return;
        };
        if self.world().get_entity(entity).is_err() {
            return;
        }
        // Engine-internal entities: resource entities (despawning one makes the
        // next resource access panic) and the lifecycle observers themselves.
        let internal = self
            .world()
            .get::<bevy_ecs::resource::IsResource>(entity)
            .is_some()
            || self.world().get::<EngineObserver>(entity).is_some();
        if internal {
            self.api_log(&format!(
                "engine.kill: refused an engine-internal entity {id}"
            ));
            return;
        }
        self.world_mut().entity_mut(entity).despawn();
    }
}

/// Rebuild the tile plane while keeping it a world resource: the plane is
/// taken out, rebuilt against the world, then put back, so queries and the
/// mutable plane never borrow the world twice.
fn refresh_tile_plane(world: &mut World, sprites: &SpriteSoa) {
    let mut tiles = world.remove_resource::<TileSoa>().unwrap_or_default();
    tiles.refresh(world, sprites);
    world.insert_resource(tiles);
}

/// Place freshly restored siblings at their recorded orders, grouped by live
/// parent. Siblings sort by `(desired order, source id, entity bits)` and are
/// placed last-first so equal desired orders keep that sequence. When a desired
/// order is already held by a live sibling, the colliding and later siblings
/// shift up by one, preserving their relative order; gaps elsewhere stay.
fn place_restored_orders(world: &mut World, restored: &[(Entity, u32, u32)]) {
    let mut groups: BTreeMap<Option<Entity>, Vec<(u32, u32, Entity)>> = BTreeMap::new();
    for &(entity, source_id, desired) in restored {
        let parent = world.get::<ChildOf>(entity).map(ChildOf::parent);
        groups
            .entry(parent)
            .or_default()
            .push((desired, source_id, entity));
    }
    for (parent, mut siblings) in groups {
        siblings.sort_unstable_by_key(|&(desired, source_id, entity)| {
            (desired, source_id, entity.to_bits())
        });
        let live_siblings = crate::edit::writable_siblings(world, parent);
        for index in (0..siblings.len()).rev() {
            let (desired, _source_id, entity) = siblings[index];
            let pending: Vec<Entity> = siblings[..index].iter().map(|&(_, _, e)| e).collect();
            let settled: Vec<Entity> = live_siblings
                .iter()
                .copied()
                .filter(|other| *other != entity && !pending.contains(other))
                .collect();
            let collision = settled.iter().any(|other| {
                world
                    .get::<SceneNodeMeta>(*other)
                    .is_some_and(|meta| meta.order == desired)
            });
            if collision {
                for other in &settled {
                    if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(*other) {
                        if meta.order >= desired {
                            meta.order = meta.order.saturating_add(1);
                        }
                    }
                }
            }
            if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(entity) {
                meta.order = desired;
            }
        }
    }
}

/// One row in the source document, including rows inside prefab structural
/// `addedNodes` lists.
fn source_find_node(source: &SceneFile, id: u32) -> Option<&SceneNode> {
    if let Some(node) = source.node(id) {
        return Some(node);
    }
    source.nodes.iter().find_map(|row| {
        row.prefab
            .as_ref()
            .and_then(|prefab| prefab_find_added_node(prefab, id))
    })
}

fn prefab_find_added_node(prefab: &PrefabRef, id: u32) -> Option<&SceneNode> {
    if let Some(node) = prefab.added_nodes.iter().find(|node| node.id == id) {
        return Some(node);
    }
    prefab.added_nodes.iter().find_map(|node| {
        node.prefab
            .as_ref()
            .and_then(|inner| prefab_find_added_node(inner, id))
    })
}

/// The addedNodes list containing `id` and the id of the node row whose
/// prefab reference owns that list (the scene row, or a nested added node).
fn source_added_nodes_list(source: &SceneFile, id: u32) -> Option<(u32, Vec<SceneNode>)> {
    fn find_in(owner_id: u32, prefab: &PrefabRef, id: u32) -> Option<(u32, Vec<SceneNode>)> {
        if prefab.added_nodes.iter().any(|node| node.id == id) {
            return Some((owner_id, prefab.added_nodes.clone()));
        }
        prefab.added_nodes.iter().find_map(|node| {
            node.prefab
                .as_ref()
                .and_then(|inner| find_in(node.id, inner, id))
        })
    }
    source.nodes.iter().find_map(|row| {
        let prefab = row.prefab.as_ref()?;
        find_in(row.id, prefab, id)
    })
}

/// Ids of `root_id` and its declared descendants in a scene document.
fn source_subtree_ids(source: &SceneFile, root_id: u32) -> Vec<u32> {
    let mut ids = vec![root_id];
    let mut index = 0;
    while index < ids.len() {
        let parent = ids[index];
        for node in &source.nodes {
            if node.parent == Some(parent) {
                ids.push(node.id);
            }
        }
        index += 1;
    }
    ids
}

/// First reported export/expansion error, mirroring the loader's single-error report.
fn first_scene_error(errors: Vec<SceneError>) -> SceneError {
    errors.into_iter().next().unwrap_or_else(|| {
        SceneError::Json("scene expansion failed without a reported error".to_owned())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{TextureBinding, TextureSlots};
    use crate::script::ScriptApi;

    const SHEET: u128 = 0x1CE;

    /// A world with one host-installed sheet: `assets/items.png`, 2 cells
    /// named `gem` and `coin`, uploaded to renderer slot 5.
    fn textured_world() -> (EngineWorld, AssetGuid) {
        let guid = AssetGuid::from_u128(SHEET);
        let mut world = EngineWorld::new();
        let mut keys = SpriteKeyTable::new();
        keys.insert(
            guid,
            "assets/items.png",
            2,
            vec!["gem".to_owned(), "coin".to_owned()],
        );
        world.world_mut().insert_resource(keys);
        let mut slots = TextureSlots::new();
        slots.set_binding(
            guid,
            TextureBinding::with_regions_and_sizes(
                5,
                vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]],
                vec![[16.0, 16.0], [16.0, 16.0]],
            ),
        );
        world.world_mut().insert_resource(slots);
        (world, guid)
    }

    #[test]
    fn a_world_from_a_document_carries_its_seed_and_mask() {
        let document =
            SceneFile::from_json_str(crate::boot_scene::BOOT_SCENE).expect("the boot scene parses");
        let (world, report) =
            EngineWorld::from_scene_document(document, 7, 0x1, &PrefabLibrary::new())
                .expect("the boot document assembles");
        assert_eq!(report.nodes, 122, "61 roots plus one Hitbox child each");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(world.seed(), 7);
        assert_eq!(world.layer_mask(), 0x1);
    }

    #[test]
    fn api_spawn_sprite_generates_a_textured_sprite_that_enters_the_columns() {
        let (mut world, guid) = textured_world();
        let id = world.api_spawn_sprite("assets/items.png", "coin", 40.0, 56.0);
        assert_ne!(id, 0, "a valid call answers an entity id");

        let entity = Entity::try_from_bits(id as u64).expect("the id names an entity");
        let spawned = world.world().entity(entity);
        assert_eq!(
            spawned.get::<SpriteTexture>(),
            Some(&SpriteTexture { guid, region: 1 })
        );
        let local = spawned.get::<LocalTransform>().expect("a local transform");
        assert_eq!(local.translation, Vec2::new(40.0, 56.0));
        assert_eq!(local.scale, Vec2::ONE);
        assert_eq!(spawned.get::<Team>(), Some(&Team(1)));
        assert!(spawned.get::<Player>().is_none(), "not an authoring player");
        assert!(spawned.get::<Monster>().is_none());
        assert!(
            spawned.get::<SceneNodeMeta>().is_none(),
            "a generated sprite has no scene row"
        );
        assert!(spawned.get::<GlobalTransform>().is_some());
        assert!(spawned.get::<OrderSerial>().is_some());
        assert!(spawned.get::<RenderOrder>().is_some());
        assert!(spawned.get::<VisibilityLayer>().is_some());

        world.refresh_sprites();
        let cols = world.sprites().cols();
        assert_eq!(cols.x[0], 40.0);
        assert_eq!(cols.y[0], 56.0);
        assert_eq!(cols.texture[0], 5);
        assert_eq!(cols.uv[0], [0.5, 0.0, 1.0, 1.0]);
        assert_eq!((cols.width[0], cols.height[0]), (16.0, 16.0));
        assert_eq!(cols.team[0], 1);
    }

    #[test]
    fn a_refused_spawn_adds_no_entity_and_logs_one_line() {
        let (mut world, _) = textured_world();
        let before = world.entity_count();
        assert!(world.drain_script_log().is_empty());

        let long_path = "a".repeat(crate::assets::MAX_SPRITE_PATH_BYTES + 1);
        let long_region = "r".repeat(crate::assets::MAX_SPRITE_REGION_BYTES + 1);
        let refused = [
            ("assets/none.png", "gem", 0.0, 0.0),
            ("assets/items.png", "jump", 0.0, 0.0),
            ("assets/items.png", "", 0.0, 0.0),
            ("", "gem", 0.0, 0.0),
            (long_path.as_str(), "gem", 0.0, 0.0),
            ("assets/items.png", long_region.as_str(), 0.0, 0.0),
            ("assets/items.png", "gem", f32::INFINITY, 0.0),
            ("assets/items.png", "gem", 0.0, f32::NAN),
        ];
        for (path, region, x, y) in refused {
            assert_eq!(world.api_spawn_sprite(path, region, x, y), 0);
        }
        assert_eq!(world.entity_count(), before, "no half-built entity is left");
        let log = world.drain_script_log();
        assert_eq!(log.len(), refused.len(), "{log:?}");
        for line in &log {
            assert!(line.starts_with("engine.spawn_sprite: "), "{line}");
        }
        assert!(log[0].contains("assets/none.png"), "{}", log[0]);
        assert!(log[1].contains("jump"), "{}", log[1]);
        assert!(log[2].contains("sliced"), "{}", log[2]);
        assert!(log[4].contains("241 bytes"), "{}", log[4]);
        assert!(!log[4].contains(&long_path), "{}", log[4]);
        assert!(log[5].contains("65 bytes"), "{}", log[5]);
        assert!(!log[5].contains(&long_region), "{}", log[5]);
        assert!(log[6].contains("finite"), "{}", log[6]);

        // A world stripped of the host's table refuses the same way.
        let mut bare = EngineWorld::new();
        bare.world_mut().remove_resource::<SpriteKeyTable>();
        assert_eq!(
            bare.api_spawn_sprite("assets/items.png", "gem", 0.0, 0.0),
            0
        );
        let log = bare.drain_script_log();
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("no sprite key table"), "{log:?}");
    }

    #[test]
    fn kill_refuses_resource_and_observer_entities() {
        let mut world = EngineWorld::new();
        assert_ne!(world.api_spawn("monster", 8.0, 9.0), 0);

        let counter_entity = {
            let w = world.world();
            let id = w
                .component_id::<SpawnCounter>()
                .expect("SpawnCounter is registered");
            w.resource_entities()
                .get(id)
                .expect("SpawnCounter has a resource entity")
        };
        let observer_entity = {
            let mut query = world
                .world_mut()
                .query_filtered::<Entity, With<EngineObserver>>();
            let observers: Vec<Entity> = query.iter(world.world()).collect();
            assert_eq!(observers.len(), 6, "every lifecycle observer is marked");
            observers[0]
        };
        let before = world.spawn_counter();
        assert_eq!(before.monsters, 1);
        assert!(world.drain_script_log().is_empty());

        world.kill(counter_entity.to_bits() as i64);
        world.kill(observer_entity.to_bits() as i64);

        let log = world.drain_script_log();
        assert_eq!(log.len(), 2, "{log:?}");
        for line in &log {
            assert!(
                line.starts_with("engine.kill: refused an engine-internal entity"),
                "{line}"
            );
        }
        assert!(
            world.world().get_entity(counter_entity).is_ok(),
            "the resource entity stays"
        );
        assert!(
            world.world().get_entity(observer_entity).is_ok(),
            "the observer stays"
        );

        // The next tick still reads the resources the refused entity backed.
        world.tick(1.0 / 60.0);
        let after = world.spawn_counter();
        assert_eq!(
            (after.monsters, after.players),
            (before.monsters, before.players),
            "counters did not move"
        );
        assert_eq!(world.count_monsters(), 1);
    }

    #[test]
    fn kill_despawns_a_plain_entity() {
        let mut world = EngineWorld::new();
        let id = world.api_spawn("monster", 10.0, 20.0);
        assert_ne!(id, 0, "a finite position spawns");
        let entity = Entity::try_from_bits(id as u64).expect("an entity id");
        assert_eq!(world.count_monsters(), 1);

        world.kill(id);

        assert!(
            world.world().get_entity(entity).is_err(),
            "the entity is despawned"
        );
        assert!(
            world.drain_script_log().is_empty(),
            "a plain kill is not refused"
        );
        world.tick(1.0 / 60.0);
        assert_eq!(world.count_monsters(), 0);
    }

    #[test]
    fn api_spawn_refuses_a_non_finite_position() {
        let mut world = EngineWorld::new();
        let before = world.entity_count();
        assert!(world.drain_script_log().is_empty());

        assert_eq!(world.api_spawn("monster", f32::NAN, 0.0), 0);
        assert_eq!(world.api_spawn("player", 0.0, f32::INFINITY), 0);

        assert_eq!(world.entity_count(), before, "no entity is left behind");
        let log = world.drain_script_log();
        assert_eq!(log.len(), 2, "{log:?}");
        assert!(
            log[0].starts_with("engine.spawn: requires finite x and y"),
            "{}",
            log[0]
        );
        assert!(log[0].contains("NaN"), "{}", log[0]);
        assert!(log[1].contains("inf"), "{}", log[1]);
    }

    #[test]
    fn table_snapshot_digest_reflects_only_a_non_empty_store() {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use crate::data::{table_entries_digest, TableStore};

        let mut world = EngineWorld::new();
        assert_eq!(world.table_snapshot_digest(), None, "no store is no digest");
        world.world_mut().insert_resource(TableStore::default());
        assert_eq!(
            world.table_snapshot_digest(),
            None,
            "an empty store is no digest"
        );

        let digest = table_entries_digest(std::iter::once(("data/a.asset", "raw")));
        let mut entries = BTreeMap::new();
        entries.insert("data/a.asset".to_owned(), Arc::from("{}"));
        world
            .world_mut()
            .insert_resource(TableStore::new(entries, digest));
        assert_eq!(world.table_snapshot_digest(), Some(digest));
    }

    #[test]
    fn copy_table_miss_log_from_keeps_old_misses_quiet() {
        let mut old = EngineWorld::new();
        assert_eq!(old.api_data_table("data/missing.asset"), "null");
        assert_eq!(old.drain_script_log().len(), 1);

        let mut loaded = EngineWorld::new();
        loaded.copy_table_miss_log_from(&old);
        assert_eq!(loaded.api_data_table("data/missing.asset"), "null");
        assert!(
            loaded.drain_script_log().is_empty(),
            "a copied miss does not log twice"
        );
        assert_eq!(loaded.api_data_table("data/new.asset"), "null");
        assert_eq!(loaded.drain_script_log().len(), 1);
    }
}
