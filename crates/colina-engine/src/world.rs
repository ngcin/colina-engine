//! `EngineWorld`: the headless simulation core.
//!
//! Built on `bevy_app::App` + `bevy_asset` + `bevy_scene` so that BSN scene
//! spawning (`world.spawn_scene`) has the asset stack it expects. No renderer,
//! no windower: this crate compiles for wasm / CI / host builds alike.

use bevy_app::prelude::*;
use bevy_asset::AssetPlugin;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::SingleThreadedExecutor;
use bevy_scene::{prelude::*, ScenePlugin};
use glam::Mat2;

use crate::component::{ComponentRegistry, FieldValue};
use crate::components::*;
use crate::edit::{EditError, NewNode};
use crate::identity::{AssetGuid, EntityHandle, OrderSerial, OrderSerialAllocator};
use crate::layers::{layer_mask_of, layer_visible, LayerMask, VisibilityLayer};
use crate::ordering::RenderOrder;
use crate::prefabs;
use crate::rng::{mix, to_unit_f32, to_unit_f64, RngDomain, SimRng, SimTick, DEFAULT_SEED};
use crate::scene::{PrefabLibrary, ResolvedScene, SceneError, SceneFile};
use crate::scene_runtime::SceneLoadReport;
use crate::script::ScriptLog;
use crate::sim::*;
use crate::sim_order::{
    audit_schedule, Sim, SimOrderReport, SimOrderViolation, SystemPin, SIM_SYSTEM_NAMES,
};
use crate::soa::{bump_structure_on_add, bump_structure_on_remove, SpriteSoa, StructureRev};
use crate::transform::{propagate_transforms, GlobalTransform, LocalTransform};
/// Live entity counters maintained by lifecycle observers (no query needed).
#[derive(Resource, Default, Clone, Copy)]
pub struct SpawnCounter {
    pub monsters: u64,
    pub players: u64,
}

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
    // Sprites without a team still reach the SoA query; default keeps them visible.
    if world.get::<Team>(entity).is_none() && world.get::<SpriteSize>(entity).is_some() {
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
    schedule.add_systems((movement, wrap_bounds, propagate_transforms, despawn_dead).chain());
    let pins = [
        SystemPin::new(movement, SIM_SYSTEM_NAMES[0]),
        SystemPin::new(wrap_bounds, SIM_SYSTEM_NAMES[1]),
        SystemPin::new(propagate_transforms, SIM_SYSTEM_NAMES[2]),
        SystemPin::new(despawn_dead, SIM_SYSTEM_NAMES[3]),
    ];
    let report = audit_schedule(&mut schedule, app.world_mut(), &pins);
    if report.is_ok() {
        app.add_schedule(schedule);
    }
    report
}

pub struct EngineWorld {
    app: App,
    sprites: SpriteSoa,
    sim_order: Result<SimOrderReport, SimOrderViolation>,
    /// Document the world was last loaded from; `None` until a file loads.
    scene_source: Option<SceneFile>,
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
        app.init_resource::<ScriptLog>();
        app.init_resource::<LayerMask>();
        app.init_resource::<OrderSerialAllocator>();
        app.init_resource::<LocalIdAllocator>();
        app.insert_resource(SimRng { seed });
        app.init_resource::<SimTick>();
        {
            let world = app.world_mut();
            world.add_observer(count_monster_spawns);
            world.add_observer(count_monster_removals);
            world.add_observer(count_player_spawns);
            world.add_observer(count_player_removals);
            world.add_observer(bump_structure_on_add);
            world.add_observer(bump_structure_on_remove);
        }
        app.finish();
        let sim_order = install_sim_schedule(&mut app);
        Self {
            app,
            sprites: SpriteSoa::default(),
            sim_order,
            scene_source: None,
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
        // The allocator resource is taken out so the free function can borrow
        // the world mutably while still handing out unique serials.
        let mut serials =
            std::mem::take(&mut *self.world_mut().resource_mut::<OrderSerialAllocator>());
        let report =
            crate::scene_runtime::spawn_resolved_scene(self.world_mut(), resolved, &mut serials);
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
        let file = SceneFile::from_json_str(json)?;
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
        Ok(SceneLoadReport {
            nodes: spawned.by_local_id.len(),
            warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
        })
    }

    /// Authoring text of the current world: the document it was loaded from
    /// (an empty scene when it never loaded one) with live edits applied.
    /// Pretty JSON plus one trailing newline.
    pub fn export_scene_text(&self, registry: &ComponentRegistry) -> Result<String, SceneError> {
        let file = crate::scene_export::export_scene_file(
            self.world(),
            registry,
            self.scene_source.as_ref(),
        )?;
        let mut text = file.to_json_string_pretty()?;
        text.push('\n');
        Ok(text)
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

    /// Replace the export-base document; a world snapshot carries the source
    /// document over so both worlds export the same edits.
    pub(crate) fn set_scene_source(&mut self, source: Option<SceneFile>) {
        self.scene_source = source;
    }

    /// Next generated node id; the host uses it for one spawn's `local:` handle.
    pub fn next_node_id(&self) -> u32 {
        self.world()
            .get_resource::<LocalIdAllocator>()
            .copied()
            .unwrap_or_default()
            .next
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
        crate::edit::spawn_node(self.world_mut(), node, prefabs)
    }

    /// Despawn one live node and its descendants.
    pub fn despawn_node(&mut self, handle: EntityHandle) -> Result<(), EditError> {
        crate::edit::despawn_node(self.world_mut(), handle)
    }

    pub fn clear_monsters(&mut self) {
        crate::sim::despawn_all_with::<Monster>(self.world_mut());
    }

    /// Advance the simulation by `dt` seconds (one main-loop iteration).
    ///
    /// The tick counter advances first, so every addressed RNG draw in this tick
    /// sees the new counter. Only the audited `Sim` schedule runs — never bevy's
    /// `Main` family, which carries plugin systems outside the deterministic
    /// path. Change trackers are cleared and the sprite columns refreshed
    /// afterwards. When the schedule audit failed, the simulation is skipped and
    /// only the refresh runs (report, never panic).
    pub fn tick(&mut self, dt: f32) -> crate::soa::Refresh {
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
    pub fn refresh_sprites(&mut self) -> crate::soa::Refresh {
        let world = self.app.world_mut();
        let rev = world.resource::<StructureRev>().0;
        self.sprites.refresh(world, rev)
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

    pub fn kill(&mut self, id: i64) {
        if let Some(entity) = Entity::try_from_bits(id as u64) {
            if let Ok(entity_mut) = self.world_mut().get_entity_mut(entity) {
                entity_mut.despawn();
            }
        }
    }
}
