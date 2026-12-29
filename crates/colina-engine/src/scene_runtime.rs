//! Scene runtime mapping: [`ResolvedScene`] -> live ECS entities.
//!
//! Authoring component ids (`"Transform"`, `"SpriteAnchor"`, …) map to the
//! runtime components; `GlobalTransform` is always derived, never authored.
//! Every failure degrades to a warning plus a default value and the spawn keeps
//! going: unknown components are skipped, malformed ones keep their
//! default, and a missing parent only drops the parent link.
//!
//! Every spawned node entity carries its authoring identity in
//! [`SceneNodeMeta`], the projection source for node tables and local handles.
//!
//! One dispatch table is the single list of recognized component ids; it also
//! records the loaded value shape, so the exporter can compare live leaves with
//! the state each node had right after loading.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::*;
use glam::Vec2;
use serde_json::{Map, Value};

use crate::anim::{Animator, MAX_ANIM_SPEED};
use crate::assets::SpriteTexture;
use crate::component::FieldValue;
use crate::components::{
    parse_collision_cells, parse_terrain_cells, parse_tile_cells, Collider, ColliderShape,
    CollisionCells, CollisionLayer, DenseCells, Health, Hitbox, LayerKind, Monster, Player,
    SpriteAnchor, SpriteColor, SwarmProfile, Team, TerrainCells, TerrainLayer, TileCells,
    TileLayer, Tilemap, UserFields, Velocity, WorldWrap, MAX_TILEMAP_LAYERS,
};
use crate::identity::{AssetGuid, OrderSerialAllocator};
use crate::layers::{VisibilityLayer, LAYER_COUNT};
use crate::ordering::RenderOrder;
use crate::scene::{ResolvedScene, SceneWarning};
use crate::transform::{propagate_transforms, GlobalTransform, LocalTransform};
use crate::user::UserFieldEntries;

/// Authoring identity of a scene-file node, carried by its live entity — the
/// projection source for node tables and local handles.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct SceneNodeMeta {
    /// Node id in the declaring file (a `local:` handle).
    pub source_id: u32,
    /// Asset that declares the node (scene or prefab file).
    pub source_asset: AssetGuid,
    /// Scene-local id after prefab expansion (`ResolvedNode::local_id`).
    pub local_id: u32,
    pub name: String,
    pub order: u32,
    /// The node's own eye state (what the hierarchy row shows).
    pub visible: bool,
    /// The node's own lock state; the viewport does not pick a locked node.
    pub locked: bool,
    /// Effective eye state: the node is hidden itself or an ancestor is.
    /// Rendering and picking read this; the simulation never does.
    pub hidden: bool,
    /// Prefab GUID when this node is an expanded instance root or a
    /// placeholder standing in for a missing prefab instance.
    pub instance_of: Option<AssetGuid>,
}

/// The asset GUID of the scene document the live world was loaded from
/// (the nil GUID before any document loads). Kept in sync with
/// `EngineWorld::scene_asset` so handle resolution can tell scene rows from
/// prefab-internal nodes.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneAsset(pub AssetGuid);

/// Authoring-only marker listing the prefab-declared components removed from
/// one prefab-owned entity by a structural override. Hierarchy and Inspector
/// read it to draw the restore record; it never enters the state hash or a
/// save, and play worlds only carry it as an inert marker.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefabRemovedComponents(pub BTreeSet<String>);

/// Whether `entity` is a prefab-internal node: it carries [`SceneNodeMeta`]
/// declared by an asset other than the open scene's asset. Such nodes are
/// read-only structure in the scene editor; edits target the prefab asset.
pub fn is_prefab_internal(world: &World, entity: Entity) -> bool {
    let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
        return false;
    };
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    meta.source_asset != scene_asset
}

/// Whether `entity` is a prefab-internal node or an instance root: its
/// component set is fixed by the prefab and must be opened in the asset.
pub fn is_prefab_component_locked(world: &World, entity: Entity) -> bool {
    is_prefab_internal(world, entity)
        || world
            .get::<SceneNodeMeta>(entity)
            .is_some_and(|meta| meta.instance_of.is_some())
}

/// Result of spawning one resolved scene.
#[derive(Clone, Debug)]
pub struct SpawnedScene {
    /// Entities mapped 1:1 from `ResolvedScene::roots`.
    pub roots: Vec<Entity>,
    /// Every resolved `local_id` -> spawned entity.
    pub by_local_id: BTreeMap<u32, Entity>,
    /// Resolve warnings first, then spawn-time warnings in node order.
    pub warnings: Vec<SceneWarning>,
}

/// Outcome of loading one scene file into a world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneLoadReport {
    /// Number of nodes spawned by the file.
    pub nodes: usize,
    /// Resolve warnings first, then spawn-time warnings, as display text.
    pub warnings: Vec<String>,
}

/// Spawn every resolved node (DFS order, parents before children) into `world`,
/// then propagate transforms once.
///
/// The caller owns serial allocation so scene spawning composes with the
/// world's [`OrderSerialAllocator`] resource without borrowing it twice.
pub fn spawn_resolved_scene(
    world: &mut World,
    resolved: &ResolvedScene,
    serials: &mut OrderSerialAllocator,
) -> SpawnedScene {
    spawn_resolved_scene_with_parent(world, resolved, serials, None)
}

/// [`spawn_resolved_scene`] with a live parent context for the subtree root:
/// duplicate and paste spawn rows as roots before reattaching them, so a layer
/// root under an existing Tilemap still resolves its nearest ancestor for the
/// cell count and the 16-layer cap.
pub(crate) fn spawn_resolved_scene_with_parent(
    world: &mut World,
    resolved: &ResolvedScene,
    serials: &mut OrderSerialAllocator,
    root_parent: Option<Entity>,
) -> SpawnedScene {
    let mut report = SpawnedScene {
        roots: Vec::new(),
        by_local_id: BTreeMap::new(),
        warnings: resolved.warnings.clone(),
    };
    let resolved_index: BTreeMap<u32, &crate::scene::ResolvedNode> = resolved
        .nodes
        .iter()
        .map(|node| (node.local_id, node))
        .collect();
    let mut layer_counts: BTreeMap<Entity, usize> = BTreeMap::new();
    if let Some(root_parent) = root_parent {
        if let Some(tilemap) = tilemap_in_ancestors(world, Some(root_parent)) {
            layer_counts.insert(tilemap, count_live_layers_below(world, tilemap));
        }
    }

    // `resolved.nodes` is parent-before-child, so a node's parent entity is
    // already in `by_local_id` when its own node is spawned.
    for node in &resolved.nodes {
        let loaded = load_node_state(&node.components, node.source_id);
        report.warnings.extend(loaded.warnings().iter().cloned());
        let bundle = loaded.bundle();
        let layer_kind = if bundle.tile_layer.is_some() {
            Some(LayerKind::Tile)
        } else if bundle.terrain_layer.is_some() {
            Some(LayerKind::Terrain)
        } else if bundle.collision_layer {
            Some(LayerKind::Collision)
        } else {
            None
        };
        let mut spawn_cells: Option<DenseCells> = None;
        if let Some(kind) = layer_kind {
            let component_id = match kind {
                LayerKind::Tile => TILE_LAYER_ID,
                LayerKind::Terrain => TERRAIN_LAYER_ID,
                LayerKind::Collision => COLLISION_LAYER_ID,
            };
            let push_warning = |report: &mut SpawnedScene, message: String| {
                report.warnings.push(SceneWarning::MalformedComponent {
                    node: node.source_id,
                    component: component_id.to_owned(),
                    message,
                });
            };
            match resolved_nearest_tilemap(
                world,
                &resolved_index,
                &report.by_local_id,
                root_parent,
                node,
            ) {
                None => push_warning(
                    &mut report,
                    "cells dropped: layer has no ancestor Tilemap".to_owned(),
                ),
                Some(tilemap_entity) => {
                    let count = layer_counts.entry(tilemap_entity).or_insert(0);
                    if *count >= MAX_TILEMAP_LAYERS {
                        push_warning(
                            &mut report,
                            format!(
                                "cells dropped: Tilemap has more than {MAX_TILEMAP_LAYERS} layers"
                            ),
                        );
                    } else {
                        *count += 1;
                        let expected = world
                            .get::<Tilemap>(tilemap_entity)
                            .map_or(0, Tilemap::cell_count);
                        match &node.cells {
                            None => spawn_cells = Some(DenseCells::empty(kind, expected)),
                            Some(Value::String(text)) => {
                                let parsed = match kind {
                                    LayerKind::Tile => {
                                        parse_tile_cells(text, expected).map(DenseCells::Tile)
                                    }
                                    LayerKind::Terrain => {
                                        parse_terrain_cells(text, expected).map(DenseCells::Terrain)
                                    }
                                    LayerKind::Collision => parse_collision_cells(text, expected)
                                        .map(DenseCells::Collision),
                                };
                                match parsed {
                                    Ok(cells) => spawn_cells = Some(cells),
                                    Err(message) => push_warning(
                                        &mut report,
                                        format!("cells dropped: {message}"),
                                    ),
                                }
                            }
                            Some(other) => push_warning(
                                &mut report,
                                format!("cells dropped: cells must be a string, got {other}"),
                            ),
                        }
                    }
                }
            }
        }
        // A hidden ancestor hides the whole subtree; the node's own eye state
        // is what the hierarchy shows, the derived flag is what drawing reads.
        let parent_hidden = node
            .parent
            .and_then(|parent_local| report.by_local_id.get(&parent_local).copied())
            .and_then(|parent| world.get::<SceneNodeMeta>(parent))
            .is_some_and(|parent| parent.hidden);
        let hidden = parent_hidden || !node.visible;

        let mut entity = world.spawn_empty();
        // Every node carries the full transform/order metadata so renderers and
        // the SoA do not have to special-case scene-owned entities.
        entity.insert(bundle.local);
        entity.insert(GlobalTransform::from_local(bundle.local));
        entity.insert(serials.alloc());
        entity.insert(bundle.render_order);
        entity.insert(bundle.visibility_layer);
        entity.insert(SceneNodeMeta {
            source_id: node.source_id,
            source_asset: node.source_asset,
            local_id: node.local_id,
            name: node.name.clone(),
            order: node.order,
            visible: node.visible,
            locked: node.locked,
            hidden,
            instance_of: node.instance_of,
        });
        if let Some(team) = bundle.team {
            entity.insert(team);
        }
        if let Some(anchor) = bundle.sprite_anchor {
            entity.insert(anchor);
        }
        if let Some(color) = bundle.sprite_color {
            entity.insert(color);
        }
        if let Some(health) = bundle.health {
            entity.insert(health);
        }
        if let Some(velocity) = bundle.velocity {
            entity.insert(velocity);
        }
        if let Some(texture) = bundle.sprite_texture {
            entity.insert(texture);
        }
        if let Some(animator) = bundle.animator {
            entity.insert(animator);
        }
        if let Some(collider) = bundle.collider {
            entity.insert(collider);
        }
        if let Some(world_wrap) = bundle.world_wrap {
            entity.insert(world_wrap);
        }
        if let Some(swarm_profile) = bundle.swarm_profile {
            entity.insert(swarm_profile);
        }
        if let Some(tilemap) = bundle.tilemap {
            entity.insert(tilemap);
        }
        if let Some(tile_layer) = &bundle.tile_layer {
            entity.insert(tile_layer.clone());
        }
        if let Some(terrain_layer) = &bundle.terrain_layer {
            entity.insert(terrain_layer.clone());
        }
        if bundle.collision_layer {
            entity.insert(CollisionLayer);
        }
        if let Some(cells) = spawn_cells {
            match cells {
                DenseCells::Tile(cells) => {
                    entity.insert(TileCells(cells));
                }
                DenseCells::Terrain(cells) => {
                    entity.insert(TerrainCells(cells));
                }
                DenseCells::Collision(cells) => {
                    entity.insert(CollisionCells(cells));
                }
            }
        }
        // The user component is data-plane state: only a block that loaded at
        // least one value attaches it, so an empty or degraded block leaves no
        // component behind.
        if let Some(fields) = &bundle.user_fields {
            if !fields.entries.is_empty() {
                entity.insert(fields.clone());
            }
        }
        if bundle.player {
            entity.insert(Player);
        }
        if bundle.monster {
            entity.insert(Monster);
        }
        if bundle.hitbox {
            entity.insert(Hitbox);
        }
        if !node.removed_components.is_empty() {
            entity.insert(PrefabRemovedComponents(
                node.removed_components.iter().cloned().collect(),
            ));
        }

        let entity_id = entity.id();
        if let Some(parent_local) = node.parent {
            if let Some(parent) = report.by_local_id.get(&parent_local).copied() {
                entity.insert(ChildOf(parent));
            } else {
                report.warnings.push(SceneWarning::MalformedComponent {
                    node: node.source_id,
                    component: "ChildOf".to_owned(),
                    message: format!("parent local id {parent_local} is not present in the scene"),
                });
            }
        }
        report.by_local_id.insert(node.local_id, entity_id);
    }

    report.roots = resolved
        .roots
        .iter()
        .filter_map(|local_id| report.by_local_id.get(local_id).copied())
        .collect();
    propagate_transforms(world);
    report
}

/// Nearest ancestor Tilemap of a row being spawned: resolved rows first, then
/// the live ancestor chain of the subtree's external root parent.
fn resolved_nearest_tilemap(
    world: &World,
    resolved_index: &BTreeMap<u32, &crate::scene::ResolvedNode>,
    by_local_id: &BTreeMap<u32, Entity>,
    root_parent: Option<Entity>,
    node: &crate::scene::ResolvedNode,
) -> Option<Entity> {
    let mut current = node;
    let mut seen = BTreeSet::new();
    loop {
        if !seen.insert(current.local_id) {
            return None;
        }
        match current.parent {
            Some(parent_local) => {
                let parent_entity = *by_local_id.get(&parent_local)?;
                if world.get::<Tilemap>(parent_entity).is_some() {
                    return Some(parent_entity);
                }
                current = *resolved_index.get(&parent_local)?;
            }
            None => return tilemap_in_ancestors(world, root_parent),
        }
    }
}

/// Nearest live entity on `start`'s `ChildOf` chain (inclusive) carrying a
/// Tilemap; cycle guarded.
fn tilemap_in_ancestors(world: &World, start: Option<Entity>) -> Option<Entity> {
    let mut current = start;
    let mut seen = BTreeSet::new();
    while let Some(entity) = current {
        if !seen.insert(entity) {
            return None;
        }
        if world.get::<Tilemap>(entity).is_some() {
            return Some(entity);
        }
        current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    }
    None
}

/// Live layer entities below one Tilemap, for the 16-layer cap when a paste or
/// duplicate adds layers beside existing ones.
fn count_live_layers_below(world: &World, tilemap: Entity) -> usize {
    let mut count = 0usize;
    for entity in world.iter_entities() {
        if entity.id() == tilemap {
            continue;
        }
        if !entity.contains::<TileLayer>()
            && !entity.contains::<TerrainLayer>()
            && !entity.contains::<CollisionLayer>()
        {
            continue;
        }
        let mut current = world.get::<ChildOf>(entity.id()).map(ChildOf::parent);
        let mut seen = BTreeSet::new();
        while let Some(ancestor) = current {
            if ancestor == tilemap {
                count += 1;
                break;
            }
            if !seen.insert(ancestor) {
                break;
            }
            current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
        }
    }
    count
}

/// Nearest live ancestor entity carrying a `Tilemap`; cycle guarded.
pub(crate) fn nearest_tilemap_entity(world: &World, entity: Entity) -> Option<Entity> {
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

/// Warning label naming one live layer node: authoring id and name when the
/// node carries scene metadata, else the entity bits.
fn layer_node_label(world: &World, entity: Entity) -> String {
    match world.get::<SceneNodeMeta>(entity) {
        Some(meta) => format!("node {} ({})", meta.source_id, meta.name),
        None => format!("layer entity {}", entity.to_bits()),
    }
}

/// Remove the dense cells a layer can no longer use and return one English
/// warning naming the node. `expected` is the owning map's cell count, or
/// `None` when the layer has no `Tilemap` ancestor. A layer whose cells
/// already agree produces no warning and keeps its cells.
pub(crate) fn degrade_layer_cells(
    world: &mut World,
    entity: Entity,
    expected: Option<usize>,
) -> Vec<String> {
    let label = layer_node_label(world, entity);
    let mut problems = Vec::new();
    let mut drop_tile = false;
    let mut drop_terrain = false;
    let mut drop_collision = false;
    if world.get::<TileLayer>(entity).is_some() {
        if let Some(cells) = world.get::<TileCells>(entity) {
            let len = cells.0.len();
            if expected != Some(len) {
                drop_tile = true;
                problems.push(match expected {
                    Some(expected) => format!(
                        "tile cells length {len} do not match the Tilemap's {expected} cells"
                    ),
                    None => "layer has no ancestor Tilemap".to_owned(),
                });
            }
        }
    }
    if world.get::<TerrainLayer>(entity).is_some() {
        if let Some(cells) = world.get::<TerrainCells>(entity) {
            let len = cells.0.len();
            if expected != Some(len) {
                drop_terrain = true;
                let problem = match expected {
                    Some(expected) => format!(
                        "terrain cells length {len} do not match the Tilemap's {expected} cells"
                    ),
                    None => "layer has no ancestor Tilemap".to_owned(),
                };
                if !problems.contains(&problem) {
                    problems.push(problem);
                }
            }
        }
    }
    if world.get::<CollisionLayer>(entity).is_some() {
        if let Some(cells) = world.get::<CollisionCells>(entity) {
            let len = cells.0.len();
            if expected != Some(len) {
                drop_collision = true;
                let problem = match expected {
                    Some(expected) => format!(
                        "collision cells length {len} do not match the Tilemap's {expected} cells"
                    ),
                    None => "layer has no ancestor Tilemap".to_owned(),
                };
                if !problems.contains(&problem) {
                    problems.push(problem);
                }
            }
        }
    }
    if drop_tile {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            entity_mut.remove::<TileCells>();
        }
    }
    if drop_terrain {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            entity_mut.remove::<TerrainCells>();
        }
    }
    if drop_collision {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            entity_mut.remove::<CollisionCells>();
        }
    }
    if problems.is_empty() {
        Vec::new()
    } else {
        vec![format!("{label}: cells dropped: {}", problems.join("; "))]
    }
}

/// For every live layer whose nearest ancestor `Tilemap` is `tilemap_entity`
/// and whose dense cells length differs from that map's cell count, remove
/// the dense cells and return one English warning naming the node.
pub(crate) fn degrade_mismatched_layers(world: &mut World, tilemap_entity: Entity) -> Vec<String> {
    let Some(tilemap) = world.get::<Tilemap>(tilemap_entity).copied() else {
        return Vec::new();
    };
    let expected = tilemap.cell_count();
    let mut layers = Vec::new();
    for entity in world.iter_entities() {
        let id = entity.id();
        if id == tilemap_entity {
            continue;
        }
        if !entity.contains::<TileLayer>()
            && !entity.contains::<TerrainLayer>()
            && !entity.contains::<CollisionLayer>()
        {
            continue;
        }
        if nearest_tilemap_entity(world, id) == Some(tilemap_entity) {
            layers.push(id);
        }
    }
    let mut warnings = Vec::new();
    for layer in layers {
        warnings.extend(degrade_layer_cells(world, layer, Some(expected)));
    }
    warnings
}

/// Queue edit warnings on the engine's warning sink (`engine.warn`), the
/// channel hosts drain for edit-time messages; never prints.
pub(crate) fn push_edit_warnings(world: &mut World, warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    if let Some(mut sink) = world.get_resource_mut::<crate::script::ScriptWarnings>() {
        for warning in warnings {
            sink.push(warning);
        }
    }
}

/// Runtime patch harvested from one node's authoring component map. Not
/// `Copy`: the user-component block carries maps.
#[derive(Clone, Default)]
struct NodeBundle {
    local: LocalTransform,
    render_order: RenderOrder,
    visibility_layer: VisibilityLayer,
    sprite_anchor: Option<SpriteAnchor>,
    sprite_color: Option<SpriteColor>,
    team: Option<Team>,
    health: Option<Health>,
    velocity: Option<Velocity>,
    sprite_texture: Option<SpriteTexture>,
    animator: Option<Animator>,
    collider: Option<Collider>,
    world_wrap: Option<WorldWrap>,
    swarm_profile: Option<SwarmProfile>,
    tilemap: Option<Tilemap>,
    tile_layer: Option<TileLayer>,
    terrain_layer: Option<TerrainLayer>,
    collision_layer: bool,
    user_fields: Option<UserFields>,
    /// Warnings produced by an accepted apply (a clamped Tilemap); drained
    /// into the loader report right after the component is recorded.
    pending_warnings: Vec<String>,
    player: bool,
    monster: bool,
    hitbox: bool,
}

/// Writable leaf values of one component as the loader produces them.
pub(crate) type ComponentLeaves = Vec<(&'static str, FieldValue)>;

/// One loader-known authoring component. The spawner and the exporter share
/// this table: it is the single list of recognized ids and the single source of
/// the value shape each id loads into.
pub(crate) struct ComponentSpec {
    pub(crate) id: &'static str,
    /// Parses the authoring value into the node bundle; a failure leaves the
    /// bundle field untouched.
    apply: fn(&Value, &mut NodeBundle) -> Result<(), String>,
    /// Writable leaf values of the bundle state this spec produced.
    leaves: fn(&NodeBundle) -> ComponentLeaves,
    /// Writes one writable leaf into an authoring value, preserving the array
    /// or object shape and unknown fields; `leaves` supplies the sibling axes
    /// when a vector slot has to be created. `false` means the source shape
    /// cannot take the leaf.
    pub(crate) write_leaf: WriteLeafFn,
    /// The loader gives every spawned node this component even when the file
    /// omits it.
    pub(crate) implicit: bool,
}

type WriteLeafFn = fn(&mut Value, &str, &FieldValue, &BTreeMap<&'static str, FieldValue>) -> bool;

const TRANSFORM_ID: &str = "Transform";
const SPRITE_ANCHOR_ID: &str = "SpriteAnchor";
const RENDER_ORDER_ID: &str = "RenderOrder";
const VISIBILITY_LAYER_ID: &str = "VisibilityLayer";
const TEAM_ID: &str = "Team";
const SPRITE_COLOR_ID: &str = "SpriteColor";
const HEALTH_ID: &str = "Health";
const VELOCITY_ID: &str = "Velocity";
const SPRITE_TEXTURE_ID: &str = "SpriteTexture";
const ANIMATOR_ID: &str = "Animator";
const COLLIDER_ID: &str = "Collider";
const WORLD_WRAP_ID: &str = "WorldWrap";
const SWARM_PROFILE_ID: &str = "SwarmProfile";
const TILEMAP_ID: &str = "Tilemap";
const TILE_LAYER_ID: &str = "TileLayer";
const TERRAIN_LAYER_ID: &str = "TerrainLayer";
const COLLISION_LAYER_ID: &str = "CollisionLayer";
const PLAYER_ID: &str = "Player";
const MONSTER_ID: &str = "Monster";
const HITBOX_ID: &str = "Hitbox";
/// Authoring id of the per-entity user-component block. It has its own load /
/// export branch: the schema is dynamic, so it cannot live in the static
/// [`COMPONENT_SPECS`] table.
pub(crate) const USER_FIELDS_ID: &str = "UserFields";

/// Every authoring component the loader understands, in the loader's own
/// dispatch order.
static COMPONENT_SPECS: &[ComponentSpec] = &[
    ComponentSpec {
        id: TRANSFORM_ID,
        apply: apply_transform,
        leaves: transform_leaves,
        write_leaf: write_transform_leaf,
        implicit: true,
    },
    ComponentSpec {
        id: SPRITE_ANCHOR_ID,
        apply: apply_sprite_anchor,
        leaves: sprite_anchor_leaves,
        write_leaf: write_sprite_anchor_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: RENDER_ORDER_ID,
        apply: apply_render_order,
        leaves: render_order_leaves,
        write_leaf: write_render_order_leaf,
        implicit: true,
    },
    ComponentSpec {
        id: VISIBILITY_LAYER_ID,
        apply: apply_visibility_layer,
        leaves: visibility_layer_leaves,
        write_leaf: write_bare_leaf,
        implicit: true,
    },
    ComponentSpec {
        id: TEAM_ID,
        apply: apply_team,
        leaves: team_leaves,
        write_leaf: write_bare_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: SPRITE_COLOR_ID,
        apply: apply_sprite_color,
        leaves: sprite_color_leaves,
        write_leaf: write_sprite_color_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: HEALTH_ID,
        apply: apply_health,
        leaves: health_leaves,
        write_leaf: write_health_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: VELOCITY_ID,
        apply: apply_velocity,
        leaves: velocity_leaves,
        write_leaf: write_velocity_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: SPRITE_TEXTURE_ID,
        apply: apply_sprite_texture,
        leaves: sprite_texture_leaves,
        write_leaf: write_sprite_texture_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: ANIMATOR_ID,
        apply: apply_animator,
        leaves: animator_leaves,
        write_leaf: write_animator_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: COLLIDER_ID,
        apply: apply_collider,
        leaves: collider_leaves,
        write_leaf: write_collider_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: WORLD_WRAP_ID,
        apply: apply_world_wrap,
        leaves: world_wrap_leaves,
        write_leaf: write_world_wrap_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: SWARM_PROFILE_ID,
        apply: apply_swarm_profile,
        leaves: swarm_profile_leaves,
        write_leaf: write_swarm_profile_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: TILEMAP_ID,
        apply: apply_tilemap,
        leaves: tilemap_leaves,
        write_leaf: write_tilemap_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: TILE_LAYER_ID,
        apply: apply_tile_layer,
        leaves: tile_layer_leaves,
        write_leaf: write_tile_layer_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: TERRAIN_LAYER_ID,
        apply: apply_terrain_layer,
        leaves: terrain_layer_leaves,
        write_leaf: write_terrain_layer_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: COLLISION_LAYER_ID,
        apply: apply_collision_layer,
        leaves: empty_leaves,
        write_leaf: write_no_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: PLAYER_ID,
        apply: apply_player,
        leaves: empty_leaves,
        write_leaf: write_no_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: MONSTER_ID,
        apply: apply_monster,
        leaves: empty_leaves,
        write_leaf: write_no_leaf,
        implicit: false,
    },
    ComponentSpec {
        id: HITBOX_ID,
        apply: apply_hitbox,
        leaves: empty_leaves,
        write_leaf: write_no_leaf,
        implicit: false,
    },
];

/// The loader's component dispatch table.
pub(crate) fn component_specs() -> &'static [ComponentSpec] {
    COMPONENT_SPECS
}

fn component_spec(id: &str) -> Option<&'static ComponentSpec> {
    COMPONENT_SPECS.iter().find(|spec| spec.id == id)
}

/// How one loader-known component stood right after the node was loaded.
pub(crate) enum LoadedState {
    /// Parsed successfully; these are the writable leaves on the live entity.
    Parsed(ComponentLeaves),
    /// Recognized but malformed: `Some` holds the degraded default the loader
    /// inserted anyway, `None` marks a component the loader skipped.
    Degraded(Option<ComponentLeaves>),
}

/// Load-time state of one authoring node: the bundle the spawner installs plus
/// the per-component leaf values the exporter compares live data against.
pub(crate) struct LoadedNode {
    bundle: NodeBundle,
    states: BTreeMap<&'static str, LoadedState>,
    /// The `"UserFields"` block as loaded, schema -> field -> value. `None`
    /// when the file declared no block; a declared-but-degraded block is an
    /// empty map. The exporter diffs live values against this copy.
    user_fields: Option<UserFieldEntries>,
    warnings: Vec<SceneWarning>,
}

impl LoadedNode {
    fn bundle(&self) -> &NodeBundle {
        &self.bundle
    }

    pub(crate) fn state(&self, id: &str) -> Option<&LoadedState> {
        self.states.get(id)
    }

    /// The loaded copy of the node's user-component block.
    pub(crate) fn user_fields(&self) -> Option<&UserFieldEntries> {
        self.user_fields.as_ref()
    }

    pub(crate) fn warnings(&self) -> &[SceneWarning] {
        &self.warnings
    }

    /// Whether the node's `UserFields` block was declared but malformed and
    /// degraded to an empty map at load time.
    pub(crate) fn user_fields_degraded(&self) -> bool {
        self.warnings.iter().any(|warning| {
            matches!(
                warning,
                SceneWarning::MalformedComponent { component, .. } if component == USER_FIELDS_ID
            )
        })
    }
}

/// Replace every authoring component on `entity` with the loaded state of one
/// node, mirroring what spawning that node would install. Derived components
/// (`GlobalTransform`, `OrderSerial`, metadata, relationships) stay untouched.
pub(crate) fn reset_entity_to_loaded(entity_mut: &mut EntityWorldMut, loaded: &LoadedNode) {
    let bundle = &loaded.bundle;
    entity_mut.insert(bundle.local);
    entity_mut.insert(bundle.render_order);
    entity_mut.insert(bundle.visibility_layer);
    if let Some(anchor) = bundle.sprite_anchor {
        entity_mut.insert(anchor);
    } else {
        entity_mut.remove::<SpriteAnchor>();
    }
    if let Some(color) = bundle.sprite_color {
        entity_mut.insert(color);
    } else {
        entity_mut.remove::<SpriteColor>();
    }
    if let Some(team) = bundle.team {
        entity_mut.insert(team);
    } else {
        entity_mut.remove::<Team>();
    }
    if let Some(health) = bundle.health {
        entity_mut.insert(health);
    } else {
        entity_mut.remove::<Health>();
    }
    if let Some(velocity) = bundle.velocity {
        entity_mut.insert(velocity);
    } else {
        entity_mut.remove::<Velocity>();
    }
    if let Some(texture) = bundle.sprite_texture {
        entity_mut.insert(texture);
    } else {
        entity_mut.remove::<SpriteTexture>();
    }
    if let Some(animator) = bundle.animator {
        entity_mut.insert(animator);
    } else {
        entity_mut.remove::<Animator>();
    }
    if let Some(collider) = bundle.collider {
        entity_mut.insert(collider);
    } else {
        entity_mut.remove::<Collider>();
    }
    if let Some(wrap) = bundle.world_wrap {
        entity_mut.insert(wrap);
    } else {
        entity_mut.remove::<WorldWrap>();
    }
    if let Some(profile) = bundle.swarm_profile {
        entity_mut.insert(profile);
    } else {
        entity_mut.remove::<SwarmProfile>();
    }
    if let Some(tilemap) = bundle.tilemap {
        entity_mut.insert(tilemap);
    } else {
        entity_mut.remove::<Tilemap>();
    }
    if let Some(tile_layer) = &bundle.tile_layer {
        entity_mut.insert(tile_layer.clone());
    } else {
        entity_mut.remove::<TileLayer>();
    }
    if let Some(terrain_layer) = &bundle.terrain_layer {
        entity_mut.insert(terrain_layer.clone());
    } else {
        entity_mut.remove::<TerrainLayer>();
    }
    if bundle.collision_layer {
        entity_mut.insert(CollisionLayer);
    } else {
        entity_mut.remove::<CollisionLayer>();
    }
    entity_mut.remove::<TileCells>();
    entity_mut.remove::<TerrainCells>();
    entity_mut.remove::<CollisionCells>();
    match &bundle.user_fields {
        Some(fields) if !fields.entries.is_empty() => {
            entity_mut.insert(fields.clone());
        }
        _ => {
            entity_mut.remove::<UserFields>();
        }
    }
    if bundle.player {
        entity_mut.insert(Player);
    } else {
        entity_mut.remove::<Player>();
    }
    if bundle.monster {
        entity_mut.insert(Monster);
    } else {
        entity_mut.remove::<Monster>();
    }
    if bundle.hitbox {
        entity_mut.insert(Hitbox);
    } else {
        entity_mut.remove::<Hitbox>();
    }
}

/// Whether `components` declares `component` (an explicit block or an
/// implicit component the loader always inserts). Used to decide whether a
/// removed component is a prefab-declared override or a scene-added one.
pub(crate) fn baseline_declares_component(
    components: &Map<String, Value>,
    component: &str,
) -> bool {
    if component == USER_FIELDS_ID {
        return components.contains_key(USER_FIELDS_ID);
    }
    let Some(spec) = component_spec(component) else {
        return false;
    };
    components.contains_key(component) || spec.implicit
}

fn insert_if_present<T: Component>(entity: &mut EntityWorldMut, present: bool, value: T) -> bool {
    if present {
        entity.insert(value);
        true
    } else {
        false
    }
}

/// Insert one component restored from a prefab baseline component map.
/// Returns `Ok(false)` when the baseline does not declare the component (the
/// caller only clears the removed marker); an unknown id or a missing
/// component field is also `Ok(false)`.
pub(crate) fn restore_component_from_components(
    world: &mut World,
    entity: Entity,
    components: &Map<String, Value>,
    component: &str,
) -> Result<bool, String> {
    let loaded = load_node_state(components, 0);
    if component == USER_FIELDS_ID {
        let Some(fields) = &loaded.user_fields else {
            return Ok(false);
        };
        if fields.is_empty() {
            return Ok(false);
        }
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return Ok(false);
        };
        entity_mut.insert(UserFields {
            entries: fields.clone(),
        });
        return Ok(true);
    }
    if !COMPONENT_SPECS.iter().any(|spec| spec.id == component) {
        return Ok(false);
    }
    if loaded.state(component).is_none() {
        return Ok(false);
    }
    let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
        return Ok(false);
    };
    let bundle = &loaded.bundle;
    let inserted = match component {
        TRANSFORM_ID => {
            entity_mut.insert(bundle.local);
            true
        }
        SPRITE_ANCHOR_ID => match bundle.sprite_anchor {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        RENDER_ORDER_ID => {
            entity_mut.insert(bundle.render_order);
            true
        }
        VISIBILITY_LAYER_ID => {
            entity_mut.insert(bundle.visibility_layer);
            true
        }
        TEAM_ID => match bundle.team {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        SPRITE_COLOR_ID => match bundle.sprite_color {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        HEALTH_ID => match bundle.health {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        VELOCITY_ID => match bundle.velocity {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        SPRITE_TEXTURE_ID => match bundle.sprite_texture {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        ANIMATOR_ID => match bundle.animator {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        COLLIDER_ID => match bundle.collider {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        WORLD_WRAP_ID => match bundle.world_wrap {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        SWARM_PROFILE_ID => match bundle.swarm_profile {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        TILEMAP_ID => match bundle.tilemap {
            Some(value) => {
                entity_mut.insert(value);
                true
            }
            None => false,
        },
        TILE_LAYER_ID => match &bundle.tile_layer {
            Some(value) => {
                entity_mut.insert(value.clone());
                true
            }
            None => false,
        },
        COLLISION_LAYER_ID => {
            insert_if_present(&mut entity_mut, bundle.collision_layer, CollisionLayer)
        }
        PLAYER_ID => insert_if_present(&mut entity_mut, bundle.player, Player),
        MONSTER_ID => insert_if_present(&mut entity_mut, bundle.monster, Monster),
        HITBOX_ID => insert_if_present(&mut entity_mut, bundle.hitbox, Hitbox),
        _ => false,
    };
    Ok(inserted)
}

/// Parse one authoring component map the way the spawner does, recording what
/// each recognized component looked like at load time.
pub(crate) fn load_node_state(components: &Map<String, Value>, node: u32) -> LoadedNode {
    let mut bundle = NodeBundle::default();
    let mut states = BTreeMap::new();
    let mut warnings = Vec::new();

    // The user-component block is schema-driven, so it has its own branch
    // outside the static spec table. Any invalid leaf degrades the whole block
    // to an empty map plus one warning (the loader cannot report per-field
    // problems through the `Result<(), String>` apply shape); the file text is
    // kept verbatim until the block is edited.
    let mut user_fields = None;
    if let Some(value) = components.get(USER_FIELDS_ID) {
        let entries = match crate::user::parse_user_fields_block(value) {
            Ok(entries) => entries,
            Err(message) => {
                warnings.push(SceneWarning::MalformedComponent {
                    node,
                    component: USER_FIELDS_ID.to_owned(),
                    message,
                });
                BTreeMap::new()
            }
        };
        bundle.user_fields = Some(UserFields {
            entries: entries.clone(),
        });
        user_fields = Some(entries);
    }

    for (component, value) in components {
        if component == USER_FIELDS_ID {
            continue;
        }
        let Some(spec) = component_spec(component) else {
            warnings.push(SceneWarning::UnknownComponent {
                node,
                component: component.clone(),
            });
            continue;
        };
        bundle.pending_warnings.clear();
        match (spec.apply)(value, &mut bundle) {
            Ok(()) => {
                states.insert(spec.id, LoadedState::Parsed((spec.leaves)(&bundle)));
                for message in bundle.pending_warnings.drain(..) {
                    warnings.push(SceneWarning::MalformedComponent {
                        node,
                        component: spec.id.to_owned(),
                        message,
                    });
                }
            }
            // A malformed recognized component keeps its default (or is
            // skipped) and is reported; the node still spawns.
            Err(message) => {
                warnings.push(SceneWarning::MalformedComponent {
                    node,
                    component: component.clone(),
                    message,
                });
                states.insert(spec.id, LoadedState::Degraded(None));
            }
        }
    }

    // Transform, render order and visibility slot are on every spawned node,
    // written by the file or not.
    for spec in COMPONENT_SPECS.iter().filter(|spec| spec.implicit) {
        if !states.contains_key(spec.id) {
            states.insert(spec.id, LoadedState::Parsed((spec.leaves)(&bundle)));
        } else if matches!(states.get(spec.id), Some(LoadedState::Degraded(_))) {
            states.insert(spec.id, LoadedState::Degraded(Some((spec.leaves)(&bundle))));
        }
    }

    // A malformed animator degrades to its default, like a team does, so the
    // node still carries the component and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(ANIMATOR_ID) {
        bundle.animator = Some(Animator::default());
        let leaves = animator_leaves(&bundle);
        states.insert(ANIMATOR_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed anchor degrades to the centred default, the picture the
    // node would have without the component.
    if let Some(LoadedState::Degraded(_)) = states.get(SPRITE_ANCHOR_ID) {
        bundle.sprite_anchor = Some(SpriteAnchor::default());
        let leaves = sprite_anchor_leaves(&bundle);
        states.insert(SPRITE_ANCHOR_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed color degrades to opaque white, which leaves the node still
    // carrying the component so an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(SPRITE_COLOR_ID) {
        bundle.sprite_color = Some(SpriteColor::default());
        let leaves = sprite_color_leaves(&bundle);
        states.insert(SPRITE_COLOR_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed collider degrades to the default 16 x 16 box, so the node
    // still carries the component and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(COLLIDER_ID) {
        bundle.collider = Some(Collider::default());
        let leaves = collider_leaves(&bundle);
        states.insert(COLLIDER_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed wrap degrades to the default 1280 x 720 world, so the node
    // still carries the component and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(WORLD_WRAP_ID) {
        bundle.world_wrap = Some(WorldWrap::default());
        let leaves = world_wrap_leaves(&bundle);
        states.insert(WORLD_WRAP_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed swarm profile degrades to the defaults, so the node still
    // carries the component and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(SWARM_PROFILE_ID) {
        bundle.swarm_profile = Some(SwarmProfile::default());
        let leaves = swarm_profile_leaves(&bundle);
        states.insert(SWARM_PROFILE_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed tilemap degrades to the default 64 x 64 grid, so the node
    // stays a map and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(TILEMAP_ID) {
        bundle.tilemap = Some(Tilemap::default());
        let leaves = tilemap_leaves(&bundle);
        states.insert(TILEMAP_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed tile layer degrades to an unbound collision layer, so the
    // node stays a layer and an edit can repair it.
    if let Some(LoadedState::Degraded(_)) = states.get(TILE_LAYER_ID) {
        bundle.tile_layer = Some(TileLayer::default());
        let leaves = tile_layer_leaves(&bundle);
        states.insert(TILE_LAYER_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A malformed terrain layer degrades the same way.
    if let Some(LoadedState::Degraded(_)) = states.get(TERRAIN_LAYER_ID) {
        bundle.terrain_layer = Some(TerrainLayer::default());
        let leaves = terrain_layer_leaves(&bundle);
        states.insert(TERRAIN_LAYER_ID, LoadedState::Degraded(Some(leaves)));
    }

    // A node carrying both layer components stays a tile layer: the cells
    // above parsed as tile cells and the plane recognizes a terrain layer by
    // its dense terrain cells. Report the ignored sibling once.
    if bundle.tile_layer.is_some() && bundle.terrain_layer.is_some() {
        warnings.push(SceneWarning::MalformedComponent {
            node,
            component: TERRAIN_LAYER_ID.to_owned(),
            message: "both TileLayer and TerrainLayer are present; the tile layer wins".to_owned(),
        });
    }

    // An animator shows its frames through a sprite texture. A node with the
    // one and not the other gets the nil binding, which an export leaves out
    // of the file exactly like an implicit component until it is edited.
    if bundle.animator.is_some()
        && !matches!(states.get(SPRITE_TEXTURE_ID), Some(LoadedState::Parsed(_)))
    {
        bundle.sprite_texture = Some(SpriteTexture::default());
        let leaves = sprite_texture_leaves(&bundle);
        let state = match states.get(SPRITE_TEXTURE_ID) {
            Some(LoadedState::Degraded(_)) => LoadedState::Degraded(Some(leaves)),
            _ => LoadedState::Parsed(leaves),
        };
        states.insert(SPRITE_TEXTURE_ID, state);
    }

    // A sprite always reaches the sprite columns with a team: Team is what
    // marks a node as a sprite now that the retired size component is gone.
    // The loader inserts the default when the file omitted (or malformed) it.
    if bundle.sprite_texture.is_some()
        && !matches!(states.get(TEAM_ID), Some(LoadedState::Parsed(_)))
    {
        bundle.team = Some(Team::default());
        let leaves = team_leaves(&bundle);
        let state = match states.get(TEAM_ID) {
            Some(LoadedState::Degraded(_)) => LoadedState::Degraded(Some(leaves)),
            _ => LoadedState::Parsed(leaves),
        };
        states.insert(TEAM_ID, state);
    }

    LoadedNode {
        bundle,
        states,
        user_fields,
        warnings,
    }
}

fn apply_transform(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.local = parse_transform(value)?;
    Ok(())
}

fn apply_sprite_anchor(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.sprite_anchor = Some(parse_sprite_anchor(value)?);
    Ok(())
}

fn apply_render_order(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.render_order = parse_render_order(value)?;
    Ok(())
}

fn apply_visibility_layer(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.visibility_layer = parse_visibility_layer(value)?;
    Ok(())
}

fn apply_team(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.team = Some(parse_team(value)?);
    Ok(())
}

fn apply_sprite_color(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.sprite_color = Some(parse_sprite_color(value)?);
    Ok(())
}

fn apply_health(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.health = Some(parse_health(value)?);
    Ok(())
}

fn apply_velocity(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.velocity = Some(parse_velocity(value)?);
    Ok(())
}

/// `{ "guid": "<uuid>", "region": <n> }`; the region may be omitted and reads
/// as 0 (the whole image), unknown fields stay with the file.
fn apply_sprite_texture(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with a guid, got {value}"))?;
    let guid_text = map
        .get("guid")
        .and_then(Value::as_str)
        .ok_or_else(|| "expected a guid string".to_owned())?;
    let guid = AssetGuid::parse(guid_text)
        .map_err(|err| format!("guid {guid_text:?} is not a UUID: {err}"))?;
    let region = match map.get("region") {
        None | Some(Value::Null) => 0,
        Some(value) => value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .ok_or_else(|| format!("region must be a non-negative integer, got {value}"))?,
    };
    bundle.sprite_texture = Some(SpriteTexture { guid, region });
    Ok(())
}

fn apply_animator(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.animator = Some(parse_animator(value)?);
    Ok(())
}

fn apply_collider(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.collider = Some(parse_collider(value)?);
    Ok(())
}

fn apply_world_wrap(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.world_wrap = Some(parse_world_wrap(value)?);
    Ok(())
}

fn apply_swarm_profile(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.swarm_profile = Some(parse_swarm_profile(value)?);
    Ok(())
}

fn apply_tilemap(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    let (tilemap, warning) = parse_tilemap(value)?;
    bundle.tilemap = Some(tilemap);
    if let Some(warning) = warning {
        bundle.pending_warnings.push(warning);
    }
    Ok(())
}

fn apply_tile_layer(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.tile_layer = Some(parse_tile_layer(value)?);
    Ok(())
}

fn apply_terrain_layer(value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.terrain_layer = Some(parse_terrain_layer(value)?);
    Ok(())
}

fn apply_collision_layer(_value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.collision_layer = true;
    Ok(())
}

fn apply_player(_value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.player = true;
    Ok(())
}

fn apply_monster(_value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.monster = true;
    Ok(())
}

fn apply_hitbox(_value: &Value, bundle: &mut NodeBundle) -> Result<(), String> {
    bundle.hitbox = true;
    Ok(())
}

fn transform_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    let local = bundle.local;
    vec![
        ("translation.x", FieldValue::F32(local.translation.x)),
        ("translation.y", FieldValue::F32(local.translation.y)),
        ("rotation", FieldValue::F32(local.rotation)),
        ("scale.x", FieldValue::F32(local.scale.x)),
        ("scale.y", FieldValue::F32(local.scale.y)),
    ]
}

fn sprite_anchor_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.sprite_anchor {
        Some(anchor) => vec![
            ("anchor.x", FieldValue::F32(anchor.0.x)),
            ("anchor.y", FieldValue::F32(anchor.0.y)),
        ],
        None => Vec::new(),
    }
}

fn render_order_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    let order = bundle.render_order;
    vec![
        ("layer", FieldValue::I16(order.layer)),
        ("z", FieldValue::I32(order.z)),
        ("y_sort", FieldValue::Bool(order.y_sort)),
    ]
}

fn visibility_layer_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    vec![("value", FieldValue::U8(bundle.visibility_layer.0))]
}

fn team_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.team {
        Some(team) => vec![("value", FieldValue::U8(team.0))],
        None => Vec::new(),
    }
}

fn sprite_color_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.sprite_color {
        Some(color) => vec![
            ("r", FieldValue::U8(color.r)),
            ("g", FieldValue::U8(color.g)),
            ("b", FieldValue::U8(color.b)),
            ("a", FieldValue::U8(color.a)),
        ],
        None => Vec::new(),
    }
}

fn health_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.health {
        Some(health) => vec![
            ("current", FieldValue::F32(health.0)),
            ("max", FieldValue::F32(health.1)),
        ],
        None => Vec::new(),
    }
}

fn velocity_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.velocity {
        Some(velocity) => vec![
            ("value.x", FieldValue::F32(velocity.0.x)),
            ("value.y", FieldValue::F32(velocity.0.y)),
        ],
        None => Vec::new(),
    }
}

fn sprite_texture_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.sprite_texture {
        Some(texture) => vec![
            ("guid", FieldValue::String(texture.guid.to_string())),
            (
                "region",
                FieldValue::I32(i32::try_from(texture.region).unwrap_or(i32::MAX)),
            ),
        ],
        None => Vec::new(),
    }
}

fn animator_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.animator {
        Some(animator) => vec![
            ("clip", FieldValue::String(animator.clip.to_string())),
            ("set", FieldValue::String(animator.set.to_string())),
            ("speed", FieldValue::I32(i32::from(animator.speed))),
            ("playing", FieldValue::Bool(animator.playing)),
        ],
        None => Vec::new(),
    }
}

/// Only the active shape's geometry: a box reads `half` and a circle reads
/// `radius`, never both, so the Inspector shows the other one as "—".
fn collider_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    let Some(collider) = bundle.collider else {
        return Vec::new();
    };
    let mut leaves = vec![("shape", FieldValue::String(shape_word(collider.shape)))];
    match collider.shape {
        ColliderShape::Aabb { half } => {
            leaves.push(("half.x", FieldValue::F32(half.x)));
            leaves.push(("half.y", FieldValue::F32(half.y)));
        }
        ColliderShape::Circle { radius } => {
            leaves.push(("radius", FieldValue::F32(radius)));
        }
    }
    leaves.push(("offset.x", FieldValue::F32(collider.offset.x)));
    leaves.push(("offset.y", FieldValue::F32(collider.offset.y)));
    leaves
}

fn shape_word(shape: ColliderShape) -> String {
    match shape {
        ColliderShape::Aabb { .. } => "box".to_owned(),
        ColliderShape::Circle { .. } => "circle".to_owned(),
    }
}

fn world_wrap_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.world_wrap {
        Some(wrap) => vec![
            ("width", FieldValue::F32(wrap.width)),
            ("height", FieldValue::F32(wrap.height)),
        ],
        None => Vec::new(),
    }
}

fn swarm_profile_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.swarm_profile {
        Some(profile) => vec![
            ("speed", FieldValue::F32(profile.speed)),
            ("health", FieldValue::F32(profile.health)),
            ("damage", FieldValue::F32(profile.damage)),
            ("reach", FieldValue::F32(profile.reach)),
            ("attack_ticks", FieldValue::I32(profile.attack_ticks)),
            ("radius", FieldValue::F32(profile.radius)),
            ("separation", FieldValue::F32(profile.separation)),
            ("sight", FieldValue::F32(profile.sight)),
            ("splash", FieldValue::F32(profile.splash)),
            ("damage_type", FieldValue::U8(profile.damage_type)),
            ("armor", FieldValue::U8(profile.armor)),
            ("leak_damage", FieldValue::F32(profile.leak_damage)),
            ("leak_x", FieldValue::F32(profile.leak_x)),
        ],
        None => Vec::new(),
    }
}

fn tilemap_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match bundle.tilemap {
        Some(tilemap) => vec![
            (
                "width",
                FieldValue::I32(i32::try_from(tilemap.width).unwrap_or(i32::MAX)),
            ),
            (
                "height",
                FieldValue::I32(i32::try_from(tilemap.height).unwrap_or(i32::MAX)),
            ),
            (
                "tile_size",
                FieldValue::I32(i32::try_from(tilemap.tile_size).unwrap_or(i32::MAX)),
            ),
        ],
        None => Vec::new(),
    }
}

fn tile_layer_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match &bundle.tile_layer {
        Some(layer) => vec![
            ("tileset", FieldValue::String(layer.tileset.clone())),
            ("collision", FieldValue::Bool(layer.collision)),
        ],
        None => Vec::new(),
    }
}

fn terrain_layer_leaves(bundle: &NodeBundle) -> ComponentLeaves {
    match &bundle.terrain_layer {
        Some(layer) => vec![
            ("tileset", FieldValue::String(layer.tileset.clone())),
            ("collision", FieldValue::Bool(layer.collision)),
        ],
        None => Vec::new(),
    }
}

fn empty_leaves(_bundle: &NodeBundle) -> ComponentLeaves {
    Vec::new()
}

/// JSON form of one leaf value. An `f32` is printed through its own shortest
/// round-trip text and parsed back as `f64`, so `0.2f32` serializes as `0.2`,
/// never as the widened `0.20000000298023224`.
pub(crate) fn json_value(value: &FieldValue) -> Value {
    match value {
        FieldValue::F32(number) if number.is_finite() => number
            .to_string()
            .parse::<f64>()
            .map(Value::from)
            .unwrap_or(Value::Null),
        // JSON has no non-finite numbers; the host sees the null slot.
        FieldValue::F32(_) => Value::Null,
        // A user-component number is already f64: its own shortest round-trip
        // text is the canonical JSON form.
        FieldValue::F64(number) if number.is_finite() => Value::from(*number),
        FieldValue::F64(_) => Value::Null,
        FieldValue::Bool(value) => Value::from(*value),
        FieldValue::I32(value) => Value::from(*value),
        FieldValue::I16(value) => Value::from(*value),
        FieldValue::U8(value) => Value::from(*value),
        FieldValue::String(value) => Value::from(value.clone()),
    }
}

/// Live leaves keyed by leaf path, used to fill sibling slots of a vector.
type LeafMap = BTreeMap<&'static str, FieldValue>;

/// Write one property override into an authoring component map.
///
/// The write lands in a clone of the component slot and only replaces the
/// slot on success, so a refused field leaves `components` untouched. Unknown
/// components, fields absent from the component's loaded leaves and values of
/// the wrong shape or range are refused with English text.
pub fn apply_property_override(
    components: &mut Map<String, Value>,
    component: &str,
    field: &str,
    value: &Value,
) -> Result<(), String> {
    if component == USER_FIELDS_ID {
        let segments: Vec<&str> = field.split('.').collect();
        if segments.len() != 2 || segments.iter().any(|segment| segment.is_empty()) {
            return Err(format!(
                "UserFields field {field:?} must be <schema>.<field>"
            ));
        }
        if !valid_user_override_value(value) {
            return Err(format!(
                "UserFields field {field:?} has an invalid value: {value}"
            ));
        }
        let Some(Value::Object(schemas)) = components.get_mut(USER_FIELDS_ID) else {
            return Err("the node has no UserFields object to write into".to_owned());
        };
        let Some(Value::Object(fields)) = schemas.get_mut(segments[0]) else {
            return Err(format!(
                "UserFields schema {:?} is not declared on this node",
                segments[0]
            ));
        };
        fields.insert(segments[1].to_owned(), value.clone());
        return Ok(());
    }

    let Some(spec) = component_spec(component) else {
        return Err(format!("unknown component {component:?}"));
    };
    let loaded = load_node_state(components, 0);
    let Some(LoadedState::Parsed(leaves)) = loaded.state(component) else {
        return Err(format!(
            "component {component:?} has no parsed leaves to override"
        ));
    };
    let Some((_, reference)) = leaves.iter().find(|(path, _)| *path == field) else {
        return Err(format!("component {component:?} has no field {field:?}"));
    };
    let parsed = parse_override_field_value(reference, value, component, field)?;
    let reference_leaves: LeafMap = leaves
        .iter()
        .map(|(path, leaf)| (*path, leaf.clone()))
        .collect();
    let mut work = components
        .get(component)
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    if !(spec.write_leaf)(&mut work, field, &parsed, &reference_leaves) {
        return Err(format!(
            "component {component:?} cannot take field {field:?}"
        ));
    }
    components.insert(component.to_owned(), work);
    Ok(())
}

/// A user-component override value: bool, finite number or bounded string.
fn valid_user_override_value(value: &Value) -> bool {
    match value {
        Value::Bool(_) => true,
        Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
        Value::String(text) => text.len() <= crate::user::MAX_USER_STRING_BYTES,
        _ => false,
    }
}

/// Parse `value` into the same [`FieldValue`] variant as `reference`.
fn parse_override_field_value(
    reference: &FieldValue,
    value: &Value,
    component: &str,
    field: &str,
) -> Result<FieldValue, String> {
    let invalid = || format!("{component}.{field} has an invalid value: {value}");
    match reference {
        FieldValue::F32(_) => {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(invalid)?;
            let narrowed = number as f32;
            if !narrowed.is_finite() {
                return Err(invalid());
            }
            Ok(FieldValue::F32(narrowed))
        }
        FieldValue::F64(_) => {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(invalid)?;
            Ok(FieldValue::F64(number))
        }
        FieldValue::U8(_) => {
            let number = value.as_u64().ok_or_else(invalid)?;
            let narrowed = u8::try_from(number).map_err(|_| invalid())?;
            Ok(FieldValue::U8(narrowed))
        }
        FieldValue::I16(_) => {
            let number = value.as_i64().ok_or_else(invalid)?;
            let narrowed = i16::try_from(number).map_err(|_| invalid())?;
            Ok(FieldValue::I16(narrowed))
        }
        FieldValue::I32(_) => {
            let number = value.as_i64().ok_or_else(invalid)?;
            let narrowed = i32::try_from(number).map_err(|_| invalid())?;
            Ok(FieldValue::I32(narrowed))
        }
        FieldValue::Bool(_) => value.as_bool().map(FieldValue::Bool).ok_or_else(invalid),
        FieldValue::String(_) => value
            .as_str()
            .map(|text| FieldValue::String(text.to_owned()))
            .ok_or_else(invalid),
    }
}

/// Authoring pair from the live leaves of the same vector; missing axes fall
/// back to `null`, which the loader reports as malformed instead of panicking.
fn pair_from_leaves(leaves: &LeafMap, x: &'static str, y: &'static str) -> Value {
    let x = leaves.get(x).map(json_value).unwrap_or(Value::Null);
    let y = leaves.get(y).map(json_value).unwrap_or(Value::Null);
    Value::Array(vec![x, y])
}

/// Writes one axis of an existing `[x, y]` / `{x, y}` pair.
fn write_pair_axis(target: &mut Value, axis: usize, value: &FieldValue) -> bool {
    match target {
        Value::Array(items) => match items.get_mut(axis) {
            Some(slot) => {
                *slot = json_value(value);
                true
            }
            None => false,
        },
        Value::Object(map) => {
            map.insert(axis_name(axis).to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

fn axis_name(axis: usize) -> &'static str {
    if axis == 0 {
        "x"
    } else {
        "y"
    }
}

fn write_transform_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    leaves: &LeafMap,
) -> bool {
    let Value::Object(map) = target else {
        return false;
    };
    match path {
        "translation.x" | "translation.y" => {
            let axis = usize::from(path == "translation.y");
            let slot = map
                .entry("translation".to_owned())
                .or_insert_with(|| pair_from_leaves(leaves, "translation.x", "translation.y"));
            write_pair_axis(slot, axis, value)
        }
        "scale.x" | "scale.y" => {
            let axis = usize::from(path == "scale.y");
            let slot = map
                .entry("scale".to_owned())
                .or_insert_with(|| pair_from_leaves(leaves, "scale.x", "scale.y"));
            write_pair_axis(slot, axis, value)
        }
        "rotation" => {
            map.insert("rotation".to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

/// `[x, y]` array or `{ "x": .., "y": .. }` object, normalized to the quad.
fn write_sprite_anchor_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    match path {
        "anchor.x" => write_pair_axis(target, 0, value),
        "anchor.y" => write_pair_axis(target, 1, value),
        _ => false,
    }
}

fn write_render_order_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "layer" | "z" | "y_sort") {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

/// Visibility layer and team are bare integers in authoring data.
fn write_bare_leaf(target: &mut Value, path: &str, value: &FieldValue, _leaves: &LeafMap) -> bool {
    if path != "value" {
        return false;
    }
    *target = json_value(value);
    true
}

/// One channel of the object-shaped sprite color.
fn write_sprite_color_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "r" | "g" | "b" | "a") {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

fn write_health_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    match path {
        "current" | "max" => {
            let index = usize::from(path == "max");
            match target {
                Value::Array(items) => match items.get_mut(index) {
                    Some(slot) => {
                        *slot = json_value(value);
                        true
                    }
                    None => false,
                },
                Value::Object(map) => {
                    map.insert(path.to_owned(), json_value(value));
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn write_velocity_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    match path {
        "value.x" => write_pair_axis(target, 0, value),
        "value.y" => write_pair_axis(target, 1, value),
        _ => false,
    }
}

fn write_sprite_texture_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "guid" | "region") {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

fn write_animator_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "clip" | "set" | "speed" | "playing") {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

fn write_world_wrap_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "width" | "height") {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

/// SwarmProfile: one writable leaf per field, written in place into the
/// authoring object; unknown fields stay with the file. The five optional
/// combat leaves are removed when they hold their default value, so an export
/// never writes them back into an older block.
fn write_swarm_profile_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    let optional_default = match path {
        "splash" | "leak_damage" | "leak_x" => {
            matches!(value, FieldValue::F32(number) if *number == 0.0)
        }
        "damage_type" | "armor" => matches!(value, FieldValue::U8(0)),
        _ => false,
    };
    if optional_default {
        if let Value::Object(map) = target {
            map.remove(path);
            return true;
        }
        return false;
    }
    if !matches!(
        path,
        "speed"
            | "health"
            | "damage"
            | "reach"
            | "attack_ticks"
            | "radius"
            | "separation"
            | "sight"
            | "splash"
            | "damage_type"
            | "armor"
            | "leak_damage"
            | "leak_x"
    ) {
        return false;
    }
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), json_value(value));
            true
        }
        _ => false,
    }
}

/// `Tilemap`: one integer leaf per field, clamped into its legal range so the
/// component invariant holds after any write.
fn write_tilemap_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    if !matches!(path, "width" | "height" | "tile_size") {
        return false;
    }
    let FieldValue::I32(raw) = value else {
        return false;
    };
    let raw = *raw;
    let clamped = match path {
        "width" => raw.clamp(Tilemap::MIN_DIM as i32, Tilemap::MAX_DIM as i32),
        "height" => raw.clamp(Tilemap::MIN_DIM as i32, Tilemap::MAX_DIM as i32),
        _ => raw.clamp(Tilemap::MIN_TILE_SIZE as i32, Tilemap::MAX_TILE_SIZE as i32),
    };
    match target {
        Value::Object(map) => {
            map.insert(path.to_owned(), Value::from(clamped));
            true
        }
        _ => false,
    }
}

/// `TileLayer`: the bound tileset GUID text and the collision flag; a tileset
/// string that is not a UUID is refused.
fn write_tile_layer_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    write_layer_leaf(target, path, value)
}

fn write_terrain_layer_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    _leaves: &LeafMap,
) -> bool {
    write_layer_leaf(target, path, value)
}

/// One writable leaf shared by `TileLayer` and `TerrainLayer`: the bound
/// tileset GUID text and the collision flag.
fn write_layer_leaf(target: &mut Value, path: &str, value: &FieldValue) -> bool {
    match path {
        "tileset" => {
            let FieldValue::String(text) = value else {
                return false;
            };
            let Ok(guid) = AssetGuid::parse(text) else {
                return false;
            };
            match target {
                Value::Object(map) => {
                    map.insert(path.to_owned(), Value::from(guid.to_string()));
                    true
                }
                _ => false,
            }
        }
        "collision" => {
            let FieldValue::Bool(flag) = value else {
                return false;
            };
            match target {
                Value::Object(map) => {
                    map.insert(path.to_owned(), Value::from(*flag));
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Writes one collider leaf. The geometry keys are shape-exclusive: writing
/// `shape` converts the other side and drops its key, so an exported file never
/// carries both `half` and `radius`.
fn write_collider_leaf(
    target: &mut Value,
    path: &str,
    value: &FieldValue,
    leaves: &LeafMap,
) -> bool {
    let Value::Object(map) = target else {
        return false;
    };
    match path {
        "shape" => {
            let FieldValue::String(word) = value else {
                return false;
            };
            let current = map.get("shape").and_then(Value::as_str).unwrap_or("box");
            match word.as_str() {
                "box" => {
                    let half = if current == "circle" {
                        radius_from_target(map)
                            .or_else(|| radius_from_leaves(leaves))
                            .map(Vec2::splat)
                            .unwrap_or_else(|| Vec2::splat(8.0))
                    } else {
                        pair_from_target(map, "half")
                            .or_else(|| half_from_leaves(leaves))
                            .unwrap_or_else(|| Vec2::splat(8.0))
                    };
                    map.insert("shape".to_owned(), Value::from("box"));
                    map.remove("radius");
                    set_pair(map, "half", half);
                    true
                }
                "circle" => {
                    let radius = if current == "circle" {
                        radius_from_target(map)
                            .or_else(|| radius_from_leaves(leaves))
                            .unwrap_or(8.0)
                    } else {
                        pair_from_target(map, "half")
                            .or_else(|| half_from_leaves(leaves))
                            .map(|half| half.x.min(half.y))
                            .unwrap_or(8.0)
                    };
                    map.insert("shape".to_owned(), Value::from("circle"));
                    map.remove("half");
                    map.insert("radius".to_owned(), json_value(&FieldValue::F32(radius)));
                    true
                }
                // "none" is the absence of the component, not a component
                // shape; a typo never silently rewrites the geometry.
                _ => false,
            }
        }
        "half.x" | "half.y" => {
            // The export plane is a BTreeMap and may hand `half` before
            // `shape`: convert here so the leaf order never decides the
            // result. The registry write plane still refuses an inactive leaf.
            if map.get("shape").and_then(Value::as_str) == Some("circle") {
                let radius = radius_from_target(map)
                    .or_else(|| radius_from_leaves(leaves))
                    .unwrap_or(8.0);
                map.insert("shape".to_owned(), Value::from("box"));
                map.remove("radius");
                set_pair(map, "half", Vec2::splat(radius));
            }
            let axis = usize::from(path == "half.y");
            let slot = map
                .entry("half".to_owned())
                .or_insert_with(|| pair_from_leaves(leaves, "half.x", "half.y"));
            write_pair_axis(slot, axis, value)
        }
        "radius" => {
            // Same order-independence as the half axes above.
            if map.get("shape").and_then(Value::as_str) != Some("circle") {
                let radius = pair_from_target(map, "half")
                    .or_else(|| half_from_leaves(leaves))
                    .map(|half| half.x.min(half.y))
                    .unwrap_or(8.0);
                map.insert("shape".to_owned(), Value::from("circle"));
                map.remove("half");
                map.insert("radius".to_owned(), json_value(&FieldValue::F32(radius)));
            }
            map.insert("radius".to_owned(), json_value(value));
            true
        }
        "offset.x" | "offset.y" => {
            let axis = usize::from(path == "offset.y");
            let slot = map
                .entry("offset".to_owned())
                .or_insert_with(|| pair_from_leaves(leaves, "offset.x", "offset.y"));
            write_pair_axis(slot, axis, value)
        }
        _ => false,
    }
}

/// `f32` payload of one live leaf.
fn leaf_f32(leaves: &LeafMap, key: &'static str) -> Option<f32> {
    match leaves.get(key) {
        Some(FieldValue::F32(value)) => Some(*value),
        _ => None,
    }
}

fn half_from_leaves(leaves: &LeafMap) -> Option<Vec2> {
    Some(Vec2::new(
        leaf_f32(leaves, "half.x")?,
        leaf_f32(leaves, "half.y")?,
    ))
}

fn radius_from_leaves(leaves: &LeafMap) -> Option<f32> {
    leaf_f32(leaves, "radius")
}

/// `[x, y]` or `{ "x": .., "y": .. }` inside one target object.
fn pair_from_target(map: &Map<String, Value>, key: &str) -> Option<Vec2> {
    match map.get(key)? {
        Value::Array(items) if items.len() == 2 => Some(Vec2::new(
            items[0].as_f64()? as f32,
            items[1].as_f64()? as f32,
        )),
        Value::Object(pair) => Some(Vec2::new(
            pair.get("x")?.as_f64()? as f32,
            pair.get("y")?.as_f64()? as f32,
        )),
        _ => None,
    }
}

fn radius_from_target(map: &Map<String, Value>) -> Option<f32> {
    map.get("radius")?.as_f64().map(|radius| radius as f32)
}

/// Write both axes of a pair into the target's existing array / object form,
/// or an array when the key is new.
fn set_pair(map: &mut Map<String, Value>, key: &str, pair: Vec2) {
    let value = match map.get(key) {
        Some(Value::Object(existing)) => {
            let mut object = existing.clone();
            object.insert("x".to_owned(), json_value(&FieldValue::F32(pair.x)));
            object.insert("y".to_owned(), json_value(&FieldValue::F32(pair.y)));
            Value::Object(object)
        }
        _ => Value::Array(vec![
            json_value(&FieldValue::F32(pair.x)),
            json_value(&FieldValue::F32(pair.y)),
        ]),
    };
    map.insert(key.to_owned(), value);
}

/// Label components carry presence only, so no leaf exists to write.
fn write_no_leaf(_target: &mut Value, _path: &str, _value: &FieldValue, _leaves: &LeafMap) -> bool {
    false
}

/// The component registry builds an added component from its descriptor
/// default through parsers in this family, so an edit and a scene load share
/// one value shape.
fn parse_f32(value: &Value) -> Result<f32, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("expected a number, got {value}"))?;
    if !number.is_finite() {
        return Err(format!("expected a finite number, got {number}"));
    }
    let number = number as f32;
    if !number.is_finite() {
        return Err(format!("number overflows f32: {number}"));
    }
    Ok(number)
}

/// `[x, y]` array or `{ "x": .., "y": .. }` object.
fn parse_pair(value: &Value, field: &str) -> Result<Vec2, String> {
    match value {
        Value::Array(items) if items.len() == 2 => {
            Ok(Vec2::new(parse_f32(&items[0])?, parse_f32(&items[1])?))
        }
        Value::Object(map) => {
            let x = map
                .get("x")
                .ok_or_else(|| format!("\"{field}\" is missing \"x\""))?;
            let y = map
                .get("y")
                .ok_or_else(|| format!("\"{field}\" is missing \"y\""))?;
            Ok(Vec2::new(parse_f32(x)?, parse_f32(y)?))
        }
        other => Err(format!(
            "\"{field}\" expects [x, y] or {{x, y}}, got {other}"
        )),
    }
}

fn parse_transform(value: &Value) -> Result<LocalTransform, String> {
    let Value::Object(map) = value else {
        return Err(format!("expected an object, got {value}"));
    };
    let mut local = LocalTransform::default();
    if let Some(translation) = map.get("translation") {
        local.translation = parse_pair(translation, "translation")?;
    }
    if let Some(rotation) = map.get("rotation") {
        local.rotation = parse_f32(rotation)?;
    }
    if let Some(scale) = map.get("scale") {
        local.scale = parse_pair(scale, "scale")?;
    }
    Ok(local)
}

/// A normalized `[x, y]` pair; the loader rejects a non-finite axis and the
/// node keeps the centred default.
pub(crate) fn parse_sprite_anchor(value: &Value) -> Result<SpriteAnchor, String> {
    parse_pair(value, "anchor").map(SpriteAnchor)
}

fn parse_render_order(value: &Value) -> Result<RenderOrder, String> {
    let Value::Object(map) = value else {
        return Err(format!("expected an object, got {value}"));
    };
    let mut order = RenderOrder::default();
    if let Some(layer) = map.get("layer") {
        let raw = layer
            .as_i64()
            .ok_or_else(|| format!("layer expects an integer, got {layer}"))?;
        order.layer =
            i16::try_from(raw).map_err(|_| format!("layer {raw} is outside the i16 range"))?;
    }
    if let Some(z) = map.get("z") {
        let raw = z
            .as_i64()
            .ok_or_else(|| format!("z expects an integer, got {z}"))?;
        order.z = i32::try_from(raw).map_err(|_| format!("z {raw} is outside the i32 range"))?;
    }
    if let Some(y_sort) = map.get("y_sort") {
        order.y_sort = y_sort
            .as_bool()
            .ok_or_else(|| format!("y_sort expects a bool, got {y_sort}"))?;
    }
    Ok(order)
}

/// A visibility-layer slot is a bare integer in `0..LAYER_COUNT`; anything
/// else is malformed and keeps the default slot.
fn parse_visibility_layer(value: &Value) -> Result<VisibilityLayer, String> {
    let raw = value
        .as_i64()
        .ok_or_else(|| format!("visibility layer expects an integer, got {value}"))?;
    let layer = u8::try_from(raw)
        .ok()
        .filter(|layer| *layer < LAYER_COUNT)
        .ok_or_else(|| {
            format!(
                "visibility layer {raw} is outside the 0..{} slot range",
                LAYER_COUNT
            )
        })?;
    Ok(VisibilityLayer(layer))
}

/// `{ "clip": "<uuid>", "set"?: "<uuid>", "speed"?: <percent>, "playing"?: <bool> }`.
/// The phase is runtime state and has no authoring form; an absent `set` binds
/// no animation set.
pub(crate) fn parse_animator(value: &Value) -> Result<Animator, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with a clip, got {value}"))?;
    let clip_text = map
        .get("clip")
        .and_then(Value::as_str)
        .ok_or_else(|| "expected a clip guid string".to_owned())?;
    let clip = AssetGuid::parse(clip_text)
        .map_err(|err| format!("clip {clip_text:?} is not a UUID: {err}"))?;
    let mut animator = Animator::start(clip);
    match map.get("set") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            animator.set = AssetGuid::parse(text)
                .map_err(|err| format!("set {text:?} is not a UUID: {err}"))?;
        }
        Some(other) => {
            return Err(format!("set must be a uuid string, got {other}"));
        }
    }
    if let Some(speed) = map.get("speed") {
        let raw = speed
            .as_u64()
            .ok_or_else(|| format!("speed must be a non-negative integer, got {speed}"))?;
        animator.speed = u16::try_from(raw)
            .ok()
            .filter(|speed| *speed <= MAX_ANIM_SPEED)
            .ok_or_else(|| format!("speed {raw} is outside 0..={MAX_ANIM_SPEED}"))?;
    }
    if let Some(playing) = map.get("playing") {
        animator.playing = playing
            .as_bool()
            .ok_or_else(|| format!("playing must be a bool, got {playing}"))?;
    }
    Ok(animator)
}

/// `{ "shape": "box", "half": [w, h], "offset"?: [x, y] }` or
/// `{ "shape": "circle", "radius": r, "offset"?: [x, y] }`. The geometry the
/// active shape does not own is ignored.
pub(crate) fn parse_collider(value: &Value) -> Result<Collider, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with a shape, got {value}"))?;
    let word = map
        .get("shape")
        .and_then(Value::as_str)
        .ok_or_else(|| "expected a shape string".to_owned())?;
    let offset = match map.get("offset") {
        None | Some(Value::Null) => Vec2::ZERO,
        Some(offset) => parse_pair(offset, "offset")?,
    };
    let shape = match word {
        "box" => {
            let half = map
                .get("half")
                .ok_or_else(|| "a box collider needs \"half\"".to_owned())?;
            let half = parse_pair(half, "half")?;
            if half.x <= 0.0 || half.y <= 0.0 {
                return Err(format!("half must be positive, got {half}"));
            }
            ColliderShape::Aabb { half }
        }
        "circle" => {
            let radius = map
                .get("radius")
                .ok_or_else(|| "a circle collider needs \"radius\"".to_owned())?;
            let radius = parse_f32(radius)?;
            if radius <= 0.0 {
                return Err(format!("radius must be positive, got {radius}"));
            }
            ColliderShape::Circle { radius }
        }
        other => {
            return Err(format!(
                "shape must be \"box\" or \"circle\", got \"{other}\""
            ))
        }
    };
    Ok(Collider { shape, offset })
}

/// `{ "width": w, "height": h }`. Both fields are required in the first
/// version: a missing field, a non-number, a non-finite value, an `f32`
/// overflow or a non-positive extent is malformed. Unknown fields stay with
/// the file, and a future field may be omitted and take its default (field
/// evolution) instead of degrading the whole block.
pub(crate) fn parse_world_wrap(value: &Value) -> Result<WorldWrap, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with width and height, got {value}"))?;
    let extent = |name: &str| -> Result<f32, String> {
        let raw = map
            .get(name)
            .ok_or_else(|| format!("WorldWrap is missing \"{name}\""))?;
        let number = parse_f32(raw)?;
        if number <= 0.0 {
            return Err(format!("WorldWrap.{name} must be positive, got {number}"));
        }
        Ok(number)
    };
    Ok(WorldWrap {
        width: extent("width")?,
        height: extent("height")?,
    })
}

/// `{ "width": 64, "height": 64, "tile_size": 16 }`: all three fields are
/// required integers; an out-of-range value clamps to the nearest legal value
/// and the returned warning names the clamped fields. Unknown fields stay
/// with the file.
pub(crate) fn parse_tilemap(value: &Value) -> Result<(Tilemap, Option<String>), String> {
    let map = value.as_object().ok_or_else(|| {
        format!("expected an object with width, height and tile_size, got {value}")
    })?;
    let integer = |name: &str| -> Result<i64, String> {
        let raw = map
            .get(name)
            .ok_or_else(|| format!("Tilemap is missing \"{name}\""))?;
        raw.as_i64()
            .ok_or_else(|| format!("Tilemap.{name} expects an integer, got {raw}"))
    };
    let (tilemap, notes) =
        Tilemap::clamped(integer("width")?, integer("height")?, integer("tile_size")?);
    let warning = (!notes.is_empty()).then(|| format!("Tilemap {}", notes.join("; ")));
    Ok((tilemap, warning))
}

/// `{ "tileset": "<uuid>", "collision": true }`: `tileset` is required GUID
/// text (the nil GUID means unbound) and `collision` a bool defaulting to
/// true. Unknown fields stay with the file.
pub(crate) fn parse_tile_layer(value: &Value) -> Result<TileLayer, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with tileset and collision, got {value}"))?;
    let tileset_text = map
        .get("tileset")
        .and_then(Value::as_str)
        .ok_or_else(|| "TileLayer.tileset must be a GUID string".to_owned())?;
    let tileset = AssetGuid::parse(tileset_text)
        .map_err(|err| format!("TileLayer.tileset {tileset_text:?} is not a UUID: {err}"))?
        .to_string();
    let collision = match map.get("collision") {
        None => true,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "TileLayer.collision must be a bool".to_owned())?,
    };
    Ok(TileLayer { tileset, collision })
}

/// `{ "tileset": "<uuid>", "collision": true }`: the terrain layer's shape is
/// the tile layer's; the error text names `TerrainLayer`.
pub(crate) fn parse_terrain_layer(value: &Value) -> Result<TerrainLayer, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with tileset and collision, got {value}"))?;
    let tileset_text = map
        .get("tileset")
        .and_then(Value::as_str)
        .ok_or_else(|| "TerrainLayer.tileset must be a GUID string".to_owned())?;
    let tileset = AssetGuid::parse(tileset_text)
        .map_err(|err| format!("TerrainLayer.tileset {tileset_text:?} is not a UUID: {err}"))?
        .to_string();
    let collision = match map.get("collision") {
        None => true,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "TerrainLayer.collision must be a bool".to_owned())?,
    };
    Ok(TerrainLayer { tileset, collision })
}

/// `{ "speed": 60, "health": 10, "damage": 1, "reach": 16, "attack_ticks": 10,
/// "radius": 8, "separation": 16, "sight": 256 }` plus the five optional
/// combat fields `splash`, `damage_type`, `armor`, `leak_damage`, `leak_x`.
/// The first eight are required and a missing field, a wrong type, a
/// non-finite number, an `f32` overflow or a value outside its documented
/// range is malformed and degrades the whole block; the optional five take
/// their defaults when omitted, and when present must be valid or degrade the
/// whole block too. Unknown fields stay with the file.
pub(crate) fn parse_swarm_profile(value: &Value) -> Result<SwarmProfile, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with SwarmProfile fields, got {value}"))?;
    let number = |name: &str| -> Result<f32, String> {
        let raw = map
            .get(name)
            .ok_or_else(|| format!("SwarmProfile is missing \"{name}\""))?;
        parse_f32(raw).map_err(|err| format!("SwarmProfile.{name}: {err}"))
    };
    let optional_number = |name: &str| -> Result<f32, String> {
        match map.get(name) {
            None => Ok(0.0),
            Some(raw) => parse_f32(raw).map_err(|err| format!("SwarmProfile.{name}: {err}")),
        }
    };
    let optional_code = |name: &str| -> Result<u8, String> {
        match map.get(name) {
            None => Ok(0),
            Some(raw) => {
                let code = raw
                    .as_i64()
                    .ok_or_else(|| format!("SwarmProfile.{name} expects an integer, got {raw}"))?;
                u8::try_from(code)
                    .map_err(|_| format!("SwarmProfile.{name} {code} is outside the u8 range"))
            }
        }
    };
    let speed = number("speed")?;
    let health = number("health")?;
    let damage = number("damage")?;
    let reach = number("reach")?;
    let attack_ticks = {
        let raw = map
            .get("attack_ticks")
            .ok_or_else(|| "SwarmProfile is missing \"attack_ticks\"".to_owned())?;
        let ticks = raw
            .as_i64()
            .ok_or_else(|| format!("SwarmProfile.attack_ticks expects an integer, got {raw}"))?;
        i32::try_from(ticks)
            .map_err(|_| format!("SwarmProfile.attack_ticks {ticks} is outside the i32 range"))?
    };
    let profile = SwarmProfile {
        speed,
        health,
        damage,
        reach,
        attack_ticks,
        radius: number("radius")?,
        separation: number("separation")?,
        sight: number("sight")?,
        splash: optional_number("splash")?,
        damage_type: optional_code("damage_type")?,
        armor: optional_code("armor")?,
        leak_damage: optional_number("leak_damage")?,
        leak_x: optional_number("leak_x")?,
    };
    profile.validate()?;
    Ok(profile)
}

pub(crate) fn parse_team(value: &Value) -> Result<Team, String> {
    let raw = value
        .as_i64()
        .ok_or_else(|| format!("team expects an integer, got {value}"))?;
    let team = u8::try_from(raw).map_err(|_| format!("team {raw} is outside the u8 range"))?;
    Ok(Team(team))
}

/// `{ "r": 255, "g": 255, "b": 255, "a": 255 }`: all four channels are
/// display sRGB bytes, so a non-integer or a value outside `0..=255` is
/// malformed.
pub(crate) fn parse_sprite_color(value: &Value) -> Result<SpriteColor, String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("expected an object with four channels, got {value}"))?;
    let channel = |name: &str| -> Result<u8, String> {
        let raw = map
            .get(name)
            .ok_or_else(|| format!("SpriteColor is missing \"{name}\""))?;
        let number = raw
            .as_i64()
            .ok_or_else(|| format!("SpriteColor.{name} expects an integer, got {raw}"))?;
        u8::try_from(number)
            .map_err(|_| format!("SpriteColor.{name} {number} is outside the u8 range"))
    };
    Ok(SpriteColor {
        r: channel("r")?,
        g: channel("g")?,
        b: channel("b")?,
        a: channel("a")?,
    })
}

pub(crate) fn parse_health(value: &Value) -> Result<Health, String> {
    match value {
        Value::Array(items) if items.len() == 2 => {
            Ok(Health(parse_f32(&items[0])?, parse_f32(&items[1])?))
        }
        Value::Object(map) => {
            let current = map.get("current").ok_or("health is missing \"current\"")?;
            let max = map.get("max").ok_or("health is missing \"max\"")?;
            Ok(Health(parse_f32(current)?, parse_f32(max)?))
        }
        other => Err(format!(
            "health expects [current, max] or {{current, max}}, got {other}"
        )),
    }
}

pub(crate) fn parse_velocity(value: &Value) -> Result<Velocity, String> {
    parse_pair(value, "velocity").map(Velocity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::{ComponentRegistry, FieldValue};
    use crate::components::UserValue;
    use crate::identity::{AssetGuid, EntityHandle};
    use crate::scene::{PrefabLibrary, SceneFile};
    use crate::world::EngineWorld;
    use serde_json::json;

    const SCENE: &str = r#"{
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 3,
        "nodes": [
            { "id": 1, "parent": null, "order": 0, "name": "Wall",
              "components": { "Transform": { "translation": [0, 0] },
                              "Collider": { "shape": "box", "half": [16, 120], "offset": [0, -4] } } },
            { "id": 2, "parent": null, "order": 1, "name": "Bare",
              "components": { "Transform": { "translation": [10, 0] } } }
        ]
    }"#;

    fn collider_components(value: Value) -> Map<String, Value> {
        value.as_object().cloned().expect("an object of components")
    }

    #[test]
    fn parse_collider_accepts_both_shapes_and_rejects_bad_geometry() {
        assert_eq!(
            parse_collider(&json!({ "shape": "box", "half": [32, 120] })),
            Ok(Collider {
                shape: ColliderShape::Aabb {
                    half: Vec2::new(32.0, 120.0)
                },
                offset: Vec2::ZERO,
            })
        );
        assert_eq!(
            parse_collider(&json!({
                "shape": "circle", "radius": 20, "offset": { "x": 1, "y": -2 }
            })),
            Ok(Collider {
                shape: ColliderShape::Circle { radius: 20.0 },
                offset: Vec2::new(1.0, -2.0),
            })
        );
        for bad in [
            json!({ "shape": "blob", "half": [8, 8] }),
            json!({ "shape": "box" }),
            json!({ "shape": "box", "half": [0, 8] }),
            json!({ "shape": "box", "half": [-8, 8] }),
            json!({ "shape": "circle" }),
            json!({ "shape": "circle", "radius": 0 }),
            json!({ "shape": "circle", "radius": -4 }),
            json!({ "shape": "circle", "radius": 4, "offset": [0, 1e40] }),
        ] {
            assert!(parse_collider(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn parse_sprite_color_takes_four_bytes_and_rejects_bad_channels() {
        assert_eq!(
            parse_sprite_color(&json!({ "r": 1, "g": 2, "b": 3, "a": 4 })),
            Ok(SpriteColor {
                r: 1,
                g: 2,
                b: 3,
                a: 4,
            })
        );
        for bad in [
            json!([1, 2, 3, 4]),
            json!({ "r": 1, "g": 2, "b": 3 }),
            json!({ "r": 1.5, "g": 2, "b": 3, "a": 4 }),
            json!({ "r": -1, "g": 2, "b": 3, "a": 4 }),
            json!({ "r": 256, "g": 2, "b": 3, "a": 4 }),
            json!({ "r": "1", "g": 2, "b": 3, "a": 4 }),
        ] {
            assert!(parse_sprite_color(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn a_malformed_sprite_color_degrades_to_white_and_warns() {
        let loaded = load_node_state(
            &collider_components(json!({
                "SpriteColor": { "r": 300, "g": 0, "b": 0, "a": 255 }
            })),
            7,
        );
        assert_eq!(
            loaded.bundle().sprite_color,
            Some(SpriteColor::default()),
            "the node keeps an opaque white component"
        );
        match loaded.state("SpriteColor") {
            Some(LoadedState::Degraded(Some(leaves))) => assert_eq!(
                leaves,
                &sprite_color_leaves(loaded.bundle()),
                "the degraded state is the default white the spawner installs"
            ),
            _ => panic!("expected a degraded sprite color state"),
        }
        assert!(loaded.warnings().iter().any(|warning| matches!(
            warning,
            SceneWarning::MalformedComponent { component, .. } if component == "SpriteColor"
        )));
    }

    #[test]
    fn a_malformed_collider_degrades_to_the_default_box() {
        let loaded = load_node_state(
            &collider_components(json!({
                "Collider": { "shape": "blob" }
            })),
            7,
        );
        assert_eq!(loaded.bundle().collider, Some(Collider::default()));
        match loaded.state("Collider") {
            Some(LoadedState::Degraded(Some(leaves))) => assert_eq!(
                leaves,
                &collider_leaves(loaded.bundle()),
                "the degraded state is the default box the spawner installs"
            ),
            _ => panic!("expected a degraded collider state"),
        }
        assert!(loaded.warnings().iter().any(|warning| matches!(
            warning,
            SceneWarning::MalformedComponent { component, .. } if component == "Collider"
        )));
    }

    #[test]
    fn a_malformed_collider_spawns_and_can_be_repaired() {
        const BROKEN: &str = r#"{
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [
                { "id": 1, "parent": null, "order": 0, "name": "Broken",
                  "components": { "Transform": { "translation": [0, 0] },
                                  "Collider": { "shape": "blob" } } }
            ]
        }"#;
        let mut world = EngineWorld::new();
        world
            .spawn_scene_file(BROKEN, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("a malformed component does not fail the load");
        let entity = crate::pick::resolve_handle(world.world(), EntityHandle::Local(1))
            .expect("the node spawns");
        assert_eq!(
            world.world().get::<Collider>(entity),
            Some(&Collider::default()),
            "the bad value degrades to the default box"
        );

        let registry = ComponentRegistry::with_builtins();
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "Collider",
                "half.x",
                FieldValue::F32(4.0),
            )
            .expect("the default box is editable");
        let text = world.export_scene_text(&registry).expect("the export");
        let file = SceneFile::from_json_str(&text).expect("the export parses");
        let collider = &file.node(1).expect("the node stays").components["Collider"];
        assert_eq!(collider["shape"], json!("box"));
        assert_eq!(collider["half"], json!([4.0, 8.0]));
        assert!(collider.get("radius").is_none(), "{collider}");
    }

    #[test]
    fn parse_world_wrap_requires_both_positive_finite_extents() {
        assert_eq!(
            parse_world_wrap(&json!({ "width": 1280, "height": 720 })),
            Ok(WorldWrap {
                width: 1280.0,
                height: 720.0,
            })
        );
        assert_eq!(
            parse_world_wrap(&json!({
                "width": 2000.0, "height": 1200.0, "future": "kept"
            })),
            Ok(WorldWrap {
                width: 2000.0,
                height: 1200.0,
            }),
            "unknown fields stay with the file and never degrade the block"
        );
        for bad in [
            json!({ "width": 1280 }),
            json!({ "height": 720 }),
            json!({ "width": "1280", "height": 720 }),
            json!({ "width": 0, "height": 720 }),
            json!({ "width": 1280, "height": 0 }),
            json!({ "width": -1, "height": 720 }),
            json!({ "width": 1280, "height": -1 }),
            json!({ "width": 1e40, "height": 720 }),
            json!({ "width": 1280, "height": 1e40 }),
            json!([1280, 720]),
            json!(1280),
            Value::Null,
        ] {
            assert!(parse_world_wrap(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn a_malformed_world_wrap_degrades_to_the_default_and_can_be_repaired() {
        const BROKEN: &str = r#"{
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [
                { "id": 1, "parent": null, "order": 0, "name": "Broken",
                  "components": { "Transform": { "translation": [0, 0] },
                                  "WorldWrap": { "width": 0, "height": 720 } } }
            ]
        }"#;
        let mut world = EngineWorld::new();
        let report = world
            .spawn_scene_file(BROKEN, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("a malformed component does not fail the load");
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("WorldWrap")),
            "the malformed wrap is reported: {:?}",
            report.warnings
        );
        let entity = crate::pick::resolve_handle(world.world(), EntityHandle::Local(1))
            .expect("the node spawns");
        assert_eq!(
            world.world().get::<WorldWrap>(entity),
            Some(&WorldWrap::default()),
            "the bad value degrades to the default 1280 x 720"
        );

        let registry = ComponentRegistry::with_builtins();
        let untouched = world.export_scene_text(&registry).expect("the export");
        let file = SceneFile::from_json_str(&untouched).expect("the export parses");
        assert_eq!(
            file.node(1).expect("the node stays").components["WorldWrap"],
            json!({ "width": 0, "height": 720 }),
            "a degraded block stays verbatim until it is edited"
        );

        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "WorldWrap",
                "width",
                FieldValue::F32(640.0),
            )
            .expect("the default wrap is editable");
        let text = world.export_scene_text(&registry).expect("the export");
        let file = SceneFile::from_json_str(&text).expect("the export parses");
        let wrap = &file.node(1).expect("the node stays").components["WorldWrap"];
        assert_eq!(wrap["width"], json!(640.0));
        assert_eq!(wrap["height"], json!(720.0));
    }

    #[test]
    fn parse_swarm_profile_requires_the_eight_fields_and_rejects_bad_values() {
        let base = json!({
            "speed": 60, "health": 10, "damage": 1, "reach": 16,
            "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
        });
        assert_eq!(parse_swarm_profile(&base), Ok(SwarmProfile::default()));
        let future = json!({
            "speed": 120.0, "health": 25, "damage": 2, "reach": 20,
            "attack_ticks": 6, "radius": 4, "separation": 0, "sight": 512,
            "future": "kept"
        });
        assert_eq!(
            parse_swarm_profile(&future),
            Ok(SwarmProfile {
                speed: 120.0,
                health: 25.0,
                damage: 2.0,
                reach: 20.0,
                attack_ticks: 6,
                radius: 4.0,
                separation: 0.0,
                sight: 512.0,
                ..SwarmProfile::DEFAULT
            }),
            "unknown fields stay with the file and never degrade the block"
        );

        for field in [
            "speed",
            "health",
            "damage",
            "reach",
            "attack_ticks",
            "radius",
            "separation",
            "sight",
        ] {
            let mut missing = base.clone();
            missing.as_object_mut().expect("object").remove(field);
            assert!(parse_swarm_profile(&missing).is_err(), "missing {field}");

            let mut wrong = base.clone();
            wrong
                .as_object_mut()
                .expect("object")
                .insert(field.to_owned(), json!("bad"));
            assert!(parse_swarm_profile(&wrong).is_err(), "wrong type {field}");

            // A JSON number can only be non-finite by overflowing f32.
            if field != "attack_ticks" {
                let mut overflow = base.clone();
                overflow
                    .as_object_mut()
                    .expect("object")
                    .insert(field.to_owned(), json!(1e40));
                assert!(parse_swarm_profile(&overflow).is_err(), "overflow {field}");
            }
        }
        let mut fractional = base.clone();
        fractional
            .as_object_mut()
            .expect("object")
            .insert("attack_ticks".to_owned(), json!(1.5));
        assert!(
            parse_swarm_profile(&fractional).is_err(),
            "a fractional attack count is not an integer"
        );

        let mut combat = base.clone();
        combat.as_object_mut().expect("object").extend([
            ("splash".to_owned(), json!(60)),
            ("damage_type".to_owned(), json!(2)),
            ("armor".to_owned(), json!(1)),
            ("leak_damage".to_owned(), json!(1)),
            ("leak_x".to_owned(), json!(340)),
        ]);
        assert_eq!(
            parse_swarm_profile(&combat),
            Ok(SwarmProfile {
                splash: 60.0,
                damage_type: 2,
                armor: 1,
                leak_damage: 1.0,
                leak_x: 340.0,
                ..SwarmProfile::DEFAULT
            }),
            "the five optional combat keys parse"
        );

        for field in ["damage_type", "armor"] {
            for bad in [json!("2"), json!(1.5), json!(1.0), json!(true)] {
                let mut block = base.clone();
                block
                    .as_object_mut()
                    .expect("object")
                    .insert(field.to_owned(), bad.clone());
                assert!(
                    parse_swarm_profile(&block).is_err(),
                    "{field} = {bad} must be an integer"
                );
            }
        }
        for field in ["splash", "leak_damage", "leak_x"] {
            for bad in [json!("1"), json!(true), json!(1e40)] {
                let mut block = base.clone();
                block
                    .as_object_mut()
                    .expect("object")
                    .insert(field.to_owned(), bad.clone());
                assert!(
                    parse_swarm_profile(&block).is_err(),
                    "{field} = {bad} must be a finite number"
                );
            }
        }

        for (field, value) in [
            ("speed", json!(-1)),
            ("speed", json!(2001)),
            ("health", json!(0)),
            ("health", json!(10_000_001)),
            ("damage", json!(-1)),
            ("damage", json!(10_000_001)),
            ("reach", json!(-1)),
            ("reach", json!(1025)),
            ("attack_ticks", json!(0)),
            ("attack_ticks", json!(65536)),
            ("radius", json!(0)),
            ("radius", json!(65)),
            ("separation", json!(-1)),
            ("separation", json!(257)),
            ("sight", json!(0)),
            ("sight", json!(1025)),
            ("splash", json!(-1)),
            ("splash", json!(129)),
            ("damage_type", json!(4)),
            ("damage_type", json!(-1)),
            ("armor", json!(4)),
            ("leak_damage", json!(-1)),
            ("leak_damage", json!(1_000_001)),
            ("leak_x", json!(-1_000_001)),
            ("leak_x", json!(1_000_001)),
        ] {
            let mut bad = base.clone();
            bad.as_object_mut()
                .expect("object")
                .insert(field.to_owned(), value.clone());
            assert!(
                parse_swarm_profile(&bad).is_err(),
                "{field} = {value} must be refused"
            );
        }
        for bad in [
            json!([60, 10, 1, 16, 10, 8, 16, 256]),
            json!(60),
            Value::Null,
        ] {
            assert!(parse_swarm_profile(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn a_malformed_swarm_profile_degrades_to_the_default_and_can_be_repaired() {
        let loaded = load_node_state(
            &collider_components(json!({
                "SwarmProfile": {
                    "speed": 60, "health": 10, "damage": 1, "reach": 16,
                    "attack_ticks": 10, "radius": -1, "separation": 16, "sight": 256
                }
            })),
            7,
        );
        assert_eq!(
            loaded.bundle().swarm_profile,
            Some(SwarmProfile::default()),
            "the node keeps a default profile"
        );
        match loaded.state("SwarmProfile") {
            Some(LoadedState::Degraded(Some(leaves))) => assert_eq!(
                leaves,
                &swarm_profile_leaves(loaded.bundle()),
                "the degraded state is the default profile the spawner installs"
            ),
            _ => panic!("expected a degraded swarm profile state"),
        }
        assert!(loaded.warnings().iter().any(|warning| matches!(
            warning,
            SceneWarning::MalformedComponent { component, .. } if component == "SwarmProfile"
        )));
    }

    #[test]
    fn a_switched_collider_exports_only_the_active_geometry() {
        let mut world = EngineWorld::new();
        world
            .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the scene loads");
        let registry = ComponentRegistry::with_builtins();

        // In-place path: the source carries a box, the live edit turns it into
        // a circle whose radius is min(half).
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "Collider",
                "shape",
                FieldValue::String("circle".to_owned()),
            )
            .expect("the shape writes");
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "Collider",
                "radius",
                FieldValue::F32(20.0),
            )
            .expect("the radius writes");
        let text = world.export_scene_text(&registry).expect("the export");
        let file = SceneFile::from_json_str(&text).expect("the export parses");
        let collider = &file.node(1).expect("Wall stays").components["Collider"];
        assert_eq!(collider["shape"], json!("circle"));
        assert_eq!(collider["radius"], json!(20.0));
        assert_eq!(collider["offset"], json!([0, -4]));
        assert!(collider.get("half").is_none(), "{collider}");

        // The exported file reads back unchanged, canonical shape and all.
        let mut reloaded = EngineWorld::new();
        reloaded
            .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the exported scene loads");
        assert_eq!(
            reloaded.export_scene_text(&registry).expect("re-export"),
            text
        );

        // Added-component path: a node without a collider gets the default box
        // and export writes the box geometry only.
        world
            .add_component(&registry, EntityHandle::Local(2), "Collider")
            .expect("the default collider attaches");
        world
            .set_field(
                &registry,
                EntityHandle::Local(2),
                "Collider",
                "half.y",
                FieldValue::F32(40.0),
            )
            .expect("the extent writes");
        let text = world.export_scene_text(&registry).expect("the export");
        let file = SceneFile::from_json_str(&text).expect("the export parses");
        let collider = &file.node(2).expect("Bare stays").components["Collider"];
        assert_eq!(collider["shape"], json!("box"));
        assert_eq!(collider["half"], json!([8.0, 40.0]));
        assert!(collider.get("radius").is_none(), "{collider}");
        assert_eq!(collider["offset"], json!([0.0, 0.0]));
    }

    /// A one-node scene whose component map is `Transform` plus `user`, in
    /// either the bare `"UserFields"` block form or an invalid shape.
    fn user_scene(user: &str) -> String {
        format!(
            r#"{{
                "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
                "nodes": [
                    {{ "id": 1, "parent": null, "order": 0, "name": "Hero",
                       "components": {{ "Transform": {{ "translation": [0, 0] }}{user} }} }}
                ]
            }}"#
        )
    }

    fn load_user_scene(user: &str) -> (EngineWorld, Vec<String>) {
        let mut world = EngineWorld::new();
        let report = world
            .spawn_scene_file(&user_scene(user), AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the scene loads");
        (world, report.warnings)
    }

    fn local_entity(world: &EngineWorld) -> Entity {
        crate::pick::resolve_handle(world.world(), EntityHandle::Local(1)).expect("node 1 is live")
    }

    #[test]
    fn scene_user_fields_load_every_kind_and_an_unknown_schema() {
        let (world, warnings) = load_user_scene(
            r#", "UserFields": {
                "hero": { "score": 700, "tenth": 0.1, "alive": true, "name": "run" },
                "undeclared": { "n": -0.0 }
            }"#,
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        let entity = local_entity(&world);
        let fields = world
            .world()
            .get::<UserFields>(entity)
            .expect("the block attaches the component");
        assert_eq!(fields.entries["hero"]["score"], UserValue::Number(700.0));
        assert_eq!(fields.entries["hero"]["tenth"], UserValue::Number(0.1));
        assert_eq!(fields.entries["hero"]["alive"], UserValue::Bool(true));
        assert_eq!(
            fields.entries["hero"]["name"],
            UserValue::String("run".into())
        );
        assert!(
            matches!(
                fields.entries["undeclared"]["n"],
                UserValue::Number(value) if value == 0.0 && !value.is_sign_negative()
            ),
            "a script-less schema still loads and -0 reads as +0"
        );
    }

    #[test]
    fn a_malformed_user_fields_block_degrades_whole_and_warns() {
        let too_long_string = format!(r#"{{ "hero": {{ "name": "{}" }} }}"#, "x".repeat(1025));
        let too_long_name = format!(r#"{{ "{}": {{ "n": 1 }} }}"#, "s".repeat(65));
        let too_many_fields = format!(
            "{{ \"hero\": {{ {} }} }}",
            (0..65)
                .map(|index| format!("\"f{index}\": 1"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        for block in [
            r#"{"hero": {"score": [700]}}"#,
            r#"{"hero": {"score": {"n": 1}}}"#,
            r#"{"hero": {"score": null}}"#,
            r#"[]"#,
            r#"{"hero": []}"#,
            r#"{"": {"score": 1}}"#,
            r#"{"hero": {"": 1}}"#,
            &too_long_string,
            &too_long_name,
            &too_many_fields,
        ] {
            let user = format!(r#", "UserFields": {block}"#);
            let (world, warnings) = load_user_scene(&user);
            let entity = local_entity(&world);
            assert!(
                world.world().get::<UserFields>(entity).is_none(),
                "{block} must degrade the whole block"
            );
            assert_eq!(warnings.len(), 1, "{block}: {warnings:?}");
            assert!(
                warnings[0].contains("UserFields"),
                "{block} degrades with a UserFields warning: {warnings:?}"
            );
        }
    }

    #[test]
    fn scene_user_fields_enter_the_state_digest() {
        let digest = |user: &str| {
            crate::state_hash::state_hash(load_user_scene(user).0.world())
                .expect("the scene world hashes")
                .to_hex()
        };
        let without = digest("");
        let with_one = digest(r#", "UserFields": {"hero": {"score": 1}}"#);
        let with_two = digest(r#", "UserFields": {"hero": {"score": 2}}"#);
        assert_ne!(
            without, with_one,
            "a scene-loaded block is simulation state"
        );
        assert_ne!(with_one, with_two, "a value change moves the digest");
        assert_eq!(
            with_one,
            digest(r#", "UserFields": {"hero": {"score": 1}}"#),
            "the same scene hashes bit for bit"
        );
    }
}
