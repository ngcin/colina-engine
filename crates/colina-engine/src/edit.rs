//! Authoring edits: field writes, component add/remove, node spawn/despawn.
//!
//! These are the host-called editing entry points, not simulation systems. A
//! successful edit leaves the world consistent: global transforms are
//! recomputed and component set changes bump the structure version. Every
//! failure is returned as [`EditError`] (English text) with the world untouched;
//! nothing here panics on data-driven input. Column stores stay with the
//! presentation layer, which refreshes after an edit.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bevy_ecs::prelude::*;
use serde_json::Map;

use crate::assets::TextureSlots;
use crate::component::{ComponentDescriptor, ComponentError, ComponentRegistry, FieldValue};
use crate::components::{
    encode_collision_cells, encode_terrain_cells, encode_tile_cells, parse_collision_cells,
    parse_terrain_cells, parse_tile_cells, CollisionCells, CollisionLayer, TerrainCells,
    TerrainLayer, TileCells, TileLayer, Tilemap, MAX_TILE_KEY,
};
use crate::data::TileSetStore;
use crate::identity::{AssetGuid, EntityHandle, OrderSerial, OrderSerialAllocator};
use crate::pick::{handle_of, resolve_handle, resolve_handle_in};
use crate::scene::{PrefabLibrary, PrefabRef, SceneError, SceneFile, SceneKind, SceneNode};
use crate::scene_runtime::{
    self, PrefabRemovedComponents, SceneAsset, SceneLoadReport, SceneNodeMeta,
};
use crate::soa::StructureRev;
use crate::tile_plane::check_tile_keys;
use crate::transform::{propagate_transforms, reparent_preserving_world, GlobalTransform};
use crate::world::LocalIdAllocator;

/// One generated root node. `id` comes from the host's node-id high-water mark
/// and becomes the node's `local:` handle; an optional prefab expands below the
/// new root the same way a scene-file instance does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewNode {
    pub id: u32,
    pub name: String,
    /// Prefab to expand as the new node; a missing prefab degrades to a
    /// placeholder plus a warning, never a failure.
    pub prefab: Option<AssetGuid>,
}

/// Why an authoring edit refused to run. Displayed as red text, never panics,
/// and the world stays exactly as it was before the call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditError {
    /// The handle resolves to no live entity.
    NoLiveEntity(EntityHandle),
    /// No component is registered under that id.
    UnknownComponent(String),
    /// The registry does not allow adding or removing the component.
    NotAttachable(String),
    /// The entity already carries the component.
    ComponentPresent(String),
    /// The entity does not carry the component.
    ComponentAbsent(String),
    /// The registry write surface rejected the leaf (unknown, read-only) or the
    /// value kind.
    Component(ComponentError),
    /// The component's writer rejected the value; the world is unchanged.
    Write(String),
    /// The generated node's scene could not be built or expanded.
    Scene(SceneError),
    /// The requested node id is already held by a live node.
    NodeIdInUse(u32),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoLiveEntity(handle) => {
                write!(f, "no live entity for handle \"{}\"", handle.to_text())
            }
            Self::UnknownComponent(id) => write!(f, "unknown component \"{id}\""),
            Self::NotAttachable(id) => {
                write!(f, "component \"{id}\" cannot be added or removed")
            }
            Self::ComponentPresent(id) => write!(f, "entity already has component \"{id}\""),
            Self::ComponentAbsent(id) => write!(f, "entity has no component \"{id}\""),
            Self::Component(error) => write!(f, "{error}"),
            Self::Write(message) => write!(f, "{message}"),
            Self::Scene(error) => write!(f, "{error}"),
            Self::NodeIdInUse(id) => write!(f, "node id {id} is already in use"),
        }
    }
}

impl std::error::Error for EditError {}

/// Write one writable leaf of a component the entity carries.
pub fn set_field(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
    field: &str,
    value: FieldValue,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    registry
        .leaf_kind(component, field)
        .map_err(EditError::Component)?;
    if !component_present(world, entity, descriptor) {
        return Err(EditError::ComponentAbsent(component.to_owned()));
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        (descriptor.write)(&mut entity_mut, field, value).map_err(EditError::Write)?;
    }
    if component == "SceneNode" {
        // The hierarchy reads the node table on a structure bump and the eye
        // state cascades through the subtree; neither is a component-set change.
        if field == "visible" {
            refresh_node_visibility(world, entity);
        }
        bump_structure(world);
    }
    propagate_transforms(world);
    Ok(())
}

/// Remove one component from the authoring-only removed marker; the marker
/// component leaves the entity once its set is empty.
fn clear_removed_marker(world: &mut World, entity: Entity, component: &str) {
    let empty = match world.get_mut::<PrefabRemovedComponents>(entity) {
        Some(mut marker) => {
            marker.0.remove(component);
            marker.0.is_empty()
        }
        None => false,
    };
    if empty {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            entity_mut.remove::<PrefabRemovedComponents>();
        }
    }
}

/// Record one component in the authoring-only removed marker.
fn mark_removed_component(world: &mut World, entity: Entity, component: &str) {
    if let Some(mut marker) = world.get_mut::<PrefabRemovedComponents>(entity) {
        marker.0.insert(component.to_owned());
        return;
    }
    if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
        let mut set = BTreeSet::new();
        set.insert(component.to_owned());
        entity_mut.insert(PrefabRemovedComponents(set));
    }
}

/// Add one attachable component, built from the registry default. On a
/// prefab-owned node whose removed marker lists the component, this restores
/// the prefab baseline component instead of the registry default.
pub fn add_component(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    let insert = descriptor
        .insert
        .ok_or_else(|| EditError::NotAttachable(component.to_owned()))?;
    if component_present(world, entity, descriptor) {
        return Err(EditError::ComponentPresent(component.to_owned()));
    }
    let was_removed = world
        .get::<PrefabRemovedComponents>(entity)
        .is_some_and(|marker| marker.0.contains(component));
    if was_removed {
        let baseline = crate::scene_export::prefab_baseline_node_components(world, entity);
        let from_baseline = baseline.as_ref().is_some_and(|components| {
            scene_runtime::baseline_declares_component(components, component)
        });
        clear_removed_marker(world, entity, component);
        if from_baseline {
            if let Some(baseline) = baseline {
                scene_runtime::restore_component_from_components(
                    world, entity, &baseline, component,
                )
                .map_err(EditError::Write)?;
            }
        } else {
            {
                let mut entity_mut = world
                    .get_entity_mut(entity)
                    .map_err(|_| EditError::NoLiveEntity(handle))?;
                insert(&mut entity_mut).map_err(EditError::Write)?;
            }
            if component == "Tilemap" {
                let warnings = scene_runtime::degrade_mismatched_layers(world, entity);
                scene_runtime::push_edit_warnings(world, &warnings);
            }
        }
        bump_structure(world);
        propagate_transforms(world);
        return Ok(());
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        insert(&mut entity_mut).map_err(EditError::Write)?;
    }
    if component == "Tilemap" {
        let warnings = scene_runtime::degrade_mismatched_layers(world, entity);
        scene_runtime::push_edit_warnings(world, &warnings);
    }
    bump_structure(world);
    propagate_transforms(world);
    Ok(())
}

/// Remove one attachable component the entity carries. Removing a
/// prefab-declared component on a prefab-owned node records it in the
/// authoring-only removed marker.
pub fn remove_component(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    let remove = descriptor
        .remove
        .ok_or_else(|| EditError::NotAttachable(component.to_owned()))?;
    if !component_present(world, entity, descriptor) {
        return Err(EditError::ComponentAbsent(component.to_owned()));
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        remove(&mut entity_mut);
    }
    let baseline = crate::scene_export::prefab_baseline_node_components(world, entity);
    let prefab_declared = baseline.as_ref().is_some_and(|components| {
        scene_runtime::baseline_declares_component(components, component)
    });
    if prefab_declared {
        mark_removed_component(world, entity, component);
    } else {
        clear_removed_marker(world, entity, component);
    }
    bump_structure(world);
    propagate_transforms(world);
    Ok(())
}

/// Replace the dense cells of one tile layer after checking the length
/// against its nearest ancestor Tilemap and the tile-key range.
pub fn set_tile_cells(
    world: &mut World,
    handle: EntityHandle,
    cells: &[u32],
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if world.get::<TileLayer>(entity).is_none() {
        return Err(EditError::ComponentAbsent("TileLayer".to_owned()));
    }
    let tilemap = nearest_tilemap_of(world, entity)
        .ok_or_else(|| EditError::Write("tile layer has no ancestor Tilemap".to_owned()))?;
    let expected = tilemap.cell_count();
    if cells.len() != expected {
        return Err(EditError::Write(format!(
            "tile cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        )));
    }
    if let Some((index, &cell)) = cells
        .iter()
        .enumerate()
        .find(|(_, cell)| **cell > MAX_TILE_KEY)
    {
        return Err(EditError::Write(format!(
            "tile cell {index} value {cell} is outside 0..={MAX_TILE_KEY}"
        )));
    }
    world.entity_mut(entity).insert(TileCells(cells.to_vec()));
    Ok(())
}

/// Replace the dense cells of one terrain layer after checking the length
/// against its nearest ancestor Tilemap.
pub fn set_terrain_cells(
    world: &mut World,
    handle: EntityHandle,
    cells: &[u16],
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if world.get::<TerrainLayer>(entity).is_none() {
        return Err(EditError::ComponentAbsent("TerrainLayer".to_owned()));
    }
    let tilemap = nearest_tilemap_of(world, entity)
        .ok_or_else(|| EditError::Write("terrain layer has no ancestor Tilemap".to_owned()))?;
    let expected = tilemap.cell_count();
    if cells.len() != expected {
        return Err(EditError::Write(format!(
            "terrain cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        )));
    }
    world
        .entity_mut(entity)
        .insert(TerrainCells(cells.to_vec()));
    Ok(())
}

/// Replace the dense cells of one collision layer after checking the length
/// against its nearest ancestor Tilemap.
pub fn set_collision_cells(
    world: &mut World,
    handle: EntityHandle,
    cells: &[u8],
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if world.get::<CollisionLayer>(entity).is_none() {
        return Err(EditError::ComponentAbsent("CollisionLayer".to_owned()));
    }
    let tilemap = nearest_tilemap_of(world, entity)
        .ok_or_else(|| EditError::Write("collision layer has no ancestor Tilemap".to_owned()))?;
    let expected = tilemap.cell_count();
    if cells.len() != expected {
        return Err(EditError::Write(format!(
            "collision cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        )));
    }
    world
        .entity_mut(entity)
        .insert(CollisionCells(cells.to_vec()));
    Ok(())
}

/// One layer as a host reads it: the owning Tilemap handle, layer kind
/// (`"tile"`, `"terrain"` or `"collision"`), the map's dimensions, canonical
/// RLE cell text, the display tiles currently baked for the layer and the
/// Tilemap's cell-space transform matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct TileLayerInfo {
    /// Handle of the nearest ancestor Tilemap.
    pub map: EntityHandle,
    /// `"tile"` for a `TileLayer`, `"terrain"` for a `TerrainLayer`,
    /// `"collision"` for a `CollisionLayer`.
    pub kind: &'static str,
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    /// Canonical RLE text of the live dense cells; `None` when the engine
    /// dropped the layer's cells or their length no longer matches the map.
    pub cells: Option<String>,
    /// Display tiles currently baked in the tile plane for this layer (tile
    /// keys for a `TileLayer`, derived display tiles for a `TerrainLayer`,
    /// zero for a collision layer).
    pub derived: u32,
    /// `[x_axis.x, x_axis.y, y_axis.x, y_axis.y, tx, ty]` of the Tilemap's
    /// `GlobalTransform`; `None` when any component is non-finite or the
    /// determinant is below `1e-9` in magnitude.
    pub matrix: Option<[f32; 6]>,
}

/// Read one layer entity's tile-layer state; `None` for a dead handle, a
/// non-layer entity or a layer with no ancestor Tilemap.
pub fn tile_layer_info(world: &World, handle: EntityHandle) -> Option<TileLayerInfo> {
    let entity = resolve_handle(world, handle)?;
    let is_tile = world.get::<TileLayer>(entity).is_some();
    let is_terrain = world.get::<TerrainLayer>(entity).is_some();
    if !is_tile && !is_terrain && world.get::<CollisionLayer>(entity).is_none() {
        return None;
    }
    let (map_entity, tilemap) = nearest_tilemap_entity(world, entity)?;
    let expected = tilemap.cell_count();
    let (kind, cells) = if is_tile {
        (
            "tile",
            world
                .get::<TileCells>(entity)
                .filter(|cells| cells.0.len() == expected)
                .map(|cells| encode_tile_cells(&cells.0)),
        )
    } else if is_terrain {
        (
            "terrain",
            world
                .get::<TerrainCells>(entity)
                .filter(|cells| cells.0.len() == expected)
                .map(|cells| encode_terrain_cells(&cells.0)),
        )
    } else {
        (
            "collision",
            world
                .get::<CollisionCells>(entity)
                .filter(|cells| cells.0.len() == expected)
                .map(|cells| encode_collision_cells(&cells.0)),
        )
    };
    let derived = world
        .get_resource::<crate::tile_plane::TileSoa>()
        .map_or(0, |soa| {
            soa.rows()
                .iter()
                .filter(|row| row.layer == entity)
                .fold(0u32, |sum, row| sum.saturating_add(row.quad_count))
        });
    let matrix = world
        .get::<GlobalTransform>(map_entity)
        .copied()
        .and_then(tilemap_matrix);
    Some(TileLayerInfo {
        map: handle_of(world, map_entity),
        kind,
        width: tilemap.width,
        height: tilemap.height,
        tile_size: tilemap.tile_size,
        cells,
        derived,
        matrix,
    })
}

/// The cell-space transform matrix of one Tilemap global transform, or `None`
/// when any component is non-finite or the linear determinant is singular.
fn tilemap_matrix(global: GlobalTransform) -> Option<[f32; 6]> {
    let linear = global.linear();
    let translation = global.translation();
    let matrix = [
        linear.x_axis.x,
        linear.x_axis.y,
        linear.y_axis.x,
        linear.y_axis.y,
        translation.x,
        translation.y,
    ];
    if !matrix.iter().all(|value| value.is_finite()) {
        return None;
    }
    let determinant = linear.determinant();
    if !determinant.is_finite() || determinant.abs() < 1e-9 {
        return None;
    }
    Some(matrix)
}

/// Replace one layer's whole dense cell plane from RLE text.
///
/// A tile layer's text must decode to the owning Tilemap's cell count, every
/// key must be inside `0..=MAX_TILE_KEY`, and every non-zero key must resolve
/// to a source and atlas cell of the layer's bound tile set (a missing tile
/// set or unloaded source texture refuses any non-zero key). A collision layer
/// accepts only `0` and `1`. Any refusal leaves the world untouched and
/// returns English text.
pub fn set_layer_cells(
    world: &mut World,
    handle: EntityHandle,
    rle: &str,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if world.get::<TileLayer>(entity).is_some() {
        let tilemap = nearest_tilemap_of(world, entity)
            .ok_or_else(|| EditError::Write("tile layer has no ancestor Tilemap".to_owned()))?;
        let expected = tilemap.cell_count();
        let cells = parse_tile_cells(rle, expected).map_err(EditError::Write)?;
        let layer = world
            .get::<TileLayer>(entity)
            .cloned()
            .ok_or_else(|| EditError::ComponentAbsent("TileLayer".to_owned()))?;
        if cells.iter().any(|&key| key != 0) {
            let Some(entry) = world
                .get_resource::<TileSetStore>()
                .and_then(|store| store.lookup_text(&layer.tileset))
            else {
                return Err(EditError::Write(if layer.is_bound() {
                    format!("tileset {} is not loaded", layer.tileset)
                } else {
                    "tile layer has no bound tileset".to_owned()
                }));
            };
            let textures = world.get_resource::<TextureSlots>();
            check_tile_keys(entry, textures, &cells).map_err(EditError::Write)?;
        }
        world.entity_mut(entity).insert(TileCells(cells));
        Ok(())
    } else if world.get::<TerrainLayer>(entity).is_some() {
        let tilemap = nearest_tilemap_of(world, entity)
            .ok_or_else(|| EditError::Write("terrain layer has no ancestor Tilemap".to_owned()))?;
        let expected = tilemap.cell_count();
        let cells = parse_terrain_cells(rle, expected).map_err(EditError::Write)?;
        let layer = world
            .get::<TerrainLayer>(entity)
            .cloned()
            .ok_or_else(|| EditError::ComponentAbsent("TerrainLayer".to_owned()))?;
        if cells.iter().any(|&id| id != 0) {
            let Some(entry) = world
                .get_resource::<TileSetStore>()
                .and_then(|store| store.lookup_text(&layer.tileset))
            else {
                return Err(EditError::Write(if layer.is_bound() {
                    format!("tileset {} is not loaded", layer.tileset)
                } else {
                    "terrain layer has no bound tileset".to_owned()
                }));
            };
            if let Some((index, &id)) = cells
                .iter()
                .enumerate()
                .find(|(_, &id)| id != 0 && entry.terrain(id).is_none())
            {
                return Err(EditError::Write(format!(
                    "terrain cell {index} names terrain {id}, but the tileset has no such terrain"
                )));
            }
        }
        world.entity_mut(entity).insert(TerrainCells(cells));
        Ok(())
    } else if world.get::<CollisionLayer>(entity).is_some() {
        let tilemap = nearest_tilemap_of(world, entity).ok_or_else(|| {
            EditError::Write("collision layer has no ancestor Tilemap".to_owned())
        })?;
        let expected = tilemap.cell_count();
        let cells = parse_collision_cells(rle, expected).map_err(EditError::Write)?;
        if let Some((index, &cell)) = cells.iter().enumerate().find(|(_, &cell)| cell > 1) {
            return Err(EditError::Write(format!(
                "collision cell {index} value {cell} is not 0 or 1"
            )));
        }
        world.entity_mut(entity).insert(CollisionCells(cells));
        Ok(())
    } else {
        Err(EditError::Write(
            "entity is not a tile or collision layer".to_owned(),
        ))
    }
}

/// Nearest ancestor Tilemap of one live entity as `(entity, tilemap)`; cycle
/// guarded.
fn nearest_tilemap_entity(world: &World, entity: Entity) -> Option<(Entity, Tilemap)> {
    let mut current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    let mut seen = BTreeSet::new();
    while let Some(ancestor) = current {
        if !seen.insert(ancestor) {
            return None;
        }
        if let Some(tilemap) = world.get::<Tilemap>(ancestor) {
            return Some((ancestor, *tilemap));
        }
        current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
    }
    None
}

/// Nearest ancestor Tilemap of one live entity; cycle guarded.
fn nearest_tilemap_of(world: &World, entity: Entity) -> Option<Tilemap> {
    nearest_tilemap_entity(world, entity).map(|(_, tilemap)| tilemap)
}

/// Spawn one generated root node through the scene resolver, so prefab
/// expansion, component parsing and spawn metadata stay on one path.
///
/// The new root sorts after every existing root (`max order + 1`, `0` when the
/// world has no root nodes yet).
pub fn spawn_node(
    world: &mut World,
    node: NewNode,
    prefabs: &PrefabLibrary,
) -> Result<SceneLoadReport, EditError> {
    if resolve_handle(world, EntityHandle::Local(node.id)).is_some() {
        return Err(EditError::NodeIdInUse(node.id));
    }
    let order = next_root_order(world);
    let file = single_root_scene(&node, order);
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    let resolved = file
        .resolve(scene_asset, prefabs)
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;

    // The allocator resource is taken out so scene spawning can borrow the
    // world mutably while still handing out unique serials.
    let mut serials = world
        .get_resource_mut::<OrderSerialAllocator>()
        .map(|mut allocator| std::mem::take(&mut *allocator))
        .unwrap_or_default();
    let spawned = scene_runtime::spawn_resolved_scene(world, &resolved, &mut serials);
    world.insert_resource(serials);
    observe_local_id(world, node.id.saturating_add(1));

    Ok(SceneLoadReport {
        nodes: spawned.by_local_id.len(),
        warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
    })
}

/// Spawn a clean runtime instance of the prefab `guid` at local position
/// `(x, y)`.
///
/// The prefab root's local translation is overridden to `(x, y)` while its
/// rotation and scale stay the prefab's. The expanded entities keep their
/// transforms and order serials but carry no [`SceneNodeMeta`]: they have no
/// scene row, no local handle and never enter a scene export. A non-finite
/// position or a GUID missing from `prefabs` is refused before the world
/// changes.
pub fn spawn_prefab(
    world: &mut World,
    prefabs: &PrefabLibrary,
    guid: AssetGuid,
    x: f32,
    y: f32,
) -> Result<Entity, EditError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(EditError::Write(format!(
            "prefab spawn position ({x}, {y}) must be finite"
        )));
    }
    let Some(prefab_file) = prefabs.get(guid) else {
        return Err(EditError::Write(format!("prefab {guid} is not loaded")));
    };
    let name = prefab_file
        .nodes
        .iter()
        .find(|node| node.parent.is_none())
        .map(|node| node.name.clone())
        .unwrap_or_default();
    let mut file = SceneFile::new(SceneKind::Scene);
    file.next_local_id = 2;
    let mut components = Map::new();
    components.insert(
        "Transform".to_owned(),
        serde_json::json!({ "translation": [x, y] }),
    );
    file.nodes.push(SceneNode {
        id: 1,
        parent: None,
        order: 0,
        name,
        visible: true,
        locked: false,
        components,
        cells: None,
        prefab: Some(PrefabRef {
            guid,
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    });
    let resolved = file
        .resolve(AssetGuid::nil(), prefabs)
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
    let mut serials = world
        .get_resource_mut::<OrderSerialAllocator>()
        .map(|mut allocator| std::mem::take(&mut *allocator))
        .unwrap_or_default();
    let spawned = scene_runtime::spawn_resolved_scene(world, &resolved, &mut serials);
    world.insert_resource(serials);
    let generated: Vec<Entity> = spawned.by_local_id.values().copied().collect();
    for entity in generated {
        world.entity_mut(entity).remove::<SceneNodeMeta>();
    }
    spawned
        .roots
        .first()
        .copied()
        .ok_or_else(|| EditError::Write("prefab spawn produced no root node".to_owned()))
}

/// Move one authoring node under `parent` (`None` is a root) at `index` among
/// its new siblings, keeping the node's world transform.
///
/// Both affected sibling groups are renumbered densely from zero, the moved
/// subtree's effective visibility is refreshed and the structure version
/// advances once. Runtime parents, locked parents, the node itself or one of
/// its descendants, and an index past the target's children are refused.
pub fn move_node(
    world: &mut World,
    handle: EntityHandle,
    parent: Option<EntityHandle>,
    index: u32,
) -> Result<(), EditError> {
    let node = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if world.get::<SceneNodeMeta>(node).is_none() {
        return Err(EditError::Write(
            "move_node needs an authoring scene node".to_owned(),
        ));
    }
    if crate::scene_runtime::is_prefab_internal(world, node) {
        return Err(EditError::Write(
            "prefab node structure is read-only; open the prefab asset".to_owned(),
        ));
    }
    let parent_entity = match parent {
        Some(parent_handle) => {
            let entity = resolve_handle(world, parent_handle)
                .ok_or(EditError::NoLiveEntity(parent_handle))?;
            let meta = world.get::<SceneNodeMeta>(entity).ok_or_else(|| {
                EditError::Write("move_node parent must be an authoring scene node".to_owned())
            })?;
            if meta.locked {
                return Err(EditError::Write("move_node parent is locked".to_owned()));
            }
            Some(entity)
        }
        None => None,
    };
    if let Some(parent_entity) = parent_entity {
        let mut current = Some(parent_entity);
        let mut seen = BTreeSet::new();
        while let Some(entity) = current {
            if entity == node {
                return Err(EditError::Write(
                    "move_node cannot parent a node under itself or its descendant".to_owned(),
                ));
            }
            if !seen.insert(entity) {
                break;
            }
            current = world.get::<ChildOf>(entity).map(ChildOf::parent);
        }
    }

    let old_parent = world.get::<ChildOf>(node).map(ChildOf::parent);
    let mut new_siblings = writable_siblings(world, parent_entity);
    new_siblings.retain(|sibling| *sibling != node);
    let index_usize = usize::try_from(index).map_err(|_| {
        EditError::Write(format!(
            "move_node index {index} is past the target's {} children",
            new_siblings.len()
        ))
    })?;
    if index_usize > new_siblings.len() {
        return Err(EditError::Write(format!(
            "move_node index {index} is past the target's {} children",
            new_siblings.len()
        )));
    }
    let old_siblings = (old_parent != parent_entity).then(|| {
        let mut siblings = writable_siblings(world, old_parent);
        siblings.retain(|sibling| *sibling != node);
        siblings
    });

    let moved_subtree = node_subtree(world, node);
    reparent_preserving_world(world, node, parent_entity)
        .map_err(|error| EditError::Write(error.to_string()))?;

    let mut layer_maps = BTreeSet::new();
    let mut orphan_layers = Vec::new();
    for entity in moved_subtree {
        if world.get::<TileLayer>(entity).is_none()
            && world.get::<TerrainLayer>(entity).is_none()
            && world.get::<CollisionLayer>(entity).is_none()
        {
            continue;
        }
        match scene_runtime::nearest_tilemap_entity(world, entity) {
            Some(tilemap) => {
                layer_maps.insert(tilemap);
            }
            None => orphan_layers.push(entity),
        }
    }
    let mut warnings = Vec::new();
    for tilemap in layer_maps {
        warnings.extend(scene_runtime::degrade_mismatched_layers(world, tilemap));
    }
    for layer in orphan_layers {
        warnings.extend(scene_runtime::degrade_layer_cells(world, layer, None));
    }
    scene_runtime::push_edit_warnings(world, &warnings);

    if let Some(old_siblings) = old_siblings {
        for (order, sibling) in old_siblings.into_iter().enumerate() {
            if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(sibling) {
                meta.order = u32::try_from(order).unwrap_or(u32::MAX);
            }
        }
    }
    new_siblings.insert(index_usize, node);
    for (order, sibling) in new_siblings.into_iter().enumerate() {
        if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(sibling) {
            meta.order = u32::try_from(order).unwrap_or(u32::MAX);
        }
    }
    refresh_node_visibility(world, node);
    bump_structure(world);
    propagate_transforms(world);
    Ok(())
}

/// Despawn one live node entity; its descendants go with it.
///
/// Prefab-internal nodes are refused: the prefab asset owns their structure.
pub fn despawn_node(world: &mut World, handle: EntityHandle) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    if crate::scene_runtime::is_prefab_internal(world, entity) {
        return Err(EditError::Write(
            "prefab node structure is read-only; open the prefab asset".to_owned(),
        ));
    }
    world
        .get_entity_mut(entity)
        .map_err(|_| EditError::NoLiveEntity(handle))?
        .despawn();
    Ok(())
}

/// Whether `descriptor`'s component is present on `entity`; the read surface is
/// the only generic presence probe a descriptor carries.
fn component_present(world: &World, entity: Entity, descriptor: &ComponentDescriptor) -> bool {
    world
        .get_entity(entity)
        .is_ok_and(|entity_ref| (descriptor.read)(world, &entity_ref).is_some())
}

/// One successful add/remove changes the sprite set from the column store's
/// point of view, so the structure version advances exactly once.
fn bump_structure(world: &mut World) {
    if let Some(mut revision) = world.get_resource_mut::<StructureRev>() {
        revision.0 += 1;
    }
}

/// Root order for the next generated node: one above the largest order among
/// live scene nodes without a parent, zero when there is no root yet.
fn next_root_order(world: &mut World) -> u32 {
    let mut query = world.query::<(&SceneNodeMeta, Option<&ChildOf>)>();
    let max = query
        .iter(world)
        .filter(|(_, parent)| parent.is_none())
        .map(|(meta, _)| meta.order)
        .max();
    max.map_or(0, |order| order.saturating_add(1))
}

/// Single-root scene file standing in for one generated node; resolving it is
/// the same path a loaded scene takes.
fn single_root_scene(node: &NewNode, order: u32) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Scene);
    // `validate` requires the high-water mark to stay above every node id.
    file.next_local_id = node.id.saturating_add(1);
    file.nodes.push(SceneNode {
        id: node.id,
        parent: None,
        order,
        name: node.name.clone(),
        visible: true,
        locked: false,
        components: Map::new(),
        cells: None,
        prefab: node.prefab.map(|guid| PrefabRef {
            guid,
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    });
    file
}

/// First reported expansion error, mirroring the loader's single-error report.
fn first_scene_error(errors: Vec<SceneError>) -> SceneError {
    errors.into_iter().next().unwrap_or_else(|| {
        SceneError::Json("scene expansion failed without a reported error".to_owned())
    })
}

/// Raise the generated-node high-water mark to at least `used`.
fn observe_local_id(world: &mut World, used: u32) {
    let next = world
        .get_resource::<LocalIdAllocator>()
        .copied()
        .unwrap_or_default()
        .next
        .max(used);
    world.insert_resource(LocalIdAllocator { next });
}

/// Recompute the effective eye flag for `root` and every descendant: a node is
/// hidden when it is not visible itself or when its parent is hidden.
pub(crate) fn refresh_node_visibility(world: &mut World, root: Entity) {
    refresh_node_visibility_at(world, root);
}

fn refresh_node_visibility_at(world: &mut World, entity: Entity) {
    let Some(visible) = world.get::<SceneNodeMeta>(entity).map(|meta| meta.visible) else {
        return;
    };
    let parent_hidden = world
        .get::<ChildOf>(entity)
        .and_then(|parent| world.get::<SceneNodeMeta>(parent.parent()))
        .is_some_and(|parent| parent.hidden);
    let hidden = parent_hidden || !visible;
    if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(entity) {
        meta.hidden = hidden;
    }
    let children: Vec<Entity> = world
        .get::<Children>(entity)
        .map(|children| children.to_vec())
        .unwrap_or_default();
    for child in children {
        refresh_node_visibility_at(world, child);
    }
}

/// Authoring siblings under `parent` (`None` for roots), sorted by authoring
/// order, then creation serial, then entity bits.
pub(crate) fn sibling_entities(world: &World, parent: Option<Entity>) -> Vec<Entity> {
    let mut siblings: Vec<(u32, u64, u64, Entity)> = Vec::new();
    if let Some(query) = QueryState::<(
        Entity,
        &SceneNodeMeta,
        Option<&ChildOf>,
        Option<&OrderSerial>,
    )>::try_new(world)
    {
        for (entity, meta, child_of, serial) in query.iter_manual(world) {
            let matches = match parent {
                Some(parent) => child_of.map(ChildOf::parent) == Some(parent),
                None => child_of.is_none(),
            };
            if matches {
                siblings.push((
                    meta.order,
                    serial.map(|serial| serial.0).unwrap_or(u64::MAX),
                    entity.to_bits(),
                    entity,
                ));
            }
        }
    }
    siblings.sort_unstable();
    siblings
        .into_iter()
        .map(|(_, _, _, entity)| entity)
        .collect()
}

/// Scene-declared siblings under `parent` (`None` for roots): authoring
/// siblings whose [`SceneNodeMeta`] is declared by the open scene asset,
/// sorted like [`sibling_entities`]. Prefab-internal siblings are excluded:
/// their order is owned by the prefab asset and read-only in the open scene.
pub(crate) fn writable_siblings(world: &World, parent: Option<Entity>) -> Vec<Entity> {
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    sibling_entities(world, parent)
        .into_iter()
        .filter(|entity| {
            world
                .get::<SceneNodeMeta>(*entity)
                .is_some_and(|meta| meta.source_asset == scene_asset)
        })
        .collect()
}

/// The authoring subtree of `root` in depth-first order (root first, siblings
/// in `Children` order).
pub(crate) fn node_subtree(world: &World, root: Entity) -> Vec<Entity> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        out.push(entity);
        if let Some(children) = world.get::<Children>(entity) {
            for child in children.iter().rev() {
                stack.push(child);
            }
        }
    }
    out
}

/// Duplicate one live scene row and its scene-declared descendants under the
/// same parent, mapping the rows to `root_id..root_id + n` in depth-first
/// order. Returns the load report and the newly allocated row ids.
///
/// The source root must be a scene-declared row (`meta.source_asset ==
/// scene asset`); prefab-internal nodes are never copied. A plain row copies
/// its canonical components; an instance row (`meta.instance_of == Some(G)`)
/// is written as an instance row with the current difference against
/// `prefabs` and the source row's base components, so the copy expands from
/// the library instead of flattening. Every target id must be free: a
/// collision refuses the whole call and leaves the world untouched.
pub fn duplicate_node(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    root_id: u32,
    prefabs: &PrefabLibrary,
    source_nodes: &BTreeMap<u32, SceneNode>,
) -> Result<(SceneLoadReport, Vec<u32>), EditError> {
    let source = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    let Some(source_meta) = world.get::<SceneNodeMeta>(source) else {
        return Err(EditError::Write("duplicate needs scene nodes".to_owned()));
    };
    if source_meta.source_asset != scene_asset {
        return Err(EditError::Write(
            "cannot duplicate a prefab-internal node".to_owned(),
        ));
    }
    if root_id == 0 {
        return Err(EditError::Write(format!(
            "duplicate needs a non-zero node id, got {root_id}"
        )));
    }

    // Scene-declared rows in depth-first order; prefab-internal subtrees are
    // not entered.
    let mut rows_src: Vec<Entity> = Vec::new();
    let mut stack = vec![source];
    while let Some(entity) = stack.pop() {
        rows_src.push(entity);
        let children: Vec<Entity> = world
            .get::<Children>(entity)
            .map(|children| children.to_vec())
            .unwrap_or_default();
        for child in children.into_iter().rev() {
            if world
                .get::<SceneNodeMeta>(child)
                .is_some_and(|meta| meta.source_asset == scene_asset)
            {
                stack.push(child);
            }
        }
    }
    let count = u32::try_from(rows_src.len())
        .map_err(|_| EditError::Write("duplicate subtree is too large".to_owned()))?;
    if count == 0 {
        return Err(EditError::Write("duplicate subtree is empty".to_owned()));
    }
    let last = root_id
        .checked_add(count - 1)
        .ok_or_else(|| EditError::Write("node id range overflows".to_owned()))?;
    for id in root_id..=last {
        if resolve_handle_in(world, scene_asset, EntityHandle::Local(id)).is_some() {
            return Err(EditError::NodeIdInUse(id));
        }
    }

    let live_parent = world.get::<ChildOf>(source).map(ChildOf::parent);
    let root_order = next_child_order(world, live_parent);
    let ids: BTreeMap<Entity, u32> = rows_src
        .iter()
        .enumerate()
        .map(|(index, entity)| (*entity, root_id + index as u32))
        .collect();

    let mut file = SceneFile::new(SceneKind::Scene);
    file.next_local_id = last.saturating_add(1);
    for (index, &entity) in rows_src.iter().enumerate() {
        let Ok(entity_ref) = world.get_entity(entity) else {
            return Err(EditError::Write(
                "duplicate subtree changed under the edit".to_owned(),
            ));
        };
        let Some(meta) = entity_ref.get::<SceneNodeMeta>() else {
            return Err(EditError::Write("duplicate needs scene nodes".to_owned()));
        };
        let id = root_id + index as u32;
        let parent = if index == 0 {
            // The live parent is not part of the copied file; the spawn below
            // reattaches the new root to the same entity.
            None
        } else {
            entity_ref
                .get::<ChildOf>()
                .and_then(|parent| ids.get(&parent.parent()).copied())
        };
        let order = if index == 0 { root_order } else { meta.order };
        let source_row = source_nodes.get(&meta.source_id);
        let row_extra = source_row.map(|row| row.extra.clone()).unwrap_or_default();
        let row = if let Some(guid) = meta.instance_of {
            let base_components = source_row
                .map(|row| row.components.clone())
                .unwrap_or_default();
            let declared = source_row
                .filter(|row| {
                    row.prefab
                        .as_ref()
                        .is_some_and(|prefab| prefab.guid == guid)
                })
                .and_then(|row| row.prefab.as_ref());
            let declared_overrides = declared
                .map(|prefab| prefab.overrides.as_slice())
                .unwrap_or(&[]);
            let (components, overrides, added_components, removed_components) =
                match crate::scene_export::instance_row_update(
                    world,
                    registry,
                    prefabs,
                    entity,
                    guid,
                    &base_components,
                    declared_overrides,
                ) {
                    Some(update) => {
                        let merged = if let Some(prefab) = declared {
                            crate::scene_export::merge_overrides(
                                &prefab.overrides,
                                update.overrides,
                            )
                        } else {
                            update.overrides
                        };
                        let merged_added = if let Some(prefab) = declared {
                            crate::scene_export::merge_added_components(
                                &prefab.added_components,
                                update.added_components,
                            )
                        } else {
                            update.added_components
                        };
                        let merged_removed = if let Some(prefab) = declared {
                            crate::scene_export::merge_removed_components(
                                &prefab.removed_components,
                                update.removed_components,
                            )
                        } else {
                            update.removed_components
                        };
                        (update.components, merged, merged_added, merged_removed)
                    }
                    // Missing prefab: keep the base and the source row's declared
                    // overrides (matching GUID) instead of emptying them.
                    None => (
                        base_components,
                        declared_overrides.to_vec(),
                        declared
                            .map(|prefab| prefab.added_components.clone())
                            .unwrap_or_default(),
                        declared
                            .map(|prefab| prefab.removed_components.clone())
                            .unwrap_or_default(),
                    ),
                };
            let prefab_extra = source_row
                .and_then(|row| row.prefab.as_ref())
                .map(|prefab| prefab.extra.clone())
                .unwrap_or_default();
            SceneNode {
                id,
                parent,
                order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components,
                cells: crate::scene_export::live_cells_value(&entity_ref),
                prefab: Some(PrefabRef {
                    guid,
                    overrides,
                    added_components,
                    removed_components,
                    added_nodes: Vec::new(),
                    extra: prefab_extra,
                }),
                extra: row_extra,
            }
        } else {
            SceneNode {
                id,
                parent,
                order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components: crate::scene_export::canonical_components(world, registry, &entity_ref),
                cells: crate::scene_export::live_cells_value(&entity_ref),
                prefab: None,
                extra: row_extra,
            }
        };
        file.nodes.push(row);
    }
    let report = spawn_scene_rows(
        world,
        scene_asset,
        file,
        root_id,
        last,
        live_parent,
        prefabs,
    )?;
    let new_ids: Vec<u32> = (root_id..=last).collect();
    Ok((report, new_ids))
}

/// Paste the single-root document `file` under `parent` at `index` among its
/// new siblings.
///
/// Nodes take ids `root_id..root_id + n - 1` in depth-first pre-order (root
/// first, siblings ordered by `(order, id)`), the root is inserted at `index`
/// into the target sibling group and both the root and its new siblings are
/// renumbered densely from zero, while non-root orders keep their document
/// values. Prefab instance rows expand through `prefabs` (a missing prefab
/// degrades to a placeholder plus a warning, never flattening the instance);
/// the spawn tail is shared with [`duplicate_node`]. A zero root id, a live
/// scene-row id collision, an overflowing id range, an index past the target's
/// children, a missing/runtime/prefab-internal/locked parent, a document that
/// is not single-root, or a structurally invalid file refuses with the world
/// untouched.
pub fn paste_nodes(
    world: &mut World,
    registry: &ComponentRegistry,
    file: &SceneFile,
    parent: Option<EntityHandle>,
    index: u32,
    root_id: u32,
    prefabs: &PrefabLibrary,
) -> Result<SceneLoadReport, EditError> {
    let _ = registry;
    file.validate()
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
    let rows = document_dfs_order(file)?;
    if root_id == 0 {
        return Err(EditError::Write(format!(
            "paste_nodes needs a non-zero node id, got {root_id}"
        )));
    }
    let count = u32::try_from(rows.len())
        .map_err(|_| EditError::Write("paste document is too large".to_owned()))?;
    if count == 0 {
        return Err(EditError::Write(
            "paste document needs one root node".to_owned(),
        ));
    }
    let last = root_id
        .checked_add(count - 1)
        .ok_or_else(|| EditError::Write("node id range overflows".to_owned()))?;
    let next_local = last
        .checked_add(1)
        .ok_or_else(|| EditError::Write("node id range overflows".to_owned()))?;
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);

    let parent_entity = match parent {
        Some(handle) => {
            let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
            let meta = world.get::<SceneNodeMeta>(entity).ok_or_else(|| {
                EditError::Write("paste_nodes parent must be an authoring scene node".to_owned())
            })?;
            if meta.locked {
                return Err(EditError::Write("paste_nodes parent is locked".to_owned()));
            }
            Some(entity)
        }
        None => None,
    };
    let sibling_count = writable_siblings(world, parent_entity).len();
    let index_usize = usize::try_from(index).map_err(|_| {
        EditError::Write(format!(
            "paste_nodes index {index} is past the target's {sibling_count} children"
        ))
    })?;
    if index_usize > sibling_count {
        return Err(EditError::Write(format!(
            "paste_nodes index {index} is past the target's {sibling_count} children"
        )));
    }
    for id in root_id..=last {
        if resolve_handle_in(world, scene_asset, EntityHandle::Local(id)).is_some() {
            return Err(EditError::NodeIdInUse(id));
        }
    }

    let ids: BTreeMap<u32, u32> = rows
        .iter()
        .enumerate()
        .map(|(offset, node)| (node.id, root_id + offset as u32))
        .collect();
    let mut pasted = SceneFile::new(SceneKind::Scene);
    pasted.next_local_id = next_local;
    for (offset, node) in rows.iter().enumerate() {
        let id = root_id + offset as u32;
        let parent_id = if offset == 0 {
            None
        } else {
            Some(
                node.parent
                    .and_then(|parent| ids.get(&parent).copied())
                    .ok_or_else(|| {
                        EditError::Scene(SceneError::Json(format!(
                            "paste node {} has no parent in the document",
                            node.id
                        )))
                    })?,
            )
        };
        let mut row = (*node).clone();
        row.id = id;
        row.parent = parent_id;
        pasted.nodes.push(row);
    }
    let report = spawn_scene_rows(
        world,
        scene_asset,
        pasted,
        root_id,
        last,
        parent_entity,
        prefabs,
    )?;
    let root_entity = resolve_handle_in(world, scene_asset, EntityHandle::Local(root_id))
        .ok_or_else(|| EditError::Write("paste_nodes produced no root node".to_owned()))?;
    let mut siblings = writable_siblings(world, parent_entity);
    siblings.retain(|sibling| *sibling != root_entity);
    siblings.insert(index_usize, root_entity);
    for (order, sibling) in siblings.into_iter().enumerate() {
        if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(sibling) {
            meta.order = u32::try_from(order).unwrap_or(u32::MAX);
        }
    }
    refresh_node_visibility(world, root_entity);
    bump_structure(world);
    propagate_transforms(world);
    Ok(report)
}

/// Depth-first pre-order of a validated single-root document's nodes; refuses
/// zero or multiple roots.
fn document_dfs_order(file: &SceneFile) -> Result<Vec<&SceneNode>, EditError> {
    let mut children: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
    let mut nodes: BTreeMap<u32, &SceneNode> = BTreeMap::new();
    for node in &file.nodes {
        nodes.insert(node.id, node);
        children.entry(node.parent).or_default().push(node.id);
    }
    for ids in children.values_mut() {
        ids.sort_by_key(|id| (nodes.get(id).map(|node| node.order).unwrap_or(0), *id));
    }
    let roots = children.get(&None).cloned().unwrap_or_default();
    if roots.len() != 1 {
        return Err(EditError::Write(format!(
            "paste document needs exactly one root, got {}",
            roots.len()
        )));
    }
    let mut order = Vec::with_capacity(file.nodes.len());
    let mut stack = vec![roots[0]];
    let mut seen = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = nodes.get(&id).copied() else {
            continue;
        };
        order.push(node);
        if let Some(kids) = children.get(&Some(id)) {
            for child in kids.iter().rev() {
                stack.push(*child);
            }
        }
    }
    if order.len() != file.nodes.len() {
        return Err(EditError::Write(
            "paste document has nodes outside its root".to_owned(),
        ));
    }
    Ok(order)
}

/// Shared spawn tail of [`duplicate_node`] and [`paste_nodes`]: validate and
/// resolve the rows against the scene asset and prefab library, spawn them
/// once, attach the root under `parent` when it is live, refresh visibility
/// and propagate transforms.
fn spawn_scene_rows(
    world: &mut World,
    scene_asset: AssetGuid,
    file: SceneFile,
    root_id: u32,
    last: u32,
    parent: Option<Entity>,
    prefabs: &PrefabLibrary,
) -> Result<SceneLoadReport, EditError> {
    file.validate()
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
    let resolved = file
        .resolve(scene_asset, prefabs)
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;

    let mut serials = world
        .get_resource_mut::<OrderSerialAllocator>()
        .map(|mut allocator| std::mem::take(&mut *allocator))
        .unwrap_or_default();
    let spawned =
        scene_runtime::spawn_resolved_scene_with_parent(world, &resolved, &mut serials, parent);
    world.insert_resource(serials);
    observe_local_id(world, last.saturating_add(1));

    if let Some(parent) = parent {
        if world.get_entity(parent).is_ok() {
            if let Some(root) = resolve_handle_in(world, scene_asset, EntityHandle::Local(root_id))
            {
                world.entity_mut(root).insert(ChildOf(parent));
                refresh_node_visibility(world, root);
            }
        }
    }
    // The rows spawned as roots, so their globals still hold local values
    // until the new parent chain is propagated.
    propagate_transforms(world);
    Ok(SceneLoadReport {
        nodes: spawned.by_local_id.len(),
        warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
    })
}

/// Next sibling order under `parent` (or among roots when `parent` is `None`).
fn next_child_order(world: &World, parent: Option<Entity>) -> u32 {
    writable_siblings(world, parent)
        .into_iter()
        .filter_map(|sibling| world.get::<SceneNodeMeta>(sibling).map(|meta| meta.order))
        .max()
        .map_or(0, |order| order.saturating_add(1))
}
