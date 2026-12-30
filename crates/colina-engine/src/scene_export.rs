//! Scene export: the live world plus the document it was loaded from.
//!
//! The source document is the base. Node rows, component shapes and unknown
//! data stay verbatim; only writable leaves whose live value differs from the
//! load-time value are rewritten. A world loaded from a file therefore
//! round-trips byte for byte until something is edited, and an older tool never
//! loses data it does not understand.
//!
//! Every failure is a [`SceneError`]: document or world content never panics,
//! and the result is validated before it is returned, so a bad file is refused
//! instead of written. A source row without a live entity is kept as it was;
//! deleting rows is not an export operation.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::*;
use bevy_ecs::world::EntityRef;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::component::{ComponentRegistry, FieldValue};
use crate::components::{
    parse_collision_cells, parse_terrain_cells, parse_tile_cells, CollisionCells, CollisionLayer,
    DenseCells, LayerKind, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, UserFields,
    UserValue,
};
use crate::edit::EditError;
use crate::identity::{AssetGuid, EntityHandle, OrderSerial, OrderSerialAllocator};
use crate::pick::{handle_of, resolve_handle, resolve_handle_in};
use crate::scene::{
    AddedComponent, PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, RemovedComponent,
    ResolvedNode, ResolvedScene, SceneError, SceneFile, SceneKind, SceneNode,
};
use crate::scene_runtime::{
    self, is_prefab_internal, LoadedState, PrefabRemovedComponents, SceneAsset, SceneNodeMeta,
    USER_FIELDS_ID,
};
use crate::transform::propagate_transforms;
use crate::user::UserFieldEntries;
use crate::world::{EngineWorld, LocalIdAllocator};

/// Writable leaf values keyed by leaf path.
type Leaves = BTreeMap<&'static str, FieldValue>;

/// Export the live world as an authoring file based on `source`.
///
/// `asset` is the file `source` was declared by: a `local:` row resolves only
/// against nodes of that file, so an id shared with a prefab-internal node
/// cannot pick the wrong entity. With no source the file starts empty (a
/// `scene` with no nodes); live nodes that carry [`SceneNodeMeta`] are still
/// exported, runtime-only entities are not. The returned file always passes
/// [`SceneFile::validate`].
pub fn export_scene_file(
    world: &World,
    registry: &ComponentRegistry,
    source: Option<&SceneFile>,
    asset: AssetGuid,
) -> Result<SceneFile, SceneError> {
    export_scene_file_with_deleted(world, registry, source, asset, &BTreeSet::new())
}

/// [`export_scene_file`] for a world that deleted authoring nodes: rows whose
/// id is tombstoned are dropped, so the exported document no longer names them.
pub fn export_scene_file_with_deleted(
    world: &World,
    registry: &ComponentRegistry,
    source: Option<&SceneFile>,
    asset: AssetGuid,
    deleted: &BTreeSet<u32>,
) -> Result<SceneFile, SceneError> {
    export_scene_file_with_report(world, registry, source, asset, deleted)
        .map(|(file, _warnings)| file)
}

/// One new authoring row the export appends: the live entity, its id and its
/// authoring order.
struct NewNodeRow {
    id: u32,
    order: u32,
    entity: Entity,
}

/// The shared export implementation plus the English warnings it produces
/// (a prefab instance whose GUID is not in the world's [`PrefabStore`] keeps
/// its source overrides and reports one warning instead of rewriting them).
fn sibling_export_key(world: &World, entity: Entity) -> (u32, u64, u64) {
    let order = world
        .get::<SceneNodeMeta>(entity)
        .map(|meta| meta.order)
        .unwrap_or(u32::MAX);
    let serial = world
        .get::<OrderSerial>(entity)
        .map(|serial| serial.0)
        .unwrap_or(u64::MAX);
    (order, serial, entity.to_bits())
}

/// Scene-declared live nodes hung below prefab-internal nodes of the instance
/// rooted at `root`, in deterministic depth-first order.
fn collect_added_node_entities(
    world: &World,
    root: Entity,
    guid: AssetGuid,
    asset: AssetGuid,
) -> Vec<Entity> {
    let mut out = Vec::new();
    let mut stack: Vec<(Entity, bool)> = Vec::new();
    let mut children: Vec<Entity> = world
        .get::<Children>(root)
        .map(|children| children.to_vec())
        .unwrap_or_default();
    children.sort_by_key(|entity| sibling_export_key(world, *entity));
    for child in children.into_iter().rev() {
        stack.push((child, false));
    }
    while let Some((entity, under_internal)) = stack.pop() {
        let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
            continue;
        };
        let scene_nested_instance = meta.source_asset == asset && meta.instance_of.is_some();
        let child_under = if meta.source_asset == asset {
            if under_internal {
                out.push(entity);
            }
            under_internal
        } else if meta.source_asset == guid {
            true
        } else {
            // A prefab-declared nested instance's internal nodes are not a
            // separate scene instance row; scene children hung under them stay
            // in this instance's added-node scope.
            true
        };
        let mut kids: Vec<Entity> = world
            .get::<Children>(entity)
            .map(|children| children.to_vec())
            .unwrap_or_default();
        kids.sort_by_key(|kid| sibling_export_key(world, *kid));
        for kid in kids.into_iter().rev() {
            if scene_nested_instance
                && world
                    .get::<SceneNodeMeta>(kid)
                    .is_none_or(|kid_meta| kid_meta.source_asset != asset)
            {
                // The nested instance's own prefab-internal children belong to
                // that nested instance and export through its addedNodes list.
                continue;
            }
            stack.push((kid, child_under));
        }
    }
    out
}

/// Export the scene-declared nodes hung below prefab-internal nodes of one
/// instance as its `addedNodes` rows: ids colliding with prefab-local ids are
/// renumbered from the scene allocator (warning, live world untouched),
/// parents point at another added node id, a prefab-local id or the prefab
/// root id.
#[allow(clippy::too_many_arguments)]
fn exported_added_nodes(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    existing: &PrefabRef,
    source_file: Option<&SceneFile>,
    asset: AssetGuid,
    reserved: &BTreeSet<u32>,
    warnings: &mut Vec<String>,
    next_local_id: &mut u32,
) -> Vec<SceneNode> {
    let Some(prefab_file) = library.get(guid) else {
        return Vec::new();
    };
    let Some(prefab_root_id) = prefab_root_id(prefab_file) else {
        return Vec::new();
    };
    let prefab_ids: BTreeSet<u32> = prefab_file.nodes.iter().map(|node| node.id).collect();
    let entities = collect_added_node_entities(world, root, guid, asset);
    if entities.is_empty() {
        return Vec::new();
    }
    let all_raw: BTreeSet<u32> = entities
        .iter()
        .filter_map(|entity| {
            world
                .get::<SceneNodeMeta>(*entity)
                .map(|meta| meta.source_id)
        })
        .collect();
    let mut exported_ids: BTreeMap<u32, u32> = BTreeMap::new();
    let mut used: BTreeSet<u32> = prefab_ids.clone();
    used.extend(reserved.iter().copied());
    for &entity in &entities {
        let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
            continue;
        };
        let raw = meta.source_id;
        if exported_ids.contains_key(&raw) {
            continue;
        }
        if used.contains(&raw) {
            let mut new_id = *next_local_id;
            while new_id == 0
                || prefab_ids.contains(&new_id)
                || reserved.contains(&new_id)
                || all_raw.contains(&new_id)
                || used.contains(&new_id)
            {
                new_id = new_id.saturating_add(1);
                if new_id == 0 {
                    break;
                }
            }
            *next_local_id = new_id.saturating_add(1);
            warnings.push(format!(
                "node {}: added node id {} collides with a prefab node id; exported as {}",
                raw, raw, new_id
            ));
            exported_ids.insert(raw, new_id);
            used.insert(new_id);
        } else {
            exported_ids.insert(raw, raw);
            used.insert(raw);
        }
    }

    let mut computed = Vec::new();
    for &entity in &entities {
        let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
            continue;
        };
        let raw = meta.source_id;
        let Some(&id) = exported_ids.get(&raw) else {
            continue;
        };
        let Ok(entity_ref) = world.get_entity(entity) else {
            continue;
        };
        let parent = entity_ref
            .get::<ChildOf>()
            .map(ChildOf::parent)
            .and_then(|parent| {
                if parent == root {
                    return Some(prefab_root_id);
                }
                let parent_meta = world.get::<SceneNodeMeta>(parent)?;
                if parent_meta.source_asset == asset {
                    exported_ids.get(&parent_meta.source_id).copied()
                } else {
                    Some(parent_meta.source_id)
                }
            })
            .unwrap_or(prefab_root_id);
        let seed = existing
            .added_nodes
            .iter()
            .find(|row| row.id == raw)
            .or_else(|| source_file.and_then(|file| file.node(raw)));
        let row_extra = seed.map(|row| row.extra.clone()).unwrap_or_default();
        let row = if let Some(inner_guid) = meta.instance_of {
            let base_components = seed.map(|row| row.components.clone()).unwrap_or_default();
            let declared = seed
                .and_then(|row| row.prefab.as_ref())
                .filter(|prefab| prefab.guid == inner_guid);
            let declared_overrides = declared
                .map(|prefab| prefab.overrides.as_slice())
                .unwrap_or(&[]);
            let (components, overrides, added_components, removed_components) =
                match instance_row_update(
                    world,
                    registry,
                    library,
                    entity,
                    inner_guid,
                    &base_components,
                    declared_overrides,
                ) {
                    Some(update) => {
                        let merged = if let Some(prefab) = declared {
                            merge_overrides(&prefab.overrides, update.overrides)
                        } else {
                            update.overrides
                        };
                        let merged_added = if let Some(prefab) = declared {
                            merge_added_components(
                                &prefab.added_components,
                                update.added_components,
                            )
                        } else {
                            update.added_components
                        };
                        let merged_removed = if let Some(prefab) = declared {
                            merge_removed_components(
                                &prefab.removed_components,
                                update.removed_components,
                            )
                        } else {
                            update.removed_components
                        };
                        (update.components, merged, merged_added, merged_removed)
                    }
                    None => {
                        warnings.push(format!(
                        "node {}: prefab {} is not loaded in the scene library; overrides kept as written",
                        raw, inner_guid
                    ));
                        (
                            base_components,
                            declared_overrides.to_vec(),
                            declared
                                .map(|prefab| prefab.added_components.clone())
                                .unwrap_or_default(),
                            declared
                                .map(|prefab| prefab.removed_components.clone())
                                .unwrap_or_default(),
                        )
                    }
                };
            let prefab_extra = declared
                .map(|prefab| prefab.extra.clone())
                .unwrap_or_default();
            let nested_added_nodes = instance_added_nodes(
                world,
                registry,
                library,
                entity,
                inner_guid,
                declared,
                source_file,
                asset,
                reserved,
                warnings,
                next_local_id,
            );
            SceneNode {
                id,
                parent: Some(parent),
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components,
                cells: live_cells_value(&entity_ref),
                prefab: Some(PrefabRef {
                    guid: inner_guid,
                    overrides,
                    added_components,
                    removed_components,
                    added_nodes: nested_added_nodes,
                    extra: prefab_extra,
                }),
                extra: row_extra,
            }
        } else if let Some(seed) = seed {
            let mut row = seed.clone();
            row.id = id;
            row.parent = Some(parent);
            row.order = meta.order;
            row.name.clone_from(&meta.name);
            row.visible = meta.visible;
            row.locked = meta.locked;
            let loaded = scene_runtime::load_node_state(&row.components, raw);
            export_components(world, registry, &entity_ref, &loaded, &mut row.components);
            export_user_fields(&entity_ref, &loaded, &mut row.components);
            export_cells(world, entity, &entity_ref, &mut row);
            row.prefab = None;
            row
        } else {
            SceneNode {
                id,
                parent: Some(parent),
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components: canonical_components(world, registry, &entity_ref),
                cells: live_cells_value(&entity_ref),
                prefab: None,
                extra: Map::new(),
            }
        };
        computed.push(row);
    }
    computed.sort_by_key(|row| row.id);
    computed
}

/// Recompute one instance row's `addedNodes` from the live world, merging with
/// its declared list so untouched rows keep their order and extras.
#[allow(clippy::too_many_arguments)]
fn instance_added_nodes(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    declared: Option<&PrefabRef>,
    source_file: Option<&SceneFile>,
    asset: AssetGuid,
    reserved: &BTreeSet<u32>,
    warnings: &mut Vec<String>,
    next_local_id: &mut u32,
) -> Vec<SceneNode> {
    let empty = PrefabRef {
        guid,
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    };
    if library.get(guid).is_none() {
        return declared
            .map(|prefab| prefab.added_nodes.clone())
            .unwrap_or_default();
    }
    let existing = declared.unwrap_or(&empty);
    let computed = exported_added_nodes(
        world,
        registry,
        library,
        root,
        guid,
        existing,
        source_file,
        asset,
        reserved,
        warnings,
        next_local_id,
    );
    match declared {
        Some(prefab) => merge_added_nodes(&prefab.added_nodes, computed),
        None => computed,
    }
}

/// All live scene-instance roots and the scene-declared nodes each owns below
/// its prefab-internal nodes.
fn all_instance_added_entities(
    world: &World,
    asset: AssetGuid,
) -> (BTreeMap<Entity, AssetGuid>, BTreeSet<Entity>) {
    let mut roots: BTreeMap<Entity, AssetGuid> = BTreeMap::new();
    if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(world) {
        for (entity, meta) in query.iter_manual(world) {
            if meta.source_asset == asset {
                if let Some(guid) = meta.instance_of {
                    roots.insert(entity, guid);
                }
            }
        }
    }
    let mut added = BTreeSet::new();
    for (&root, &guid) in &roots {
        for entity in collect_added_node_entities(world, root, guid, asset) {
            added.insert(entity);
        }
    }
    (roots, added)
}

/// The shared export implementation plus the English warnings it produces
/// (a prefab instance whose GUID is not in the world's [`PrefabStore`] keeps
/// its source overrides and reports one warning instead of rewriting them).
pub(crate) fn export_scene_file_with_report(
    world: &World,
    registry: &ComponentRegistry,
    source: Option<&SceneFile>,
    asset: AssetGuid,
    deleted: &BTreeSet<u32>,
) -> Result<(SceneFile, Vec<String>), SceneError> {
    let mut file = source
        .cloned()
        .unwrap_or_else(|| SceneFile::new(SceneKind::Scene));
    if !deleted.is_empty() {
        file.nodes.retain(|node| !deleted.contains(&node.id));
    }
    let source_ids: BTreeSet<u32> = file.nodes.iter().map(|node| node.id).collect();
    let (_instance_roots, added_entities) = all_instance_added_entities(world, asset);
    let new_nodes: Vec<NewNodeRow> = collect_new_nodes(world, asset, &source_ids)
        .into_iter()
        .filter(|row| !deleted.contains(&row.id) && !added_entities.contains(&row.entity))
        .collect();
    let new_ids: BTreeSet<u32> = new_nodes.iter().map(|row| row.id).collect();
    let exported_ids: BTreeSet<u32> = source_ids.iter().chain(new_ids.iter()).copied().collect();
    let mut warnings = Vec::new();
    let mut moved_source_ids: BTreeSet<u32> = BTreeSet::new();
    let allocator_next = world
        .get_resource::<LocalIdAllocator>()
        .copied()
        .unwrap_or_default()
        .next;
    let mut next_local_id = file
        .next_local_id
        .max(allocator_next)
        .max(
            source_ids
                .iter()
                .next_back()
                .map_or(0, |id| id.saturating_add(1)),
        )
        .max(
            new_ids
                .iter()
                .next_back()
                .map_or(0, |id| id.saturating_add(1)),
        );
    if let Some(query) = QueryState::<&SceneNodeMeta>::try_new(world) {
        for meta in query.iter_manual(world) {
            if meta.source_asset == asset {
                next_local_id = next_local_id.max(meta.source_id.saturating_add(1));
            }
        }
    }

    for node in &mut file.nodes {
        if node.prefab.is_some() {
            let Some(entity) = resolve_handle_in(world, asset, EntityHandle::Local(node.id)) else {
                continue;
            };
            let Ok(entity_ref) = world.get_entity(entity) else {
                continue;
            };
            if added_entities.contains(&entity) {
                moved_source_ids.insert(node.id);
                continue;
            }
            let Some(meta) = entity_ref.get::<SceneNodeMeta>() else {
                warnings.push(format!(
                    "node {}: prefab instance root carries no scene node metadata; overrides kept as written",
                    node.id
                ));
                continue;
            };
            node.name.clone_from(&meta.name);
            node.visible = meta.visible;
            node.locked = meta.locked;
            node.order = meta.order;
            node.parent =
                exported_parent(world, entity, &entity_ref, asset, &exported_ids, node.id);
            let prefab_guid = node
                .prefab
                .as_ref()
                .map(|prefab| prefab.guid)
                .unwrap_or_else(AssetGuid::nil);
            let update = world.get_resource::<PrefabStore>().and_then(|store| {
                let declared = node
                    .prefab
                    .as_ref()
                    .map(|prefab| prefab.overrides.as_slice())
                    .unwrap_or(&[]);
                let update = instance_row_update(
                    world,
                    registry,
                    &store.library,
                    entity,
                    prefab_guid,
                    &node.components,
                    declared,
                );
                update.map(|update| (update, std::sync::Arc::clone(&store.library)))
            });
            match update {
                Some((update, library)) => {
                    let existing_prefab = node.prefab.clone();
                    let mut computed_added_nodes = Vec::new();
                    if let Some(existing) = existing_prefab.as_ref() {
                        computed_added_nodes = exported_added_nodes(
                            world,
                            registry,
                            &library,
                            entity,
                            prefab_guid,
                            existing,
                            source,
                            asset,
                            &BTreeSet::new(),
                            &mut warnings,
                            &mut next_local_id,
                        );
                    }
                    node.components = update.components;
                    if let Some(prefab_ref) = node.prefab.as_mut() {
                        prefab_ref.overrides =
                            merge_overrides(&prefab_ref.overrides, update.overrides);
                        prefab_ref.added_components = merge_added_components(
                            &prefab_ref.added_components,
                            update.added_components,
                        );
                        prefab_ref.removed_components = merge_removed_components(
                            &prefab_ref.removed_components,
                            update.removed_components,
                        );
                        prefab_ref.added_nodes =
                            merge_added_nodes(&prefab_ref.added_nodes, computed_added_nodes);
                    }
                }
                None => {
                    warnings.push(format!(
                        "node {}: prefab {} is not loaded in the scene library; overrides kept as written",
                        node.id, prefab_guid
                    ));
                }
            }
            export_cells(world, entity, &entity_ref, node);
            continue;
        }
        // A node whose entity is gone (despawned or never spawned) keeps its
        // whole row: the exporter only rewrites live values.
        let Some(entity) = resolve_handle_in(world, asset, EntityHandle::Local(node.id)) else {
            continue;
        };
        let Ok(entity_ref) = world.get_entity(entity) else {
            continue;
        };
        if let Some(meta) = entity_ref.get::<SceneNodeMeta>() {
            if added_entities.contains(&entity) {
                moved_source_ids.insert(node.id);
                continue;
            }
            // Name, the two authoring flags, parent and sibling order have a
            // live write plane, so the row follows them the same way component
            // leaves do.
            node.name.clone_from(&meta.name);
            node.visible = meta.visible;
            node.locked = meta.locked;
            node.order = meta.order;
            node.parent =
                exported_parent(world, entity, &entity_ref, asset, &exported_ids, node.id);
        }
        let loaded = scene_runtime::load_node_state(&node.components, node.id);
        export_components(world, registry, &entity_ref, &loaded, &mut node.components);
        export_user_fields(&entity_ref, &loaded, &mut node.components);
        export_cells(world, entity, &entity_ref, node);
    }
    if !moved_source_ids.is_empty() {
        file.nodes
            .retain(|node| !moved_source_ids.contains(&node.id));
    }

    for row in new_nodes {
        let Ok(entity_ref) = world.get_entity(row.entity) else {
            continue;
        };
        let Some(meta) = entity_ref.get::<SceneNodeMeta>() else {
            continue;
        };
        let parent = exported_parent(world, row.entity, &entity_ref, asset, &exported_ids, row.id);
        if let Some(guid) = meta.instance_of {
            let update = world.get_resource::<PrefabStore>().and_then(|store| {
                instance_row_update(
                    world,
                    registry,
                    &store.library,
                    row.entity,
                    guid,
                    &Map::new(),
                    &[],
                )
                .map(|update| (update, std::sync::Arc::clone(&store.library)))
            });
            let (components, overrides, added_components, removed_components, added_nodes, warning) =
                match update {
                    Some((update, library)) => {
                        let existing = PrefabRef {
                            guid,
                            overrides: Vec::new(),
                            added_components: Vec::new(),
                            removed_components: Vec::new(),
                            added_nodes: Vec::new(),
                            extra: Map::new(),
                        };
                        let computed = exported_added_nodes(
                            world,
                            registry,
                            &library,
                            row.entity,
                            guid,
                            &existing,
                            source,
                            asset,
                            &BTreeSet::new(),
                            &mut warnings,
                            &mut next_local_id,
                        );
                        (
                            update.components,
                            update.overrides,
                            update.added_components,
                            update.removed_components,
                            computed,
                            None,
                        )
                    }
                    None => (
                        Map::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Some(format!(
                            "node {}: prefab {} is not loaded in the scene library; overrides left empty",
                            row.id, guid
                        )),
                    ),
                };
            if let Some(warning) = warning {
                warnings.push(warning);
            }
            file.nodes.push(SceneNode {
                id: row.id,
                parent,
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components,
                cells: live_cells_value(&entity_ref),
                prefab: Some(PrefabRef {
                    guid,
                    overrides,
                    added_components,
                    removed_components,
                    added_nodes,
                    extra: Map::new(),
                }),
                extra: Map::new(),
            });
        } else {
            file.nodes.push(SceneNode {
                id: row.id,
                parent,
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components: canonical_components(world, registry, &entity_ref),
                cells: live_cells_value(&entity_ref),
                prefab: None,
                extra: Map::new(),
            });
        }
    }

    let max_id = file.nodes.iter().map(|node| node.id).max().unwrap_or(0);
    file.next_local_id = next_local_id
        .max(file.next_local_id)
        .max(allocator_next)
        .max(max_id.saturating_add(1));

    // Never hand out a file the loader itself would reject.
    if let Err(errors) = file.validate() {
        if let Some(first) = errors.into_iter().next() {
            return Err(first);
        }
    }
    Ok((file, warnings))
}

/// Export one live authoring node subtree as a single-root [`SceneFile`].
///
/// Only rows the current scene declares (`meta.source_asset` equals the live
/// scene asset) enter the document: prefab-internal nodes are never exported.
/// Rows are numbered `1..n` in depth-first pre-order (siblings ordered by
/// `(order, creation serial, entity)`), with live `order` / `name` / `visible`
/// / `locked` values and `next_local_id = n + 1`. A plain row carries its
/// canonical components and the source row's `extra`; a prefab instance root
/// (`meta.instance_of == Some(guid)`) stays an instance row: `components` is
/// the scene source row's base components for the same GUID, `overrides` come
/// from [`compute_instance_overrides`] and `extra` comes from the source row
/// and its prefab reference. A dead handle, a runtime entity or a
/// prefab-internal node is refused with an English [`EditError`]; the world is
/// never changed.
pub fn export_subtree(
    world: &World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    source: Option<&SceneFile>,
) -> Result<SceneFile, EditError> {
    let asset = world_scene_asset(world);
    let root = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let Some(root_meta) = world.get::<SceneNodeMeta>(root) else {
        return Err(EditError::Write(
            "export_subtree needs an authoring scene node".to_owned(),
        ));
    };
    if root_meta.source_asset != asset || is_prefab_internal(world, root) {
        return Err(EditError::Write(
            "prefab node structure is read-only; open the prefab asset".to_owned(),
        ));
    }

    // Depth-first pre-order over scene-declared rows; siblings sort by
    // (authoring order, creation serial, entity bits) like the node table.
    let mut rows: Vec<Entity> = Vec::new();
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        rows.push(entity);
        let mut children: Vec<(u32, u64, u64, Entity)> = Vec::new();
        if let Some(children_ref) = world.get::<Children>(entity) {
            for child in children_ref.iter() {
                let Some(meta) = world.get::<SceneNodeMeta>(child) else {
                    continue;
                };
                if meta.source_asset != asset {
                    continue;
                }
                let serial = world
                    .get::<OrderSerial>(child)
                    .map(|serial| serial.0)
                    .unwrap_or(u64::MAX);
                children.push((meta.order, serial, child.to_bits(), child));
            }
        }
        children.sort_unstable();
        for (_, _, _, child) in children.into_iter().rev() {
            stack.push(child);
        }
    }
    let count = rows.len();
    let row_count = u32::try_from(count)
        .ok()
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| EditError::Write("export_subtree is too large".to_owned()))?;
    let mut next_local_id = row_count;
    let reserved: BTreeSet<u32> = (1..=u32::try_from(count).unwrap_or(u32::MAX)).collect();
    let ids: BTreeMap<Entity, u32> = rows
        .iter()
        .enumerate()
        .map(|(index, &entity)| (entity, index as u32 + 1))
        .collect();

    let empty_library = PrefabLibrary::new();
    let store = world.get_resource::<PrefabStore>();
    let library = store
        .map(|store| store.library.as_ref())
        .unwrap_or(&empty_library);
    let mut file = SceneFile::new(SceneKind::Scene);
    file.next_local_id = row_count;
    let mut export_warnings: Vec<String> = Vec::new();
    for (index, &entity) in rows.iter().enumerate() {
        let Ok(entity_ref) = world.get_entity(entity) else {
            continue;
        };
        let Some(meta) = entity_ref.get::<SceneNodeMeta>() else {
            continue;
        };
        let id = index as u32 + 1;
        let parent = entity_ref
            .get::<ChildOf>()
            .map(ChildOf::parent)
            .filter(|parent| *parent != entity)
            .and_then(|parent| ids.get(&parent).copied());
        let source_row = source.and_then(|file| file.node(meta.source_id));
        let row_extra = source_row.map(|row| row.extra.clone()).unwrap_or_default();
        let row = if let Some(guid) = meta.instance_of {
            let base_components = source_row_components(source, meta.source_id, guid);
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
                match instance_row_update(
                    world,
                    registry,
                    library,
                    entity,
                    guid,
                    &base_components,
                    declared_overrides,
                ) {
                    Some(update) => {
                        let merged = if let Some(prefab) = declared {
                            merge_overrides(&prefab.overrides, update.overrides)
                        } else {
                            update.overrides
                        };
                        let merged_added = if let Some(prefab) = declared {
                            merge_added_components(
                                &prefab.added_components,
                                update.added_components,
                            )
                        } else {
                            update.added_components
                        };
                        let merged_removed = if let Some(prefab) = declared {
                            merge_removed_components(
                                &prefab.removed_components,
                                update.removed_components,
                            )
                        } else {
                            update.removed_components
                        };
                        (update.components, merged, merged_added, merged_removed)
                    }
                    // Prefab missing from the library: keep the source row's
                    // declared overrides (when the GUID matches) instead of
                    // emptying them; base components stay as written.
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
            let prefab_extra = declared
                .map(|prefab| prefab.extra.clone())
                .unwrap_or_default();
            let added_nodes = instance_added_nodes(
                world,
                registry,
                library,
                entity,
                guid,
                declared,
                source,
                asset,
                &reserved,
                &mut export_warnings,
                &mut next_local_id,
            );
            SceneNode {
                id,
                parent,
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components,
                cells: live_cells_value(&entity_ref),
                prefab: Some(PrefabRef {
                    guid,
                    overrides,
                    added_components,
                    removed_components,
                    added_nodes,
                    extra: prefab_extra,
                }),
                extra: row_extra,
            }
        } else {
            SceneNode {
                id,
                parent,
                order: meta.order,
                name: meta.name.clone(),
                visible: meta.visible,
                locked: meta.locked,
                components: canonical_components(world, registry, &entity_ref),
                cells: live_cells_value(&entity_ref),
                prefab: None,
                extra: row_extra,
            }
        };
        file.nodes.push(row);
    }
    file.next_local_id = file.next_local_id.max(next_local_id);
    file.validate()
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;
    Ok(file)
}

/// First reported export/expansion error, mirroring the loader's single-error report.
fn first_scene_error(errors: Vec<SceneError>) -> SceneError {
    errors.into_iter().next().unwrap_or_else(|| {
        SceneError::Json("scene export failed without a reported error".to_owned())
    })
}

/// Source id of `entity`'s live parent when that parent is an exported row of
/// `asset`; anything else (a runtime entity, a prefab-internal node, a
/// self-link or a parent that will not be in the document) degrades to a root.
fn exported_parent(
    world: &World,
    entity: Entity,
    entity_ref: &EntityRef,
    asset: AssetGuid,
    exported_ids: &BTreeSet<u32>,
    self_id: u32,
) -> Option<u32> {
    let parent = entity_ref.get::<ChildOf>()?.parent();
    if parent == entity {
        return None;
    }
    let meta = world.get::<SceneNodeMeta>(parent)?;
    if meta.source_asset != asset
        || meta.source_id == self_id
        || !exported_ids.contains(&meta.source_id)
    {
        return None;
    }
    Some(meta.source_id)
}

/// New rows `asset` declares that the source does not, paired with their live
/// entity and authoring order for the append sort. Runtime-only entities (no
/// [`SceneNodeMeta`]) are not authoring nodes, and a prefab-internal node
/// carries the prefab file's guid, so neither ever appears.
fn collect_new_nodes(
    world: &World,
    asset: AssetGuid,
    source_ids: &BTreeSet<u32>,
) -> Vec<NewNodeRow> {
    let mut ids: BTreeMap<u32, Option<Entity>> = BTreeMap::new();
    if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(world) {
        for (entity, meta) in query.iter_manual(world) {
            if meta.source_asset == asset && !source_ids.contains(&meta.source_id) {
                ids.entry(meta.source_id)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(entity));
            }
        }
    }

    let mut nodes: Vec<NewNodeRow> = ids
        .into_iter()
        .filter_map(|(id, entity)| {
            // Two live entities claiming one source id are ambiguous: an
            // arbitrary pick would export the wrong node, so the id is skipped.
            let entity = entity?;
            let order = world
                .get::<SceneNodeMeta>(entity)
                .map(|meta| meta.order)
                .unwrap_or(0);
            Some(NewNodeRow { id, order, entity })
        })
        .collect();
    nodes.sort_unstable_by_key(|row| (row.order, row.id));
    nodes
}

/// One live override leaf plus the prefab default it differs from.
#[derive(Clone, Debug, PartialEq)]
pub struct OverrideLeaf {
    /// The live property override the export writes.
    pub live: PropertyOverride,
    /// The prefab baseline leaf as JSON; a revert writes this value back.
    pub base: Value,
}

/// Difference between one prefab instance's live leaves and the prefab's
/// defaults for the instance's own node set, each paired with its baseline.
///
/// The baseline is the prefab expanded through its single-root wrapper with
/// `base_row_components` overlaid on the root. Only nodes the prefab declares
/// (`source_asset == guid`), reachable without crossing a nested instance root,
/// are candidates; root leaves whose component key appears in
/// `base_row_components` are skipped because the source row locks them. A GUID
/// missing from `library` answers an empty difference.
pub fn instance_override_leaves(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
) -> Vec<OverrideLeaf> {
    instance_override_entries(world, registry, library, root, guid, base_row_components)
        .into_iter()
        .map(|(_, leaf)| leaf)
        .collect()
}

/// [`instance_override_leaves`] paired with the live entity each leaf belongs
/// to; the single difference implementation behind the export, the badges,
/// revert and apply.
fn instance_override_entries(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
) -> Vec<(Entity, OverrideLeaf)> {
    let Some(root_meta) = world.get::<SceneNodeMeta>(root) else {
        return Vec::new();
    };
    let Some((prefab_root_id, baseline)) = resolve_prefab_baseline(
        library,
        guid,
        root_meta.source_id,
        &root_meta.name,
        base_row_components,
    ) else {
        return Vec::new();
    };

    let mut live: BTreeMap<u32, Entity> = BTreeMap::new();
    live.insert(prefab_root_id, root);
    collect_instance_candidates(world, root, guid, &mut live);

    let mut entries: Vec<(Entity, OverrideLeaf)> = Vec::new();
    let empty_user_fields = UserFieldEntries::new();
    for (&node_key, base_node) in &baseline {
        let Some(&entity) = live.get(&node_key) else {
            continue;
        };
        let Ok(entity_ref) = world.get_entity(entity) else {
            continue;
        };
        let is_root = node_key == prefab_root_id;
        let loaded = scene_runtime::load_node_state(&base_node.components, base_node.source_id);
        for spec in scene_runtime::component_specs() {
            if is_root && base_row_components.contains_key(spec.id) {
                continue;
            }
            let Some(LoadedState::Parsed(leaves)) = loaded.state(spec.id) else {
                continue;
            };
            let Some(descriptor) = registry.get(spec.id) else {
                continue;
            };
            let Some(raw) = (descriptor.read)(world, &entity_ref) else {
                continue;
            };
            let live_leaves = writable_leaves(registry, spec.id, raw);
            for (path, base_value) in leaves {
                if registry.leaf_kind(spec.id, path).is_err() {
                    continue;
                }
                let Some(live_value) = live_leaves.get(path) else {
                    continue;
                };
                if leaf_values_equal(live_value, base_value) {
                    continue;
                }
                entries.push((
                    entity,
                    OverrideLeaf {
                        live: PropertyOverride {
                            node: node_key,
                            component: spec.id.to_owned(),
                            field: (*path).to_owned(),
                            value: scene_runtime::json_value(live_value),
                            extra: Map::new(),
                        },
                        base: scene_runtime::json_value(base_value),
                    },
                ));
            }
        }
        if is_root && base_row_components.contains_key(USER_FIELDS_ID) {
            continue;
        }
        let Some(base_fields) = loaded.user_fields() else {
            continue;
        };
        let live_fields = entity_ref
            .get::<UserFields>()
            .map(|fields| &fields.entries)
            .unwrap_or(&empty_user_fields);
        for (schema, fields) in base_fields {
            let schema_key: &str = schema.as_ref();
            if schema_key.contains('.') {
                continue;
            }
            for (field, base_value) in fields {
                let field_key: &str = field.as_ref();
                if field_key.contains('.') {
                    continue;
                }
                let Some(live_value) = live_fields
                    .get(schema_key)
                    .and_then(|entry| entry.get(field_key))
                else {
                    continue;
                };
                if user_values_equal(live_value, base_value) {
                    continue;
                }
                entries.push((
                    entity,
                    OverrideLeaf {
                        live: PropertyOverride {
                            node: node_key,
                            component: USER_FIELDS_ID.to_owned(),
                            field: format!("{schema}.{field}"),
                            value: user_value_json(live_value),
                            extra: Map::new(),
                        },
                        base: user_value_json(base_value),
                    },
                ));
            }
        }
    }
    entries.sort_by(|a, b| {
        (
            a.1.live.node,
            a.1.live.component.as_str(),
            a.1.live.field.as_str(),
        )
            .cmp(&(
                b.1.live.node,
                b.1.live.component.as_str(),
                b.1.live.field.as_str(),
            ))
    });
    entries
}

/// Difference between one prefab instance's live leaves and the prefab's
/// defaults for the instance's own node set.
///
/// The live half of [`instance_override_leaves`]; the candidate, locking and
/// ordering rules live there.
pub fn compute_instance_overrides(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
) -> Vec<PropertyOverride> {
    instance_override_leaves(world, registry, library, root, guid, base_row_components)
        .into_iter()
        .map(|leaf| leaf.live)
        .collect()
}

/// Resolve one prefab instance's baseline: the prefab root node id and every
/// node declared by `guid` in the expanded wrapper, keyed by prefab-local id.
/// The wrapper root carries `base_row_components` overlaid on the prefab root.
fn resolve_prefab_baseline(
    library: &PrefabLibrary,
    guid: AssetGuid,
    root_source_id: u32,
    root_name: &str,
    base_row_components: &Map<String, Value>,
) -> Option<(u32, BTreeMap<u32, ResolvedNode>)> {
    resolve_prefab_baseline_with_overrides(
        library,
        guid,
        root_source_id,
        root_name,
        base_row_components,
        &[],
    )
}

/// [`resolve_prefab_baseline`] with the wrapper applying `overrides` before
/// the base row components; the export fold compares live leaves against this
/// load-equivalent baseline so untouched declared overrides stay untouched.
fn resolve_prefab_baseline_with_overrides(
    library: &PrefabLibrary,
    guid: AssetGuid,
    root_source_id: u32,
    root_name: &str,
    base_row_components: &Map<String, Value>,
    overrides: &[PropertyOverride],
) -> Option<(u32, BTreeMap<u32, ResolvedNode>)> {
    let prefab_file = library.get(guid)?;
    let prefab_root_id = prefab_file
        .nodes
        .iter()
        .find(|node| node.parent.is_none())
        .map(|node| node.id)?;
    let wrapper_id = root_source_id;
    let mut wrapper = SceneFile::new(SceneKind::Scene);
    wrapper.next_local_id = wrapper_id.saturating_add(1);
    wrapper.nodes.push(SceneNode {
        id: wrapper_id,
        parent: None,
        order: 0,
        name: root_name.to_owned(),
        visible: true,
        locked: false,
        components: base_row_components.clone(),
        cells: None,
        prefab: Some(PrefabRef {
            guid,
            overrides: overrides.to_vec(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    });
    let resolved = wrapper.resolve(AssetGuid::nil(), library).ok()?;
    let root_local_id = *resolved.roots.first()?;
    let mut baseline = BTreeMap::new();
    for node in resolved.nodes {
        if node.local_id == root_local_id {
            baseline.insert(prefab_root_id, node);
        } else if node.source_asset == guid {
            baseline.insert(node.source_id, node);
        }
    }
    Some((prefab_root_id, baseline))
}

/// One prefab instance root row's updated base components and computed
/// override difference.
pub(crate) struct InstanceRowUpdate {
    pub components: Map<String, Value>,
    pub overrides: Vec<PropertyOverride>,
    pub added_components: Vec<AddedComponent>,
    pub removed_components: Vec<RemovedComponent>,
}

/// The prefab baseline component map and prefab node key for one live prefab
/// instance root or internal node; `None` for a plain node or missing prefab.
pub(crate) fn prefab_baseline_node_components(
    world: &World,
    entity: Entity,
) -> Option<Map<String, Value>> {
    let meta = world.get::<SceneNodeMeta>(entity)?;
    let scene_asset = world_scene_asset(world);
    let root = if meta.source_asset == scene_asset {
        meta.instance_of?;
        entity
    } else {
        owning_instance_root(world, entity)?
    };
    let root_meta = world.get::<SceneNodeMeta>(root)?;
    let guid = root_meta.instance_of?;
    let store = world.get_resource::<PrefabStore>()?;
    let base = Map::new();
    let (prefab_root_id, baseline) = resolve_prefab_baseline(
        &store.library,
        guid,
        root_meta.source_id,
        &root_meta.name,
        &base,
    )?;
    let key = if entity == root {
        prefab_root_id
    } else {
        meta.source_id
    };
    baseline.get(&key).map(|node| node.components.clone())
}

/// Update one prefab instance root row from its live entity.
///
/// With `guid` loaded in `library`: the base row components are taken as the
/// starting shape, every base-declared component the live root carries gets
/// its live writable leaves that differ from the load baseline (prefab
/// defaults overlaid with the declared overrides and the base) written in
/// place with the component spec writer (partial and unknown shape kept), and
/// live root components absent from both the base and the expanded prefab
/// baseline root are added canonically (Team, UserFields, ...). The override
/// difference is then computed against the updated base. `None` when the
/// prefab is missing from `library` or its baseline cannot be resolved, so the
/// caller keeps the base and any declared overrides as written.
pub(crate) fn instance_row_update(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
    declared_overrides: &[PropertyOverride],
) -> Option<InstanceRowUpdate> {
    let root_meta = world.get::<SceneNodeMeta>(root)?;
    let (prefab_root_id, baseline) = resolve_prefab_baseline_with_overrides(
        library,
        guid,
        root_meta.source_id,
        &root_meta.name,
        base_row_components,
        declared_overrides,
    )?;
    let baseline_root = baseline.get(&prefab_root_id)?;
    let entity_ref = world.get_entity(root).ok()?;
    let baseline_loaded =
        scene_runtime::load_node_state(&baseline_root.components, baseline_root.source_id);
    let mut base = base_row_components.clone();

    for spec in scene_runtime::component_specs() {
        let Some(source) = base.get_mut(spec.id) else {
            continue;
        };
        let Some(descriptor) = registry.get(spec.id) else {
            continue;
        };
        let Some(raw) = (descriptor.read)(world, &entity_ref) else {
            continue;
        };
        let baseline_leaves = match baseline_loaded.state(spec.id) {
            Some(LoadedState::Parsed(leaves)) => leaves,
            Some(LoadedState::Degraded(Some(leaves))) => leaves,
            _ => continue,
        };
        let baseline_leaves: Leaves = baseline_leaves
            .iter()
            .map(|(path, value)| (*path, value.clone()))
            .collect();
        let live = writable_leaves(registry, spec.id, raw);
        if !live
            .iter()
            .any(|(path, value)| baseline_leaves.get(path) != Some(value))
        {
            continue;
        }
        let mut ok = true;
        for (path, value) in &live {
            if baseline_leaves.get(path) == Some(value) {
                continue;
            }
            ok &= (spec.write_leaf)(&mut *source, path, value, &live);
        }
        if !ok {
            let canonical = canonical_component(registry, spec, &live);
            base.insert(spec.id.to_owned(), canonical);
        }
    }
    if base.contains_key(USER_FIELDS_ID) {
        let empty = UserFieldEntries::new();
        let live_fields = entity_ref
            .get::<UserFields>()
            .map(|fields| &fields.entries)
            .unwrap_or(&empty);
        if let Some(baseline_fields) = baseline_loaded.user_fields() {
            if baseline_fields != live_fields {
                if let Some(source) = base.get_mut(USER_FIELDS_ID) {
                    if !edit_user_fields(source, baseline_fields, live_fields) {
                        base.insert(
                            USER_FIELDS_ID.to_owned(),
                            canonical_user_fields(live_fields),
                        );
                    }
                }
            }
        }
    }

    let overrides = compute_instance_overrides(world, registry, library, root, guid, &base);
    let (added_components, removed_components) =
        instance_structural_components(world, registry, library, root, guid, &base);
    Some(InstanceRowUpdate {
        components: base,
        overrides,
        added_components,
        removed_components,
    })
}

/// The scene asset the world was loaded from (nil before any document loads).
fn world_scene_asset(world: &World) -> AssetGuid {
    world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0)
}

/// Components of the scene source row that declares the instance root, when
/// that row names the same prefab GUID; empty when there is no such row.
fn source_row_components(
    source: Option<&SceneFile>,
    row_id: u32,
    guid: AssetGuid,
) -> Map<String, Value> {
    source
        .and_then(|file| file.node(row_id))
        .filter(|row| {
            row.prefab
                .as_ref()
                .is_some_and(|prefab| prefab.guid == guid)
        })
        .map(|row| row.components.clone())
        .unwrap_or_default()
}

/// The scene-row prefab instance root that owns `entity`: `entity` itself when
/// it is one, otherwise the first such ancestor along `ChildOf` (with cycle
/// protection).
pub(crate) fn owning_instance_root(world: &World, entity: Entity) -> Option<Entity> {
    let scene_asset = world_scene_asset(world);
    let mut current = Some(entity);
    let mut seen = BTreeSet::new();
    while let Some(candidate) = current {
        if !seen.insert(candidate) {
            return None;
        }
        if let Some(meta) = world.get::<SceneNodeMeta>(candidate) {
            if meta.source_asset == scene_asset && meta.instance_of.is_some() {
                return Some(candidate);
            }
        }
        current = world.get::<ChildOf>(candidate).map(ChildOf::parent);
    }
    None
}

/// Whether `entity`'s node structure is owned by a prefab and read-only in the
/// open scene: a placeholder instance root whose prefab is missing, or a
/// prefab-internal node that is unreachable, unloaded or outside its owning
/// instance's candidates (past a nested instance root).
pub fn is_prefab_node_locked(world: &World, entity: Entity) -> bool {
    let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
        return false;
    };
    let scene_asset = world_scene_asset(world);
    let store = world.get_resource::<PrefabStore>();
    if meta.source_asset == scene_asset {
        let Some(guid) = meta.instance_of else {
            return false;
        };
        return !store.is_some_and(|store| store.library.get(guid).is_some());
    }
    let Some(store) = store else {
        return true;
    };
    if store.library.get(meta.source_asset).is_none() {
        return true;
    }
    let Some(root) = owning_instance_root(world, entity) else {
        return true;
    };
    let Some(root_meta) = world.get::<SceneNodeMeta>(root) else {
        return true;
    };
    let Some(guid) = root_meta.instance_of else {
        return true;
    };
    if store.library.get(guid).is_none() {
        return true;
    }
    let mut candidates = BTreeMap::new();
    collect_instance_candidates(world, root, guid, &mut candidates);
    // Compare by entity: a nested prefab's node can share its source id with an
    // outer candidate and must not be mistaken for it.
    candidates.get(&meta.source_id) != Some(&entity)
}

/// Prefab ownership of one live entity, for the host Inspector.
struct PrefabBaselineContext {
    prefab_root_id: u32,
    baseline: BTreeMap<u32, ResolvedNode>,
    base_row_components: Map<String, Value>,
}

impl EngineWorld {
    /// Resolve the baseline of the owning scene instance for `entity` from the
    /// world's [`PrefabStore`]: the library keyed by the instance root's
    /// `instance_of` and the baseline node keyed by the entity's `source_id`.
    fn prefab_baseline_context(&self, entity: Entity) -> Option<PrefabBaselineContext> {
        let world = self.world();
        let meta = world.get::<SceneNodeMeta>(entity)?;
        let scene_asset = self.scene_asset();
        let root = if meta.source_asset == scene_asset && meta.instance_of.is_some() {
            entity
        } else if meta.source_asset != scene_asset {
            owning_instance_root(world, entity)?
        } else {
            return None;
        };
        let root_meta = world.get::<SceneNodeMeta>(root)?;
        let root_guid = root_meta.instance_of?;
        let store = world.get_resource::<PrefabStore>()?;
        let base_row_components =
            source_row_components(self.scene_source(), root_meta.source_id, root_guid);
        let (prefab_root_id, baseline) = resolve_prefab_baseline(
            &store.library,
            root_guid,
            root_meta.source_id,
            &root_meta.name,
            &base_row_components,
        )?;
        Some(PrefabBaselineContext {
            prefab_root_id,
            baseline,
            base_row_components,
        })
    }

    /// Whether a leaf write on `entity` would be dropped by the scene export.
    ///
    /// A plain scene node is never locked. Prefab-owned nodes are refused when
    /// the structural node lock applies, when the instance's source row locks
    /// the root component, when the baseline component did not load as parsed,
    /// or when a `UserFields` leaf has a dot in either segment or does not
    /// exist in the baseline block. A component the baseline does not declare
    /// is writable when the registry knows it and the live entity carries it,
    /// because the export lists it under `addedComponents`. The same candidate
    /// and baseline helpers as [`instance_override_leaves`] keep "writable"
    /// equal to "the diff exports it".
    pub fn prefab_field_locked(
        &self,
        registry: &ComponentRegistry,
        entity: Entity,
        component: &str,
        field: &str,
    ) -> bool {
        let world = self.world();
        let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
            return false;
        };
        let scene_asset = self.scene_asset();
        let is_root = meta.source_asset == scene_asset && meta.instance_of.is_some();
        let is_internal = meta.source_asset != scene_asset;
        if !is_root && !is_internal {
            return false;
        }
        if is_prefab_node_locked(world, entity) {
            return true;
        }
        let Some(context) = self.prefab_baseline_context(entity) else {
            return true;
        };
        if is_root && context.base_row_components.contains_key(component) {
            return true;
        }
        let node_key = if is_root {
            context.prefab_root_id
        } else {
            meta.source_id
        };
        let Some(base_node) = context.baseline.get(&node_key) else {
            return true;
        };
        let loaded = scene_runtime::load_node_state(&base_node.components, base_node.source_id);
        if component == USER_FIELDS_ID {
            let Some((schema, leaf)) = field.split_once('.') else {
                return true;
            };
            if schema.is_empty() || leaf.is_empty() || schema.contains('.') || leaf.contains('.') {
                return true;
            }
            let Some(base_fields) = loaded.user_fields() else {
                return true;
            };
            return base_fields
                .get(schema)
                .and_then(|fields| fields.get(leaf))
                .is_none();
        }
        if let Some(state) = loaded.state(component) {
            return !matches!(state, LoadedState::Parsed(_));
        }
        // A component the baseline does not declare is a structural addition:
        // writable only when the registry knows it and the live entity still
        // carries it, matching what `instance_structural_components` exports.
        let Some(descriptor) = registry.get(component) else {
            return true;
        };
        let Ok(entity_ref) = world.get_entity(entity) else {
            return true;
        };
        (descriptor.read)(world, &entity_ref).is_none()
    }

    /// Whether a world-position move of `entity` would write a `Transform`
    /// translation leaf the scene export drops. The viewport drag path checks
    /// this before rewriting the transform.
    pub fn prefab_translation_locked(&self, registry: &ComponentRegistry, entity: Entity) -> bool {
        self.prefab_field_locked(registry, entity, "Transform", "translation.x")
            || self.prefab_field_locked(registry, entity, "Transform", "translation.y")
    }
}

/// One override leaf as the editor Inspector reads it: its prefab-local node
/// id, the live entity handle, the leaf path and the live and baseline values.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefabOverrideRow {
    pub node: u32,
    pub handle: String,
    pub component: String,
    pub field: String,
    pub value: Value,
    pub base: Value,
}

/// Prefab ownership and override state of one live entity, for the editor
/// Inspector.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityPrefabState {
    pub internal: bool,
    pub instance_root: bool,
    pub overridable: bool,
    pub prefab_guid: Option<String>,
    pub prefab_path: Option<String>,
    pub prefab_name: Option<String>,
    pub overridden: BTreeMap<String, Value>,
    pub live_overrides: Vec<PrefabOverrideRow>,
    pub locked_components: Vec<String>,
    pub locked_user_fields: Vec<String>,
    /// Structural override: component ids this entity gained over its prefab
    /// baseline (the Inspector draws a `+` badge on their blocks).
    pub added_components: Vec<String>,
    /// Structural override: prefab-declared component ids removed from this
    /// entity, including entries the prefab no longer declares (restore list).
    pub removed_components: Vec<String>,
}

impl EngineWorld {
    /// Prefab state of the entity behind `handle`.
    pub fn entity_prefab_state(
        &self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
    ) -> Result<EntityPrefabState, String> {
        let world = self.world();
        let entity = resolve_handle(world, handle)
            .ok_or_else(|| format!("no live entity for handle {}", handle.to_text()))?;
        let meta = world.get::<SceneNodeMeta>(entity);
        let scene_asset = self.scene_asset();
        let internal = is_prefab_internal(world, entity);
        let instance_root =
            meta.is_some_and(|meta| meta.source_asset == scene_asset && meta.instance_of.is_some());
        let overridable = !is_prefab_node_locked(world, entity);

        let prefab_guid = if instance_root {
            meta.and_then(|meta| meta.instance_of)
        } else if internal {
            meta.map(|meta| meta.source_asset)
        } else {
            None
        };
        let store = world.get_resource::<PrefabStore>();
        let prefab_path = match (prefab_guid, store) {
            (Some(guid), Some(store)) => store
                .paths
                .iter()
                .find_map(|(path, mapped)| (*mapped == guid).then(|| path.clone())),
            _ => None,
        };
        let prefab_name = prefab_path.as_deref().map(|path| {
            let file_name = path.rsplit('/').next().unwrap_or(path);
            file_name
                .strip_suffix(".prefab")
                .unwrap_or(file_name)
                .to_owned()
        });

        let owning_root = if instance_root {
            Some(entity)
        } else if internal {
            owning_instance_root(world, entity)
        } else {
            None
        };

        let mut leaves: Vec<(Entity, PrefabOverrideRow)> = Vec::new();
        if let Some(root) = owning_root {
            if let Some(store) = store {
                let root_info = world
                    .get::<SceneNodeMeta>(root)
                    .and_then(|meta| meta.instance_of.map(|guid| (guid, meta.source_id)));
                if let Some((root_guid, root_source_id)) = root_info {
                    if store.library.get(root_guid).is_some() {
                        let base_row_components =
                            source_row_components(self.scene_source(), root_source_id, root_guid);
                        leaves = instance_override_entries(
                            world,
                            registry,
                            &store.library,
                            root,
                            root_guid,
                            &base_row_components,
                        )
                        .into_iter()
                        .map(|(entity, leaf)| {
                            let handle = handle_of(world, entity).to_text();
                            (
                                entity,
                                PrefabOverrideRow {
                                    node: leaf.live.node,
                                    handle,
                                    component: leaf.live.component,
                                    field: leaf.live.field,
                                    value: leaf.live.value,
                                    base: leaf.base,
                                },
                            )
                        })
                        .collect();
                    }
                }
            }
        }

        let live_overrides: Vec<PrefabOverrideRow> =
            leaves.iter().map(|(_, row)| row.clone()).collect();
        let mut overridden = BTreeMap::new();
        if overridable {
            for (leaf_entity, row) in &leaves {
                if *leaf_entity != entity {
                    continue;
                }
                overridden.insert(format!("{}.{}", row.component, row.field), row.base.clone());
            }
        }

        let mut added_components: Vec<String> = Vec::new();
        let mut removed_components: BTreeSet<String> = BTreeSet::new();
        if let Some(marker) = world.get::<PrefabRemovedComponents>(entity) {
            removed_components.extend(marker.0.iter().cloned());
        }
        if let Some(root) = owning_root {
            if let Some(store) = store {
                let root_info = world
                    .get::<SceneNodeMeta>(root)
                    .and_then(|meta| meta.instance_of.map(|guid| (guid, meta.source_id)));
                if let Some((root_guid, root_source_id)) = root_info {
                    if let Some(prefab_file) = store.library.get(root_guid) {
                        let base_row_components =
                            source_row_components(self.scene_source(), root_source_id, root_guid);
                        let (added, removed) = instance_structural_components(
                            world,
                            registry,
                            &store.library,
                            root,
                            root_guid,
                            &base_row_components,
                        );
                        let node_key = if instance_root {
                            prefab_root_id(prefab_file).unwrap_or(0)
                        } else {
                            meta.map(|meta| meta.source_id).unwrap_or(0)
                        };
                        for entry in added {
                            if entry.node == node_key {
                                added_components.push(entry.component);
                            }
                        }
                        for entry in removed {
                            if entry.node == node_key {
                                removed_components.insert(entry.component);
                            }
                        }
                    }
                }
            }
        }

        let mut locked_components = BTreeSet::new();
        let mut locked_user_fields = BTreeSet::new();
        if overridable && (instance_root || internal) {
            if let Some(context) = self.prefab_baseline_context(entity) {
                let node_key = if instance_root {
                    context.prefab_root_id
                } else {
                    meta.map(|meta| meta.source_id).unwrap_or(0)
                };
                if let Some(base_node) = context.baseline.get(&node_key) {
                    if instance_root {
                        for component in context.base_row_components.keys() {
                            if component != USER_FIELDS_ID {
                                locked_components.insert(component.clone());
                            }
                        }
                    }
                    let loaded =
                        scene_runtime::load_node_state(&base_node.components, base_node.source_id);
                    for component in base_node.components.keys() {
                        if component == USER_FIELDS_ID {
                            continue;
                        }
                        if !matches!(loaded.state(component), Some(LoadedState::Parsed(_))) {
                            locked_components.insert(component.clone());
                        }
                    }
                    if let Some(base_fields) = loaded.user_fields() {
                        let lock_all = instance_root
                            && context.base_row_components.contains_key(USER_FIELDS_ID);
                        for (schema, fields) in base_fields {
                            let schema_has_dot = schema.contains('.');
                            for field in fields.keys() {
                                if lock_all || schema_has_dot || field.contains('.') {
                                    locked_user_fields.insert(format!("{schema}.{field}"));
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(EntityPrefabState {
            internal,
            instance_root,
            overridable,
            prefab_guid: prefab_guid.map(|guid| guid.to_string()),
            prefab_path,
            prefab_name,
            overridden,
            live_overrides,
            locked_components: locked_components.into_iter().collect(),
            locked_user_fields: locked_user_fields.into_iter().collect(),
            added_components,
            removed_components: removed_components.into_iter().collect(),
        })
    }
}

/// One override leaf applied to a `.prefab` document: the prefab-local node,
/// the leaf path and live value, plus the baseline value the scene diff
/// recorded when the instance was loaded. The baseline is checked against the
/// disk document before anything is written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApplyLeaf {
    pub node: u32,
    pub component: String,
    pub field: String,
    pub value: Value,
    pub base: Value,
}

const PREFAB_CHANGED_ON_DISK: &str =
    "prefab changed on disk since this instance was loaded; reopen the scene and apply again";

/// The baseline value of one leaf path inside a resolved baseline node, in the
/// same JSON shape the scene diff records for `base`.
fn baseline_leaf_value(base_node: &ResolvedNode, component: &str, field: &str) -> Option<Value> {
    let loaded = scene_runtime::load_node_state(&base_node.components, base_node.source_id);
    if component == USER_FIELDS_ID {
        let (schema, leaf) = field.split_once('.')?;
        if schema.is_empty() || leaf.is_empty() || schema.contains('.') || leaf.contains('.') {
            return None;
        }
        let fields = loaded.user_fields()?;
        fields.get(schema)?.get(leaf).map(user_value_json)
    } else {
        let Some(LoadedState::Parsed(leaves)) = loaded.state(component) else {
            return None;
        };
        leaves
            .iter()
            .find(|(path, _)| *path == field)
            .map(|(_, value)| scene_runtime::json_value(value))
    }
}

/// Check every leaf against one resolved baseline: the target node must exist
/// and its leaf must carry the recorded baseline value.
fn validate_apply_leaves(
    baseline: &BTreeMap<u32, ResolvedNode>,
    leaves: &[ApplyLeaf],
) -> Result<(), SceneError> {
    for leaf in leaves {
        let Some(base_node) = baseline.get(&leaf.node) else {
            return Err(SceneError::Json(format!(
                "node {} is not in the prefab: {PREFAB_CHANGED_ON_DISK}",
                leaf.node
            )));
        };
        let matches = baseline_leaf_value(base_node, &leaf.component, &leaf.field)
            .is_some_and(|value| json_values_equal(&value, &leaf.base));
        if !matches {
            return Err(SceneError::Json(format!(
                "node {} {}.{}: {PREFAB_CHANGED_ON_DISK}",
                leaf.node, leaf.component, leaf.field
            )));
        }
    }
    Ok(())
}

/// Apply `leaves` to a `.prefab` document's text and return the new text
/// (pretty JSON plus one trailing newline).
///
/// The document must parse as a valid prefab with at least one leaf; every
/// leaf's recorded baseline must equal the value the disk document's baseline
/// resolves to, and the changed leaf must be writable on its target row. A row
/// carrying a `prefab` reference receives the leaf in its `prefab.overrides`
/// targeting the referenced prefab's root node; any other row receives it in
/// `row.components`. A variant document (one root row that is an instance of a
/// base prefab) receives leaves relative to the base prefab in its root row's
/// `prefab.overrides`, targeting base-local node ids. Any failure returns an
/// English [`SceneError`] without changing the caller's text: the work happens
/// on a parsed copy.
pub fn apply_overrides_to_prefab(
    prefab_text: &str,
    guid: AssetGuid,
    leaves: &[ApplyLeaf],
    library: Option<&PrefabLibrary>,
) -> Result<String, SceneError> {
    let mut file = SceneFile::from_json_str(prefab_text)?;
    if file.kind != SceneKind::Prefab {
        return Err(SceneError::NotAPrefab);
    }
    if let Err(errors) = file.validate() {
        if let Some(first) = errors.into_iter().next() {
            return Err(first);
        }
        return Err(SceneError::Json("prefab validation failed".to_owned()));
    }
    if leaves.is_empty() {
        return Err(SceneError::Json("no overrides to apply".to_owned()));
    }

    let mut check = PrefabLibrary::new();
    if let Some(library) = library {
        for (entry_guid, entry_file) in library.iter() {
            check.insert(entry_guid, entry_file.clone())?;
        }
    }
    check.insert(guid, file.clone())?;
    let empty = Map::new();
    let roots: Vec<&SceneNode> = file
        .nodes
        .iter()
        .filter(|node| node.parent.is_none())
        .collect();
    let variant_root = match roots.as_slice() {
        [root] => root.prefab.as_ref().map(|prefab| (root.id, prefab.guid)),
        _ => None,
    };

    // A regular document validates against its own resolved baseline. A
    // variant document also accepts leaves authored against the base prefab's
    // pure baseline (the variant document root is an instance of the base);
    // when the own-baseline check fails, fall back to the base baseline.
    let regular =
        resolve_prefab_baseline(&check, guid, 1, "apply", &empty).map(|(_, baseline)| baseline);
    let mut baseline = None;
    let mut variant_document_apply = false;
    if let Some(regular_baseline) = &regular {
        if variant_root.is_none() {
            validate_apply_leaves(regular_baseline, leaves)?;
            baseline = Some(regular_baseline.clone());
        } else if validate_apply_leaves(regular_baseline, leaves).is_ok() {
            baseline = Some(regular_baseline.clone());
        }
    }
    if baseline.is_none() {
        let base_error = variant_root.and_then(|(_, base_guid)| {
            let (_, base_baseline) =
                resolve_prefab_baseline(&check, base_guid, 1, "apply", &empty)?;
            match validate_apply_leaves(&base_baseline, leaves) {
                Ok(()) => {
                    baseline = Some(base_baseline);
                    variant_document_apply = true;
                    None
                }
                Err(error) => Some(error),
            }
        });
        if baseline.is_none() {
            if let Some(error) = base_error {
                return Err(error);
            }
            let Some(regular_baseline) = &regular else {
                return Err(SceneError::Json(
                    "cannot resolve the prefab baseline".to_owned(),
                ));
            };
            validate_apply_leaves(regular_baseline, leaves)?;
        }
    }
    let baseline = baseline.expect("a validated baseline is chosen above");

    if variant_document_apply {
        let (root_id, _) = variant_root.expect("variant document detected above");
        let row = file
            .nodes
            .iter_mut()
            .find(|node| node.id == root_id)
            .ok_or_else(|| {
                SceneError::Json(format!(
                    "node {root_id} is not in the prefab: {PREFAB_CHANGED_ON_DISK}"
                ))
            })?;
        let prefab = row.prefab.as_mut().ok_or_else(|| {
            SceneError::Json(format!(
                "node {root_id} is not a prefab instance: {PREFAB_CHANGED_ON_DISK}"
            ))
        })?;
        for leaf in leaves {
            let Some(base_node) = baseline.get(&leaf.node) else {
                return Err(SceneError::Json(format!(
                    "node {} is not in the prefab: {PREFAB_CHANGED_ON_DISK}",
                    leaf.node
                )));
            };
            let mut scratch = base_node.components.clone();
            scene_runtime::apply_property_override(
                &mut scratch,
                &leaf.component,
                &leaf.field,
                &leaf.value,
            )
            .map_err(|message| {
                SceneError::Json(format!(
                    "node {} {}.{}: {message}",
                    leaf.node, leaf.component, leaf.field
                ))
            })?;
            if let Some(existing) = prefab.overrides.iter_mut().find(|item| {
                item.node == leaf.node
                    && item.component == leaf.component.as_str()
                    && item.field == leaf.field.as_str()
            }) {
                existing.value = leaf.value.clone();
            } else {
                prefab.overrides.push(PropertyOverride {
                    node: leaf.node,
                    component: leaf.component.clone(),
                    field: leaf.field.clone(),
                    value: leaf.value.clone(),
                    extra: Map::new(),
                });
            }
        }
    } else {
        for leaf in leaves {
            let Some(row) = file.nodes.iter_mut().find(|node| node.id == leaf.node) else {
                return Err(SceneError::Json(format!(
                    "node {} is not in the prefab: {PREFAB_CHANGED_ON_DISK}",
                    leaf.node
                )));
            };
            if let Some(prefab) = row.prefab.as_mut() {
                // Validate the value against the referenced prefab's resolved
                // root, where the override will actually land.
                let Some((inner_root_id, inner_baseline)) =
                    resolve_prefab_baseline(&check, prefab.guid, 1, "apply", &empty)
                else {
                    return Err(SceneError::Json(format!(
                        "node {} references prefab {} which is not in the prefab library",
                        leaf.node, prefab.guid
                    )));
                };
                let Some(inner_root) = inner_baseline.get(&inner_root_id) else {
                    return Err(SceneError::Json(format!(
                        "prefab {} has no root node",
                        prefab.guid
                    )));
                };
                let mut scratch = inner_root.components.clone();
                if let Err(message) = scene_runtime::apply_property_override(
                    &mut scratch,
                    &leaf.component,
                    &leaf.field,
                    &leaf.value,
                ) {
                    return Err(SceneError::Json(format!(
                        "node {} {}.{}: {message}",
                        leaf.node, leaf.component, leaf.field
                    )));
                }
                if let Some(existing) = prefab.overrides.iter_mut().find(|item| {
                    item.node == inner_root_id
                        && item.component == leaf.component.as_str()
                        && item.field == leaf.field.as_str()
                }) {
                    existing.value = leaf.value.clone();
                } else {
                    prefab.overrides.push(PropertyOverride {
                        node: inner_root_id,
                        component: leaf.component.clone(),
                        field: leaf.field.clone(),
                        value: leaf.value.clone(),
                        extra: Map::new(),
                    });
                }
            } else {
                scene_runtime::apply_property_override(
                    &mut row.components,
                    &leaf.component,
                    &leaf.field,
                    &leaf.value,
                )
                .map_err(|message| {
                    SceneError::Json(format!(
                        "node {} {}.{}: {message}",
                        leaf.node, leaf.component, leaf.field
                    ))
                })?;
            }
        }
    }
    if let Err(errors) = file.validate() {
        if let Some(first) = errors.into_iter().next() {
            return Err(first);
        }
        return Err(SceneError::Json("prefab validation failed".to_owned()));
    }
    let mut text = file.to_json_string_pretty()?;
    text.push('\n');
    Ok(text)
}

/// Collect `root`'s eligible prefab-internal descendants into `out` keyed by
/// their prefab-file source id: nodes declared by `guid` whose ancestor path
/// up to `root` (exclusive) crosses no nested instance root.
pub(crate) fn collect_instance_candidates(
    world: &World,
    root: Entity,
    guid: AssetGuid,
    out: &mut BTreeMap<u32, Entity>,
) {
    let mut stack: Vec<Entity> = Vec::new();
    if let Some(children) = world.get::<Children>(root) {
        stack.extend(children.iter().rev());
    }
    while let Some(entity) = stack.pop() {
        if let Some(children) = world.get::<Children>(entity) {
            stack.extend(children.iter().rev());
        }
        let Some(meta) = world.get::<SceneNodeMeta>(entity) else {
            continue;
        };
        if meta.source_asset != guid {
            continue;
        }
        let mut current = world.get::<ChildOf>(entity).map(ChildOf::parent);
        let mut seen = BTreeSet::new();
        let mut blocked = false;
        while let Some(ancestor) = current {
            if ancestor == root {
                break;
            }
            if !seen.insert(ancestor) {
                break;
            }
            if world
                .get::<SceneNodeMeta>(ancestor)
                .is_some_and(|meta| meta.instance_of.is_some())
            {
                blocked = true;
                break;
            }
            current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
        }
        if !blocked {
            out.insert(meta.source_id, entity);
        }
    }
}

/// Structural component difference of one prefab instance: components live
/// on a candidate node whose prefab baseline does not declare them, and
/// prefab-declared components the live entity no longer carries (including
/// ones the removed marker still lists after the prefab dropped them).
/// Sorted by `(node, component)`.
pub(crate) fn instance_structural_components(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
) -> (Vec<AddedComponent>, Vec<RemovedComponent>) {
    let Some(root_meta) = world.get::<SceneNodeMeta>(root) else {
        return (Vec::new(), Vec::new());
    };
    let Some((prefab_root_id, baseline)) = resolve_prefab_baseline(
        library,
        guid,
        root_meta.source_id,
        &root_meta.name,
        base_row_components,
    ) else {
        return (Vec::new(), Vec::new());
    };
    let mut live: BTreeMap<u32, Entity> = BTreeMap::new();
    live.insert(prefab_root_id, root);
    collect_instance_candidates(world, root, guid, &mut live);

    let mut added: Vec<AddedComponent> = Vec::new();
    let mut removed: Vec<RemovedComponent> = Vec::new();
    for (&node_key, base_node) in &baseline {
        let Some(&entity) = live.get(&node_key) else {
            continue;
        };
        let Ok(entity_ref) = world.get_entity(entity) else {
            continue;
        };
        let is_root = node_key == prefab_root_id;
        let loaded = scene_runtime::load_node_state(&base_node.components, base_node.source_id);
        let marker = entity_ref.get::<PrefabRemovedComponents>();
        let mut listed: BTreeSet<&str> = BTreeSet::new();
        for spec in scene_runtime::component_specs() {
            if is_root && base_row_components.contains_key(spec.id) {
                continue;
            }
            let Some(descriptor) = registry.get(spec.id) else {
                continue;
            };
            let base_loaded_present = loaded.state(spec.id).is_some();
            let base_declared = base_node.components.contains_key(spec.id)
                || (spec.implicit && base_loaded_present);
            let raw = (descriptor.read)(world, &entity_ref);
            let live_present = raw.is_some();
            if live_present && !base_loaded_present {
                if let Some(raw) = raw {
                    let leaves = writable_leaves(registry, spec.id, raw);
                    added.push(AddedComponent {
                        node: node_key,
                        component: spec.id.to_owned(),
                        value: canonical_component(registry, spec, &leaves),
                        extra: Map::new(),
                    });
                }
            } else if !live_present {
                let marked = marker.is_some_and(|marker| marker.0.contains(spec.id));
                if base_declared || marked {
                    listed.insert(spec.id);
                    removed.push(RemovedComponent {
                        node: node_key,
                        component: spec.id.to_owned(),
                        extra: Map::new(),
                    });
                }
            }
        }
        if !(is_root && base_row_components.contains_key(USER_FIELDS_ID)) {
            let base_fields = loaded
                .user_fields()
                .is_some_and(|fields| !fields.is_empty());
            let live_fields = entity_ref.get::<UserFields>();
            let live_present = live_fields.is_some_and(|fields| !fields.entries.is_empty());
            if live_present && !base_fields {
                if let Some(fields) = live_fields {
                    added.push(AddedComponent {
                        node: node_key,
                        component: USER_FIELDS_ID.to_owned(),
                        value: canonical_user_fields(&fields.entries),
                        extra: Map::new(),
                    });
                }
            } else if !live_present
                && (base_fields || marker.is_some_and(|marker| marker.0.contains(USER_FIELDS_ID)))
            {
                listed.insert(USER_FIELDS_ID);
                removed.push(RemovedComponent {
                    node: node_key,
                    component: USER_FIELDS_ID.to_owned(),
                    extra: Map::new(),
                });
            }
        }
        if let Some(marker) = marker {
            for component in &marker.0 {
                if listed.contains(component.as_str()) {
                    continue;
                }
                if scene_runtime::component_specs()
                    .iter()
                    .any(|spec| spec.id == component)
                {
                    // A component the live entity still carries is not removed;
                    // a stale marker entry with the component present is ignored.
                    if let Some(descriptor) = registry.get(component) {
                        if (descriptor.read)(world, &entity_ref).is_some() {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                removed.push(RemovedComponent {
                    node: node_key,
                    component: component.clone(),
                    extra: Map::new(),
                });
            }
        }
    }
    added.sort_by(|a, b| (a.node, a.component.as_str()).cmp(&(b.node, b.component.as_str())));
    added.dedup_by(|a, b| a.node == b.node && a.component == b.component);
    removed.sort_by(|a, b| (a.node, a.component.as_str()).cmp(&(b.node, b.component.as_str())));
    removed.dedup_by(|a, b| a.node == b.node && a.component == b.component);
    (added, removed)
}

/// Merge freshly computed added-component entries into the source ones in
/// place: unchanged lists keep their exact order and extras; otherwise
/// existing entries keep position (value updated when changed) and new keys
/// append in sorted order.
pub(crate) fn merge_added_components(
    existing: &[AddedComponent],
    computed: Vec<AddedComponent>,
) -> Vec<AddedComponent> {
    let computed_map: BTreeMap<(u32, &str), &AddedComponent> = computed
        .iter()
        .map(|item| ((item.node, item.component.as_str()), item))
        .collect();
    let mut existing_keys = BTreeSet::new();
    let mut duplicate = false;
    for item in existing {
        if !existing_keys.insert((item.node, item.component.as_str())) {
            duplicate = true;
        }
    }
    let same_keys = !duplicate
        && existing_keys.len() == computed_map.len()
        && existing_keys
            .iter()
            .all(|key| computed_map.contains_key(key));
    if same_keys
        && existing.iter().all(|item| {
            computed_map
                .get(&(item.node, item.component.as_str()))
                .is_some_and(|computed_item| json_values_equal(&item.value, &computed_item.value))
        })
    {
        return existing.to_vec();
    }
    let mut merged = Vec::with_capacity(computed.len());
    let mut kept = BTreeSet::new();
    for item in existing {
        let key = (item.node, item.component.as_str());
        let Some(computed_item) = computed_map.get(&key) else {
            continue;
        };
        if !kept.insert(key) {
            continue;
        }
        let mut next = item.clone();
        if !json_values_equal(&item.value, &computed_item.value) {
            next.value = computed_item.value.clone();
        }
        merged.push(next);
    }
    let mut added: Vec<&AddedComponent> = computed
        .iter()
        .filter(|item| !existing_keys.contains(&(item.node, item.component.as_str())))
        .collect();
    added.sort_by(|a, b| (a.node, a.component.as_str()).cmp(&(b.node, b.component.as_str())));
    merged.extend(added.into_iter().cloned());
    merged
}

/// Merge freshly computed removed-component entries into the source ones in
/// place; unchanged key sets keep the exact order and extras.
pub(crate) fn merge_removed_components(
    existing: &[RemovedComponent],
    computed: Vec<RemovedComponent>,
) -> Vec<RemovedComponent> {
    let computed_set: BTreeSet<(u32, &str)> = computed
        .iter()
        .map(|item| (item.node, item.component.as_str()))
        .collect();
    let implicit = |component: &str| {
        scene_runtime::component_specs()
            .iter()
            .any(|spec| spec.id == component && spec.implicit)
    };
    let mut existing_keys = BTreeSet::new();
    let mut duplicate = false;
    for item in existing {
        if !existing_keys.insert((item.node, item.component.as_str())) {
            duplicate = true;
        }
    }
    if !duplicate
        && existing_keys.len() == computed_set.len()
        && existing_keys.iter().all(|key| computed_set.contains(key))
    {
        return existing.to_vec();
    }
    let mut merged = Vec::with_capacity(computed.len());
    let mut kept = BTreeSet::new();
    for item in existing {
        let key = (item.node, item.component.as_str());
        // A skipped implicit-component removal stays in the file as written so
        // a save never silently rewrites what the loader refused to apply.
        if (!computed_set.contains(&key) && !implicit(&item.component)) || !kept.insert(key) {
            continue;
        }
        merged.push(item.clone());
    }
    let mut added: Vec<&RemovedComponent> = computed
        .iter()
        .filter(|item| !existing_keys.contains(&(item.node, item.component.as_str())))
        .collect();
    added.sort_by(|a, b| (a.node, a.component.as_str()).cmp(&(b.node, b.component.as_str())));
    merged.extend(added.into_iter().cloned());
    merged
}

/// Merge freshly exported added-node rows into the source ones in place: an
/// unchanged list keeps its exact order and extras; otherwise existing rows
/// keep position when their id survives and new rows append sorted by id.
pub(crate) fn merge_added_nodes(
    existing: &[SceneNode],
    computed: Vec<SceneNode>,
) -> Vec<SceneNode> {
    let computed_map: BTreeMap<u32, &SceneNode> =
        computed.iter().map(|row| (row.id, row)).collect();
    if existing.len() == computed.len()
        && existing
            .iter()
            .all(|row| computed_map.get(&row.id) == Some(&row))
    {
        return existing.to_vec();
    }
    let mut merged = Vec::with_capacity(computed.len());
    let mut kept = BTreeSet::new();
    for row in existing {
        let Some(computed_row) = computed_map.get(&row.id) else {
            continue;
        };
        if !kept.insert(row.id) {
            continue;
        }
        merged.push((*computed_row).clone());
    }
    let mut added: Vec<&SceneNode> = computed
        .iter()
        .filter(|row| !existing.iter().any(|old| old.id == row.id))
        .collect();
    added.sort_by_key(|row| row.id);
    merged.extend(added.into_iter().cloned());
    merged
}

/// Merge a freshly computed difference into the source row's existing
/// overrides in place.
///
/// An existing list with no duplicate keys, the same key set as `computed`
/// and equal values keeps its exact order and `extra` maps. Otherwise items
/// still present keep their position and `extra` (only a changed `value`
/// moves), vanished items drop, and new keys append in sorted order.
pub(crate) fn merge_overrides(
    existing: &[PropertyOverride],
    computed: Vec<PropertyOverride>,
) -> Vec<PropertyOverride> {
    let computed_map: BTreeMap<(u32, &str, &str), &PropertyOverride> = computed
        .iter()
        .map(|item| {
            (
                (item.node, item.component.as_str(), item.field.as_str()),
                item,
            )
        })
        .collect();
    let mut existing_keys = BTreeSet::new();
    let mut duplicate = false;
    for item in existing {
        if !existing_keys.insert((item.node, item.component.as_str(), item.field.as_str())) {
            duplicate = true;
        }
    }
    let same_keys = !duplicate
        && existing_keys.len() == computed_map.len()
        && existing_keys
            .iter()
            .all(|key| computed_map.contains_key(key));
    if same_keys
        && existing.iter().all(|item| {
            let key = (item.node, item.component.as_str(), item.field.as_str());
            computed_map
                .get(&key)
                .is_some_and(|computed_item| json_values_equal(&item.value, &computed_item.value))
        })
    {
        return existing.to_vec();
    }

    let mut merged = Vec::with_capacity(computed.len());
    let mut kept = BTreeSet::new();
    for item in existing {
        let key = (item.node, item.component.as_str(), item.field.as_str());
        let Some(computed_item) = computed_map.get(&key) else {
            continue;
        };
        if !kept.insert(key) {
            continue;
        }
        let mut next = item.clone();
        if !json_values_equal(&item.value, &computed_item.value) {
            next.value = computed_item.value.clone();
        }
        merged.push(next);
    }
    let mut added: Vec<&PropertyOverride> = computed
        .iter()
        .filter(|item| {
            !existing_keys.contains(&(item.node, item.component.as_str(), item.field.as_str()))
        })
        .collect();
    added.sort_by(|a, b| {
        (a.node, a.component.as_str(), a.field.as_str()).cmp(&(
            b.node,
            b.component.as_str(),
            b.field.as_str(),
        ))
    });
    merged.extend(added.into_iter().cloned());
    merged
}

/// Leaf comparison: floats compare their bit patterns so an untouched
/// load/export round trip never invents a difference.
fn leaf_values_equal(a: &FieldValue, b: &FieldValue) -> bool {
    match (a, b) {
        (FieldValue::F32(left), FieldValue::F32(right)) => left.to_bits() == right.to_bits(),
        (FieldValue::F64(left), FieldValue::F64(right)) => left.to_bits() == right.to_bits(),
        _ => a == b,
    }
}

fn user_values_equal(a: &UserValue, b: &UserValue) -> bool {
    match (a, b) {
        (UserValue::Number(left), UserValue::Number(right)) => left.to_bits() == right.to_bits(),
        _ => a == b,
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(left), Value::Number(right)) => left.as_f64() == right.as_f64(),
        _ => a == b,
    }
}

/// Layer kind of one live entity from the layer component it carries.
fn live_layer_kind(entity: &EntityRef) -> Option<LayerKind> {
    if entity.get::<TileLayer>().is_some() {
        Some(LayerKind::Tile)
    } else if entity.get::<TerrainLayer>().is_some() {
        Some(LayerKind::Terrain)
    } else if entity.get::<CollisionLayer>().is_some() {
        Some(LayerKind::Collision)
    } else {
        None
    }
}

/// Dense cells of one live layer entity, paired with their layer kind.
fn live_dense_cells(entity: &EntityRef) -> Option<(LayerKind, DenseCells)> {
    match live_layer_kind(entity)? {
        LayerKind::Tile => entity
            .get::<TileCells>()
            .map(|cells| (LayerKind::Tile, DenseCells::Tile(cells.0.clone()))),
        LayerKind::Terrain => entity
            .get::<TerrainCells>()
            .map(|cells| (LayerKind::Terrain, DenseCells::Terrain(cells.0.clone()))),
        LayerKind::Collision => entity
            .get::<CollisionCells>()
            .map(|cells| (LayerKind::Collision, DenseCells::Collision(cells.0.clone()))),
    }
}

/// Canonical RLE text of one live layer entity's cells as the authoring
/// `cells` value; `None` when the entity is not a layer or its cells degraded.
pub(crate) fn live_cells_value(entity: &EntityRef) -> Option<Value> {
    live_dense_cells(entity).map(|(_, cells)| Value::String(cells.to_rle()))
}

/// Decode a source row's `cells` field against the layer kind and cell count.
/// An absent field is an all-empty layer; a bad value answers `None`.
fn source_dense_cells(
    source: Option<&Value>,
    kind: LayerKind,
    expected: usize,
) -> Option<DenseCells> {
    match source {
        None => Some(DenseCells::empty(kind, expected)),
        Some(Value::String(text)) => match kind {
            LayerKind::Tile => parse_tile_cells(text, expected).ok().map(DenseCells::Tile),
            LayerKind::Terrain => parse_terrain_cells(text, expected)
                .ok()
                .map(DenseCells::Terrain),
            LayerKind::Collision => parse_collision_cells(text, expected)
                .ok()
                .map(DenseCells::Collision),
        },
        Some(_) => None,
    }
}

/// Nearest ancestor Tilemap of a live layer entity; cycle guarded.
fn nearest_tilemap(world: &World, entity: Entity) -> Option<Tilemap> {
    let mut current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    let mut seen = BTreeSet::new();
    while let Some(ancestor) = current {
        if !seen.insert(ancestor) {
            return None;
        }
        if let Some(tilemap) = world.get::<Tilemap>(ancestor) {
            return Some(*tilemap);
        }
        current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
    }
    None
}

/// Number of cells in one decoded dense layer array.
fn dense_cells_len(cells: &DenseCells) -> usize {
    match cells {
        DenseCells::Tile(cells) => cells.len(),
        DenseCells::Terrain(cells) => cells.len(),
        DenseCells::Collision(cells) => cells.len(),
    }
}

/// Rewrite one node's node-level `cells` field from the live dense cells.
///
/// A live value is written only when its length matches the nearest Tilemap's
/// cell count; otherwise the field is absent, so an exported document never
/// carries a `cells` text its own loader would drop.
fn export_cells(world: &World, entity: Entity, entity_ref: &EntityRef, node: &mut SceneNode) {
    let Some(kind) = live_layer_kind(entity_ref) else {
        return;
    };
    let expected = nearest_tilemap(world, entity).map(|tilemap| tilemap.cell_count());
    match live_dense_cells(entity_ref) {
        Some((_, live)) => {
            let Some(expected) = expected else {
                node.cells = None;
                return;
            };
            if dense_cells_len(&live) != expected {
                node.cells = None;
                return;
            }
            let loaded = source_dense_cells(node.cells.as_ref(), kind, expected);
            if loaded.as_ref() == Some(&live) {
                // Untouched: keep the author's text verbatim (a hand-written
                // canonical string or an absent field stays byte for byte).
                return;
            }
            node.cells = Some(Value::String(live.to_rle()));
        }
        None => {
            // No live dense cells: the layer is degraded, so the field is
            // absent rather than a text the loader would drop on reload.
            node.cells = None;
        }
    }
}

/// Rewrite one node's component map from the live entity.
fn export_components(
    world: &World,
    registry: &ComponentRegistry,
    entity: &EntityRef,
    loaded: &scene_runtime::LoadedNode,
    components: &mut Map<String, Value>,
) {
    for spec in scene_runtime::component_specs() {
        let Some(descriptor) = registry.get(spec.id) else {
            // A registry without this descriptor cannot read the live leaves;
            // the source value passes through untouched.
            continue;
        };
        let Some(raw) = (descriptor.read)(world, entity) else {
            // The live entity no longer carries the component. A component the
            // file declared and the loader installed was removed by an edit;
            // an implicit or malformed one stays as the file had it.
            if matches!(loaded.state(spec.id), Some(LoadedState::Parsed(_))) {
                components.remove(spec.id);
            }
            continue;
        };
        let live = writable_leaves(registry, spec.id, raw);
        let Some(state) = loaded.state(spec.id) else {
            // Absent at load, present now: an edit added the component.
            components.insert(
                spec.id.to_owned(),
                canonical_component(registry, spec, &live),
            );
            continue;
        };

        match state {
            LoadedState::Parsed(load) => {
                let load: Leaves = load
                    .iter()
                    .map(|(path, value)| (*path, value.clone()))
                    .collect();
                if load == live {
                    continue;
                }
                let Some(source_value) = components.get_mut(spec.id) else {
                    // An implicit component only materializes once edited.
                    components.insert(
                        spec.id.to_owned(),
                        canonical_component(registry, spec, &live),
                    );
                    continue;
                };
                if edit_in_place(spec, source_value, &load, &live) {
                    continue;
                }
                // A source shape that cannot take the leaf: fall back to the
                // canonical component so the live value still lands.
                components.insert(
                    spec.id.to_owned(),
                    canonical_component(registry, spec, &live),
                );
            }
            LoadedState::Degraded(degraded) => {
                if let Some(degraded) = degraded {
                    let degraded: Leaves = degraded
                        .iter()
                        .map(|(path, value)| (*path, value.clone()))
                        .collect();
                    if degraded == live {
                        // The loader degraded the source value and nothing was
                        // edited: keep the author's text verbatim.
                        continue;
                    }
                }
                // A malformed source value that was edited is rewritten whole in
                // the canonical shape; there is no trustworthy shape to edit.
                components.insert(
                    spec.id.to_owned(),
                    canonical_component(registry, spec, &live),
                );
            }
        }
    }
}

/// Rewrite one node's `"UserFields"` block from the live component.
///
/// The block is schema-driven (dynamic keys), so it has its own branch outside
/// the static spec table. The loaded copy is the comparison base: an equal
/// live map leaves the source text alone (a degraded block therefore survives
/// a save verbatim), a differing one rewrites only the changed leaves in
/// place, a component the file declared and the live entity lost removes the
/// key, and a component the file never declared is written canonically.
fn export_user_fields(
    entity: &EntityRef,
    loaded: &scene_runtime::LoadedNode,
    components: &mut Map<String, Value>,
) {
    let empty = UserFieldEntries::new();
    let live = entity
        .get::<UserFields>()
        .map(|fields| &fields.entries)
        .unwrap_or(&empty);
    let Some(load) = loaded.user_fields() else {
        // The file declared no block: only an edit can put one there.
        if !live.is_empty() {
            components.insert(USER_FIELDS_ID.to_owned(), canonical_user_fields(live));
        }
        return;
    };
    if live.is_empty() {
        if !load.is_empty() {
            // The file declared values and the live component was removed.
            components.remove(USER_FIELDS_ID);
        }
        // An empty or degraded block that was never edited stays verbatim:
        // unknown data outlives a degraded load.
        return;
    }
    if load == live {
        // Nothing changed: keep the author's block, unknown schemas and a
        // degraded bad block included.
        return;
    }
    let Some(source) = components.get_mut(USER_FIELDS_ID) else {
        components.insert(USER_FIELDS_ID.to_owned(), canonical_user_fields(live));
        return;
    };
    if !edit_user_fields(source, load, live) {
        // A source shape that cannot take a dynamic key: fall back to the
        // canonical block so the live value still lands.
        components.insert(USER_FIELDS_ID.to_owned(), canonical_user_fields(live));
    }
}

/// Writes the leaves that differ from the loaded copy into the source block,
/// inserts an empty object for a live schema the source map does not have,
/// drops schemas the live component lost, and preserves the author's shape
/// and unknown fields; `false` when a schema slot is not an object and cannot
/// take a dynamic key.
fn edit_user_fields(source: &mut Value, load: &UserFieldEntries, live: &UserFieldEntries) -> bool {
    let Value::Object(schemas) = source else {
        return false;
    };
    let mut ok = true;
    for (schema, fields) in live {
        for (field, value) in fields {
            if load.get(schema).and_then(|loaded| loaded.get(field)) == Some(value) {
                continue;
            }
            ok &= write_user_leaf(schemas, schema, field, value);
        }
    }
    // A live schema the source map does not have (an empty block created by
    // an edit) would otherwise be dropped; write it as an empty object.
    for schema in live.keys() {
        if !schemas.contains_key(schema.as_ref()) {
            schemas.insert(schema.to_string(), Value::Object(Map::new()));
        }
    }
    // A schema the file declared and the live component lost leaves the block;
    // schemas and fields still live stay as the author wrote them.
    for schema in load.keys() {
        if !live.contains_key(schema) {
            schemas.remove(schema.as_ref());
        }
    }
    ok
}

fn write_user_leaf(
    schemas: &mut Map<String, Value>,
    schema: &str,
    field: &str,
    value: &UserValue,
) -> bool {
    let entry = schemas
        .entry(schema.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    let Value::Object(fields) = entry else {
        return false;
    };
    fields.insert(field.to_owned(), user_value_json(value));
    true
}

/// The user block in canonical shape: empty tables plus every live leaf.
fn canonical_user_fields(entries: &UserFieldEntries) -> Value {
    let mut schemas = Map::new();
    for (schema, fields) in entries {
        let mut out = Map::new();
        for (field, value) in fields {
            out.insert(field.to_string(), user_value_json(value));
        }
        schemas.insert(schema.to_string(), Value::Object(out));
    }
    Value::Object(schemas)
}

/// JSON form of one user value. A non-finite number has no JSON number and
/// writes the loader's null slot instead of panicking; validated paths never
/// store one.
fn user_value_json(value: &UserValue) -> Value {
    match value {
        UserValue::Number(number) if number.is_finite() => Value::from(*number),
        UserValue::Number(_) => Value::Null,
        UserValue::Bool(flag) => Value::from(*flag),
        UserValue::String(text) => Value::from(text.to_string()),
    }
}

/// Live writable leaves in registry leaf order; derived (read-only) leaves such
/// as `world_*` never reach a file.
fn writable_leaves(
    registry: &ComponentRegistry,
    id: &str,
    leaves: Vec<(&'static str, FieldValue)>,
) -> Leaves {
    leaves
        .into_iter()
        .filter(|(path, _)| registry.leaf_kind(id, path).is_ok())
        .collect()
}

/// Writes every changed leaf into the source value in place; returns `false`
/// when the source shape rejects one of them.
fn edit_in_place(
    spec: &scene_runtime::ComponentSpec,
    source: &mut Value,
    load: &Leaves,
    live: &Leaves,
) -> bool {
    let mut ok = true;
    for (path, value) in live {
        if load.get(path) == Some(value) {
            continue;
        }
        ok &= (spec.write_leaf)(&mut *source, path, value, live);
    }
    ok
}

/// The component's authoring value in its canonical shape: the registry default
/// overlaid with every live writable leaf.
fn canonical_component(
    registry: &ComponentRegistry,
    spec: &scene_runtime::ComponentSpec,
    live: &Leaves,
) -> Value {
    let mut value = registry.default_value(spec.id).unwrap_or(Value::Null);
    for (path, leaf) in live {
        (spec.write_leaf)(&mut value, path, leaf, live);
    }
    value
}

/// Every known component on the live entity, in canonical shape.
pub(crate) fn canonical_components(
    world: &World,
    registry: &ComponentRegistry,
    entity: &EntityRef,
) -> Map<String, Value> {
    let mut components = Map::new();
    for spec in scene_runtime::component_specs() {
        let Some(descriptor) = registry.get(spec.id) else {
            continue;
        };
        let Some(raw) = (descriptor.read)(world, entity) else {
            continue;
        };
        let live = writable_leaves(registry, spec.id, raw);
        components.insert(
            spec.id.to_owned(),
            canonical_component(registry, spec, &live),
        );
    }
    // The user block has no registry descriptor, so it is written here as its
    // own canonical shape: an empty table plus every live leaf.
    if let Some(fields) = entity.get::<UserFields>() {
        if !fields.entries.is_empty() {
            components.insert(
                USER_FIELDS_ID.to_owned(),
                canonical_user_fields(&fields.entries),
            );
        }
    }
    components
}

/// Outcome of merging one prefab definition change into the live authoring
/// world: how many live instance roots were visited and the English warnings
/// for steps that were refused and left untouched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefabMergeReport {
    pub instances: usize,
    pub warnings: Vec<String>,
}

/// One resolved prefab definition seen as an instance wrapper: the wrapper
/// root node and every node declared by `guid` that sits outside a nested
/// instance root, keyed by prefab-local id.
struct InstanceResolution {
    root_local_id: u32,
    root_node: ResolvedNode,
    eligible: BTreeMap<u32, ResolvedNode>,
    all_nodes: Vec<ResolvedNode>,
}

/// The prefab root node id of a `.prefab` file.
fn prefab_root_id(file: &SceneFile) -> Option<u32> {
    file.nodes
        .iter()
        .find(|node| node.parent.is_none())
        .map(|node| node.id)
}

/// Whether `from` is `target` or a variant chain that reaches it: each prefab
/// in the chain has a root row that is an instance of the next prefab. A
/// prefab that merely nests a variant below its root is not part of the chain.
fn prefab_variant_chain_reaches(
    library: &PrefabLibrary,
    from: AssetGuid,
    target: AssetGuid,
) -> bool {
    let mut guid = from;
    let mut seen = BTreeSet::new();
    loop {
        if guid == target {
            return true;
        }
        if !seen.insert(guid) {
            return false;
        }
        let Some(file) = library.get(guid) else {
            return false;
        };
        let Some(root) = file.nodes.iter().find(|node| node.parent.is_none()) else {
            return false;
        };
        let Some(prefab) = &root.prefab else {
            return false;
        };
        guid = prefab.guid;
    }
}

/// Resolve one prefab definition through the same single-root wrapper the
/// baseline and export use, carrying `base_row_components` on the root.
fn resolve_instance_definition(
    library: &PrefabLibrary,
    guid: AssetGuid,
    root_source_id: u32,
    root_name: &str,
    base_row_components: &Map<String, Value>,
) -> Option<InstanceResolution> {
    prefab_root_id(library.get(guid)?)?;
    let wrapper_id = if root_source_id == 0 {
        1
    } else {
        root_source_id
    };
    let mut wrapper = SceneFile::new(SceneKind::Scene);
    wrapper.next_local_id = wrapper_id.saturating_add(1);
    wrapper.nodes.push(SceneNode {
        id: wrapper_id,
        parent: None,
        order: 0,
        name: root_name.to_owned(),
        visible: true,
        locked: false,
        components: base_row_components.clone(),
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
    let resolved = wrapper.resolve(AssetGuid::nil(), library).ok()?;
    let root_local_id = *resolved.roots.first()?;
    let nodes_by_local: BTreeMap<u32, &ResolvedNode> = resolved
        .nodes
        .iter()
        .map(|node| (node.local_id, node))
        .collect();
    let mut blocked_below: BTreeMap<u32, bool> = BTreeMap::new();
    let mut root_node = None;
    let mut eligible = BTreeMap::new();
    for node in &resolved.nodes {
        let blocked = match node.parent {
            Some(parent) if parent != root_local_id => {
                let parent_blocked = blocked_below.get(&parent).copied().unwrap_or(false);
                let parent_instance = nodes_by_local
                    .get(&parent)
                    .is_some_and(|parent_node| parent_node.instance_of.is_some());
                parent_blocked || parent_instance
            }
            _ => false,
        };
        blocked_below.insert(node.local_id, blocked);
        if node.local_id == root_local_id {
            root_node = Some(node.clone());
        } else if node.source_asset == guid && !blocked {
            eligible.insert(node.source_id, node.clone());
        }
    }
    Some(InstanceResolution {
        root_local_id,
        root_node: root_node?,
        eligible,
        all_nodes: resolved.nodes,
    })
}

/// Components of the declaring row of an instance root when that row names
/// the same prefab GUID; empty otherwise.
fn declaring_row_components(
    scene_source: Option<&SceneFile>,
    scene_asset: AssetGuid,
    library: &PrefabLibrary,
    root_meta: &SceneNodeMeta,
    guid: AssetGuid,
) -> Map<String, Value> {
    let row = if root_meta.source_asset == scene_asset {
        scene_source.and_then(|file| file.node(root_meta.source_id))
    } else {
        library
            .get(root_meta.source_asset)
            .and_then(|file| file.node(root_meta.source_id))
    };
    row.filter(|row| {
        row.prefab
            .as_ref()
            .is_some_and(|prefab| prefab.guid == guid)
    })
    .map(|row| row.components.clone())
    .unwrap_or_default()
}

/// The declaring row's prefab reference for an instance root when it names
/// the same prefab GUID.
fn declaring_row_prefab(
    scene_source: Option<&SceneFile>,
    scene_asset: AssetGuid,
    old_library: &PrefabLibrary,
    new_library: &PrefabLibrary,
    root_meta: &SceneNodeMeta,
    guid: AssetGuid,
) -> Option<PrefabRef> {
    let row = if root_meta.source_asset == scene_asset {
        scene_source.and_then(|file| file.node(root_meta.source_id))
    } else {
        new_library
            .get(root_meta.source_asset)
            .or_else(|| old_library.get(root_meta.source_asset))
            .and_then(|file| file.node(root_meta.source_id))
    }?;
    row.prefab
        .as_ref()
        .filter(|prefab| prefab.guid == guid)
        .cloned()
}

/// One matched node update: the live entity, its old baseline definition (when
/// the old prefab had the same prefab-local id) and its new definition.
struct MatchedUpdate {
    entity: Entity,
    old: Option<ResolvedNode>,
    new: ResolvedNode,
    internal: bool,
    structural_added: BTreeSet<String>,
    structural_removed: BTreeSet<String>,
}

/// Where a matched internal node's new definition places its parent.
enum ParentTarget {
    /// The live instance root.
    Root,
    /// A matched live entity already known before the apply.
    Entity(Entity),
    /// A node the merge adds in this plan, keyed by its prefab-local source id.
    AddedSource(u32),
}

/// One matched internal node to move under its new definition's parent.
struct ReparentTask {
    entity: Entity,
    source_id: u32,
    target: ParentTarget,
    depth: usize,
}

/// One new subtree to spawn under an existing live parent entity.
struct AddedSubtree {
    parent: Entity,
    scene: ResolvedScene,
    root_local: u32,
}

/// One instance's merge plan, computed before the world is touched.
struct InstancePlan {
    root: Entity,
    updates: Vec<MatchedUpdate>,
    reparent: Vec<ReparentTask>,
    added: Vec<AddedSubtree>,
    removed: Vec<(Entity, u32)>,
}

/// Build the new subtree rooted at `root_local` from a resolved prefab
/// definition, remapping local ids densely from 1. Nodes in `skip_roots` and
/// their descendants are left out: they are backed by matched live entities
/// the merge updates in place instead of spawning.
fn resolved_subtree(
    all_nodes: &[ResolvedNode],
    root_local: u32,
    root_local_id_of_definition: u32,
    skip_roots: &BTreeSet<u32>,
) -> Option<ResolvedScene> {
    let by_local: BTreeMap<u32, &ResolvedNode> =
        all_nodes.iter().map(|node| (node.local_id, node)).collect();
    let mut keep: BTreeSet<u32> = BTreeSet::new();
    for node in all_nodes {
        let mut current = Some(node.local_id);
        let mut seen = BTreeSet::new();
        while let Some(local) = current {
            if !seen.insert(local) {
                break;
            }
            if skip_roots.contains(&local) {
                break;
            }
            if local == root_local {
                keep.insert(node.local_id);
                break;
            }
            if local == root_local_id_of_definition {
                break;
            }
            current = by_local.get(&local).and_then(|entry| entry.parent);
        }
    }
    if !keep.contains(&root_local) {
        return None;
    }
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    for (offset, node) in all_nodes
        .iter()
        .filter(|node| keep.contains(&node.local_id))
        .enumerate()
    {
        let id = u32::try_from(offset).ok()?.checked_add(1)?;
        remap.insert(node.local_id, id);
    }
    let mut nodes = Vec::with_capacity(remap.len());
    for node in all_nodes
        .iter()
        .filter(|node| keep.contains(&node.local_id))
    {
        let mut next = node.clone();
        next.local_id = *remap.get(&node.local_id)?;
        next.parent = if node.local_id == root_local {
            None
        } else {
            Some(*remap.get(&node.parent?)?)
        };
        nodes.push(next);
    }
    Some(ResolvedScene {
        nodes,
        roots: vec![*remap.get(&root_local)?],
        warnings: Vec::new(),
    })
}

fn live_component_leaves(
    world: &World,
    registry: &ComponentRegistry,
    entity: Entity,
) -> BTreeMap<&'static str, Leaves> {
    let mut out = BTreeMap::new();
    let Ok(entity_ref) = world.get_entity(entity) else {
        return out;
    };
    for spec in scene_runtime::component_specs() {
        let Some(descriptor) = registry.get(spec.id) else {
            continue;
        };
        let Some(raw) = (descriptor.read)(world, &entity_ref) else {
            continue;
        };
        out.insert(spec.id, writable_leaves(registry, spec.id, raw));
    }
    out
}

fn user_field_entries(world: &World, entity: Entity) -> UserFieldEntries {
    world
        .get::<UserFields>(entity)
        .map(|fields| fields.entries.clone())
        .unwrap_or_default()
}

fn user_entries_equal(a: &UserFieldEntries, b: &UserFieldEntries) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().all(|(schema, fields)| {
        b.get(schema).is_some_and(|other| {
            fields.len() == other.len()
                && fields.iter().all(|(field, value)| {
                    other
                        .get(field)
                        .is_some_and(|other_value| user_values_equal(value, other_value))
                })
        })
    })
}

/// Whether a despawn of `entity` would take a scene-declared node with it.
fn owns_scene_declared_descendant(world: &World, entity: Entity, scene_asset: AssetGuid) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<Entity> = world
        .get::<Children>(entity)
        .map(|children| children.iter().collect())
        .unwrap_or_default();
    while let Some(current) = stack.pop() {
        if !seen.insert(current) {
            continue;
        }
        if let Some(meta) = world.get::<SceneNodeMeta>(current) {
            if meta.source_asset == scene_asset {
                return true;
            }
        }
        if let Some(children) = world.get::<Children>(current) {
            stack.extend(children.iter());
        }
    }
    false
}

/// Merge one matched node's live components with the new prefab definition:
/// leaves whose live value differs from the old baseline stay, every other leaf
/// takes the new default. Returns whether the live entity changed.
fn apply_matched_node(
    world: &mut World,
    registry: &ComponentRegistry,
    update: &MatchedUpdate,
    guid: AssetGuid,
    warnings: &mut Vec<String>,
) -> bool {
    let entity = update.entity;
    let old = update.old.as_ref();
    let new = &update.new;
    let internal = update.internal;
    if world.get_entity(entity).is_err() {
        return false;
    }
    let old_loaded =
        old.map(|node| scene_runtime::load_node_state(&node.components, node.source_id));
    let new_loaded = scene_runtime::load_node_state(&new.components, new.source_id);
    let live_leaves = live_component_leaves(world, registry, entity);
    let mut changed = false;

    let marker_removed: BTreeSet<String> = world
        .get::<PrefabRemovedComponents>(entity)
        .map(|marker| marker.0.iter().cloned().collect())
        .unwrap_or_default();
    for spec in scene_runtime::component_specs() {
        let Some(descriptor) = registry.get(spec.id) else {
            continue;
        };
        let old_state = old_loaded.as_ref().and_then(|loaded| loaded.state(spec.id));
        let new_state = new_loaded.state(spec.id);
        let structurally_removed =
            update.structural_removed.contains(spec.id) || marker_removed.contains(spec.id);
        let live_added = old_state.is_none() && live_leaves.contains_key(spec.id);
        let structurally_added = update.structural_added.contains(spec.id) || live_added;
        match new_state {
            None => {
                if structurally_added {
                    // An added component is not removed by a prefab change.
                } else if old_state.is_some() && live_leaves.contains_key(spec.id) {
                    if let Some(remove) = descriptor.remove {
                        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
                            remove(&mut entity_mut);
                            changed = true;
                        }
                    }
                }
            }
            Some(LoadedState::Degraded(_)) => {}
            Some(LoadedState::Parsed(new_leaves)) => {
                if structurally_removed || structurally_added {
                    // A removed component is not re-added and an added
                    // component keeps its live values across a prefab change.
                    continue;
                }
                if !live_leaves.contains_key(spec.id) {
                    let Some(insert) = descriptor.insert else {
                        continue;
                    };
                    let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
                        continue;
                    };
                    if insert(&mut entity_mut).is_err() {
                        continue;
                    }
                    changed = true;
                }
                let old_leaves: Option<Leaves> = match old_state {
                    Some(LoadedState::Parsed(leaves)) => Some(
                        leaves
                            .iter()
                            .map(|(path, value)| (*path, value.clone()))
                            .collect(),
                    ),
                    Some(LoadedState::Degraded(Some(leaves))) => Some(
                        leaves
                            .iter()
                            .map(|(path, value)| (*path, value.clone()))
                            .collect(),
                    ),
                    _ => None,
                };
                let live_map = live_leaves.get(spec.id);
                for (field, new_value) in new_leaves {
                    let field = *field;
                    if registry.leaf_kind(spec.id, field).is_err() {
                        continue;
                    }
                    let live_value = live_map.and_then(|leaves| leaves.get(field));
                    let desired = match (
                        old_leaves.as_ref().and_then(|leaves| leaves.get(field)),
                        live_value,
                    ) {
                        (Some(old_value), Some(live_value))
                            if !leaf_values_equal(live_value, old_value) =>
                        {
                            live_value.clone()
                        }
                        _ => new_value.clone(),
                    };
                    if live_value.is_some_and(|value| leaf_values_equal(value, &desired)) {
                        continue;
                    }
                    let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
                        continue;
                    };
                    if (descriptor.write)(&mut entity_mut, field, desired).is_ok() {
                        changed = true;
                    }
                }
            }
        }
    }

    if new_loaded.user_fields_degraded() {
        warnings.push(format!(
            "prefab {guid}: node {} UserFields block is malformed; live user fields kept",
            new.source_id
        ));
    } else {
        let old_fields = old_loaded
            .as_ref()
            .and_then(|loaded| loaded.user_fields())
            .cloned();
        let new_fields = new_loaded.user_fields().cloned();
        let user_removed = update.structural_removed.contains(USER_FIELDS_ID)
            || marker_removed.contains(USER_FIELDS_ID);
        let user_added = update.structural_added.contains(USER_FIELDS_ID)
            || (old_fields.is_none() && !user_field_entries(world, entity).is_empty());
        if (old_fields.is_some() || new_fields.is_some()) && !user_removed && !user_added {
            let live_fields = user_field_entries(world, entity);
            let mut desired: UserFieldEntries = BTreeMap::new();
            if let Some(new_fields) = &new_fields {
                for (schema, fields) in new_fields {
                    for (field, new_value) in fields {
                        let live_value = live_fields
                            .get(schema)
                            .and_then(|entries| entries.get(field));
                        let old_value = old_fields
                            .as_ref()
                            .and_then(|entries| entries.get(schema))
                            .and_then(|entries| entries.get(field));
                        let chosen = match (old_value, live_value) {
                            (Some(old_value), Some(live_value))
                                if !user_values_equal(live_value, old_value) =>
                            {
                                live_value.clone()
                            }
                            _ => new_value.clone(),
                        };
                        desired
                            .entry(schema.clone())
                            .or_default()
                            .insert(field.clone(), chosen);
                    }
                }
            }
            if desired.is_empty() {
                if !live_fields.is_empty() {
                    if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
                        entity_mut.remove::<UserFields>();
                        changed = true;
                    }
                }
            } else if !user_entries_equal(&desired, &live_fields) {
                if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
                    entity_mut.insert(UserFields { entries: desired });
                    changed = true;
                }
            }
        }
    }

    if internal {
        if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(entity) {
            if meta.name != new.name
                || meta.order != new.order
                || meta.visible != new.visible
                || meta.locked != new.locked
            {
                meta.name.clone_from(&new.name);
                meta.order = new.order;
                meta.visible = new.visible;
                meta.locked = new.locked;
                changed = true;
            }
        }
    }
    changed
}

/// Depth of every node in a resolved prefab tree, root at depth 0.
fn resolved_depths(all_nodes: &[ResolvedNode]) -> BTreeMap<u32, usize> {
    let by_local: BTreeMap<u32, &ResolvedNode> =
        all_nodes.iter().map(|node| (node.local_id, node)).collect();
    let mut depths = BTreeMap::new();
    for node in all_nodes {
        let mut depth = 0usize;
        let mut current = node.parent;
        let mut seen = BTreeSet::new();
        while let Some(local) = current {
            if !seen.insert(local) {
                break;
            }
            depth += 1;
            current = by_local.get(&local).and_then(|parent| parent.parent);
        }
        depths.insert(node.local_id, depth);
    }
    depths
}

/// Where a matched internal node's new definition places its parent.
fn merge_parent_target(
    guid: AssetGuid,
    new_node: &ResolvedNode,
    root_local_id: u32,
    nodes_by_local: &BTreeMap<u32, &ResolvedNode>,
    live: &BTreeMap<u32, Entity>,
    added_sources: &BTreeSet<u32>,
) -> Option<ParentTarget> {
    let parent_local = new_node.parent?;
    if parent_local == root_local_id {
        return Some(ParentTarget::Root);
    }
    let parent = *nodes_by_local.get(&parent_local)?;
    if parent.source_asset != guid {
        return None;
    }
    if let Some(&entity) = live.get(&parent.source_id) {
        Some(ParentTarget::Entity(entity))
    } else if added_sources.contains(&parent.source_id) {
        Some(ParentTarget::AddedSource(parent.source_id))
    } else {
        None
    }
}

/// Whether `candidate` sits on `ancestor`'s live `ChildOf` chain (cycle guarded).
fn is_descendant_of(world: &World, ancestor: Entity, candidate: Entity) -> bool {
    let mut current = Some(candidate);
    let mut seen = BTreeSet::new();
    while let Some(entity) = current {
        if entity == ancestor {
            return true;
        }
        if !seen.insert(entity) {
            return false;
        }
        current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    }
    false
}

/// Spawn one remapped subtree under `parent`, allocating unique local ids from
/// `next_local_id` and attaching its root. Returns the spawn report and the
/// spawned root entity when it exists.
fn spawn_added_subtree(
    world: &mut World,
    parent: Entity,
    mut added: AddedSubtree,
    next_local_id: &mut u32,
    serials: &mut OrderSerialAllocator,
) -> (scene_runtime::SpawnedScene, Option<Entity>) {
    let base = *next_local_id;
    let offset = base.saturating_sub(1);
    let node_count = added.scene.nodes.len() as u32;
    let root_local = added.root_local.saturating_add(offset);
    for node in &mut added.scene.nodes {
        node.local_id = node.local_id.saturating_add(offset);
        node.parent = node.parent.map(|parent| parent.saturating_add(offset));
    }
    *next_local_id = next_local_id.saturating_add(node_count);
    let spawned =
        scene_runtime::spawn_resolved_scene_with_parent(world, &added.scene, serials, Some(parent));
    let root_entity = spawned.by_local_id.get(&root_local).copied();
    if let Some(root_entity) = root_entity {
        if let Ok(mut entity_mut) = world.get_entity_mut(root_entity) {
            entity_mut.insert(ChildOf(parent));
        }
    }
    (spawned, root_entity)
}

/// Raise the world's generated local-id high-water mark after a merge spawned
/// new nodes, so a later save never refuses the freshly allocated ids.
fn raise_local_id_allocator(world: &mut World, next_local_id: u32) {
    let current = world
        .get_resource::<LocalIdAllocator>()
        .map(|allocator| allocator.next)
        .unwrap_or(1);
    if next_local_id > current {
        world.insert_resource(LocalIdAllocator {
            next: next_local_id,
        });
    }
}

/// Pick up the live authoring components of the instance root after a rebuild
/// and mirror the resolved root's cells when the root is a tile or collision
/// layer.
fn install_root_cells(world: &mut World, entity: Entity, cells: Option<&Value>) {
    let kind = if world.get::<TileLayer>(entity).is_some() {
        Some(LayerKind::Tile)
    } else if world.get::<TerrainLayer>(entity).is_some() {
        Some(LayerKind::Terrain)
    } else if world.get::<CollisionLayer>(entity).is_some() {
        Some(LayerKind::Collision)
    } else {
        None
    };
    let Some(kind) = kind else {
        return;
    };
    let expected = scene_runtime::nearest_tilemap_entity(world, entity)
        .and_then(|tilemap| world.get::<Tilemap>(tilemap).copied())
        .map(|tilemap| tilemap.cell_count());
    let Some(expected) = expected else {
        return;
    };
    let dense = match cells {
        None => Some(DenseCells::empty(kind, expected)),
        Some(Value::String(text)) => match kind {
            LayerKind::Tile => parse_tile_cells(text, expected).ok().map(DenseCells::Tile),
            LayerKind::Terrain => parse_terrain_cells(text, expected)
                .ok()
                .map(DenseCells::Terrain),
            LayerKind::Collision => parse_collision_cells(text, expected)
                .ok()
                .map(DenseCells::Collision),
        },
        Some(_) => None,
    };
    if let Some(dense) = dense {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            match dense {
                DenseCells::Tile(values) => {
                    entity_mut.insert(TileCells(values));
                }
                DenseCells::Terrain(values) => {
                    entity_mut.insert(TerrainCells(values));
                }
                DenseCells::Collision(values) => {
                    entity_mut.insert(CollisionCells(values));
                }
            }
        }
    }
}

/// Live prefab-owned descendants of `root` (nodes whose declaring asset is not
/// the open scene asset).
fn prefab_owned_descendants(world: &World, root: Entity, scene_asset: AssetGuid) -> Vec<Entity> {
    let mut out = Vec::new();
    let mut stack: Vec<Entity> = world
        .get::<Children>(root)
        .map(|children| children.iter().collect())
        .unwrap_or_default();
    while let Some(entity) = stack.pop() {
        if world
            .get::<SceneNodeMeta>(entity)
            .is_some_and(|meta| meta.source_asset != scene_asset)
        {
            out.push(entity);
        }
        if let Some(children) = world.get::<Children>(entity) {
            stack.extend(children.iter());
        }
    }
    out.sort_unstable_by_key(|entity| entity.to_bits());
    out
}

/// Reattach scene-declared nodes that live under one of the prefab-owned
/// subtrees about to be replaced to `root`, so replacing the subtree keeps
/// them alive.
fn detach_scene_descendants(
    world: &mut World,
    top_prefab: &[Entity],
    root: Entity,
    scene_asset: AssetGuid,
) {
    for &top in top_prefab {
        let mut stack = vec![top];
        while let Some(entity) = stack.pop() {
            let children: Vec<Entity> = world
                .get::<Children>(entity)
                .map(|children| children.to_vec())
                .unwrap_or_default();
            for child in children {
                let Some(meta) = world.get::<SceneNodeMeta>(child) else {
                    continue;
                };
                if meta.source_asset == scene_asset {
                    if let Ok(mut entity_mut) = world.get_entity_mut(child) {
                        entity_mut.insert(ChildOf(root));
                    }
                } else {
                    stack.push(child);
                }
            }
        }
    }
}

struct RebuildPlan {
    root: Entity,
    root_meta: SceneNodeMeta,
    resolved: ResolvedScene,
    root_local: u32,
}

impl EngineWorld {
    /// Rebuild live instances of a prefab definition that just returned to the
    /// library (the old definition is gone): each live instance root is reset
    /// from its declaring row's recorded overrides applied on top of the new
    /// definition, the same result reopening the scene gives.
    fn rebuild_missing_prefab_instances(
        &mut self,
        guid: AssetGuid,
        old_library: &PrefabLibrary,
        new_library: &PrefabLibrary,
    ) -> PrefabMergeReport {
        let scene_asset = self.scene_asset();
        let mut roots: Vec<(Entity, SceneNodeMeta)> = Vec::new();
        if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(self.world()) {
            for (entity, meta) in query.iter_manual(self.world()) {
                if meta.instance_of == Some(guid) {
                    roots.push((entity, meta.clone()));
                }
            }
        }
        if roots.is_empty() {
            return PrefabMergeReport::default();
        }
        roots.sort_by_key(|(entity, _)| entity.to_bits());

        let mut warnings = Vec::new();
        let mut plans = Vec::with_capacity(roots.len());
        for (root, root_meta) in roots {
            let row = if root_meta.source_asset == scene_asset {
                self.scene_source()
                    .and_then(|file| file.node(root_meta.source_id))
                    .cloned()
            } else {
                new_library
                    .get(root_meta.source_asset)
                    .or_else(|| old_library.get(root_meta.source_asset))
                    .and_then(|file| file.node(root_meta.source_id))
                    .cloned()
            };
            let Some(mut row) = row else {
                warnings.push(format!(
                    "prefab {guid}: instance node {} has no declaring row; live instance kept",
                    root_meta.source_id
                ));
                continue;
            };
            if !row
                .prefab
                .as_ref()
                .is_some_and(|prefab| prefab.guid == guid)
            {
                warnings.push(format!(
                    "prefab {guid}: instance node {} declaring row names another prefab; live instance kept",
                    root_meta.source_id
                ));
                continue;
            }
            if root_meta.source_id == 0 {
                warnings.push(format!(
                    "prefab {guid}: instance node 0 cannot be rebuilt; live instance kept"
                ));
                continue;
            }
            row.id = root_meta.source_id;
            row.parent = None;
            row.name.clone_from(&root_meta.name);
            row.order = root_meta.order;
            row.visible = root_meta.visible;
            row.locked = root_meta.locked;
            let mut file = SceneFile::new(SceneKind::Scene);
            file.next_local_id = root_meta.source_id.saturating_add(1);
            file.nodes.push(row);
            let Ok(resolved) = file.resolve(root_meta.source_asset, new_library) else {
                warnings.push(format!(
                    "prefab {guid}: instance node {} cannot be rebuilt from the new definition; live instance kept",
                    root_meta.source_id
                ));
                continue;
            };
            let Some(&root_local) = resolved.roots.first() else {
                warnings.push(format!(
                    "prefab {guid}: instance node {} rebuilt without a root; live instance kept",
                    root_meta.source_id
                ));
                continue;
            };
            plans.push(RebuildPlan {
                root,
                root_meta,
                resolved,
                root_local,
            });
        }
        if plans.is_empty() {
            return PrefabMergeReport {
                instances: 0,
                warnings,
            };
        }

        let world = self.world_mut();
        let mut next_local_id = {
            let world_ref: &World = world;
            QueryState::<&SceneNodeMeta>::try_new(world_ref)
                .map(|query| {
                    query
                        .iter_manual(world_ref)
                        .map(|meta| meta.local_id)
                        .max()
                        .unwrap_or(0)
                        .saturating_add(1)
                })
                .unwrap_or(1)
        };
        let mut serials = world
            .get_resource_mut::<OrderSerialAllocator>()
            .map(|mut allocator| std::mem::take(&mut *allocator))
            .unwrap_or_default();
        let mut any_changed = false;
        let mut spawned_any = false;
        let mut rebuilt = 0usize;
        for plan in plans {
            if world.get_entity(plan.root).is_err() {
                continue;
            }
            let Some(root_node) = plan
                .resolved
                .nodes
                .iter()
                .find(|node| node.local_id == plan.root_local)
                .cloned()
            else {
                continue;
            };
            let loaded = scene_runtime::load_node_state(&root_node.components, root_node.source_id);
            let live_user_fields = world.get::<UserFields>(plan.root).cloned();
            if let Ok(mut entity_mut) = world.get_entity_mut(plan.root) {
                scene_runtime::reset_entity_to_loaded(&mut entity_mut, &loaded);
                if root_node.removed_components.is_empty() {
                    entity_mut.remove::<PrefabRemovedComponents>();
                } else {
                    entity_mut.insert(PrefabRemovedComponents(
                        root_node.removed_components.iter().cloned().collect(),
                    ));
                }
            }
            if loaded.user_fields_degraded() {
                warnings.push(format!(
                    "prefab {guid}: node {} UserFields block is malformed; live user fields kept",
                    root_node.source_id
                ));
                if let Some(fields) = live_user_fields {
                    if !fields.entries.is_empty() {
                        if let Ok(mut entity_mut) = world.get_entity_mut(plan.root) {
                            entity_mut.insert(fields);
                        }
                    }
                }
            }
            install_root_cells(world, plan.root, root_node.cells.as_ref());
            if let Some(mut meta) = world.get_mut::<SceneNodeMeta>(plan.root) {
                meta.name.clone_from(&root_node.name);
                meta.order = root_node.order;
                meta.visible = root_node.visible;
                meta.locked = root_node.locked;
                meta.source_asset = plan.root_meta.source_asset;
                meta.source_id = plan.root_meta.source_id;
                meta.local_id = plan.root_meta.local_id;
                meta.instance_of = Some(guid);
            }

            let old_prefab = prefab_owned_descendants(world, plan.root, scene_asset);
            let old_set: BTreeSet<Entity> = old_prefab.iter().copied().collect();
            let mut top_old: Vec<Entity> = old_prefab
                .into_iter()
                .filter(|entity| {
                    !world
                        .get::<ChildOf>(*entity)
                        .map(ChildOf::parent)
                        .is_some_and(|parent| old_set.contains(&parent))
                })
                .collect();
            top_old.sort_by_key(|entity| entity.to_bits());
            detach_scene_descendants(world, &top_old, plan.root, scene_asset);
            for entity in top_old {
                if world.get_entity(entity).is_ok() {
                    if let Ok(entity_mut) = world.get_entity_mut(entity) {
                        entity_mut.despawn();
                    }
                }
            }

            let top_children: Vec<u32> = plan
                .resolved
                .nodes
                .iter()
                .filter(|node| node.parent == Some(plan.root_local))
                .map(|node| node.local_id)
                .collect();
            for child_local in top_children {
                let Some(scene) = resolved_subtree(
                    &plan.resolved.nodes,
                    child_local,
                    plan.root_local,
                    &BTreeSet::new(),
                ) else {
                    continue;
                };
                let root_local = scene.roots.first().copied().unwrap_or(1);
                let added = AddedSubtree {
                    parent: plan.root,
                    scene,
                    root_local,
                };
                let (spawned, root_entity) =
                    spawn_added_subtree(world, plan.root, added, &mut next_local_id, &mut serials);
                if root_entity.is_some() {
                    spawned_any = true;
                }
                for warning in spawned.warnings {
                    warnings.push(warning.to_string());
                }
            }
            crate::edit::refresh_node_visibility(world, plan.root);
            any_changed = true;
            rebuilt += 1;
        }
        world.insert_resource(serials);
        if spawned_any {
            raise_local_id_allocator(world, next_local_id);
        }
        if any_changed {
            propagate_transforms(world);
        }
        PrefabMergeReport {
            instances: rebuilt,
            warnings,
        }
    }

    /// Merge one prefab definition change into the authoring world.
    ///
    /// For every live instance root whose `instance_of` is `guid` (nested
    /// inside another prefab included), nodes pair old and new definitions by
    /// prefab-local id: matched nodes take each new leaf default unless the
    /// live leaf differs from the old baseline, matched nodes move under their
    /// new definition's parent, added nodes are spawned under their matched
    /// parents, removed nodes are despawned, and scene-declared children of an
    /// instance root are left untouched. Live instances of a prefab that
    /// references `guid` (a variant, or a variant chain) merge the same way:
    /// leaves overriding the old base keep their live value while the rest
    /// take the new base default. A removed node with a scene-declared
    /// descendant is kept with one English warning. When the old definition is
    /// missing and the new one exists, live instances are rebuilt from their
    /// declaring row's recorded overrides on top of the new definition. A
    /// missing new or unresolvable definition leaves the world unchanged; input
    /// never panics.
    pub fn merge_prefab_instances(
        &mut self,
        registry: &ComponentRegistry,
        guid: AssetGuid,
        old_library: &PrefabLibrary,
        new_library: &PrefabLibrary,
    ) -> PrefabMergeReport {
        let Some(new_prefab) = new_library.get(guid) else {
            return PrefabMergeReport::default();
        };
        let Some(old_prefab) = old_library.get(guid) else {
            return self.rebuild_missing_prefab_instances(guid, old_library, new_library);
        };
        if old_prefab == new_prefab {
            return PrefabMergeReport::default();
        }
        let scene_asset = self.scene_asset();
        let mut roots: Vec<(Entity, SceneNodeMeta)> = Vec::new();
        if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(self.world()) {
            for (entity, meta) in query.iter_manual(self.world()) {
                if meta.instance_of.is_some_and(|instance_guid| {
                    prefab_variant_chain_reaches(new_library, instance_guid, guid)
                }) {
                    roots.push((entity, meta.clone()));
                }
            }
        }
        if roots.is_empty() {
            return PrefabMergeReport::default();
        }
        roots.sort_by_key(|(entity, _)| entity.to_bits());

        // Plan every instance before mutating anything: an unresolvable
        // baseline leaves the world byte-for-byte unchanged.
        let mut plans = Vec::with_capacity(roots.len());
        for (root, root_meta) in &roots {
            let root = *root;
            let old_base = declaring_row_components(
                self.scene_source(),
                scene_asset,
                old_library,
                root_meta,
                guid,
            );
            let new_base = declaring_row_components(
                self.scene_source(),
                scene_asset,
                new_library,
                root_meta,
                guid,
            );
            let Some(old_res) = resolve_instance_definition(
                old_library,
                guid,
                root_meta.source_id,
                &root_meta.name,
                &old_base,
            ) else {
                return PrefabMergeReport {
                    instances: 0,
                    warnings: vec![format!(
                        "prefab {guid}: old definition for instance node {} cannot be resolved; live instances kept",
                        root_meta.source_id
                    )],
                };
            };
            let Some(new_res) = resolve_instance_definition(
                new_library,
                guid,
                root_meta.source_id,
                &root_meta.name,
                &new_base,
            ) else {
                return PrefabMergeReport {
                    instances: 0,
                    warnings: vec![format!(
                        "prefab {guid}: new definition for instance node {} cannot be resolved; live instances kept",
                        root_meta.source_id
                    )],
                };
            };
            let mut live = BTreeMap::new();
            collect_instance_candidates(self.world(), root, guid, &mut live);
            let nodes_by_local: BTreeMap<u32, &ResolvedNode> = new_res
                .all_nodes
                .iter()
                .map(|node| (node.local_id, node))
                .collect();
            let added_sources: BTreeSet<u32> = new_res
                .eligible
                .keys()
                .copied()
                .filter(|source_id| !live.contains_key(source_id))
                .collect();
            let depths = resolved_depths(&new_res.all_nodes);
            let row_prefab = declaring_row_prefab(
                self.scene_source(),
                scene_asset,
                old_library,
                new_library,
                root_meta,
                guid,
            );
            let root_key = new_library
                .get(guid)
                .or_else(|| old_library.get(guid))
                .and_then(prefab_root_id)
                .unwrap_or(0);
            let mut added_by_node: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
            let mut removed_by_node: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
            if let Some(prefab_ref) = &row_prefab {
                for entry in &prefab_ref.added_components {
                    added_by_node
                        .entry(entry.node)
                        .or_default()
                        .insert(entry.component.clone());
                }
                for entry in &prefab_ref.removed_components {
                    removed_by_node
                        .entry(entry.node)
                        .or_default()
                        .insert(entry.component.clone());
                }
            }
            let mut updates = Vec::new();
            updates.push(MatchedUpdate {
                entity: root,
                old: Some(old_res.root_node.clone()),
                new: new_res.root_node.clone(),
                internal: false,
                structural_added: added_by_node.get(&root_key).cloned().unwrap_or_default(),
                structural_removed: removed_by_node.get(&root_key).cloned().unwrap_or_default(),
            });
            let mut reparent = Vec::new();
            let mut removed = Vec::new();
            for (&source_id, &entity) in &live {
                if let Some(new_node) = new_res.eligible.get(&source_id) {
                    if let Some(target) = merge_parent_target(
                        guid,
                        new_node,
                        new_res.root_local_id,
                        &nodes_by_local,
                        &live,
                        &added_sources,
                    ) {
                        reparent.push(ReparentTask {
                            entity,
                            source_id,
                            target,
                            depth: depths.get(&new_node.local_id).copied().unwrap_or(0),
                        });
                    }
                    updates.push(MatchedUpdate {
                        entity,
                        old: old_res.eligible.get(&source_id).cloned(),
                        new: new_node.clone(),
                        internal: true,
                        structural_added: added_by_node
                            .get(&source_id)
                            .cloned()
                            .unwrap_or_default(),
                        structural_removed: removed_by_node
                            .get(&source_id)
                            .cloned()
                            .unwrap_or_default(),
                    });
                } else {
                    removed.push((entity, source_id));
                }
            }
            reparent.sort_by_key(|task| (task.depth, task.entity.to_bits(), task.source_id));
            // Nodes backed by live candidates are updated in place, never
            // spawned again as part of an added subtree.
            let matched_locals: BTreeSet<u32> = new_res
                .all_nodes
                .iter()
                .filter(|node| node.source_asset == guid && live.contains_key(&node.source_id))
                .map(|node| node.local_id)
                .collect();
            // Added definition nodes not backed by a live candidate; keep only
            // the topmost added node of each new subtree.
            let mut added = Vec::new();
            for (&source_id, new_node) in &new_res.eligible {
                if live.contains_key(&source_id) {
                    continue;
                }
                let mut current = new_node.parent;
                let mut ancestor_added = false;
                let mut seen = BTreeSet::new();
                while let Some(local) = current {
                    if !seen.insert(local) {
                        break;
                    }
                    if local == new_res.root_local_id {
                        break;
                    }
                    if let Some(ancestor) = nodes_by_local.get(&local) {
                        if ancestor.source_asset == guid {
                            if live.contains_key(&ancestor.source_id) {
                                break;
                            }
                            if added_sources.contains(&ancestor.source_id) {
                                ancestor_added = true;
                                break;
                            }
                        }
                        current = ancestor.parent;
                    } else {
                        break;
                    }
                }
                if ancestor_added {
                    continue;
                }
                let parent_local = new_node.parent;
                let parent_entity = match parent_local {
                    Some(local) if local == new_res.root_local_id => Some(root),
                    Some(local) => nodes_by_local.get(&local).and_then(|parent_node| {
                        if parent_node.source_asset == guid {
                            live.get(&parent_node.source_id).copied()
                        } else {
                            None
                        }
                    }),
                    None => Some(root),
                };
                let Some(parent_entity) = parent_entity else {
                    continue;
                };
                let Some(scene) = resolved_subtree(
                    &new_res.all_nodes,
                    new_node.local_id,
                    new_res.root_local_id,
                    &matched_locals,
                ) else {
                    continue;
                };
                let root_local = scene.roots.first().copied().unwrap_or(1);
                added.push(AddedSubtree {
                    parent: parent_entity,
                    scene,
                    root_local,
                });
            }
            // Removed candidates: only the topmost entity of each removed
            // subtree is despawned.
            let removed_entities: BTreeSet<Entity> =
                removed.iter().map(|(entity, _)| *entity).collect();
            let mut top_removed: Vec<(Entity, u32)> = removed
                .into_iter()
                .filter(|(entity, _)| {
                    !self
                        .world()
                        .get::<ChildOf>(*entity)
                        .map(ChildOf::parent)
                        .is_some_and(|parent| removed_entities.contains(&parent))
                })
                .collect();
            top_removed.sort_by_key(|(entity, _)| entity.to_bits());
            plans.push(InstancePlan {
                root,
                updates,
                reparent,
                added,
                removed: top_removed,
            });
        }

        let mut report = PrefabMergeReport {
            instances: plans.len(),
            warnings: Vec::new(),
        };
        let world = self.world_mut();
        let mut next_local_id = {
            let world_ref: &World = world;
            QueryState::<&SceneNodeMeta>::try_new(world_ref)
                .map(|query| {
                    query
                        .iter_manual(world_ref)
                        .map(|meta| meta.local_id)
                        .max()
                        .unwrap_or(0)
                        .saturating_add(1)
                })
                .unwrap_or(1)
        };
        let mut serials = world
            .get_resource_mut::<OrderSerialAllocator>()
            .map(|mut allocator| std::mem::take(&mut *allocator))
            .unwrap_or_default();
        let mut any_changed = false;
        let mut spawned_any = false;
        for plan in plans {
            let mut changed = false;
            // Added nodes first: matched nodes can be reparented under them.
            let mut added_by_source: BTreeMap<u32, Entity> = BTreeMap::new();
            for added in plan.added {
                if world.get_entity(added.parent).is_err() {
                    continue;
                }
                let (spawned, root_entity) = spawn_added_subtree(
                    world,
                    added.parent,
                    added,
                    &mut next_local_id,
                    &mut serials,
                );
                if root_entity.is_some() {
                    changed = true;
                    spawned_any = true;
                }
                for entity in spawned.by_local_id.values() {
                    if let Some(meta) = world.get::<SceneNodeMeta>(*entity) {
                        if meta.source_asset == guid {
                            added_by_source.insert(meta.source_id, *entity);
                        }
                    }
                }
                for warning in spawned.warnings {
                    report.warnings.push(warning.to_string());
                }
            }
            // Matched nodes take their new definition's parent before any
            // removed ancestor is despawned.
            for task in &plan.reparent {
                if world.get_entity(task.entity).is_err() {
                    continue;
                }
                let target = match task.target {
                    ParentTarget::Root => Some(plan.root),
                    ParentTarget::Entity(entity) => Some(entity),
                    ParentTarget::AddedSource(source_id) => {
                        added_by_source.get(&source_id).copied()
                    }
                };
                let Some(target) = target else {
                    continue;
                };
                if target == task.entity || is_descendant_of(world, task.entity, target) {
                    report.warnings.push(format!(
                        "prefab {guid}: node {} parent change would create a cycle; kept in place",
                        task.source_id
                    ));
                    continue;
                }
                let current_parent = world.get::<ChildOf>(task.entity).map(ChildOf::parent);
                if current_parent == Some(target) {
                    continue;
                }
                if let Ok(mut entity_mut) = world.get_entity_mut(task.entity) {
                    entity_mut.insert(ChildOf(target));
                    changed = true;
                }
            }
            for update in &plan.updates {
                changed |= apply_matched_node(world, registry, update, guid, &mut report.warnings);
            }
            // Removals last: children moved out by the reparent step survive.
            // Scene-declared children under a removed prefab node move up to
            // the instance root instead of refusing the removal.
            for (entity, _source_id) in plan.removed {
                if world.get_entity(entity).is_err() {
                    continue;
                }
                if owns_scene_declared_descendant(world, entity, scene_asset) {
                    detach_scene_descendants(world, &[entity], plan.root, scene_asset);
                }
                if let Ok(entity_mut) = world.get_entity_mut(entity) {
                    entity_mut.despawn();
                    changed = true;
                }
            }
            if changed {
                any_changed = true;
                crate::edit::refresh_node_visibility(world, plan.root);
            }
        }
        world.insert_resource(serials);
        if spawned_any {
            raise_local_id_allocator(world, next_local_id);
        }
        if any_changed {
            propagate_transforms(world);
        }
        report
    }
}
