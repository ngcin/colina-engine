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
use std::sync::Arc;

use bevy_ecs::prelude::*;
use bevy_ecs::world::EntityRef;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::component::{ComponentRegistry, FieldValue};
use crate::components::{
    parse_collision_cells, parse_tile_cells, CollisionCells, CollisionLayer, DenseCells, LayerKind,
    TileCells, TileLayer, Tilemap, UserFields, UserValue,
};
use crate::edit::EditError;
use crate::identity::{AssetGuid, EntityHandle, OrderSerial};
use crate::pick::{handle_of, resolve_handle, resolve_handle_in};
use crate::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, ResolvedNode, SceneError, SceneFile,
    SceneKind, SceneNode,
};
use crate::scene_runtime::{
    self, is_prefab_internal, LoadedState, SceneAsset, SceneNodeMeta, USER_FIELDS_ID,
};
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
    let new_nodes: Vec<NewNodeRow> = collect_new_nodes(world, asset, &source_ids)
        .into_iter()
        .filter(|row| !deleted.contains(&row.id))
        .collect();
    let new_ids: BTreeSet<u32> = new_nodes.iter().map(|row| row.id).collect();
    let exported_ids: BTreeSet<u32> = source_ids.iter().chain(new_ids.iter()).copied().collect();
    let mut warnings = Vec::new();

    for node in &mut file.nodes {
        if node.prefab.is_some() {
            let Some(entity) = resolve_handle_in(world, asset, EntityHandle::Local(node.id)) else {
                continue;
            };
            let Ok(entity_ref) = world.get_entity(entity) else {
                continue;
            };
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
                instance_row_update(
                    world,
                    registry,
                    &store.library,
                    entity,
                    prefab_guid,
                    &node.components,
                    declared,
                )
            });
            match update {
                Some(update) => {
                    node.components = update.components;
                    if let Some(prefab_ref) = node.prefab.as_mut() {
                        prefab_ref.overrides =
                            merge_overrides(&prefab_ref.overrides, update.overrides);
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
            });
            let (components, overrides, warning) = match update {
                Some(update) => (update.components, update.overrides, None),
                None => (
                    Map::new(),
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
    let allocator_next = world
        .get_resource::<LocalIdAllocator>()
        .copied()
        .unwrap_or_default()
        .next;
    file.next_local_id = file
        .next_local_id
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
    let next_local_id = u32::try_from(count)
        .ok()
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| EditError::Write("export_subtree is too large".to_owned()))?;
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
    file.next_local_id = next_local_id;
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
            let (components, overrides) = match instance_row_update(
                world,
                registry,
                library,
                entity,
                guid,
                &base_components,
                declared_overrides,
            ) {
                Some(update) => {
                    let merged = if declared.is_some() {
                        merge_overrides(declared_overrides, update.overrides)
                    } else {
                        update.overrides
                    };
                    (update.components, merged)
                }
                // Prefab missing from the library: keep the source row's
                // declared overrides (when the GUID matches) instead of
                // emptying them; base components stay as written.
                None => (base_components, declared_overrides.to_vec()),
            };
            let prefab_extra = declared
                .map(|prefab| prefab.extra.clone())
                .unwrap_or_default();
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

    let mut baseline_ids: BTreeSet<&str> = BTreeSet::new();
    for spec in scene_runtime::component_specs() {
        if baseline_loaded.state(spec.id).is_some() {
            baseline_ids.insert(spec.id);
        }
    }
    if baseline_loaded.user_fields().is_some() {
        baseline_ids.insert(USER_FIELDS_ID);
    }
    let live_components = canonical_components(world, registry, &entity_ref);
    for (id, value) in live_components {
        if base.contains_key(&id) || baseline_ids.contains(id.as_str()) {
            continue;
        }
        base.insert(id, value);
    }

    let overrides = compute_instance_overrides(world, registry, library, root, guid, &base);
    Some(InstanceRowUpdate {
        components: base,
        overrides,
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
    /// exist in the baseline block. The same candidate and baseline helpers as
    /// [`instance_override_leaves`] keep "writable" equal to "the diff exports
    /// it".
    pub fn prefab_field_locked(&self, entity: Entity, component: &str, field: &str) -> bool {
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
        !matches!(loaded.state(component), Some(LoadedState::Parsed(_)))
    }

    /// Whether a world-position move of `entity` would write a `Transform`
    /// translation leaf the scene export drops. The viewport drag path checks
    /// this before rewriting the transform.
    pub fn prefab_translation_locked(&self, entity: Entity) -> bool {
        self.prefab_field_locked(entity, "Transform", "translation.x")
            || self.prefab_field_locked(entity, "Transform", "translation.y")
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
}

impl EngineWorld {
    /// Prefab state of the entity behind `handle`.
    ///
    /// `host_library` is the library the host currently holds: when it is a
    /// different library than the authoring world's store, the override
    /// difference is intersected with the host library's difference so a value
    /// the prefab just adopted no longer reads as an override. The export keeps
    /// using the authoring library.
    pub fn entity_prefab_state(
        &self,
        registry: &ComponentRegistry,
        handle: EntityHandle,
        host_library: Option<&PrefabLibrary>,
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
                        if let Some(host) = host_library {
                            let same_library = std::ptr::eq(Arc::as_ptr(&store.library), host);
                            if !same_library {
                                let host_keys: BTreeSet<(u32, String, String)> =
                                    if host.get(root_guid).is_some() {
                                        instance_override_entries(
                                            world,
                                            registry,
                                            host,
                                            root,
                                            root_guid,
                                            &base_row_components,
                                        )
                                        .into_iter()
                                        .map(|(_, leaf)| {
                                            (leaf.live.node, leaf.live.component, leaf.live.field)
                                        })
                                        .collect()
                                    } else {
                                        BTreeSet::new()
                                    };
                                leaves.retain(|(_, row)| {
                                    host_keys.contains(&(
                                        row.node,
                                        row.component.clone(),
                                        row.field.clone(),
                                    ))
                                });
                            }
                        }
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

/// Apply `leaves` to a `.prefab` document's text and return the new text
/// (pretty JSON plus one trailing newline).
///
/// The document must parse as a valid prefab with at least one leaf; every
/// leaf's recorded baseline must equal the value the disk document's baseline
/// resolves to, and the changed leaf must be writable on its target row. A row
/// carrying a `prefab` reference receives the leaf in its `prefab.overrides`
/// targeting the referenced prefab's root node; any other row receives it in
/// `row.components`. Any failure returns an English [`SceneError`] without
/// changing the caller's text: the work happens on a parsed copy.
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
    let Some((_, baseline)) = resolve_prefab_baseline(&check, guid, 1, "apply", &empty) else {
        return Err(SceneError::Json(
            "cannot resolve the prefab baseline".to_owned(),
        ));
    };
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
