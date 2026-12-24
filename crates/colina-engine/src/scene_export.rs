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
use serde_json::{Map, Value};

use crate::component::{ComponentRegistry, FieldValue};
use crate::components::{UserFields, UserValue};
use crate::identity::{AssetGuid, EntityHandle};
use crate::pick::resolve_handle_in;
use crate::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, ResolvedNode, SceneError, SceneFile,
    SceneKind, SceneNode,
};
use crate::scene_runtime::{self, LoadedState, SceneNodeMeta, USER_FIELDS_ID};
use crate::user::UserFieldEntries;
use crate::world::LocalIdAllocator;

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
            let store = world.get_resource::<PrefabStore>();
            match store {
                Some(store) if store.library.get(prefab_guid).is_some() => {
                    let computed = compute_instance_overrides(
                        world,
                        registry,
                        &store.library,
                        entity,
                        prefab_guid,
                        &node.components,
                    );
                    if let Some(prefab_ref) = node.prefab.as_mut() {
                        prefab_ref.overrides = merge_overrides(&prefab_ref.overrides, computed);
                    }
                }
                _ => {
                    warnings.push(format!(
                        "node {}: prefab {} is not loaded in the scene library; overrides kept as written",
                        node.id, prefab_guid
                    ));
                }
            }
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
            let store = world.get_resource::<PrefabStore>();
            let (prefab, warning) = match store {
                Some(store) if store.library.get(guid).is_some() => {
                    let overrides = compute_instance_overrides(
                        world,
                        registry,
                        &store.library,
                        row.entity,
                        guid,
                        &Map::new(),
                    );
                    (
                        PrefabRef {
                            guid,
                            overrides,
                            extra: Map::new(),
                        },
                        None,
                    )
                }
                _ => (
                    PrefabRef {
                        guid,
                        overrides: Vec::new(),
                        extra: Map::new(),
                    },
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
                components: Map::new(),
                prefab: Some(prefab),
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

/// Difference between one prefab instance's live leaves and the prefab's
/// defaults for the instance's own node set.
///
/// The baseline is the prefab expanded through its single-root wrapper with
/// `base_row_components` overlaid on the root. Only nodes the prefab declares
/// (`source_asset == guid`), reachable without crossing a nested instance root,
/// are candidates; root leaves whose component key appears in
/// `base_row_components` are skipped because the source row locks them. A GUID
/// missing from `library` answers an empty difference.
pub fn compute_instance_overrides(
    world: &World,
    registry: &ComponentRegistry,
    library: &PrefabLibrary,
    root: Entity,
    guid: AssetGuid,
    base_row_components: &Map<String, Value>,
) -> Vec<PropertyOverride> {
    let Some(prefab_file) = library.get(guid) else {
        return Vec::new();
    };
    let Some(root_meta) = world.get::<SceneNodeMeta>(root) else {
        return Vec::new();
    };
    let Some(prefab_root_id) = prefab_file
        .nodes
        .iter()
        .find(|node| node.parent.is_none())
        .map(|node| node.id)
    else {
        return Vec::new();
    };

    let mut live: BTreeMap<u32, Entity> = BTreeMap::new();
    live.insert(prefab_root_id, root);
    collect_instance_candidates(world, root, guid, &mut live);

    let wrapper_id = root_meta.source_id;
    let mut wrapper = SceneFile::new(SceneKind::Scene);
    wrapper.next_local_id = wrapper_id.saturating_add(1);
    wrapper.nodes.push(SceneNode {
        id: wrapper_id,
        parent: None,
        order: 0,
        name: root_meta.name.clone(),
        visible: true,
        locked: false,
        components: base_row_components.clone(),
        prefab: Some(PrefabRef {
            guid,
            overrides: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    });
    let Ok(resolved) = wrapper.resolve(AssetGuid::nil(), library) else {
        return Vec::new();
    };
    let Some(&root_local_id) = resolved.roots.first() else {
        return Vec::new();
    };
    let mut baseline: BTreeMap<u32, &ResolvedNode> = BTreeMap::new();
    for node in &resolved.nodes {
        if node.local_id == root_local_id {
            baseline.insert(prefab_root_id, node);
        } else if node.source_asset == guid {
            baseline.insert(node.source_id, node);
        }
    }

    let mut overrides = Vec::new();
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
                overrides.push(PropertyOverride {
                    node: node_key,
                    component: spec.id.to_owned(),
                    field: (*path).to_owned(),
                    value: scene_runtime::json_value(live_value),
                    extra: Map::new(),
                });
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
                overrides.push(PropertyOverride {
                    node: node_key,
                    component: USER_FIELDS_ID.to_owned(),
                    field: format!("{schema}.{field}"),
                    value: user_value_json(live_value),
                    extra: Map::new(),
                });
            }
        }
    }
    overrides.sort_by(|a, b| {
        (a.node, a.component.as_str(), a.field.as_str()).cmp(&(
            b.node,
            b.component.as_str(),
            b.field.as_str(),
        ))
    });
    overrides
}

/// Collect `root`'s eligible prefab-internal descendants into `out` keyed by
/// their prefab-file source id: nodes declared by `guid` whose ancestor path
/// up to `root` (exclusive) crosses no nested instance root.
fn collect_instance_candidates(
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
fn merge_overrides(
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
