//! Bulk world reads for hosts: the flat node table, one entity's component
//! values and the component-registry export.
//!
//! Everything is read in one pass and handed over as plain data (node rows,
//! component values, JSON text), so a host never walks the ECS entity by
//! entity. Reads borrow `&World` and never write; a broken parent link or a
//! stale child link degrades instead of panicking.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::*;
use schemars::JsonSchema;
use serde::Serialize;
use ts_rs::TS;

use crate::component::{ComponentCategory, ComponentRegistry, FieldKind, FieldSchema, FieldValue};
use crate::components::{UserFields, UserValue};
use crate::identity::{EntityHandle, EntityId, OrderSerial};
use crate::layers::LAYERS;
use crate::pick;
use crate::scene::SceneError;
use crate::scene_runtime::{PrefabRemovedComponents, SceneAsset, SceneLoadReport, SceneNodeMeta};
use crate::soa::StructureRev;

/// Which prefab role a node row plays in the open scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
#[serde(rename_all = "snake_case")]
pub enum NodePrefabRole {
    /// A scene row that instantiates a prefab.
    Instance,
    /// A node declared by a prefab rather than the scene (nested instance
    /// roots included).
    Internal,
}

/// The prefab role and declaring prefab GUID of one node row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
pub struct NodePrefab {
    pub role: NodePrefabRole,
    pub guid: String,
    /// Prefab GUID this row instantiates when it is a nested instance root;
    /// `None` on top-level instance roots and every other prefab row.
    pub instance: Option<String>,
}

/// One row of the flat node table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
pub struct NodeRow {
    /// Canonical handle text (`local:<id>` / `entity:<bits>`).
    pub handle: String,
    /// Parent handle text; a root (or a node whose parent is not a node)
    /// reports `null`.
    pub parent: Option<String>,
    /// Scene-file node name; a generated entity reports `null`.
    pub name: Option<String>,
    /// Entity kind (`player` / `monster` / `hitbox` / `other`).
    pub kind: &'static str,
    /// Authoring order; a generated node reports the maximum value and sorts
    /// last.
    pub order: u32,
    /// The node's own eye state; a generated entity is visible.
    pub visible: bool,
    /// The node's own lock state; a generated entity is unlocked.
    pub locked: bool,
    /// Direct child nodes of this row.
    pub children: u32,
    /// Prefab role and declaring GUID; `null` for scene-owned nodes.
    pub prefab: Option<NodePrefab>,
    /// Authoring-only removed prefab component ids (the restore records);
    /// empty for a node without structural removals.
    pub removed_components: Vec<String>,
}

/// One component's field values as read from a live entity.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema, TS)]
pub struct ComponentValues {
    /// Registered component id (e.g. `"Transform"`).
    pub id: String,
    /// Leaf path (`"translation.x"`) -> value; the outer `null` is the host's
    /// absent-value slot (a non-finite float serializes as `null`).
    pub fields: BTreeMap<String, Option<FieldValue>>,
}

/// One field of a user component as a host reads it: the value's kind word
/// (`number` / `boolean` / `string`, the script kind ids) and the bare value.
#[derive(Serialize)]
pub struct UserFieldValues {
    pub kind: &'static str,
    pub value: FieldValue,
}

/// One user schema attached to a live entity; `fields` keeps the component's
/// byte order.
#[derive(Serialize)]
pub struct UserSchemaValues {
    pub schema: String,
    pub fields: BTreeMap<String, UserFieldValues>,
}

/// Serialization-failure fallback: an empty node table.
const EMPTY_NODE_TABLE: &str = r#"{"revision":0,"nodes":[]}"#;

/// Serialization-failure fallback: no layers.
const EMPTY_LAYERS: &str = "[]";

/// Serialization-failure fallback: a successful load of no nodes.
const EMPTY_LOAD_REPORT: &str = r#"{"ok":true,"nodes":0,"warnings":[]}"#;

/// Serialization-failure fallback: a failed load with no detail.
const FAILED_LOAD: &str = r#"{"ok":false,"error":"scene load failed"}"#;

/// Flat node table in display order: DFS preorder, parents before children.
///
/// A node is every entity carrying an [`OrderSerial`] plus all of their
/// descendants along `Children` (a hitbox child has no serial). Siblings ascend
/// by authoring order, then creation serial, then entity bits, so the table
/// never depends on archetype iteration order.
pub fn node_rows(world: &World) -> Vec<NodeRow> {
    let mut nodes = collect_nodes(world);
    nodes.sort_by_key(|entity| node_key(world, *entity));
    let node_set: BTreeSet<Entity> = nodes.iter().copied().collect();

    let mut parent_of: BTreeMap<Entity, Entity> = BTreeMap::new();
    let mut children_of: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
    for &entity in &nodes {
        let Some(parent) = world.get::<ChildOf>(entity).map(ChildOf::parent) else {
            continue;
        };
        // A parent outside the node set (or a self-link) behaves as a root.
        if parent == entity || !node_set.contains(&parent) {
            continue;
        }
        parent_of.insert(entity, parent);
        children_of.entry(parent).or_default().push(entity);
    }
    for children in children_of.values_mut() {
        children.sort_by_key(|entity| node_key(world, *entity));
    }

    let mut rows = Vec::with_capacity(nodes.len());
    let mut visited: BTreeSet<Entity> = BTreeSet::new();
    let roots = nodes
        .iter()
        .copied()
        .filter(|entity| !parent_of.contains_key(entity));
    // Roots first, then anything unreachable (corrupt parent links, e.g. a
    // cycle) in key order: every node appears exactly once, and the visited
    // set keeps a cycle from looping forever.
    for seed in roots.chain(nodes.iter().copied()) {
        if visited.contains(&seed) {
            continue;
        }
        let mut stack = vec![seed];
        while let Some(entity) = stack.pop() {
            if !visited.insert(entity) {
                continue;
            }
            if let Some(children) = children_of.get(&entity) {
                stack.extend(children.iter().rev().copied());
            }
            rows.push(node_row(world, entity, &parent_of, &children_of));
        }
    }
    rows
}

/// Component values of one live entity, in registry display order.
///
/// `None` when the handle resolves to no live entity. Only components present
/// on the entity become entries; a label component reads an empty field map.
pub fn entity_components(
    world: &World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
) -> Option<Vec<ComponentValues>> {
    let entity = pick::resolve_handle(world, handle)?;
    let entity_ref = world.get_entity(entity).ok()?;
    let values = registry
        .ordered()
        .into_iter()
        .filter_map(|descriptor| {
            let leaves = (descriptor.read)(world, &entity_ref)?;
            Some(ComponentValues {
                id: descriptor.id.to_owned(),
                fields: leaves
                    .into_iter()
                    .map(|(path, value)| (path.to_owned(), Some(value)))
                    .collect(),
            })
        })
        .collect();
    Some(values)
}

/// Visibility-layer slot table for host panels: the named slots in ascending
/// slot order (a slot's mask bit is its own number), as JSON text.
pub fn layer_info_json() -> String {
    serde_json::to_string(&LAYERS).unwrap_or_else(|_| EMPTY_LAYERS.to_owned())
}

/// Component registry export for the host: every descriptor with its category,
/// version, attachability and display field table, in registry display order.
pub fn component_info_json(registry: &ComponentRegistry) -> String {
    let fields_of = |schema: &'static [FieldSchema]| -> Vec<FieldInfo> {
        schema.iter().map(field_info).collect()
    };
    let info: Vec<ComponentInfo> = registry
        .ordered()
        .into_iter()
        .map(|descriptor| ComponentInfo {
            id: descriptor.id,
            version: descriptor.version,
            category: descriptor.category,
            attachable: descriptor.attachable(),
            fields: fields_of((descriptor.schema)()),
        })
        .collect();
    serde_json::to_string(&info).unwrap_or_else(|_| "[]".to_owned())
}

/// Node table plus the structure version it was read at.
pub fn node_table_json(world: &World) -> String {
    let table = NodeTable {
        revision: world
            .get_resource::<StructureRev>()
            .map(|revision| revision.0)
            .unwrap_or(0),
        nodes: node_rows(world),
    };
    serde_json::to_string(&table).unwrap_or_else(|_| EMPTY_NODE_TABLE.to_owned())
}

/// JSON form of [`entity_components`]; `None` when the handle is not live.
pub fn entity_components_json(
    world: &World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
) -> Option<String> {
    let components = entity_components(world, registry, handle)?;
    Some(serde_json::to_string(&components).unwrap_or_else(|_| "[]".to_owned()))
}

/// JSON form of one entity's user components for the Inspector:
/// `[{"schema":"hero","fields":{"score":{"kind":"number","value":700.0}}}]`.
/// Schemas and fields keep the component's `BTreeMap` byte order (the maps are
/// serialized directly); an entity without user components reads `[]`.
pub fn user_fields_json(fields: &UserFields) -> String {
    let payload: Vec<UserSchemaValues> = fields
        .entries
        .iter()
        .map(|(schema, entries)| UserSchemaValues {
            schema: schema.to_string(),
            fields: entries
                .iter()
                .map(|(field, value)| (field.to_string(), user_field_value(value)))
                .collect(),
        })
        .collect();
    serde_json::to_string(&payload).unwrap_or_else(|_| "[]".to_owned())
}

fn user_field_value(value: &UserValue) -> UserFieldValues {
    let kind = value.kind().as_str();
    let value = match value {
        UserValue::Number(number) => FieldValue::F64(*number),
        UserValue::Bool(flag) => FieldValue::Bool(*flag),
        UserValue::String(text) => FieldValue::String(text.to_string()),
    };
    UserFieldValues { kind, value }
}

/// JSON form of a scene load that succeeded: `{"ok":true,"nodes":<n>,"warnings":[…]}`.
pub fn load_report_json(report: &SceneLoadReport) -> String {
    let payload = LoadReport {
        ok: true,
        nodes: report.nodes,
        warnings: report.warnings.clone(),
    };
    serde_json::to_string(&payload).unwrap_or_else(|_| EMPTY_LOAD_REPORT.to_owned())
}

/// JSON form of a scene load that failed: `{"ok":false,"error":"<Display text of the error>"}`.
pub fn load_error_json(error: &SceneError) -> String {
    let payload = LoadError {
        ok: false,
        error: error.to_string(),
    };
    serde_json::to_string(&payload).unwrap_or_else(|_| FAILED_LOAD.to_owned())
}

/// Every node entity: order-serial holders plus all of their descendants.
fn collect_nodes(world: &World) -> Vec<Entity> {
    let mut seen: BTreeSet<Entity> = BTreeSet::new();
    let mut pending: Vec<Entity> = match QueryState::<(Entity, &OrderSerial)>::try_new(world) {
        Some(query) => query.iter_manual(world).map(|(entity, _)| entity).collect(),
        None => Vec::new(),
    };
    let mut nodes = Vec::new();
    while let Some(entity) = pending.pop() {
        if !seen.insert(entity) {
            continue;
        }
        // A stale child link (an entity that no longer exists) is skipped.
        if world.get_entity(entity).is_err() {
            continue;
        }
        nodes.push(entity);
        if let Some(children) = world.get::<Children>(entity) {
            pending.extend(children.iter());
        }
    }
    nodes
}

/// Sibling sort key: authoring order, then creation serial, then entity bits.
fn node_key(world: &World, entity: Entity) -> (u32, u64, u64) {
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

fn node_row(
    world: &World,
    entity: Entity,
    parent_of: &BTreeMap<Entity, Entity>,
    children_of: &BTreeMap<Entity, Vec<Entity>>,
) -> NodeRow {
    let meta = world.get::<SceneNodeMeta>(entity);
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(crate::identity::AssetGuid::nil(), |asset| asset.0);
    let prefab = meta.and_then(|meta| {
        if meta.source_asset == scene_asset {
            meta.instance_of.map(|guid| NodePrefab {
                role: NodePrefabRole::Instance,
                guid: guid.to_string(),
                instance: None,
            })
        } else {
            Some(NodePrefab {
                role: NodePrefabRole::Internal,
                guid: meta.source_asset.to_string(),
                instance: meta.instance_of.map(|guid| guid.to_string()),
            })
        }
    });
    let removed_components = world
        .get::<PrefabRemovedComponents>(entity)
        .map(|marker| marker.0.iter().cloned().collect())
        .unwrap_or_default();
    NodeRow {
        handle: pick::handle_of(world, entity).to_text(),
        parent: parent_of
            .get(&entity)
            .map(|parent| pick::handle_of(world, *parent).to_text()),
        name: meta.map(|meta| meta.name.clone()),
        kind: pick::entity_kind(world, entity),
        order: meta.map(|meta| meta.order).unwrap_or(u32::MAX),
        visible: meta.is_none_or(|meta| meta.visible),
        locked: meta.is_some_and(|meta| meta.locked),
        children: children_of
            .get(&entity)
            .map(|children| u32::try_from(children.len()).unwrap_or(u32::MAX))
            .unwrap_or(0),
        prefab,
        removed_components,
    }
}

/// One component registry entry as exported to a host.
#[derive(Serialize, JsonSchema, TS)]
pub struct ComponentInfo {
    pub id: &'static str,
    pub version: u32,
    pub category: ComponentCategory,
    pub attachable: bool,
    pub fields: Vec<FieldInfo>,
}

/// One field of a registry entry; `min` / `max` are the inclusive display
/// range for the integer kinds and `null` elsewhere.
#[derive(Serialize, JsonSchema, TS)]
pub struct FieldInfo {
    pub name: &'static str,
    pub kind: FieldKind,
    pub required: bool,
    pub read_only: bool,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

fn field_info(field: &FieldSchema) -> FieldInfo {
    let (min, max) = match field.kind.range() {
        Some((min, max)) => (Some(min), Some(max)),
        None => (None, None),
    };
    FieldInfo {
        name: field.name,
        kind: field.kind,
        required: field.required,
        read_only: field.read_only,
        min,
        max,
    }
}

/// The node table payload: the structure revision and the flat node rows in
/// display order.
#[derive(Serialize, JsonSchema, TS)]
pub struct NodeTable {
    #[ts(type = "number")]
    pub revision: u64,
    pub nodes: Vec<NodeRow>,
}

/// A scene load that succeeded: the spawned node count and the warning text.
#[derive(Serialize, JsonSchema, TS)]
pub struct LoadReport {
    #[ts(type = "true")]
    pub ok: bool,
    pub nodes: usize,
    pub warnings: Vec<String>,
}

/// A scene load that failed, carrying the error text.
#[derive(Serialize, JsonSchema, TS)]
pub struct LoadError {
    #[ts(type = "false")]
    pub ok: bool,
    pub error: String,
}

/// Which handle namespace a [`SnapshotPayload`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum HandleKind {
    /// A node declared by the open scene: `local:<id>`.
    Local,
    /// A generated entity: `entity:<bits>`.
    Entity,
}

/// One sprite's world-space quad for a host overlay. `half_x` / `half_y` are
/// the renderer's half axes, so a rotated, scaled or anchored sprite frames
/// exactly the pixels it draws.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, JsonSchema, TS)]
pub struct QuadPayload {
    pub cx: f32,
    pub cy: f32,
    pub half_x: [f32; 2],
    pub half_y: [f32; 2],
}

/// One entity's details in the shape a host details panel reads.
///
/// `children` counts direct children; a generated entity has no `name`.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema, TS)]
pub struct SnapshotPayload {
    /// Handle namespace; the inline union keeps the generated declaration
    /// self-contained.
    #[ts(type = "\"local\" | \"entity\"")]
    pub handle_kind: HandleKind,
    /// File-local node id for a `local:` handle, `null` otherwise.
    pub local_id: Option<u32>,
    /// Generational id for an `entity:` handle, `null` otherwise. A u64 can
    /// leave the JavaScript safe integer range, so it crosses as a `bigint`.
    #[ts(type = "bigint | null")]
    pub entity_id: Option<EntityId>,
    /// Entity kind (`player` / `monster` / `hitbox` / `other`).
    pub kind: &'static str,
    pub x: f32,
    pub y: f32,
    /// Base sprite rectangle in pixels, before `Transform.scale`; `0` on
    /// both axes when the entity has no sprite.
    pub width: f32,
    pub height: f32,
    pub team: u8,
    pub hp: f32,
    pub hp_max: f32,
    pub children: u32,
    /// Scene-file node name; a generated entity reports `null`.
    pub name: Option<String>,
    /// The drawn sprite quad; `null` for an entity without a sprite.
    pub quad: Option<QuadPayload>,
}

impl From<&pick::EntitySnapshot> for SnapshotPayload {
    fn from(snapshot: &pick::EntitySnapshot) -> Self {
        let (handle_kind, local_id, entity_id) = match snapshot.handle {
            EntityHandle::Local(id) => (HandleKind::Local, Some(id), None),
            EntityHandle::Runtime(id) => (HandleKind::Entity, None, Some(id)),
        };
        Self {
            handle_kind,
            local_id,
            entity_id,
            kind: snapshot.kind,
            x: snapshot.x,
            y: snapshot.y,
            width: snapshot.width,
            height: snapshot.height,
            team: snapshot.team,
            hp: snapshot.hp,
            hp_max: snapshot.hp_max,
            children: u32::try_from(snapshot.children).unwrap_or(u32::MAX),
            name: snapshot.name.clone(),
            quad: snapshot.quad.map(|quad| QuadPayload {
                cx: quad.cx,
                cy: quad.cy,
                half_x: quad.half_x.to_array(),
                half_y: quad.half_y.to_array(),
            }),
        }
    }
}
