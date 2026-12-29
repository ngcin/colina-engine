//! Bulk world reads: the flat node table, entity component values and the
//! component-registry export.

use std::collections::BTreeSet;

use colina_engine::component::ComponentRegistry;
use colina_engine::pick::resolve_handle;
use colina_engine::scene::PrefabLibrary;
use colina_engine::{
    inspect, AssetGuid, ComponentValues, EngineWorld, EntityHandle, EntityId, FieldValue, NodeRow,
    SceneError, SceneLoadReport, UserValue,
};
use serde_json::{json, Value};

const SAMPLE: &str = include_str!("fixtures/nodes.scene");

fn load_sample(world: &mut EngineWorld) {
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
}

fn component<'a>(components: &'a [ComponentValues], id: &str) -> &'a ComponentValues {
    components
        .iter()
        .find(|component| component.id == id)
        .unwrap_or_else(|| panic!("component {id} is present"))
}

fn field<'a>(component: &'a ComponentValues, path: &str) -> &'a FieldValue {
    component
        .fields
        .get(path)
        .unwrap_or_else(|| panic!("component {} has a {path} field", component.id))
        .as_ref()
        .unwrap_or_else(|| panic!("component {} reports a {path} value", component.id))
}

fn f32_field(component: &ComponentValues, path: &str) -> f32 {
    match field(component, path) {
        FieldValue::F32(value) => *value,
        other => panic!("{path} is an f32, got {other:?}"),
    }
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-3,
        "{what}: {actual} != {expected}"
    );
}

/// Every leaf field of every exported component.
fn exported_fields(components: &[Value]) -> impl Iterator<Item = &Value> {
    components.iter().flat_map(|component| {
        component["fields"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
    })
}

fn collect_keys(value: &Value, keys: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                keys.insert(key.clone());
                collect_keys(item, keys);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_keys(item, keys)),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// Item-by-item JSON equality. Field values travel as f32, whose shortest JSON
/// form parses back to the nearest f64, so numbers compare at f32 precision.
fn assert_json_f32_eq(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Number(actual), Value::Number(expected)) => {
            let actual = actual.as_f64().expect("a finite number") as f32;
            let expected = expected.as_f64().expect("a finite number") as f32;
            assert_eq!(actual, expected, "number value");
        }
        (Value::Array(actual), Value::Array(expected)) => {
            assert_eq!(actual.len(), expected.len(), "array length");
            for (actual, expected) in actual.iter().zip(expected) {
                assert_json_f32_eq(actual, expected);
            }
        }
        (Value::Object(actual), Value::Object(expected)) => {
            assert_eq!(actual.len(), expected.len(), "object length");
            for (key, actual) in actual {
                let expected = expected
                    .get(key)
                    .unwrap_or_else(|| panic!("missing key {key}"));
                assert_json_f32_eq(actual, expected);
            }
        }
        (actual, expected) => assert_eq!(actual, expected),
    }
}

#[test]
fn node_rows_match_the_scene_file_item_by_item() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let rows: Vec<NodeRow> = inspect::node_rows(world.world());

    let expected = vec![
        ("local:2", None, Some("Arena"), "other", 0, 3),
        ("local:3", Some("local:2"), Some("炮塔 A"), "other", 0, 0),
        (
            "local:8",
            Some("local:2"),
            Some("Turret C"),
            "monster",
            0,
            0,
        ),
        ("local:5", Some("local:2"), Some("Turret B"), "other", 1, 0),
        ("local:6", None, Some("Ghost"), "other", 0, 0),
        ("local:7", None, Some("Backdrop"), "other", 16, 0),
    ];
    assert_eq!(rows.len(), expected.len(), "one row per scene node");
    for (row, (handle, parent, name, kind, order, children)) in rows.iter().zip(expected) {
        assert_eq!(row.handle, handle);
        assert_eq!(row.parent.as_deref(), parent);
        assert_eq!(row.name.as_deref(), name);
        assert_eq!(row.kind, kind);
        assert_eq!(row.order, order);
        assert_eq!(row.children, children);
    }

    // A runtime spawn appends its own subtree: the new root follows the scene
    // roots and its hitbox child (a node without a serial) closes the table.
    world.spawn_monster(900.0, 100.0);
    let rows = inspect::node_rows(world.world());
    assert_eq!(rows.len(), 8);
    let last_root = rows
        .iter()
        .rev()
        .find(|row| row.parent.is_none())
        .expect("the table has roots");
    assert!(
        last_root.handle.starts_with("entity:"),
        "got {}",
        last_root.handle
    );
    assert_eq!(last_root.name, None);
    assert_eq!(last_root.kind, "monster");
    assert_eq!(last_root.children, 1);
    assert_eq!(rows[7].parent.as_deref(), Some(last_root.handle.as_str()));
    assert_eq!(rows[7].kind, "hitbox");
}

#[test]
fn runtime_entities_come_in_spawn_order_with_their_children() {
    let mut world = EngineWorld::new();
    world.spawn_player(100.0, 100.0);
    world.spawn_monster(200.0, 100.0);
    world.spawn_monster(300.0, 100.0);
    world.spawn_monster(400.0, 100.0);

    let rows = inspect::node_rows(world.world());
    assert_eq!(rows.len(), 8, "four spawns with one hitbox child each");
    let kinds: Vec<&str> = rows.iter().map(|row| row.kind).collect();
    assert_eq!(
        kinds,
        vec!["player", "hitbox", "monster", "hitbox", "monster", "hitbox", "monster", "hitbox"]
    );
    for row in &rows {
        assert!(row.name.is_none(), "generated entities have no name");
        assert!(row.handle.starts_with("entity:"), "got {}", row.handle);
    }
    for pair in rows.chunks(2) {
        let (root, child) = (&pair[0], &pair[1]);
        assert_eq!(root.parent, None, "the player and the monsters are roots");
        assert_eq!(root.children, 1);
        assert_eq!(child.parent.as_deref(), Some(root.handle.as_str()));
        assert_eq!(child.children, 0);
    }
}

#[test]
fn entity_components_follow_the_registry_and_report_world_transforms() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let registry = ComponentRegistry::with_builtins();

    let turret_b = inspect::entity_components(world.world(), &registry, EntityHandle::Local(5))
        .expect("local:5 is a live node");
    let ids: Vec<&str> = turret_b.iter().map(|value| value.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "Transform",
            "RenderOrder",
            "VisibilityLayer",
            "Team",
            "Velocity",
            "SceneNode"
        ]
    );

    // The arena scales x by 2; the turret adds translation and a 0.5 rotation.
    let transform = component(&turret_b, "Transform");
    assert_eq!(
        field(transform, "translation.x"),
        &FieldValue::F32(100.0),
        "the authored local x"
    );
    let c = libm::cosf(0.5);
    let s = libm::sinf(0.5);
    assert_eq!(
        field(transform, "world_translation.x"),
        &FieldValue::F32(840.0)
    );
    assert_eq!(
        field(transform, "world_translation.y"),
        &FieldValue::F32(360.0)
    );
    assert_close(
        f32_field(transform, "world_rotation"),
        libm::atan2f(s, 2.0 * c),
        "world rotation",
    );
    assert_close(
        f32_field(transform, "world_scale.x"),
        (4.0 * c * c + s * s).sqrt(),
        "world scale x",
    );
    assert_close(
        f32_field(transform, "world_scale.y"),
        (4.0 * s * s + c * c).sqrt(),
        "world scale y",
    );
    assert_eq!(
        field(component(&turret_b, "SceneNode"), "name"),
        &FieldValue::String("Turret B".to_owned())
    );

    let turret_a = inspect::entity_components(world.world(), &registry, EntityHandle::Local(3))
        .expect("local:3 is a live node");
    let transform = component(&turret_a, "Transform");
    assert_close(
        f32_field(transform, "world_translation.x"),
        440.0,
        "turret A world x",
    );
    assert_close(
        f32_field(transform, "world_translation.y"),
        360.0,
        "turret A world y",
    );
    assert_close(
        f32_field(transform, "world_scale.x"),
        2.0,
        "turret A world scale x",
    );
    assert_close(
        f32_field(transform, "world_scale.y"),
        1.0,
        "turret A world scale y",
    );

    let turret_c = inspect::entity_components(world.world(), &registry, EntityHandle::Local(8))
        .expect("local:8 has no sprite but is a live node");
    let ids: Vec<&str> = turret_c.iter().map(|value| value.id.as_str()).collect();
    for id in ["Hitbox", "Monster"] {
        assert!(ids.contains(&id), "local:8 carries {id}");
        assert!(
            component(&turret_c, id).fields.is_empty(),
            "{id} is a label component"
        );
    }
}

#[test]
fn entity_components_are_none_for_a_dead_or_unknown_handle() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let registry = ComponentRegistry::with_builtins();

    assert_eq!(
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(999)),
        None,
        "an undeclared node id has no components"
    );
    let unallocated = EntityId::from_bits(1_000_000).expect("index-only bits are a valid id");
    assert_eq!(
        inspect::entity_components(world.world(), &registry, EntityHandle::Runtime(unallocated)),
        None,
        "a never-allocated runtime id has no components"
    );

    let entity = resolve_handle(world.world(), EntityHandle::Local(5)).expect("local:5 is live");
    let dead = EntityHandle::Runtime(EntityId::from_entity(entity));
    world
        .world_mut()
        .get_entity_mut(entity)
        .expect("the node is alive")
        .despawn();
    assert_eq!(
        inspect::entity_components(world.world(), &registry, dead),
        None,
        "a despawned node drops its component read"
    );
    assert_eq!(
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(5)),
        None,
        "the local handle drops with the node"
    );
}

#[test]
fn component_info_json_exports_every_kind() {
    let registry = ComponentRegistry::with_builtins();
    let info: Value = serde_json::from_str(&inspect::component_info_json(&registry))
        .expect("the registry export is JSON");
    let components = info.as_array().expect("an array of components");

    let ids: Vec<&str> = components
        .iter()
        .map(|component| component["id"].as_str().expect("every entry has an id"))
        .collect();
    assert_eq!(
        ids,
        vec![
            "Transform",
            "Animator",
            "RenderOrder",
            "SpriteAnchor",
            "SpriteColor",
            "SpriteTexture",
            "VisibilityLayer",
            "Collider",
            "CollisionLayer",
            "Health",
            "Hitbox",
            "Monster",
            "Player",
            "SwarmProfile",
            "Team",
            "TerrainLayer",
            "TileLayer",
            "Tilemap",
            "Velocity",
            "WorldWrap",
            "SceneNode"
        ],
        "category order first, component id second"
    );

    let kinds: BTreeSet<&str> = exported_fields(components)
        .filter_map(|field| field["kind"].as_str())
        .collect();
    assert_eq!(
        kinds,
        BTreeSet::from(["f32", "vec2", "bool", "i32", "i16", "u8", "string"])
    );

    for component in components {
        let id = component["id"].as_str().expect("every entry has an id");
        let descriptor = registry
            .get(id)
            .expect("every exported component is registered");
        assert_eq!(
            component["attachable"].as_bool(),
            Some(descriptor.attachable()),
            "{id} exports the descriptor's attachability"
        );
    }

    let transform = components
        .iter()
        .find(|component| component["id"] == "Transform")
        .expect("Transform is exported");
    let fields = transform["fields"].as_array().expect("fields is an array");
    assert_eq!(fields.len(), 6);
    for field in &fields[3..] {
        assert_eq!(field["read_only"], json!(true), "world values are derived");
        assert_eq!(field["required"], json!(false));
    }

    for (kind, min, max) in [
        ("i16", -32768.0, 32767.0),
        ("i32", -2147483648.0, 2147483647.0),
        ("u8", 0.0, 255.0),
    ] {
        let field = exported_fields(components)
            .find(|field| field["kind"] == kind)
            .unwrap_or_else(|| panic!("a {kind} field is exported"));
        assert_eq!(field["min"].as_f64(), Some(min), "{kind} min");
        assert_eq!(field["max"].as_f64(), Some(max), "{kind} max");
    }

    let scene_node = components
        .iter()
        .find(|component| component["id"] == "SceneNode")
        .expect("SceneNode is exported");
    let name = scene_node["fields"]
        .as_array()
        .and_then(|fields| fields.iter().find(|field| field["name"] == "name"))
        .expect("SceneNode exports a name field");
    assert_eq!(name["kind"], json!("string"));

    let mut keys = BTreeSet::new();
    collect_keys(&info, &mut keys);
    let expected_keys: BTreeSet<String> = [
        "id",
        "version",
        "category",
        "attachable",
        "fields",
        "name",
        "kind",
        "required",
        "read_only",
        "min",
        "max",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(keys, expected_keys);
}

#[test]
fn node_table_json_round_trips() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let table: Value = serde_json::from_str(&inspect::node_table_json(world.world()))
        .expect("the node table is JSON");
    assert_eq!(table["revision"], json!(world.structure_rev()));
    let rows = inspect::node_rows(world.world());
    assert_eq!(
        table["nodes"],
        serde_json::to_value(&rows).expect("node rows serialize")
    );
}

#[test]
fn entity_components_json_round_trips() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let registry = ComponentRegistry::with_builtins();

    let components = inspect::entity_components(world.world(), &registry, EntityHandle::Local(5))
        .expect("local:5 is a live node");
    let json_text =
        inspect::entity_components_json(world.world(), &registry, EntityHandle::Local(5))
            .expect("local:5 is a live node");
    let parsed: Value = serde_json::from_str(&json_text).expect("component values are JSON");
    assert_json_f32_eq(
        &parsed,
        &serde_json::to_value(&components).expect("component values serialize"),
    );

    assert_eq!(
        inspect::entity_components_json(world.world(), &registry, EntityHandle::Local(999)),
        None,
        "an undeclared node id exports nothing"
    );
}

#[test]
fn load_report_json_escapes_warning_text() {
    let report = SceneLoadReport {
        nodes: 6,
        warnings: vec![
            "node 1: unknown component \"A\\B\" 炮塔".to_owned(),
            "node 2: line\nbreak".to_owned(),
        ],
    };
    let parsed: Value =
        serde_json::from_str(&inspect::load_report_json(&report)).expect("the load report is JSON");
    assert_json_f32_eq(
        &parsed,
        &json!({
            "ok": true,
            "nodes": 6,
            "warnings": [
                "node 1: unknown component \"A\\B\" 炮塔",
                "node 2: line\nbreak",
            ],
        }),
    );
}

#[test]
fn load_report_json_pins_the_shape() {
    let empty = SceneLoadReport {
        nodes: 0,
        warnings: Vec::new(),
    };
    assert_eq!(
        inspect::load_report_json(&empty),
        r#"{"ok":true,"nodes":0,"warnings":[]}"#,
        "key order and spelling are part of the host contract"
    );

    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    let parsed: Value =
        serde_json::from_str(&inspect::load_report_json(&report)).expect("the load report is JSON");
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(parsed["nodes"], json!(6));
    let warnings = parsed["warnings"].as_array().expect("warnings is an array");
    assert_eq!(warnings.len(), 2);
    assert_eq!(
        parsed["warnings"],
        serde_json::to_value(&report.warnings).expect("warnings serialize")
    );
}

#[test]
fn load_error_json_round_trips() {
    assert_eq!(
        inspect::load_error_json(&SceneError::DuplicateNodeId(3)),
        r#"{"ok":false,"error":"duplicate node id 3"}"#
    );
    assert_eq!(
        inspect::load_error_json(&SceneError::UnsupportedVersion(7)),
        r#"{"ok":false,"error":"unsupported scene version 7"}"#
    );
}

#[test]
fn user_fields_payload_orders_by_bytes_and_round_trips_f64() {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    let handle = EntityHandle::Local(5);
    world
        .set_user_field(handle, "zeta", "b", UserValue::String("run".into()))
        .expect("a string leaf writes");
    world
        .set_user_field(handle, "alpha", "z", UserValue::Bool(true))
        .expect("a boolean leaf writes");
    world
        .set_user_field(handle, "alpha", "a", UserValue::Number(0.1))
        .expect("a number leaf writes");

    let text = inspect::user_fields_json(world.user_fields(handle).expect("the node is live"));
    assert_eq!(
        text,
        r#"[{"schema":"alpha","fields":{"a":{"kind":"number","value":0.1},"z":{"kind":"boolean","value":true}}},{"schema":"zeta","fields":{"b":{"kind":"string","value":"run"}}}]"#,
        "schema and field order are the component's byte order, kind and value travel together"
    );
    let parsed: Value = serde_json::from_str(&text).expect("the payload is JSON");
    assert_eq!(
        parsed[0]["fields"]["a"]["value"].as_f64(),
        Some(0.1),
        "the f64 value survives the payload"
    );
    assert_eq!(parsed[0]["fields"]["a"]["kind"], json!("number"));

    // A live entity without user components reads an empty list.
    assert_eq!(
        inspect::user_fields_json(world.user_fields(EntityHandle::Local(2)).expect("live")),
        "[]"
    );
    // An unlive handle reads nothing at all.
    assert!(world.user_fields(EntityHandle::Local(99)).is_none());
}
