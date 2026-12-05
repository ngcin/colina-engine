//! Component registry tests: builtin defaults, version migration with
//! unknown-field preservation, field metadata, live reads, plus
//! `PrefabLibrary::insert` structural guards.

use std::collections::BTreeSet;

use bevy_ecs::world::EntityRef;
use glam::Vec2;
use serde_json::{json, Value};

use colina_engine::component::{
    ComponentCategory, ComponentDescriptor, ComponentError, ComponentRegistry, FieldKind,
    FieldSchema, FieldValue,
};
use colina_engine::components::Hitbox;
use colina_engine::scene::{PrefabLibrary, SceneError, SceneFile, SceneKind};
use colina_engine::transform::LocalTransform;
use colina_engine::{AssetGuid, EngineWorld, SceneNodeMeta};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";

fn prefab_guid() -> AssetGuid {
    AssetGuid::parse(PREFAB_GUID).expect("fixed guid literal parses")
}

/// Version-2 component whose migration renames `old` to `new`.
fn renamed_descriptor() -> ComponentDescriptor {
    fn default_value() -> Value {
        json!({ "new": 0 })
    }

    fn schema() -> &'static [FieldSchema] {
        static FIELDS: &[FieldSchema] = &[FieldSchema {
            name: "new",
            kind: FieldKind::I32,
            required: true,
            read_only: false,
        }];
        FIELDS
    }

    fn read(_entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
        None
    }

    fn migrate(from: u32, value: &mut Value) -> Result<(), String> {
        if from != 1 {
            return Err(format!("unsupported source version {from}"));
        }
        let object = value
            .as_object_mut()
            .ok_or_else(|| "component value must be an object".to_owned())?;
        let old = object
            .remove("old")
            .ok_or_else(|| "missing field \"old\"".to_owned())?;
        object.insert("new".to_owned(), old);
        Ok(())
    }

    ComponentDescriptor {
        id: "Renamed",
        version: 2,
        default: default_value,
        schema,
        category: ComponentCategory::ScriptData,
        read,
        migrate: Some(migrate),
    }
}

#[test]
fn registry_rejects_duplicate_ids() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("first registration succeeds");

    match registry.register(renamed_descriptor()) {
        Err(ComponentError::DuplicateId(id)) => assert_eq!(id, "Renamed"),
        other => panic!("expected DuplicateId, got {other:?}"),
    }
}

#[test]
fn builtin_defaults_are_stable() {
    let registry = ComponentRegistry::with_builtins();

    assert_eq!(
        registry.default_value("Transform"),
        Some(json!({
            "translation": [0.0, 0.0],
            "rotation": 0.0,
            "scale": [1.0, 1.0],
        }))
    );
    assert_eq!(
        registry.default_value("SpriteSize"),
        Some(json!({ "size": 16.0 }))
    );
    assert_eq!(
        registry.default_value("RenderOrder"),
        Some(json!({ "layer": 0, "z": 0, "y_sort": false }))
    );
    assert_eq!(registry.default_value("VisibilityLayer"), Some(json!(0)));
    assert_eq!(registry.default_value("Team"), Some(json!(1)));
    assert_eq!(registry.default_value("Health"), Some(json!([10.0, 10.0])));
    assert_eq!(registry.default_value("Velocity"), Some(json!([0.0, 0.0])));
    assert_eq!(registry.default_value("SceneNode"), Some(json!({})));
    for id in ["Player", "Monster", "Hitbox"] {
        assert_eq!(
            registry.default_value(id),
            Some(Value::Null),
            "{id} has no authoring payload"
        );
    }

    for id in [
        "Transform",
        "SpriteSize",
        "RenderOrder",
        "VisibilityLayer",
        "Team",
        "Health",
        "Velocity",
        "Player",
        "Monster",
        "Hitbox",
        "SceneNode",
    ] {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        assert_eq!(descriptor.version, 1, "{id} starts at version 1");
    }
}

#[test]
fn field_kinds_have_stable_names_and_ranges() {
    for (kind, name) in [
        (FieldKind::F32, "f32"),
        (FieldKind::Vec2, "vec2"),
        (FieldKind::Bool, "bool"),
        (FieldKind::I32, "i32"),
        (FieldKind::I16, "i16"),
        (FieldKind::U8, "u8"),
        (FieldKind::String, "string"),
    ] {
        assert_eq!(kind.as_str(), name);
    }

    assert_eq!(FieldKind::U8.range(), Some((0.0, 255.0)));
    assert_eq!(FieldKind::I16.range(), Some((-32768.0, 32767.0)));
    assert_eq!(FieldKind::I32.range(), Some((-2147483648.0, 2147483647.0)));
    for kind in [
        FieldKind::F32,
        FieldKind::Vec2,
        FieldKind::Bool,
        FieldKind::String,
    ] {
        assert_eq!(kind.range(), None, "{} has no integer range", kind.as_str());
    }
}

#[test]
fn builtin_field_tables_cover_the_registry_kinds() {
    let registry = ComponentRegistry::with_builtins();
    let mut kinds = BTreeSet::new();
    for id in registry.ids() {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        for field in (descriptor.schema)() {
            kinds.insert(field.kind.as_str());
        }
    }
    // The builtins exercise every field kind; `string` appears only on scene
    // node metadata.
    assert_eq!(
        kinds,
        BTreeSet::from(["bool", "f32", "i16", "i32", "string", "u8", "vec2"])
    );
}

#[test]
fn transform_world_fields_are_derived_not_authored() {
    let registry = ComponentRegistry::with_builtins();
    let transform = registry.get("Transform").expect("Transform is registered");
    let world_fields: Vec<&FieldSchema> = (transform.schema)()
        .iter()
        .filter(|field| field.name.starts_with("world_"))
        .collect();
    assert_eq!(world_fields.len(), 3, "every world value has a row");
    for field in world_fields {
        assert!(field.read_only, "{} is derived", field.name);
        assert!(!field.required, "{} never appears in a file", field.name);
    }
}

#[test]
fn component_categories_have_stable_names_and_order() {
    for (order, (category, name)) in [
        (ComponentCategory::Transform, "transform"),
        (ComponentCategory::Render, "render"),
        (ComponentCategory::Physics, "physics"),
        (ComponentCategory::Gameplay, "gameplay"),
        (ComponentCategory::ScriptData, "script_data"),
        (ComponentCategory::EditorMeta, "editor_meta"),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(category.as_str(), name);
        assert_eq!(
            category.order() as usize,
            order,
            "{name} keeps its declaration order"
        );
    }
}

#[test]
fn ordered_puts_categories_first_then_ids() {
    let registry = ComponentRegistry::with_builtins();
    let seen: Vec<(&str, &str)> = registry
        .ordered()
        .iter()
        .map(|descriptor| (descriptor.category.as_str(), descriptor.id))
        .collect();
    assert_eq!(
        seen,
        vec![
            ("transform", "Transform"),
            ("render", "RenderOrder"),
            ("render", "SpriteSize"),
            ("render", "VisibilityLayer"),
            ("gameplay", "Health"),
            ("gameplay", "Hitbox"),
            ("gameplay", "Monster"),
            ("gameplay", "Player"),
            ("gameplay", "Team"),
            ("gameplay", "Velocity"),
            ("editor_meta", "SceneNode"),
        ]
    );
}

fn value_kind(value: &FieldValue) -> FieldKind {
    match value {
        FieldValue::F32(_) => FieldKind::F32,
        FieldValue::Bool(_) => FieldKind::Bool,
        FieldValue::I32(_) => FieldKind::I32,
        FieldValue::I16(_) => FieldKind::I16,
        FieldValue::U8(_) => FieldKind::U8,
        FieldValue::String(_) => FieldKind::String,
    }
}

/// Leaves one field contributes: a Vec2 splits into `<name>.x` / `<name>.y`,
/// every other kind keeps its name.
fn expected_leaves(schema: &[FieldSchema]) -> Vec<(String, FieldKind)> {
    let mut leaves = Vec::new();
    for field in schema {
        match field.kind {
            FieldKind::Vec2 => {
                leaves.push((format!("{}.x", field.name), FieldKind::F32));
                leaves.push((format!("{}.y", field.name), FieldKind::F32));
            }
            kind => leaves.push((field.name.to_owned(), kind)),
        }
    }
    leaves
}

#[test]
fn builtin_reads_match_their_field_tables() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let monster = world.spawn_monster(100.0, 100.0);
    // Hitbox children carry no transform: they cover the label components and
    // the "component absent" answer.
    let hitbox = world
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<Hitbox>())
        .map(|entity| entity.id())
        .expect("the player prefab spawns a hitbox child");
    // Scene node metadata also carries no transform; it covers the
    // editor-facing row.
    let scene_node = world
        .world_mut()
        .spawn(SceneNodeMeta {
            source_id: 5,
            source_asset: prefab_guid(),
            local_id: 3,
            name: "Turret B".to_owned(),
            order: 1,
        })
        .id();

    let registry = ComponentRegistry::with_builtins();
    let descriptors = registry.ordered();
    assert_eq!(descriptors.len(), 11, "all builtins take part");

    for descriptor in descriptors {
        let (_, leaves) = [player, monster, hitbox, scene_node]
            .into_iter()
            .find_map(|entity| {
                let entity_ref = world.world().get_entity(entity).ok()?;
                let leaves = (descriptor.read)(&entity_ref)?;
                Some((entity, leaves))
            })
            .unwrap_or_else(|| panic!("no probe entity carries {}", descriptor.id));

        let actual: Vec<(String, FieldKind)> = leaves
            .iter()
            .map(|(path, value)| ((*path).to_owned(), value_kind(value)))
            .collect();
        assert_eq!(
            actual,
            expected_leaves((descriptor.schema)()),
            "{} reads exactly its field table",
            descriptor.id
        );
    }

    // Values come from the live components, not from defaults.
    let player_ref = world.world().get_entity(player).expect("player is alive");
    let transform = registry.get("Transform").expect("Transform is registered");
    let leaves = (transform.read)(&player_ref).expect("player has a transform");
    assert!(leaves.contains(&("translation.x", FieldValue::F32(10.0))));
    assert!(leaves.contains(&("translation.y", FieldValue::F32(20.0))));
    assert!(leaves.contains(&("world_translation.x", FieldValue::F32(10.0))));
    assert!(leaves.contains(&("world_translation.y", FieldValue::F32(20.0))));
    let sprite = registry
        .get("SpriteSize")
        .expect("SpriteSize is registered");
    assert_eq!(
        (sprite.read)(&player_ref),
        Some(vec![("size", FieldValue::F32(24.0))])
    );
    let team = registry.get("Team").expect("Team is registered");
    assert_eq!(
        (team.read)(&player_ref),
        Some(vec![("value", FieldValue::U8(0))])
    );

    // A label reads an empty list when present and `None` when absent.
    let player_tag = registry.get("Player").expect("Player is registered");
    assert_eq!((player_tag.read)(&player_ref), Some(Vec::new()));
    let hitbox_ref = world.world().get_entity(hitbox).expect("hitbox is alive");
    assert_eq!((player_tag.read)(&hitbox_ref), None);
    let hitbox_tag = registry.get("Hitbox").expect("Hitbox is registered");
    assert_eq!((hitbox_tag.read)(&hitbox_ref), Some(Vec::new()));
    let transform_read = (transform.read)(&hitbox_ref);
    assert_eq!(transform_read, None, "no transform, no Transform section");

    // Scene node metadata reads its display name.
    let scene_row = registry.get("SceneNode").expect("SceneNode is registered");
    let node_ref = world
        .world()
        .get_entity(scene_node)
        .expect("scene node entity is alive");
    assert_eq!(
        (scene_row.read)(&node_ref),
        Some(vec![("name", FieldValue::String("Turret B".to_owned()))])
    );
}

#[test]
fn transform_read_falls_back_to_the_local_transform() {
    let mut world = EngineWorld::new();
    let entity = world
        .world_mut()
        .spawn(LocalTransform {
            translation: Vec2::new(5.0, -3.0),
            rotation: 0.5,
            scale: Vec2::new(2.0, 2.0),
        })
        .id();
    let registry = ComponentRegistry::with_builtins();
    let entity_ref = world.world().get_entity(entity).expect("entity is alive");
    let transform = registry.get("Transform").expect("Transform is registered");
    let leaves = (transform.read)(&entity_ref).expect("the entity has a local transform");
    let leaf = |name: &str| {
        leaves
            .iter()
            .find(|(path, _)| *path == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("missing leaf {name}"))
    };
    assert_eq!(leaf("translation.x"), FieldValue::F32(5.0));
    assert_eq!(leaf("translation.y"), FieldValue::F32(-3.0));
    assert_eq!(leaf("rotation"), FieldValue::F32(0.5));
    assert_eq!(leaf("world_translation.x"), FieldValue::F32(5.0));
    assert_eq!(leaf("world_translation.y"), FieldValue::F32(-3.0));
    assert_eq!(leaf("world_scale.x"), FieldValue::F32(2.0));
    assert_eq!(leaf("world_scale.y"), FieldValue::F32(2.0));
    match leaf("world_rotation") {
        FieldValue::F32(rotation) => assert!((rotation - 0.5).abs() < 1e-6),
        other => panic!("world_rotation is a float, got {other:?}"),
    }
}

#[test]
fn field_values_serialize_to_json_scalars() {
    assert_eq!(
        serde_json::to_value(FieldValue::F32(1.5)).expect("finite float serializes"),
        json!(1.5)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::Bool(false)).expect("bool serializes"),
        json!(false)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::I32(-7)).expect("i32 serializes"),
        json!(-7)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::I16(-300)).expect("i16 serializes"),
        json!(-300)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::U8(255)).expect("u8 serializes"),
        json!(255)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::String("Turret B".to_owned())).expect("string serializes"),
        json!("Turret B")
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            serde_json::to_value(FieldValue::F32(value)).expect("non-finite float serializes"),
            Value::Null,
            "{value} has no JSON number"
        );
    }
}

#[test]
fn migration_from_old_version_preserves_unknown_fields() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "old": 3, "future": true, "nested": { "keep": "me" } });
    registry
        .migrate("Renamed", 1, &mut value)
        .expect("v1 -> v2 migration succeeds");

    assert_eq!(value["new"], json!(3), "old field is renamed");
    assert!(value.get("old").is_none(), "old field is consumed");
    assert_eq!(value["future"], json!(true), "unknown field survives");
    assert_eq!(
        value["nested"]["keep"],
        json!("me"),
        "unknown nested data survives"
    );
}

#[test]
fn migration_callback_failure_is_reported() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "future": 1 });
    match registry.migrate("Renamed", 1, &mut value) {
        Err(ComponentError::MigrationFailed { id, from, message }) => {
            assert_eq!(id, "Renamed");
            assert_eq!(from, 1);
            assert!(
                message.contains("old"),
                "failure message names the missing field: {message}"
            );
        }
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn migrate_equal_version_is_noop() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "new": 7, "future": [1, 2] });
    let before = value.clone();
    registry
        .migrate("Renamed", 2, &mut value)
        .expect("same version needs no migration");
    assert_eq!(value, before);
}

#[test]
fn migrate_without_path_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({ "translation": [0.0, 0.0], "rotation": 0.0, "scale": [1.0, 1.0] });
    match registry.migrate("Transform", 0, &mut value) {
        Err(ComponentError::MigrationFailed { id, from, .. }) => {
            assert_eq!(id, "Transform");
            assert_eq!(from, 0);
        }
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn migrate_from_newer_version_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({});
    match registry.migrate("Transform", 2, &mut value) {
        Err(ComponentError::MigrationFailed { from: 2, .. }) => {}
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn unknown_component_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({});
    match registry.migrate("NoSuchComponent", 1, &mut value) {
        Err(ComponentError::UnknownComponent(id)) => assert_eq!(id, "NoSuchComponent"),
        other => panic!("expected UnknownComponent, got {other:?}"),
    }
}

#[test]
fn prefab_insert_rejects_non_prefab_files() {
    let mut library = PrefabLibrary::new();
    assert_eq!(
        library.insert(prefab_guid(), SceneFile::new(SceneKind::Scene)),
        Err(SceneError::NotAPrefab)
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");
}

#[test]
fn prefab_insert_requires_exactly_one_root() {
    let mut library = PrefabLibrary::new();

    let empty = SceneFile::new(SceneKind::Prefab);
    assert_eq!(
        library.insert(prefab_guid(), empty),
        Err(SceneError::PrefabMultipleRoots {
            guid: prefab_guid(),
            roots: 0,
        })
    );

    let mut two_roots = SceneFile::new(SceneKind::Prefab);
    two_roots.add_root("a");
    two_roots.add_root("b");
    assert_eq!(
        library.insert(prefab_guid(), two_roots),
        Err(SceneError::PrefabMultipleRoots {
            guid: prefab_guid(),
            roots: 2,
        })
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");
}

#[test]
fn prefab_insert_rejects_invalid_structure() {
    let mut library = PrefabLibrary::new();

    let mut broken = SceneFile::new(SceneKind::Prefab);
    broken.add_root("root");
    broken.add_child(999, "orphan");
    assert_eq!(
        library.insert(prefab_guid(), broken),
        Err(SceneError::MissingParent {
            node: 2,
            parent: 999,
        })
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");

    // A failed insert must not replace the existing valid entry.
    let mut valid = SceneFile::new(SceneKind::Prefab);
    valid.add_root("valid");
    library
        .insert(prefab_guid(), valid)
        .expect("valid prefab inserts");

    let mut stale = SceneFile::new(SceneKind::Prefab);
    let stale_root = stale.add_root("stale");
    stale.next_local_id = stale_root;
    assert_eq!(
        library.insert(prefab_guid(), stale),
        Err(SceneError::NextLocalIdTooSmall {
            next_local_id: 1,
            max_id: 1,
        })
    );
    let stored = library
        .get(prefab_guid())
        .and_then(|file| file.node(1))
        .map(|node| node.name.as_str());
    assert_eq!(stored, Some("valid"), "previous entry stays intact");
}
