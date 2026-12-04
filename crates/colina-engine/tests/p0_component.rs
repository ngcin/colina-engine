//! Component registry tests: builtin defaults, version migration with
//! unknown-field preservation, plus `PrefabLibrary::insert` structural guards.

use serde_json::{json, Value};

use colina_engine::component::{
    ComponentDescriptor, ComponentError, ComponentRegistry, FieldKind, FieldSchema,
};
use colina_engine::scene::{PrefabLibrary, SceneError, SceneFile, SceneKind};
use colina_engine::AssetGuid;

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
        }];
        FIELDS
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

    for id in ["Transform", "SpriteSize", "RenderOrder"] {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        assert_eq!(descriptor.version, 1, "{id} starts at version 1");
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
