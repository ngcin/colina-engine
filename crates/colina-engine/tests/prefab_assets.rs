//! Prefab asset library entry and canonical prefab text: the engine face a
//! host uses to add a prefab to the open scene and to export one node subtree
//! as a `.prefab` file.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Map};

use colina_engine::component::ComponentRegistry;
use colina_engine::inspect::{self, NodePrefab, NodePrefabRole, NodeRow};
use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, PrefabRef, PrefabStore, SceneFile, SceneKind};
use colina_engine::{
    ensure_prefab_entry, prefab_text, AssetGuid, EngineWorld, EntityHandle, SceneNodeMeta,
};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";
const INNER_GUID: &str = "018f0000-0000-7000-8000-0000000000bb";
const OTHER_GUID: &str = "018f0000-0000-7000-8000-0000000000cc";
const MISSING_GUID: &str = "018f0000-0000-7000-8000-0000000000ee";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid literal parses")
}

fn prefab_file(name: &str) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Prefab);
    let root = file.add_root(name);
    file.set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    file
}

fn prefab_text_of(file: &SceneFile) -> String {
    let mut text = file.to_json_string_pretty().expect("prefab serializes");
    text.push('\n');
    text
}

fn scene_text(file: &SceneFile) -> String {
    let mut text = file.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    text
}

fn prefab_ref(guid: AssetGuid) -> PrefabRef {
    PrefabRef {
        guid,
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    }
}

fn store_with(entries: &[(&str, AssetGuid, SceneFile)]) -> PrefabStore {
    let mut library = PrefabLibrary::new();
    let mut paths = BTreeMap::new();
    for (path, entry_guid, file) in entries {
        library
            .insert(*entry_guid, file.clone())
            .expect("fixed prefab registers");
        paths.insert((*path).to_owned(), *entry_guid);
    }
    PrefabStore {
        library: Arc::new(library),
        paths,
    }
}

enum Expected {
    Added,
    AlreadyPresent,
    Rejected(&'static str),
}

#[test]
fn prefab_store_with_entry_adds_once_and_refuses_in_order() {
    let store = store_with(&[(
        "prefabs/existing.prefab",
        guid(PREFAB_GUID),
        prefab_file("Existing"),
    )]);
    let original_len = store.library.len();
    let original_paths = store.paths.clone();

    let mut not_a_prefab = SceneFile::new(SceneKind::Scene);
    not_a_prefab.add_root("NotPrefab");
    let mut multi_root = SceneFile::new(SceneKind::Prefab);
    multi_root.add_root("First");
    multi_root.add_root("Second");

    let cases: Vec<(&str, &str, AssetGuid, String, Expected)> = vec![
        (
            "good entry",
            "prefabs/new.prefab",
            guid(OTHER_GUID),
            prefab_text_of(&prefab_file("New")),
            Expected::Added,
        ),
        (
            "same GUID already present",
            "prefabs/other.prefab",
            guid(PREFAB_GUID),
            prefab_text_of(&prefab_file("Replacement")),
            Expected::AlreadyPresent,
        ),
        (
            "same GUID already present wins over bad path, text and path conflict",
            "prefabs/existing.prefab",
            guid(PREFAB_GUID),
            "{ not json".to_owned(),
            Expected::AlreadyPresent,
        ),
        (
            "bad text",
            "prefabs/bad.prefab",
            guid(OTHER_GUID),
            "{ not json".to_owned(),
            Expected::Rejected("scene JSON error"),
        ),
        (
            "kind is not prefab",
            "prefabs/scene.prefab",
            guid(OTHER_GUID),
            scene_text(&not_a_prefab),
            Expected::Rejected("not a prefab"),
        ),
        (
            "multiple roots",
            "prefabs/multi.prefab",
            guid(OTHER_GUID),
            prefab_text_of(&multi_root),
            Expected::Rejected("roots"),
        ),
        (
            "nil GUID",
            "prefabs/nil.prefab",
            AssetGuid::nil(),
            prefab_text_of(&prefab_file("Nil")),
            Expected::Rejected("nil GUID"),
        ),
        (
            "invalid path",
            "../escape.prefab",
            guid(OTHER_GUID),
            prefab_text_of(&prefab_file("Escape")),
            Expected::Rejected("`..` segment"),
        ),
        (
            "invalid path is checked before nil GUID",
            "/absolute.prefab",
            AssetGuid::nil(),
            prefab_text_of(&prefab_file("Absolute")),
            Expected::Rejected("project-relative"),
        ),
        (
            "path already maps to another GUID",
            "prefabs/existing.prefab",
            guid(OTHER_GUID),
            prefab_text_of(&prefab_file("Conflict")),
            Expected::Rejected("conflicts with the earlier entry"),
        ),
    ];

    for (name, path, entry_guid, text, expected) in cases {
        let outcome = store.with_entry(path, entry_guid, &text);
        match (expected, outcome) {
            (Expected::Added, Ok((updated, added))) => {
                assert!(added, "{name}: reports the entry was added");
                assert_eq!(updated.library.len(), original_len + 1, "{name}");
                assert_eq!(
                    updated
                        .library
                        .get(entry_guid)
                        .map(|file| &file.nodes[0].name),
                    Some(&"New".to_owned()),
                    "{name}: the new entry holds the parsed prefab"
                );
                assert_eq!(updated.paths.get(path), Some(&entry_guid), "{name}");
                assert_eq!(updated.paths.len(), original_paths.len() + 1, "{name}");
                assert!(
                    updated.library.get(guid(PREFAB_GUID)).is_some(),
                    "{name}: the existing entry survives"
                );
            }
            (Expected::AlreadyPresent, Ok((updated, added))) => {
                assert!(!added, "{name}: reports the entry was unchanged");
                assert!(
                    Arc::ptr_eq(&updated.library, &store.library),
                    "{name}: the existing store is returned"
                );
                assert_eq!(updated.paths, store.paths, "{name}");
                assert_eq!(
                    updated
                        .library
                        .get(guid(PREFAB_GUID))
                        .map(|file| &file.nodes[0].name),
                    Some(&"Existing".to_owned()),
                    "{name}: the existing entry is not replaced"
                );
            }
            (Expected::Rejected(reason), Err(error)) => {
                assert!(
                    error.contains(reason),
                    "{name}: {reason:?} not in {error:?}"
                );
                assert_eq!(store.library.len(), original_len, "{name}: store library");
                assert_eq!(store.paths, original_paths, "{name}: store paths");
                assert!(
                    store.library.get(entry_guid).is_none(),
                    "{name}: no partial entry"
                );
            }
            _ => panic!("{name}: unexpected outcome"),
        }
    }
}

#[test]
fn ensure_prefab_entry_refuses_placeholder_instance_roots() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let placeholder = scene.add_root("MissingInstance");
    scene.node_mut(placeholder).expect("row").prefab = Some(prefab_ref(guid(MISSING_GUID)));
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &PrefabLibrary::new())
        .expect("a missing prefab degrades to a placeholder");
    let placeholder_entity = resolve_handle(world.world(), EntityHandle::Local(placeholder))
        .expect("the placeholder root is live");
    assert_eq!(
        world
            .world()
            .get::<SceneNodeMeta>(placeholder_entity)
            .and_then(|meta| meta.instance_of),
        Some(guid(MISSING_GUID)),
        "the world holds a placeholder instance root"
    );

    let store = store_with(&[]);
    let rows_before = inspect::node_rows(world.world());
    let error = ensure_prefab_entry(
        world.world(),
        &store,
        "prefabs/missing.prefab",
        guid(MISSING_GUID),
        &prefab_text_of(&prefab_file("Missing")),
    )
    .err()
    .expect("a placeholder instance root refuses the entry");
    assert_eq!(
        error,
        format!(
            "prefab {} has placeholder instances in this scene; reopen the scene",
            guid(MISSING_GUID)
        )
    );
    assert_eq!(
        inspect::node_rows(world.world()),
        rows_before,
        "the world is unchanged after a refusal"
    );
    assert_eq!(
        store.library.len(),
        0,
        "the store is unchanged after a refusal"
    );
    assert!(store.paths.is_empty(), "the store paths are unchanged");

    // No placeholder waits on this GUID: the entry is added.
    let (updated, added) = ensure_prefab_entry(
        world.world(),
        &store,
        "prefabs/other.prefab",
        guid(OTHER_GUID),
        &prefab_text_of(&prefab_file("Other")),
    )
    .expect("no placeholder for the GUID admits the entry");
    assert!(added, "reports the entry was added");
    assert!(updated.library.get(guid(OTHER_GUID)).is_some());
    assert_eq!(
        updated.paths.get("prefabs/other.prefab"),
        Some(&guid(OTHER_GUID))
    );
    assert_eq!(
        inspect::node_rows(world.world()),
        rows_before,
        "the world is unchanged after adding the entry"
    );

    // The GUID is already in the library: unchanged, false, even with a
    // placeholder row for it in the world.
    let present = store_with(&[(
        "prefabs/missing.prefab",
        guid(MISSING_GUID),
        prefab_file("Present"),
    )]);
    let (unchanged, added) = ensure_prefab_entry(
        world.world(),
        &present,
        "prefabs/missing.prefab",
        guid(MISSING_GUID),
        &prefab_text_of(&prefab_file("Replacement")),
    )
    .expect("an existing entry skips the placeholder guard");
    assert!(!added, "reports the entry was already present");
    assert!(Arc::ptr_eq(&unchanged.library, &present.library));
    assert_eq!(
        unchanged
            .library
            .get(guid(MISSING_GUID))
            .map(|file| &file.nodes[0].name),
        Some(&"Present".to_owned()),
        "the existing entry is not replaced"
    );
}

#[test]
fn prefab_text_emits_canonical_single_root_text_for_an_exported_subtree() {
    let registry = ComponentRegistry::with_builtins();
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Crate");
    scene
        .set_component(
            root,
            "Transform",
            json!({ "translation": [2.0, 3.0], "scale": [1.0, 1.0] }),
        )
        .expect("root transform");
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    let exported = world
        .export_subtree(&registry, EntityHandle::Local(root))
        .expect("the subtree exports");
    assert_eq!(exported.kind, SceneKind::Scene);

    let prefab_guid = guid(PREFAB_GUID);
    let text = prefab_text(exported, prefab_guid).expect("prefab text emits");
    assert!(text.ends_with('\n'), "ends with one trailing newline");
    assert!(
        text.contains("\"kind\": \"prefab\""),
        "the kind is rewritten to prefab: {text}"
    );
    assert!(
        text.contains("1.0"),
        "unit scale stays a float literal: {text}"
    );

    let parsed = SceneFile::from_json_str(&text).expect("the text parses");
    assert_eq!(parsed.kind, SceneKind::Prefab);
    assert_eq!(parsed.nodes.len(), 1);
    assert_eq!(parsed.nodes[0].parent, None);
    assert_eq!(
        parsed.nodes[0]
            .components
            .get("Transform")
            .and_then(|value| value.get("scale")),
        Some(&json!([1.0, 1.0]))
    );
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, parsed)
        .expect("the text passes the prefab load gate");
    assert!(library.get(prefab_guid).is_some());

    let nil_error = prefab_text(prefab_file("Nil"), AssetGuid::nil())
        .expect_err("a nil GUID refuses prefab text");
    assert!(nil_error.to_string().contains("nil GUID"), "{nil_error}");

    let mut multi_root = SceneFile::new(SceneKind::Prefab);
    multi_root.add_root("First");
    multi_root.add_root("Second");
    let multi_error =
        prefab_text(multi_root, prefab_guid).expect_err("multiple roots refuse prefab text");
    assert!(multi_error.to_string().contains("roots"), "{multi_error}");
}

#[test]
fn node_rows_report_instance_only_on_nested_instance_roots() {
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner.add_child(inner_root, "InnerChild");

    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer.add_child(outer_root, "OuterChild");
    let nested = outer.add_child(outer_root, "Nested");
    outer.node_mut(nested).expect("nested row").prefab = Some(prefab_ref(guid(INNER_GUID)));

    let mut library = PrefabLibrary::new();
    library
        .insert(guid(INNER_GUID), inner)
        .expect("inner registers");
    library
        .insert(guid(PREFAB_GUID), outer)
        .expect("outer registers");

    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    scene.node_mut(instance).expect("instance row").prefab = Some(prefab_ref(guid(PREFAB_GUID)));
    scene.add_root("Plain");

    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("the scene loads");

    let rows: Vec<NodeRow> = inspect::node_rows(world.world());
    let row_of = |name: &str| -> &NodeRow {
        rows.iter()
            .find(|row| row.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("row named {name}"))
    };
    let outer_guid = guid(PREFAB_GUID).to_string();
    let inner_guid = guid(INNER_GUID).to_string();

    assert_eq!(
        row_of("Instance").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Instance,
            guid: outer_guid.clone(),
            instance: None,
        })
    );
    assert_eq!(row_of("Plain").prefab, None);
    assert_eq!(
        row_of("OuterChild").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: outer_guid.clone(),
            instance: None,
        })
    );
    assert_eq!(
        row_of("Nested").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: outer_guid.clone(),
            instance: Some(inner_guid.clone()),
        })
    );
    assert_eq!(
        row_of("InnerChild").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: inner_guid.clone(),
            instance: None,
        })
    );

    let nested_json = serde_json::to_value(row_of("Nested")).expect("row serializes");
    assert_eq!(nested_json["prefab"]["instance"], json!(inner_guid));
    let instance_json = serde_json::to_value(row_of("Instance")).expect("row serializes");
    assert_eq!(instance_json["prefab"]["instance"], serde_json::Value::Null);
}
