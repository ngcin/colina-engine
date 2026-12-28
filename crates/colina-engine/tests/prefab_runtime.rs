//! Prefab runtime: library assembly, instance provenance and handles, override
//! differences, export round trips, nesting, runtime spawning and duplication.

use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map, Value};

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::inspect;
use colina_engine::pick::{handle_of, resolve_handle, resolve_handle_in};
use colina_engine::scene::{
    prefab_library, PrefabEntryStatus, PrefabLibrary, PrefabLibraryEntry, PrefabRef, PrefabStore,
    PropertyOverride, SceneFile, SceneKind, MAX_RESOLVED_NODES,
};
use colina_engine::{
    apply_property_override, compute_instance_overrides, entity_hashes, is_prefab_component_locked,
    is_prefab_internal, spawn_prefab, state_hash, AssetGuid, EngineWorld, EntityHandle, EntityId,
    GlobalTransform, LocalTransform, NewNode, OrderSerial, SceneNodeMeta, ScriptApi, UserFields,
    UserValue,
};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";
const INNER_GUID: &str = "018f0000-0000-7000-8000-0000000000bb";
const OTHER_GUID: &str = "018f0000-0000-7000-8000-0000000000cc";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid literal parses")
}

fn prefab_ref(guid: AssetGuid, overrides: Vec<PropertyOverride>) -> PrefabRef {
    PrefabRef {
        guid,
        overrides,
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    }
}

fn over(node: u32, component: &str, field: &str, value: Value) -> PropertyOverride {
    PropertyOverride {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        extra: Map::new(),
    }
}

fn over_with_extra(
    node: u32,
    component: &str,
    field: &str,
    value: Value,
    extra: &[(&str, &str)],
) -> PropertyOverride {
    let mut map = Map::new();
    for (key, value) in extra {
        map.insert((*key).to_owned(), Value::from(*value));
    }
    PropertyOverride {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        extra: map,
    }
}

fn scene_text(file: &SceneFile) -> String {
    let mut text = file.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    text
}

fn valid_prefab(name: &str) -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    prefab.add_root(name);
    prefab
}

fn library_with(entries: &[(AssetGuid, SceneFile)]) -> PrefabLibrary {
    let mut library = PrefabLibrary::new();
    for (guid, file) in entries {
        library
            .insert(*guid, file.clone())
            .expect("prefab registers");
    }
    library
}

fn store_for(library: &Arc<PrefabLibrary>, paths: &[(&str, AssetGuid)]) -> PrefabStore {
    PrefabStore {
        library: Arc::clone(library),
        paths: paths
            .iter()
            .map(|(path, guid)| ((*path).to_owned(), *guid))
            .collect(),
    }
}

/// One prefab: root (id 1) with a child (id 2) whose translation is `[10, 0]`.
fn turret_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(
            root,
            "Transform",
            json!({ "translation": [0.0, 0.0], "rotation": 0.5, "scale": [2.0, 3.0] }),
        )
        .expect("root transform");
    let child = prefab.add_child(root, "Barrel");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
}

fn scene_with_instance(row_id: u32, overrides: Vec<PropertyOverride>) -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let row = scene.add_root("Instance");
    assert_eq!(row, row_id);
    scene.node_mut(row).expect("row exists").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), overrides));
    scene
}

fn child_entities(world: &EngineWorld, parent: Entity) -> Vec<Entity> {
    world
        .world()
        .get::<Children>(parent)
        .map(|children| children.iter().collect())
        .unwrap_or_default()
}

fn internal_child_under(world: &EngineWorld, parent: Entity, guid: AssetGuid) -> Entity {
    child_entities(world, parent)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_asset == guid)
        })
        .expect("a prefab-internal child under the instance root")
}

fn entities_with_meta(world: &EngineWorld, source_asset: AssetGuid, source_id: u32) -> Vec<Entity> {
    world
        .world()
        .iter_entities()
        .filter_map(|entity| {
            let meta = entity.get::<SceneNodeMeta>()?;
            (meta.source_asset == source_asset && meta.source_id == source_id)
                .then_some(entity.id())
        })
        .collect()
}

fn entity_of_handle(world: &EngineWorld, handle: EntityHandle) -> Entity {
    resolve_handle(world.world(), handle)
        .unwrap_or_else(|| panic!("handle {} is live", handle.to_text()))
}

fn x_of(world: &EngineWorld, handle: EntityHandle) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity_of_handle(world, handle))
        .expect("entity has a local transform")
        .translation
        .x
}

fn branchy_library(levels: usize) -> (PrefabLibrary, AssetGuid) {
    let base = 0x018f_0000_0000_7000_8000_0000_0000_1000u128;
    let guids: Vec<AssetGuid> = (0..=levels)
        .map(|level| AssetGuid::from_u128(base + level as u128))
        .collect();
    let mut library = PrefabLibrary::new();
    for level in 0..levels {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root(format!("Root{level}"));
        for side in 0..2 {
            let child = prefab.add_child(root, format!("Branch{level}-{side}"));
            prefab.node_mut(child).expect("child row exists").prefab =
                Some(prefab_ref(guids[level + 1], Vec::new()));
        }
        library
            .insert(guids[level], prefab)
            .expect("branching prefab registers");
    }
    let mut leaf = SceneFile::new(SceneKind::Prefab);
    leaf.add_root("Leaf");
    library
        .insert(guids[levels], leaf)
        .expect("leaf prefab registers");
    (library, guids[0])
}

#[test]
fn prefab_library_reports_bad_duplicate_and_nil_entries_without_overwriting() {
    let guid_a = guid(PREFAB_GUID);
    let guid_b = guid(OTHER_GUID);
    let guid_c = AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c1);
    let guid_d = AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c2);
    let mut multi_root = SceneFile::new(SceneKind::Prefab);
    multi_root.add_root("One");
    multi_root.add_root("Two");

    let entries = vec![
        PrefabLibraryEntry {
            path: "prefabs/e.prefab".to_owned(),
            guid: guid_b,
            text: scene_text(&valid_prefab("GoodB")),
        },
        PrefabLibraryEntry {
            path: "prefabs/a.prefab".to_owned(),
            guid: guid_a,
            text: scene_text(&valid_prefab("GoodA")),
        },
        PrefabLibraryEntry {
            path: "prefabs/a.prefab".to_owned(),
            guid: guid_c,
            text: scene_text(&valid_prefab("DuplicatePath")),
        },
        PrefabLibraryEntry {
            path: "prefabs/c.prefab".to_owned(),
            guid: guid_a,
            text: scene_text(&valid_prefab("DuplicateGuid")),
        },
        PrefabLibraryEntry {
            path: "prefabs/nil.prefab".to_owned(),
            guid: AssetGuid::nil(),
            text: scene_text(&valid_prefab("NilGuid")),
        },
        PrefabLibraryEntry {
            path: "prefabs/bad.prefab".to_owned(),
            guid: guid_d,
            text: "{ not json".to_owned(),
        },
        PrefabLibraryEntry {
            path: "prefabs/wrongkind.prefab".to_owned(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c3),
            text: scene_text(&SceneFile::new(SceneKind::Scene)),
        },
        PrefabLibraryEntry {
            path: "prefabs/multi.prefab".to_owned(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c4),
            text: scene_text(&multi_root),
        },
        PrefabLibraryEntry {
            path: String::new(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c5),
            text: scene_text(&valid_prefab("EmptyPath")),
        },
        PrefabLibraryEntry {
            path: "/abs.prefab".to_owned(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c6),
            text: scene_text(&valid_prefab("AbsPath")),
        },
        PrefabLibraryEntry {
            path: "prefabs\\win.prefab".to_owned(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c7),
            text: scene_text(&valid_prefab("Backslash")),
        },
        PrefabLibraryEntry {
            path: "prefabs/../escape.prefab".to_owned(),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c8),
            text: scene_text(&valid_prefab("DotDot")),
        },
        PrefabLibraryEntry {
            path: format!("prefabs/{}.prefab", "a".repeat(1024)),
            guid: AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00c9),
            text: scene_text(&valid_prefab("TooLong")),
        },
    ];

    let (library, statuses) = prefab_library(&entries);
    assert!(
        statuses.windows(2).all(|pair| pair[0].path <= pair[1].path),
        "statuses are ordered by path"
    );
    assert_eq!(statuses.len(), entries.len());
    for status in &statuses {
        if !status.ok {
            let error = status
                .error
                .as_deref()
                .unwrap_or_else(|| panic!("refused entry {:?} carries an error", status.path));
            assert!(
                error.contains(&status.path) || error.contains(&format!("{:?}", status.path)),
                "error for {:?} names the path: {error:?}",
                status.path
            );
        }
    }

    let ok_paths: Vec<&str> = statuses
        .iter()
        .filter(|status| status.ok)
        .map(|status| status.path.as_str())
        .collect();
    assert_eq!(ok_paths, vec!["prefabs/a.prefab", "prefabs/e.prefab"]);
    assert_eq!(library.len(), 2);
    assert_eq!(
        library
            .get(guid_a)
            .and_then(|file| file.nodes.first())
            .map(|node| node.name.as_str()),
        Some("GoodA"),
        "the first path keeps its file; the duplicate does not overwrite it"
    );
    assert!(library.get(guid_b).is_some());
    assert!(library.get(guid_c).is_none());
    assert!(library.get(guid_d).is_none());
    assert!(library.get(AssetGuid::nil()).is_none());

    let by_path = |path: &str, ok: bool| -> Vec<&PrefabEntryStatus> {
        statuses
            .iter()
            .filter(|status| status.path == path && status.ok == ok)
            .collect()
    };
    let duplicate_path = by_path("prefabs/a.prefab", false);
    assert_eq!(duplicate_path.len(), 1);
    assert!(duplicate_path[0]
        .error
        .as_deref()
        .expect("error")
        .contains("prefabs/a.prefab"));
    let duplicate_guid = by_path("prefabs/c.prefab", false);
    assert!(duplicate_guid[0]
        .error
        .as_deref()
        .expect("error")
        .contains("prefabs/a.prefab"));
}

#[test]
fn a_failed_entry_does_not_reserve_its_path_or_guid() {
    let guid_a = guid(PREFAB_GUID);
    let guid_b = guid(OTHER_GUID);
    let guid_c = AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00d1);
    let entries = vec![
        PrefabLibraryEntry {
            path: "prefabs/a.prefab".to_owned(),
            guid: guid_a,
            text: "{ not json".to_owned(),
        },
        PrefabLibraryEntry {
            path: "prefabs/b.prefab".to_owned(),
            guid: guid_a,
            text: scene_text(&valid_prefab("LateA")),
        },
        PrefabLibraryEntry {
            path: "prefabs/c.prefab".to_owned(),
            guid: guid_b,
            text: "{ still not json".to_owned(),
        },
        PrefabLibraryEntry {
            path: "prefabs/c.prefab".to_owned(),
            guid: guid_c,
            text: scene_text(&valid_prefab("LateC")),
        },
    ];

    let (library, statuses) = prefab_library(&entries);
    let ok_paths: Vec<&str> = statuses
        .iter()
        .filter(|status| status.ok)
        .map(|status| status.path.as_str())
        .collect();
    assert_eq!(
        ok_paths,
        vec!["prefabs/b.prefab", "prefabs/c.prefab"],
        "a parse failure reserves neither its path nor its GUID: {:?}",
        statuses
            .iter()
            .map(|status| (&status.path, status.ok, &status.error))
            .collect::<Vec<_>>()
    );
    assert_eq!(library.len(), 2);
    assert_eq!(
        library
            .get(guid_a)
            .and_then(|file| file.nodes.first())
            .map(|node| node.name.as_str()),
        Some("LateA")
    );
    assert_eq!(
        library
            .get(guid_c)
            .and_then(|file| file.nodes.first())
            .map(|node| node.name.as_str()),
        Some("LateC")
    );
    assert!(library.get(guid_b).is_none());
    for status in statuses.iter().filter(|status| !status.ok) {
        let error = status
            .error
            .as_deref()
            .expect("refused entry carries a reason");
        assert!(
            !error.contains("already loaded") && !error.contains("conflicts"),
            "{:?} was refused for the wrong reason: {error}",
            status.path
        );
    }
}

#[test]
fn ambiguous_new_node_source_ids_are_skipped_by_export() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let make_meta = |id: u32, name: &str| SceneNodeMeta {
        source_id: id,
        source_asset: AssetGuid::nil(),
        local_id: id,
        name: name.to_owned(),
        order: id,
        visible: true,
        locked: false,
        hidden: false,
        instance_of: None,
    };
    for (id, name) in [(5, "DupA"), (5, "DupB"), (6, "Solo")] {
        world.world_mut().spawn(make_meta(id, name));
    }
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(
        exported.node(5).is_none(),
        "two live entities sharing source id 5 are skipped"
    );
    let solo = exported.node(6).expect("unambiguous id exports");
    assert_eq!(solo.name, "Solo");
    assert_eq!(exported.nodes.len(), 1);
}

#[test]
fn apply_property_override_writes_known_leaves_and_refuses_bad_shapes() {
    // Missing Transform materializes only the edited axis pair.
    let mut components = Map::new();
    apply_property_override(&mut components, "Transform", "translation.x", &json!(5.0))
        .expect("implicit transform takes a leaf");
    assert_eq!(
        components["Transform"],
        json!({ "translation": [5.0, 0.0] })
    );
    apply_property_override(&mut components, "Transform", "translation.y", &json!(7.0))
        .expect("the sibling axis writes");
    assert_eq!(
        components["Transform"],
        json!({ "translation": [5.0, 7.0] })
    );

    // A present Transform omitting translation keeps rotation and fills the pair.
    let mut components = Map::new();
    components.insert("Transform".to_owned(), json!({ "rotation": 1.0 }));
    apply_property_override(&mut components, "Transform", "translation.y", &json!(3.0))
        .expect("omitted translation fills both axes");
    assert_eq!(
        components["Transform"],
        json!({ "rotation": 1.0, "translation": [0.0, 3.0] })
    );

    // Bare scalar components replace their value.
    let mut components = Map::new();
    components.insert("Team".to_owned(), json!(2));
    apply_property_override(&mut components, "Team", "value", &json!(4)).expect("bare team writes");
    assert_eq!(components["Team"], json!(4));

    // RenderOrder covers i16, i32 and bool leaves.
    let mut components = Map::new();
    components.insert(
        "RenderOrder".to_owned(),
        json!({ "layer": 0, "z": 0, "y_sort": false }),
    );
    apply_property_override(&mut components, "RenderOrder", "layer", &json!(-5))
        .expect("i16 layer writes");
    apply_property_override(&mut components, "RenderOrder", "z", &json!(100))
        .expect("i32 z writes");
    apply_property_override(&mut components, "RenderOrder", "y_sort", &json!(true))
        .expect("bool y_sort writes");
    assert_eq!(
        components["RenderOrder"],
        json!({ "layer": -5, "z": 100, "y_sort": true })
    );

    // UserFields only inserts into an existing schema object.
    let mut components = Map::new();
    components.insert(
        "UserFields".to_owned(),
        json!({ "stats": { "hp": 10.0, "alive": true, "tag": "a" } }),
    );
    apply_property_override(&mut components, "UserFields", "stats.hp", &json!(12.5))
        .expect("number leaf writes");
    apply_property_override(&mut components, "UserFields", "stats.alive", &json!(false))
        .expect("bool leaf writes");
    apply_property_override(&mut components, "UserFields", "stats.tag", &json!("b"))
        .expect("string leaf writes");
    assert_eq!(
        components["UserFields"],
        json!({ "stats": { "hp": 12.5, "alive": false, "tag": "b" } })
    );
    let longest = "x".repeat(1024);
    apply_property_override(&mut components, "UserFields", "stats.long", &json!(longest))
        .expect("a string at the byte limit writes");

    // Refusals never leave a half-written component map.
    let before = components.clone();
    for (component, field, value) in [
        ("Transform", "translation.z", json!(1.0)),
        ("Transform", "translation.x", json!("5")),
        ("RenderOrder", "layer", json!(40_000)),
        ("RenderOrder", "z", json!(3.5)),
        ("RenderOrder", "y_sort", json!("yes")),
        ("Team", "value", json!(300)),
        ("Team", "value", json!(-1)),
        ("UserFields", "stats", json!(1.0)),
        ("UserFields", "stats.hp.x", json!(1.0)),
        ("UserFields", ".hp", json!(1.0)),
        ("UserFields", "stats.", json!(1.0)),
        ("UserFields", "missing.hp", json!(1.0)),
        ("UserFields", "stats.bad", Value::Null),
        ("UserFields", "stats.bad", json!([1])),
        ("UserFields", "stats.bad", json!({ "a": 1 })),
        ("UserFields", "stats.bad", json!("x".repeat(1025))),
        ("Unknown", "field", json!(1)),
    ] {
        assert!(
            apply_property_override(&mut components, component, field, &value).is_err(),
            "{component}.{field} = {value} must be refused"
        );
        assert_eq!(
            components, before,
            "a refused {component}.{field} leaves components unchanged"
        );
    }

    let mut no_block = Map::new();
    no_block.insert("Transform".to_owned(), json!({ "rotation": 1.0 }));
    let original = no_block.clone();
    assert!(apply_property_override(&mut no_block, "UserFields", "stats.hp", &json!(1.0)).is_err());
    assert_eq!(no_block, original);
    let mut scalar_block = Map::new();
    scalar_block.insert("UserFields".to_owned(), json!(5));
    assert!(
        apply_property_override(&mut scalar_block, "UserFields", "stats.hp", &json!(1.0)).is_err()
    );
    assert_eq!(scalar_block["UserFields"], json!(5));
    let mut malformed = Map::new();
    malformed.insert("Transform".to_owned(), json!({ "translation": [1.0] }));
    let original = malformed.clone();
    assert!(
        apply_property_override(&mut malformed, "Transform", "translation.x", &json!(2.0)).is_err()
    );
    assert_eq!(malformed, original);
}

#[test]
fn instance_handles_are_unique_and_edits_hit_one_entity() {
    let registry = ComponentRegistry::with_builtins();
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let mut scene = SceneFile::new(SceneKind::Scene);
    let inst_a = scene.add_root("InstA");
    let scene_row = scene.add_root("SceneRow");
    let inst_b = scene.add_root("InstB");
    assert_eq!((inst_a, scene_row, inst_b), (1, 2, 3));
    scene.node_mut(inst_a).expect("row").prefab = Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(inst_b).expect("row").prefab = Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene
        .set_component(
            scene_row,
            "Transform",
            json!({ "translation": [100.0, 0.0] }),
        )
        .expect("scene row transform");

    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");

    let row_entity = entity_of_handle(&world, EntityHandle::Local(2));
    assert_eq!(handle_of(world.world(), row_entity), EntityHandle::Local(2));
    assert_eq!(
        resolve_handle(world.world(), EntityHandle::Local(2)),
        Some(row_entity),
        "the scene row owns local:2 even though prefab children share source id 2"
    );
    let root_a = entity_of_handle(&world, EntityHandle::Local(1));
    let root_b = entity_of_handle(&world, EntityHandle::Local(3));

    let internal = entities_with_meta(&world, guid(PREFAB_GUID), 2);
    assert_eq!(internal.len(), 2, "one prefab child per instance");
    let child_a = internal
        .iter()
        .copied()
        .find(|entity| {
            world
                .world()
                .get::<ChildOf>(*entity)
                .is_some_and(|parent| parent.parent() == root_a)
        })
        .expect("instance A child");
    let child_b = internal
        .iter()
        .copied()
        .find(|entity| {
            world
                .world()
                .get::<ChildOf>(*entity)
                .is_some_and(|parent| parent.parent() == root_b)
        })
        .expect("instance B child");

    let handle_a = handle_of(world.world(), child_a);
    let handle_b = handle_of(world.world(), child_b);
    assert!(matches!(handle_a, EntityHandle::Runtime(_)));
    assert!(matches!(handle_b, EntityHandle::Runtime(_)));
    assert_ne!(handle_a, handle_b);
    assert_ne!(handle_a, EntityHandle::Local(2));
    assert_eq!(resolve_handle(world.world(), handle_a), Some(child_a));
    assert_eq!(resolve_handle(world.world(), handle_b), Some(child_b));

    let components_a = inspect::entity_components(world.world(), &registry, handle_a)
        .expect("internal handle reads its entity");
    let transform_a = components_a
        .iter()
        .find(|values| values.id == "Transform")
        .expect("Transform");
    assert_eq!(
        transform_a.fields.get("translation.x"),
        Some(&Some(FieldValue::F32(10.0)))
    );

    world
        .set_field(
            &registry,
            handle_a,
            "Transform",
            "translation.x",
            FieldValue::F32(9.0),
        )
        .expect("instance A child writes");
    assert_eq!(x_of(&world, handle_a), 9.0);
    assert_eq!(x_of(&world, handle_b), 10.0);
    assert_eq!(x_of(&world, EntityHandle::Local(2)), 100.0);
    assert_eq!(
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(2))
            .expect("scene row reads")
            .iter()
            .find(|values| values.id == "SceneNode")
            .and_then(|values| values.fields.get("name")),
        Some(&Some(FieldValue::String("SceneRow".to_owned())))
    );

    let hashes = entity_hashes(world.world()).expect("world hashes");
    assert_eq!(hashes.len(), 5, "three scene rows and two prefab children");
    let handles: Vec<&str> = hashes.iter().map(|row| row.handle.as_str()).collect();
    let unique: std::collections::BTreeSet<&str> = handles.iter().copied().collect();
    assert_eq!(
        unique.len(),
        handles.len(),
        "handles never collide: {handles:?}"
    );
    assert_eq!(
        handles
            .iter()
            .filter(|handle| handle.starts_with("entity:"))
            .count(),
        2,
        "prefab-internal nodes hash under entity: handles: {handles:?}"
    );
    for id in [1, 2, 3] {
        assert!(handles.contains(&format!("local:{id}").as_str()));
    }
}

#[test]
fn an_untouched_instance_scene_exports_byte_for_byte() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let scene = scene_with_instance(
        1,
        vec![over_with_extra(
            2,
            "Transform",
            "translation.x",
            json!(25.0),
            &[("note", "keep")],
        )],
    );
    let canonical = scene_text(&scene);

    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&canonical, AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let (file, warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("export succeeds");
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(file, scene, "the exported document equals the source");
    let (text, text_warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export text succeeds");
    assert!(text_warnings.is_empty());
    assert_eq!(text, canonical, "the exported text is byte-identical");
}

#[test]
fn new_instance_rows_export_as_prefab_rows_with_only_the_difference() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));
    world
        .spawn_node(
            NewNode {
                id: 5,
                name: "Instance".to_owned(),
                prefab: Some(guid(PREFAB_GUID)),
            },
            &library,
        )
        .expect("instance spawns");

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let row = exported.node(5).expect("new row");
    assert_eq!(row.components, Map::new(), "no expanded component snapshot");
    let prefab = row.prefab.as_ref().expect("prefab row");
    assert_eq!(prefab.guid, guid(PREFAB_GUID));
    assert!(prefab.overrides.is_empty(), "{:?}", prefab.overrides);

    let root = entity_of_handle(&world, EntityHandle::Local(5));
    let child = internal_child_under(&world, root, guid(PREFAB_GUID));
    world
        .set_field(
            &registry,
            handle_of(world.world(), child),
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child leaf writes");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let row = exported.node(5).expect("new row");
    assert_eq!(row.components, Map::new());
    assert_eq!(
        row.prefab.as_ref().expect("prefab row").overrides,
        vec![over(2, "Transform", "translation.x", json!(20.0))]
    );
}

#[test]
fn instance_leaf_differences_appear_and_disappear_with_the_edit() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root = entity_of_handle(&world, EntityHandle::Local(1));
    let child = internal_child_under(&world, root, guid(PREFAB_GUID));
    let child_handle = handle_of(world.world(), child);

    world
        .set_field(
            &registry,
            child_handle,
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child leaf writes");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let row = exported.node(1).expect("instance row");
    assert_eq!(
        row.components,
        Map::new(),
        "source row components stay empty"
    );
    assert_eq!(
        row.prefab.as_ref().expect("prefab").overrides,
        vec![over(2, "Transform", "translation.x", json!(20.0))]
    );

    world
        .set_field(
            &registry,
            child_handle,
            "Transform",
            "translation.x",
            FieldValue::F32(10.0),
        )
        .expect("the default writes back");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides
        .is_empty());

    // The instance root itself has writable leaves too.
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(7.0),
        )
        .expect("root leaf writes");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert_eq!(
        exported
            .node(1)
            .expect("instance row")
            .prefab
            .as_ref()
            .expect("prefab")
            .overrides,
        vec![over(1, "Transform", "translation.x", json!(7.0))]
    );
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(0.0),
        )
        .expect("root default writes back");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides
        .is_empty());
}

#[test]
fn omitted_transform_and_translation_keys_round_trip_without_orphans() {
    let registry = ComponentRegistry::with_builtins();
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Root");
    prefab
        .set_component(root, "Team", json!(1))
        .expect("root team");
    let partial = prefab.add_child(root, "Partial");
    prefab
        .set_component(partial, "Transform", json!({ "rotation": 1.0 }))
        .expect("partial transform");
    let bare = prefab.add_child(root, "Bare");
    prefab
        .set_component(bare, "Team", json!(0))
        .expect("bare team");
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), prefab)]));
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root_entity = entity_of_handle(&world, EntityHandle::Local(1));
    let partial_entity = internal_child_under(&world, root_entity, guid(PREFAB_GUID));
    let bare_entity = entities_with_meta(&world, guid(PREFAB_GUID), 3)
        .into_iter()
        .next()
        .expect("bare child");
    world
        .set_field(
            &registry,
            handle_of(world.world(), partial_entity),
            "Transform",
            "translation.x",
            FieldValue::F32(7.0),
        )
        .expect("partial leaf writes");
    world
        .set_field(
            &registry,
            handle_of(world.world(), bare_entity),
            "Transform",
            "translation.y",
            FieldValue::F32(-4.0),
        )
        .expect("implicit transform leaf writes");

    let (text, warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export succeeds");
    assert!(warnings.is_empty(), "{warnings:?}");
    let exported = SceneFile::from_json_str(&text).expect("export parses");
    let overrides = &exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides;
    assert_eq!(
        overrides,
        &vec![
            over(2, "Transform", "translation.x", json!(7.0)),
            over(3, "Transform", "translation.y", json!(-4.0)),
        ]
    );

    let mut reloaded = EngineWorld::new();
    let report = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("exported scene reloads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let partial = resolve_handle_in(reloaded.world(), guid(PREFAB_GUID), EntityHandle::Local(2))
        .expect("partial child");
    let partial_local = reloaded
        .world()
        .get::<LocalTransform>(partial)
        .expect("partial local");
    assert_eq!(partial_local.translation.x, 7.0);
    assert_eq!(partial_local.translation.y, 0.0, "the sibling axis stays");
    assert_eq!(partial_local.rotation, 1.0, "rotation stays");
    let bare = resolve_handle_in(reloaded.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("bare child");
    let bare_local = reloaded
        .world()
        .get::<LocalTransform>(bare)
        .expect("bare local");
    assert_eq!(bare_local.translation.x, 0.0);
    assert_eq!(bare_local.translation.y, -4.0);
}

#[test]
fn user_field_differences_only_cover_dot_free_baseline_leaves() {
    let registry = ComponentRegistry::with_builtins();
    let mut prefab = turret_prefab();
    let child = prefab
        .nodes
        .iter()
        .find(|node| node.name == "Barrel")
        .expect("child row")
        .id;
    prefab
        .set_component(
            child,
            "UserFields",
            json!({
                "stats": { "hp": 10, "alive": true, "tag": "a" },
                "weird": { "a.b": 1 },
                "bad.schema": { "ok": 1 }
            }),
        )
        .expect("user block");
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), prefab)]));
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let child_entity = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(2))
        .expect("prefab child");
    let child_handle = handle_of(world.world(), child_entity);
    world
        .set_user_field(child_handle, "stats", "hp", UserValue::Number(20.0))
        .expect("existing leaf writes");
    world
        .set_user_field(child_handle, "stats", "tag", UserValue::String("b".into()))
        .expect("existing string leaf writes");
    world
        .set_user_field(child_handle, "stats", "extra", UserValue::Number(5.0))
        .expect("new field in an existing schema");
    world
        .set_user_field(child_handle, "fresh", "x", UserValue::Number(1.0))
        .expect("new schema");
    {
        let mut fields = world
            .world_mut()
            .get_mut::<UserFields>(child_entity)
            .expect("user component");
        fields
            .entries
            .get_mut("weird")
            .expect("weird schema")
            .insert("a.b".into(), UserValue::Number(2.0));
        fields
            .entries
            .get_mut("bad.schema")
            .expect("dotted schema")
            .insert("ok".into(), UserValue::Number(2.0));
    }

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let overrides = &exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides;
    assert_eq!(overrides.len(), 2, "{overrides:?}");
    assert_eq!(overrides[0].node, 2);
    assert_eq!(overrides[0].component, "UserFields");
    assert_eq!(overrides[0].field, "stats.hp");
    assert_eq!(overrides[0].value.as_f64(), Some(20.0));
    assert_eq!(overrides[1].field, "stats.tag");
    assert_eq!(overrides[1].value, json!("b"));

    world
        .set_user_field(child_handle, "stats", "hp", UserValue::Number(10.0))
        .expect("default hp writes back");
    world
        .set_user_field(child_handle, "stats", "tag", UserValue::String("a".into()))
        .expect("default tag writes back");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides
        .is_empty());
}

#[test]
fn non_empty_row_components_lock_root_leaves_but_not_internal_ones() {
    let registry = ComponentRegistry::with_builtins();
    let mut prefab = turret_prefab();
    let root = prefab
        .nodes
        .iter()
        .find(|node| node.name == "Turret")
        .expect("root row")
        .id;
    prefab
        .set_component(root, "UserFields", json!({ "s": { "f": 1 } }))
        .expect("root user block");
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), prefab)]));
    let mut scene = scene_with_instance(1, Vec::new());
    let locked_components = json!({
        "Transform": { "translation": [50.0, 60.0] },
        "UserFields": { "s": { "f": 2 } }
    });
    scene.node_mut(1).expect("instance row").components =
        locked_components.as_object().expect("object").clone();

    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root_entity = entity_of_handle(&world, EntityHandle::Local(1));
    let root_local = world
        .world()
        .get::<LocalTransform>(root_entity)
        .expect("root local");
    assert_eq!(root_local.translation.x, 50.0);
    assert_eq!(root_local.translation.y, 60.0);
    assert_eq!(root_local.rotation, 0.5);
    assert_eq!(root_local.scale.x, 2.0);
    assert_eq!(
        world
            .world()
            .get::<UserFields>(root_entity)
            .expect("root user fields")
            .entries["s"]["f"],
        UserValue::Number(2.0)
    );

    let child = internal_child_under(&world, root_entity, guid(PREFAB_GUID));
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(77.0),
        )
        .expect("root leaf writes");
    world
        .set_user_field(EntityHandle::Local(1), "s", "f", UserValue::Number(3.0))
        .expect("root user leaf writes");
    world
        .set_field(
            &registry,
            handle_of(world.world(), child),
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child leaf writes");

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let row = exported.node(1).expect("instance row");
    assert_eq!(
        Value::Object(row.components.clone()),
        json!({
            "Transform": { "translation": [77.0, 60.0] },
            "UserFields": { "s": { "f": 3.0 } }
        }),
        "the source row's base components follow live root leaves without becoming overrides"
    );
    assert_eq!(
        row.prefab.as_ref().expect("prefab").overrides,
        vec![over(2, "Transform", "translation.x", json!(20.0))]
    );
}

#[test]
fn merge_keeps_existing_order_and_extra_while_updating_changed_leaves() {
    let registry = ComponentRegistry::with_builtins();
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Root");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    for (id, name, x) in [(2, "Child", 10.0), (3, "Child2", 20.0), (4, "Child3", 40.0)] {
        let child = prefab.add_child(root, name);
        assert_eq!(child, id);
        prefab
            .set_component(child, "Transform", json!({ "translation": [x, 0.0] }))
            .expect("child transform");
    }
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), prefab)]));
    let scene = scene_with_instance(
        1,
        vec![
            over_with_extra(
                3,
                "Transform",
                "translation.x",
                json!(30.0),
                &[("keep", "3")],
            ),
            over_with_extra(
                2,
                "Transform",
                "translation.x",
                json!(10.0),
                &[("stale", "drop")],
            ),
        ],
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root_entity = entity_of_handle(&world, EntityHandle::Local(1));
    let child3 = entities_with_meta(&world, guid(PREFAB_GUID), 3)
        .into_iter()
        .find(|entity| {
            world
                .world()
                .get::<ChildOf>(*entity)
                .is_some_and(|parent| parent.parent() == root_entity)
        })
        .expect("child 3");
    let child4 = entities_with_meta(&world, guid(PREFAB_GUID), 4)
        .into_iter()
        .find(|entity| {
            world
                .world()
                .get::<ChildOf>(*entity)
                .is_some_and(|parent| parent.parent() == root_entity)
        })
        .expect("child 4");
    world
        .set_field(
            &registry,
            handle_of(world.world(), child3),
            "Transform",
            "translation.x",
            FieldValue::F32(35.0),
        )
        .expect("child 3 writes");
    world
        .set_field(
            &registry,
            handle_of(world.world(), child4),
            "Transform",
            "translation.x",
            FieldValue::F32(45.0),
        )
        .expect("child 4 writes");

    let (text, warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export succeeds");
    assert!(warnings.is_empty(), "{warnings:?}");
    let exported = SceneFile::from_json_str(&text).expect("export parses");
    let overrides = &exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides;
    assert_eq!(overrides.len(), 2, "{overrides:?}");
    assert_eq!(overrides[0].node, 3);
    assert_eq!(overrides[0].value.as_f64(), Some(35.0));
    assert_eq!(
        overrides[0].extra.get("keep"),
        Some(&Value::from("3")),
        "extra survives an updated value"
    );
    assert_eq!(overrides[1].node, 4);
    assert_eq!(overrides[1].value.as_f64(), Some(45.0));
    assert!(overrides[1].extra.is_empty());

    let (second, _) = world
        .export_scene_text_with_warnings(&registry)
        .expect("second export succeeds");
    assert_eq!(second, text, "a second export is stable");
}

#[test]
fn a_missing_library_keeps_source_overrides_and_reports_warnings() {
    let registry = ComponentRegistry::with_builtins();
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let overrides = vec![over_with_extra(
        2,
        "Transform",
        "translation.x",
        json!(25.0),
        &[("note", "keep")],
    )];
    let scene = scene_with_instance(1, overrides.clone());
    let canonical = scene_text(&scene);
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&canonical, AssetGuid::nil(), &library)
        .expect("scene loads");

    let (file, warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("export succeeds");
    assert_eq!(
        file.node(1)
            .expect("row")
            .prefab
            .as_ref()
            .expect("prefab")
            .overrides,
        overrides,
        "source overrides stay verbatim"
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("node 1"), "{warnings:?}");
    assert!(
        warnings[0].contains(&guid(PREFAB_GUID).to_string()),
        "{warnings:?}"
    );
    let (text, text_warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export text succeeds");
    assert_eq!(text_warnings, warnings);
    assert_eq!(text, canonical);

    // A PrefabStore that lacks the GUID reports the same warning.
    let empty_library = Arc::new(PrefabLibrary::new());
    world
        .world_mut()
        .insert_resource(store_for(&empty_library, &[]));
    let (_, missing_store_warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export succeeds");
    assert_eq!(missing_store_warnings.len(), 1);

    let root = entity_of_handle(&world, EntityHandle::Local(1));
    assert!(compute_instance_overrides(
        world.world(),
        &registry,
        &empty_library,
        root,
        guid(PREFAB_GUID),
        &Map::new(),
    )
    .is_empty());
}

#[test]
fn nested_prefabs_only_expose_outer_declared_nodes() {
    let registry = ComponentRegistry::with_builtins();
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [1.0, 0.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [2.0, 0.0] }),
        )
        .expect("inner child transform");

    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer
        .set_component(
            outer_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("outer root transform");
    let nested = outer.add_child(outer_root, "Nested");
    outer.node_mut(nested).expect("nested row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    let outer_child = outer.add_child(outer_root, "OuterChild");
    outer
        .set_component(
            outer_child,
            "Transform",
            json!({ "translation": [3.0, 0.0] }),
        )
        .expect("outer child transform");

    let library = Arc::new(library_with(&[
        (guid(INNER_GUID), inner),
        (guid(PREFAB_GUID), outer),
    ]));
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/outer.prefab", guid(PREFAB_GUID))],
    ));

    let outer_root_entity = entity_of_handle(&world, EntityHandle::Local(1));
    let nested_entity = child_entities(&world, outer_root_entity)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_id == 2 && meta.source_asset == guid(PREFAB_GUID))
        })
        .expect("nested instance root");
    let inner_child_entity = internal_child_under(&world, nested_entity, guid(INNER_GUID));
    let outer_child_entity = child_entities(&world, outer_root_entity)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_id == 3)
        })
        .expect("outer child");

    for (handle, x) in [
        (EntityHandle::Local(1), 8.0),
        (handle_of(world.world(), nested_entity), 4.0),
        (handle_of(world.world(), outer_child_entity), 6.0),
        (handle_of(world.world(), inner_child_entity), 9.0),
    ] {
        world
            .set_field(
                &registry,
                handle,
                "Transform",
                "translation.x",
                FieldValue::F32(x),
            )
            .expect("transform leaf writes");
    }

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let overrides = &exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab")
        .overrides;
    assert_eq!(
        overrides,
        &vec![
            over(1, "Transform", "translation.x", json!(8.0)),
            over(2, "Transform", "translation.x", json!(4.0)),
            over(3, "Transform", "translation.x", json!(6.0)),
        ],
        "the inner prefab's own child is not an outer override candidate"
    );
}

#[test]
fn scene_children_under_an_instance_round_trip_and_keep_overrides_separate() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let outer = scene.add_root("Instance");
    let scene_child = scene.add_child(outer, "SceneChild");
    let child_instance = scene.add_child(outer, "ChildInst");
    assert_eq!((outer, scene_child, child_instance), (1, 2, 3));
    scene.node_mut(outer).expect("outer row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene
        .set_component(
            scene_child,
            "Transform",
            json!({ "translation": [7.0, 0.0] }),
        )
        .expect("scene child transform");
    scene
        .node_mut(child_instance)
        .expect("child instance row")
        .prefab = Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));

    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let outer_root = entity_of_handle(&world, EntityHandle::Local(1));
    let child_root = entity_of_handle(&world, EntityHandle::Local(3));
    let outer_internal = internal_child_under(&world, outer_root, guid(PREFAB_GUID));
    let child_internal = internal_child_under(&world, child_root, guid(PREFAB_GUID));
    assert_ne!(outer_internal, child_internal);

    for (handle, x) in [
        (handle_of(world.world(), outer_internal), 8.0),
        (handle_of(world.world(), child_internal), 12.0),
        (EntityHandle::Local(2), 9.0),
    ] {
        world
            .set_field(
                &registry,
                handle,
                "Transform",
                "translation.x",
                FieldValue::F32(x),
            )
            .expect("transform leaf writes");
    }

    let (text, warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("export succeeds");
    assert!(warnings.is_empty(), "{warnings:?}");
    let exported = SceneFile::from_json_str(&text).expect("export parses");
    let outer_row = exported.node(1).expect("outer row");
    let scene_row = exported.node(2).expect("scene child row");
    let child_row = exported.node(3).expect("child instance row");
    assert_eq!(
        outer_row.prefab.as_ref().expect("prefab").overrides,
        vec![over(2, "Transform", "translation.x", json!(8.0))]
    );
    assert!(scene_row.prefab.is_none());
    assert_eq!(scene_row.parent, Some(1));
    assert_eq!(
        scene_row.components["Transform"]["translation"],
        json!([9.0, 0.0])
    );
    assert_eq!(child_row.parent, Some(1));
    assert_eq!(
        child_row.prefab.as_ref().expect("prefab").overrides,
        vec![over(2, "Transform", "translation.x", json!(12.0))]
    );

    let mut reloaded = EngineWorld::new();
    let report = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("exported scene reloads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let outer_root = entity_of_handle(&reloaded, EntityHandle::Local(1));
    let scene_child = entity_of_handle(&reloaded, EntityHandle::Local(2));
    let child_root = entity_of_handle(&reloaded, EntityHandle::Local(3));
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(scene_child)
            .map(ChildOf::parent),
        Some(outer_root)
    );
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(child_root)
            .map(ChildOf::parent),
        Some(outer_root)
    );
    assert_eq!(x_of(&reloaded, EntityHandle::Local(2)), 9.0);
    let outer_internal = internal_child_under(&reloaded, outer_root, guid(PREFAB_GUID));
    let child_internal = internal_child_under(&reloaded, child_root, guid(PREFAB_GUID));
    assert_eq!(
        x_of(&reloaded, handle_of(reloaded.world(), outer_internal)),
        8.0
    );
    assert_eq!(
        x_of(&reloaded, handle_of(reloaded.world(), child_internal)),
        12.0
    );

    // A scene child deletes and restores normally; an internal node is refused.
    let mut world = reloaded;
    world
        .despawn_node(EntityHandle::Local(2))
        .expect("the scene child tombstones");
    assert!(resolve_handle(world.world(), EntityHandle::Local(2)).is_none());
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(exported.node(2).is_none(), "the deleted scene child drops");
    world
        .restore_node(EntityHandle::Local(2), &library)
        .expect("the scene child restores");
    let restored = entity_of_handle(&world, EntityHandle::Local(2));
    assert_eq!(
        world.world().get::<ChildOf>(restored).map(ChildOf::parent),
        Some(entity_of_handle(&world, EntityHandle::Local(1)))
    );

    let internal_handle = handle_of(world.world(), outer_internal);
    let err = world
        .despawn_node(internal_handle)
        .expect_err("a prefab-internal node cannot be despawned");
    assert!(
        err.to_string()
            .contains("prefab node structure is read-only; open the prefab asset"),
        "unexpected refusal: {err}"
    );
    assert!(resolve_handle(world.world(), internal_handle).is_some());
}

#[test]
fn prefab_gates_classify_scene_rows_instances_and_internal_nodes() {
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    let plain = scene.add_root("Plain");
    let scene_child = scene.add_child(instance, "SceneChild");
    assert_eq!((instance, plain, scene_child), (1, 2, 3));
    scene.node_mut(instance).expect("instance row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");

    let instance_entity = entity_of_handle(&world, EntityHandle::Local(1));
    let plain_entity = entity_of_handle(&world, EntityHandle::Local(2));
    let scene_child_entity = entity_of_handle(&world, EntityHandle::Local(3));
    let internal_entity = internal_child_under(&world, instance_entity, guid(PREFAB_GUID));
    let runtime_entity = world.spawn_monster(1.0, 2.0);

    for (name, entity, internal, locked) in [
        ("plain scene row", plain_entity, false, false),
        (
            "scene child under instance",
            scene_child_entity,
            false,
            false,
        ),
        ("instance root", instance_entity, false, true),
        ("prefab-internal node", internal_entity, true, true),
        ("runtime entity", runtime_entity, false, false),
    ] {
        assert_eq!(
            is_prefab_internal(world.world(), entity),
            internal,
            "{name}: is_prefab_internal"
        );
        assert_eq!(
            is_prefab_component_locked(world.world(), entity),
            locked,
            "{name}: is_prefab_component_locked"
        );
    }

    // Engine move_node still refuses moving a prefab-internal node, while a
    // scene node may parent under an internal node as a structural override.
    let internal_handle = handle_of(world.world(), internal_entity);
    let err = world
        .move_node(internal_handle, Some(EntityHandle::Local(2)), 0)
        .expect_err("moving an internal node is refused");
    assert!(
        err.to_string()
            .contains("prefab node structure is read-only; open the prefab asset"),
        "{err}"
    );
    assert_eq!(
        world
            .world()
            .get::<ChildOf>(internal_entity)
            .map(ChildOf::parent),
        Some(instance_entity),
        "the refused move leaves the internal node under its instance root"
    );
    // Parenting a scene node under an internal node is allowed; use an
    // identity-transform prefab so the world-preserving reparent decomposes.
    let simple_guid = guid("018f0000-0000-7000-8000-0000000000cc");
    let mut simple = SceneFile::new(SceneKind::Prefab);
    let simple_root = simple.add_root("Simple");
    simple.add_child(simple_root, "Child");
    let simple_library = library_with(&[(simple_guid, simple)]);
    let mut simple_scene = SceneFile::new(SceneKind::Scene);
    let simple_instance = simple_scene.add_root("SimpleInstance");
    let simple_plain = simple_scene.add_root("Plain");
    simple_scene
        .node_mut(simple_instance)
        .expect("row exists")
        .prefab = Some(prefab_ref(simple_guid, Vec::new()));
    assert_eq!((simple_instance, simple_plain), (1, 2));
    let mut simple_world = EngineWorld::new();
    simple_world
        .spawn_scene_file(
            &scene_text(&simple_scene),
            AssetGuid::nil(),
            &simple_library,
        )
        .expect("simple scene loads");
    let simple_root_entity = entity_of_handle(&simple_world, EntityHandle::Local(1));
    let simple_internal = internal_child_under(&simple_world, simple_root_entity, simple_guid);
    let simple_internal_handle = handle_of(simple_world.world(), simple_internal);
    simple_world
        .move_node(EntityHandle::Local(2), Some(simple_internal_handle), 0)
        .expect("parenting a scene node under an internal node is allowed");
    assert_eq!(
        simple_world
            .world()
            .get::<ChildOf>(entity_of_handle(&simple_world, EntityHandle::Local(2)))
            .map(ChildOf::parent),
        Some(simple_internal)
    );
    let _ = plain_entity;
}

#[test]
fn spawn_prefab_places_the_root_and_keeps_no_authoring_metadata() {
    let registry = ComponentRegistry::with_builtins();
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let mut world = EngineWorld::new();
    let before = world.entity_count();
    let root = spawn_prefab(world.world_mut(), &library, guid(PREFAB_GUID), 100.0, 50.0)
        .expect("prefab spawns");

    let local = world
        .world()
        .get::<LocalTransform>(root)
        .expect("root local transform");
    assert_eq!(local.translation.x, 100.0);
    assert_eq!(local.translation.y, 50.0);
    assert_eq!(local.rotation, 0.5, "prefab rotation stays");
    assert_eq!(local.scale.x, 2.0, "prefab scale stays");
    assert_eq!(local.scale.y, 3.0);
    let global = world
        .world()
        .get::<GlobalTransform>(root)
        .expect("root global transform");
    assert_eq!(global.translation().x, 100.0);
    assert_eq!(global.translation().y, 50.0);
    assert!(world.world().get::<OrderSerial>(root).is_some());
    assert!(world.world().get::<SceneNodeMeta>(root).is_none());

    let children = child_entities(&world, root);
    assert_eq!(children.len(), 1);
    let child = children[0];
    let child_local = world
        .world()
        .get::<LocalTransform>(child)
        .expect("child local transform");
    assert_eq!(child_local.translation.x, 10.0);
    assert_eq!(child_local.translation.y, 0.0);
    assert!(world.world().get::<OrderSerial>(child).is_some());
    assert!(world.world().get::<SceneNodeMeta>(child).is_none());

    assert_eq!(world.entity_count(), before + 2);
    assert_eq!(world.next_node_id(), 1, "no local id is observed");
    assert_eq!(resolve_handle(world.world(), EntityHandle::Local(1)), None);
    assert!(matches!(
        handle_of(world.world(), root),
        EntityHandle::Runtime(_)
    ));
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(exported.nodes.is_empty(), "runtime entities never export");
}

#[test]
fn spawn_prefab_refuses_bad_coordinates_missing_guids_and_oversized_expansions() {
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let mut world = EngineWorld::new();
    let before = world.entity_count();
    for (x, y) in [
        (f32::NAN, 0.0),
        (0.0, f32::INFINITY),
        (0.0, f32::NEG_INFINITY),
    ] {
        assert!(
            spawn_prefab(world.world_mut(), &library, guid(PREFAB_GUID), x, y).is_err(),
            "({x}, {y}) must be refused"
        );
        assert_eq!(world.entity_count(), before);
    }
    assert!(spawn_prefab(world.world_mut(), &library, guid(OTHER_GUID), 0.0, 0.0).is_err());
    assert_eq!(world.entity_count(), before);

    let (branchy, branchy_guid) = branchy_library(17);
    let before = world.entity_count();
    assert!(
        spawn_prefab(world.world_mut(), &branchy, branchy_guid, 0.0, 0.0).is_err(),
        "an expansion past MAX_RESOLVED_NODES ({MAX_RESOLVED_NODES}) is refused"
    );
    assert_eq!(
        world.entity_count(),
        before,
        "a refused expansion spawns nothing"
    );
}

fn world_with_prefab_store(
    library: &Arc<PrefabLibrary>,
    paths: &[(&str, AssetGuid)],
) -> EngineWorld {
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(store_for(library, paths));
    world
}

#[test]
fn api_prefab_spawn_spawns_by_path_and_logs_every_refusal() {
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut world =
        world_with_prefab_store(&library, &[("prefabs/turret.prefab", guid(PREFAB_GUID))]);
    let (id, nodes) = world.api_prefab_spawn("prefabs/turret.prefab", 100.0, 100.0);
    assert_ne!(id, 0);
    assert_eq!(nodes, 2, "the root and its prefab child");
    let root = Entity::try_from_bits(id as u64).expect("a spawned entity id");
    let local = world
        .world()
        .get::<LocalTransform>(root)
        .expect("root local transform");
    assert_eq!((local.translation.x, local.translation.y), (100.0, 100.0));
    assert!(world.world().get::<SceneNodeMeta>(root).is_none());

    let _ = world.drain_script_log();
    for _ in 0..2 {
        assert_eq!(
            world.api_prefab_spawn("prefabs/missing.prefab", 0.0, 0.0),
            (0, 0)
        );
    }
    let lines = world.drain_script_log();
    assert_eq!(
        lines,
        vec![
            "engine.prefab.spawn: prefab prefabs/missing.prefab is not loaded".to_owned(),
            "engine.prefab.spawn: prefab prefabs/missing.prefab is not loaded".to_owned(),
        ],
        "each refusal logs its own line"
    );

    let before = world.entity_count();
    assert_eq!(
        world.api_prefab_spawn("prefabs/turret.prefab", f32::NAN, 0.0),
        (0, 0)
    );
    let lines = world.drain_script_log();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("engine.prefab.spawn: "), "{lines:?}");
    assert_eq!(world.entity_count(), before);

    let mut bare = EngineWorld::new();
    assert_eq!(
        bare.api_prefab_spawn("prefabs/turret.prefab", 0.0, 0.0),
        (0, 0)
    );
    assert_eq!(
        bare.drain_script_log(),
        vec!["engine.prefab.spawn: prefab prefabs/turret.prefab is not loaded".to_owned()]
    );
}

#[test]
fn api_prefab_spawn_bounds_the_echoed_path_on_refusal() {
    let mut world = EngineWorld::new();
    // 2,000 bytes of 2-byte characters: the cut must land on a boundary.
    let path = "é".repeat(1_000);
    assert_eq!(path.len(), 2_000);
    assert_eq!(world.api_prefab_spawn(&path, 0.0, 0.0), (0, 0));
    let lines = world.drain_script_log();
    assert_eq!(lines.len(), 1, "{lines:?}");
    let line = &lines[0];
    assert!(line.len() < 300, "{} bytes", line.len());
    assert!(line.starts_with("engine.prefab.spawn: prefab "), "{line:?}");
    assert!(line.ends_with("... is not loaded"), "{line:?}");
}

#[test]
fn api_prefab_spawn_is_deterministic_for_the_same_seed() {
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut first =
        world_with_prefab_store(&library, &[("prefabs/turret.prefab", guid(PREFAB_GUID))]);
    let mut second =
        world_with_prefab_store(&library, &[("prefabs/turret.prefab", guid(PREFAB_GUID))]);
    let (first_id, first_nodes) = first.api_prefab_spawn("prefabs/turret.prefab", 30.0, 40.0);
    let (second_id, second_nodes) = second.api_prefab_spawn("prefabs/turret.prefab", 30.0, 40.0);
    assert_ne!(first_id, 0);
    assert_eq!((first_id, first_nodes), (second_id, second_nodes));
    assert_eq!(
        state_hash(first.world()).expect("first world hashes"),
        state_hash(second.world()).expect("second world hashes")
    );
}

#[test]
fn engine_spawn_refuses_unknown_kinds_and_keeps_player_and_monster() {
    let mut world = EngineWorld::new();
    let before = world.entity_count();
    let _ = world.drain_script_log();
    assert_eq!(world.api_spawn("turret", 10.0, 20.0), 0);
    assert_eq!(world.entity_count(), before);
    assert_eq!(world.count_monsters(), 0);
    assert_eq!(world.count_players(), 0);
    assert_eq!(
        world.drain_script_log(),
        vec!["engine.spawn: unknown kind turret".to_owned()]
    );

    assert_eq!(world.api_spawn("turret", f32::NAN, 0.0), 0);
    let lines = world.drain_script_log();
    assert_eq!(lines.len(), 1);
    assert!(
        lines[0].starts_with("engine.spawn: requires finite x and y"),
        "{lines:?}"
    );

    assert_ne!(world.api_spawn("player", 1.0, 2.0), 0);
    assert_ne!(world.api_spawn("monster", 3.0, 4.0), 0);
    assert_eq!(world.count_players(), 1);
    assert_eq!(world.count_monsters(), 1);
}

#[test]
fn duplicate_node_copies_instances_with_the_live_difference() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root = entity_of_handle(&world, EntityHandle::Local(1));
    let child = internal_child_under(&world, root, guid(PREFAB_GUID));
    world
        .set_field(
            &registry,
            handle_of(world.world(), child),
            "Transform",
            "translation.x",
            FieldValue::F32(42.0),
        )
        .expect("unsaved leaf edit");
    let before = world.entity_count();
    let report = world
        .duplicate_node(&registry, EntityHandle::Local(1), 10)
        .expect("instance duplicates");
    assert_eq!(report.nodes, 2, "the root and its prefab child");
    assert_eq!(world.entity_count(), before + 2);
    assert!(resolve_handle(world.world(), EntityHandle::Local(10)).is_some());
    assert!(
        resolve_handle(world.world(), EntityHandle::Local(11)).is_none(),
        "the copy takes only scene-row ids"
    );

    let new_root = entity_of_handle(&world, EntityHandle::Local(10));
    let new_child = internal_child_under(&world, new_root, guid(PREFAB_GUID));
    assert_eq!(x_of(&world, handle_of(world.world(), new_child)), 42.0);

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let row = exported.node(10).expect("new row");
    assert_eq!(row.components, Map::new());
    let prefab = row.prefab.as_ref().expect("the copy stays an instance row");
    assert_eq!(prefab.guid, guid(PREFAB_GUID));
    assert_eq!(
        prefab.overrides,
        vec![over(2, "Transform", "translation.x", json!(42.0))]
    );
    assert_eq!(
        exported
            .node(1)
            .expect("source row")
            .prefab
            .as_ref()
            .expect("prefab")
            .overrides,
        vec![over(2, "Transform", "translation.x", json!(42.0))],
        "the source instance carries the same live edit"
    );

    let internal_handle = handle_of(world.world(), child);
    let err = world
        .duplicate_node(&registry, internal_handle, 20)
        .expect_err("a prefab-internal node cannot be duplicated");
    assert!(
        err.to_string()
            .contains("cannot duplicate a prefab-internal node"),
        "{err}"
    );
}

#[test]
fn duplicate_node_keeps_a_child_instance_unflattened_and_clears_only_new_ids() {
    let registry = ComponentRegistry::with_builtins();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));

    // A plain parent carrying an instance child duplicates into two rows.
    let mut scene = SceneFile::new(SceneKind::Scene);
    let parent = scene.add_root("Parent");
    let child_instance = scene.add_child(parent, "ChildInst");
    scene
        .set_component(parent, "Transform", json!({ "translation": [1.0, 1.0] }))
        .expect("parent transform");
    scene.node_mut(child_instance).expect("child row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));
    let before = world.entity_count();
    let report = world
        .duplicate_node(&registry, EntityHandle::Local(1), 20)
        .expect("parent duplicates");
    assert_eq!(
        report.nodes, 3,
        "plain parent + instance root + internal child"
    );
    assert_eq!(world.entity_count(), before + 3);
    assert!(resolve_handle(world.world(), EntityHandle::Local(20)).is_some());
    assert!(resolve_handle(world.world(), EntityHandle::Local(21)).is_some());
    assert!(resolve_handle(world.world(), EntityHandle::Local(22)).is_none());
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let plain = exported.node(20).expect("copied parent");
    assert!(plain.prefab.is_none());
    assert_eq!(plain.parent, None);
    let instance = exported.node(21).expect("copied child instance");
    assert_eq!(instance.parent, Some(20));
    assert_eq!(instance.components, Map::new());
    assert_eq!(
        instance.prefab.as_ref().expect("instance row").guid,
        guid(PREFAB_GUID)
    );
    let new_root = entity_of_handle(&world, EntityHandle::Local(21));
    let new_child = internal_child_under(&world, new_root, guid(PREFAB_GUID));
    assert_eq!(x_of(&world, handle_of(world.world(), new_child)), 10.0);

    // A tombstone on a row id beyond the scene-row count survives the copy.
    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    scene.next_local_id = 20;
    let doomed_a = scene.add_root("DoomedA");
    let doomed_b = scene.add_root("DoomedB");
    assert_eq!((instance, doomed_a, doomed_b), (1, 20, 21));
    scene.node_mut(instance).expect("instance row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));
    world
        .despawn_node(EntityHandle::Local(20))
        .expect("row 20 despawns");
    world
        .despawn_node(EntityHandle::Local(21))
        .expect("row 21 despawns");
    let report = world
        .duplicate_node(&registry, EntityHandle::Local(1), 20)
        .expect("instance duplicates into the free row id");
    assert_eq!(report.nodes, 2);
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    assert!(
        exported.node(21).is_none(),
        "the tombstone on id 21 is not cleared by the copy's expanded node count"
    );
}

#[test]
fn restore_node_restores_an_instance_row_from_the_library() {
    let library = library_with(&[(guid(PREFAB_GUID), turret_prefab())]);
    let scene = scene_with_instance(1, Vec::new());
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(&scene), AssetGuid::nil(), &library)
        .expect("scene loads");
    world
        .despawn_node(EntityHandle::Local(1))
        .expect("instance despawns");
    let report = world
        .restore_node(EntityHandle::Local(1), &library)
        .expect("instance restores");
    assert_eq!(report.nodes, 2);
    let root = entity_of_handle(&world, EntityHandle::Local(1));
    let child = internal_child_under(&world, root, guid(PREFAB_GUID));
    assert_eq!(x_of(&world, handle_of(world.world(), child)), 10.0);
}

fn gate_p_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    prefab
        .set_component(
            root,
            "Animator",
            json!({ "clip": "018f0000-0000-7000-8000-0000000000c1", "speed": 1, "playing": true }),
        )
        .expect("root animator");
    let child = prefab.add_child(root, "PChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
        .set_component(child, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .expect("child health");
    prefab
}

fn gate_q_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("QRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    let child = prefab.add_child(root, "QChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [4.0, 0.0] }))
        .expect("child transform");
    prefab
}

#[test]
fn prefab_structure_gate_refuses_prefab_nodes_and_allows_structural_edits() {
    let library = Arc::new(library_with(&[
        (guid(PREFAB_GUID), gate_p_prefab()),
        (guid(INNER_GUID), gate_q_prefab()),
    ]));
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 7,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "addedNodes": [ {{ "id": 5, "parent": 2, "order": 0, "name": "Nest",
            "components": {{ "Transform": {{ "translation": [3.0, 0.0] }} }},
            "prefab": {{ "guid": "{q}", "overrides": [] }} }} ] }} }}
  ]
}}"#,
        p = PREFAB_GUID,
        q = INNER_GUID
    );
    let mut world = EngineWorld::new();
    let warnings = world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("loads")
        .warnings;
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(store_for(&library, &[]));
    let registry = ComponentRegistry::with_builtins();
    let readonly = "prefab node structure is read-only; open the prefab asset";

    let p_child =
        resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(2)).unwrap();
    let q_child =
        resolve_handle_in(world.world(), guid(INNER_GUID), EntityHandle::Local(2)).unwrap();

    let error = world
        .despawn_node(handle_of(world.world(), p_child))
        .expect_err("despawn of a prefab node is refused");
    assert!(error.to_string().contains(readonly), "{error}");
    let error = world
        .despawn_node(handle_of(world.world(), q_child))
        .expect_err("despawn of a nested prefab node is refused");
    assert!(error.to_string().contains(readonly), "{error}");
    let error = world
        .move_node(handle_of(world.world(), p_child), None, 0)
        .expect_err("re-parenting a prefab node is refused");
    assert!(error.to_string().contains(readonly), "{error}");

    world
        .add_component(&registry, handle_of(world.world(), p_child), "SpriteColor")
        .expect("component adds on an internal node");
    world
        .remove_component(&registry, handle_of(world.world(), p_child), "Health")
        .expect("prefab component removes on an internal node");
    let state = world
        .entity_prefab_state(&registry, handle_of(world.world(), p_child))
        .expect("prefab state reads");
    assert_eq!(state.removed_components, vec!["Health".to_owned()]);
    assert_eq!(state.added_components, vec!["SpriteColor".to_owned()]);
    world
        .add_component(&registry, handle_of(world.world(), q_child), "SpriteColor")
        .expect("component adds on a nested instance's internal node");

    let error = world
        .add_component(&registry, handle_of(world.world(), p_child), "Transform")
        .expect_err("Transform is not attachable");
    assert!(
        error.to_string().contains("cannot be added or removed"),
        "{error}"
    );
    let error = world
        .remove_component(&registry, handle_of(world.world(), p_child), "Transform")
        .expect_err("Transform is not removable");
    assert!(
        error.to_string().contains("cannot be added or removed"),
        "{error}"
    );

    world
        .set_user_field(
            handle_of(world.world(), p_child),
            "stats",
            "hp",
            UserValue::Number(3.0),
        )
        .expect("user field writes on an internal node");

    world
        .spawn_node(
            NewNode {
                id: 6,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Extra spawns");
    world
        .move_node(
            EntityHandle::Local(6),
            Some(EntityHandle::Runtime(EntityId::from_entity(p_child))),
            0,
        )
        .expect("Extra moves under the internal node");
    world
        .move_node(EntityHandle::Local(6), None, 0)
        .expect("the added node moves back out to the roots");

    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    let reload_warnings = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("reloads")
        .warnings;
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let again = reloaded.export_scene_text(&registry).expect("re-exports");
    assert_eq!(text, again, "post-gate-probe export round-trips");
}
