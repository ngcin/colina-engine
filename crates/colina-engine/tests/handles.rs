//! Stable entity handles: canonical text grammar, local resolution and the
//! scene load report.

use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, SceneError};
use colina_engine::{state_hash, AssetGuid, EngineWorld, EntityHandle, EntityId, SceneNodeMeta};

const SAMPLE: &str = include_str!("fixtures/nodes.scene");

const GOOD_TEXTS: [&str; 6] = [
    "local:0",
    "local:12",
    "local:4294967295",
    "entity:0",
    "entity:7",
    "entity:18446744073709551615",
];

const BAD_TEXTS: [&str; 20] = [
    "",
    "12",
    "local:",
    "entity:",
    "local:01",
    "local:4294967296",
    "entity:18446744073709551616",
    "entity:-1",
    "local:+1",
    "local: 1",
    "local:1 ",
    "local:1.0",
    "entity:0x10",
    "foo:1",
    "LOCAL:1",
    "local:1:2",
    "entity:1e3",
    "local:1\n",
    "entity:1\n",
    "local:1\t",
];

#[test]
fn handle_text_round_trips() {
    for text in GOOD_TEXTS {
        let handle = EntityHandle::parse(text).unwrap_or_else(|| panic!("\"{text}\" must parse"));
        assert_eq!(handle.to_text(), text, "the canonical text is the input");
        assert_eq!(EntityHandle::parse(&handle.to_text()), Some(handle));
    }
    // Handles built from live ids round-trip through text as well.
    for id in [0_u32, 12, u32::MAX] {
        let handle = EntityHandle::Local(id);
        assert_eq!(EntityHandle::parse(&handle.to_text()), Some(handle));
    }
    let runtime = EntityHandle::Runtime(EntityId::from_bits(7).expect("index-only bits are valid"));
    assert_eq!(EntityHandle::parse(&runtime.to_text()), Some(runtime));
}

#[test]
fn non_canonical_text_is_not_a_handle() {
    for text in BAD_TEXTS {
        assert_eq!(EntityHandle::parse(text), None, "{text:?} must not parse");
    }
}

#[test]
fn a_local_handle_resolves_the_declared_node() {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");

    let entity =
        resolve_handle(world.world(), EntityHandle::Local(5)).expect("local:5 is a live node");
    let meta = world
        .world()
        .get::<SceneNodeMeta>(entity)
        .expect("a scene node carries its authoring metadata");
    assert_eq!(meta.name, "Turret B");
    assert_eq!(meta.source_id, 5);
    let snap = world.snapshot(entity).expect("snapshot");
    assert_eq!(snap.handle, EntityHandle::Local(5));
    assert_eq!(snap.name.as_deref(), Some("Turret B"));

    assert_eq!(
        resolve_handle(world.world(), EntityHandle::Local(999)),
        None,
        "an undeclared node id resolves to nothing"
    );

    world
        .world_mut()
        .get_entity_mut(entity)
        .expect("node is alive")
        .despawn();
    assert_eq!(
        resolve_handle(world.world(), EntityHandle::Local(5)),
        None,
        "a despawned node drops its handle"
    );
}

#[test]
fn the_sample_scene_reports_its_nodes_and_warnings() {
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    assert_eq!(report.nodes, 6);
    assert_eq!(
        report.warnings,
        vec![
            "node 6: prefab 018f0000-0000-7000-8000-0000000000ff is missing".to_owned(),
            "node 3: unknown component \"Future\"".to_owned(),
        ]
    );
}

#[test]
fn spawn_scene_file_rejects_broken_input_without_touching_the_world() {
    let mut world = EngineWorld::new();
    world.spawn_monster(10.0, 10.0);
    let before = world.entity_count();
    let prefabs = PrefabLibrary::new();
    let guid = AssetGuid::nil();

    let bad_json = world.spawn_scene_file("{ not json", guid, &prefabs);
    assert!(
        matches!(bad_json, Err(SceneError::Json(_))),
        "got {bad_json:?}"
    );
    assert_eq!(
        world.entity_count(),
        before,
        "a parse failure spawns nothing"
    );

    let wrong_format =
        r#"{"format":"lemon","version":1,"kind":"scene","next_local_id":1,"nodes":[]}"#;
    assert_eq!(
        world.spawn_scene_file(wrong_format, guid, &prefabs),
        Err(SceneError::InvalidFormat {
            expected: "colina",
            actual: "lemon".to_owned(),
        })
    );
    assert_eq!(
        world.entity_count(),
        before,
        "a format failure spawns nothing"
    );

    let duplicate = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":9,"nodes":[
        {"id": 3, "order": 0, "name": "A"},
        {"id": 3, "order": 1, "name": "B"}
    ]}"#;
    assert_eq!(
        world.spawn_scene_file(duplicate, guid, &prefabs),
        Err(SceneError::DuplicateNodeId(3))
    );
    assert_eq!(
        world.entity_count(),
        before,
        "a structural failure spawns nothing"
    );
    assert_eq!(
        world.count_monsters(),
        1,
        "the pre-existing world is intact"
    );
}

#[test]
fn a_loaded_scene_world_still_hashes() {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    assert!(
        state_hash(world.world()).is_ok(),
        "SceneNodeMeta is exempt from the digest"
    );
}
