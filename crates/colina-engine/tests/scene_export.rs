//! Scene export: an untouched document round-trips byte for byte, edits rewrite
//! only the leaves that differ, source shapes and unknown data survive, and new
//! nodes append after the source rows. Every result is either a valid document
//! or an `Err`; nothing here panics on document or world content.

use std::collections::BTreeMap;
use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map, Value};

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::pick::{handle_of, resolve_handle, resolve_handle_in};
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, SceneFile, SceneKind, SceneNode,
};
use colina_engine::{
    export_scene_file, AssetGuid, EditError, EngineWorld, EntityHandle, EntityId, LocalIdAllocator,
    LocalTransform, NewNode, OrderSerial, SceneError, SceneNodeMeta, UserFields, UserValue,
};

const FIXTURE: &str = include_str!("fixtures/scene_roundtrip.scene");

const MALFORMED: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 4,
  "nodes": [
    {
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Broken",
      "components": {
        "Health": "oops",
        "Team": "big",
        "Transform": {
          "translation": [
            1
          ]
        }
      }
    }
  ]
}"#;

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_builtins()
}

fn source_file() -> SceneFile {
    SceneFile::from_json_str(FIXTURE).expect("the round-trip fixture parses")
}

fn load_fixture() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(FIXTURE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the round-trip fixture loads");
    world
}

fn export_source(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    source: &SceneFile,
) -> SceneFile {
    export_scene_file(world.world(), registry, Some(source), AssetGuid::nil())
        .expect("export succeeds")
}

fn export(world: &EngineWorld, registry: &ComponentRegistry) -> SceneFile {
    export_source(world, registry, &source_file())
}

fn node(file: &SceneFile, id: u32) -> &SceneNode {
    file.node(id)
        .unwrap_or_else(|| panic!("node {id} is in the document"))
}

fn components(file: &SceneFile, id: u32) -> &Map<String, Value> {
    &node(file, id).components
}

fn component<'a>(file: &'a SceneFile, id: u32, name: &str) -> &'a Value {
    components(file, id)
        .get(name)
        .unwrap_or_else(|| panic!("node {id} has component {name}"))
}

#[test]
fn canonical_fixture_round_trips_byte_for_byte() {
    let parsed = source_file();
    let pretty = parsed
        .to_json_string_pretty()
        .expect("the fixture serializes");
    assert_eq!(
        format!("{pretty}\n"),
        FIXTURE,
        "the fixture is canonical pretty JSON plus one newline"
    );

    let world = load_fixture();
    let registry = registry();
    let text = world
        .export_scene_text(&registry)
        .expect("export text succeeds");
    assert_eq!(
        text, FIXTURE,
        "an untouched world exports the document verbatim"
    );
    assert_eq!(
        export(&world, &registry),
        parsed,
        "the exported document equals the source document"
    );
}

#[test]
fn edited_leaves_keep_source_shapes_and_unknown_fields() {
    let registry = registry();
    let mut world = load_fixture();
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(110.0),
        )
        .expect("the local x writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Team",
            "value",
            FieldValue::U8(3),
        )
        .expect("the bare-number team writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "Health",
            "current",
            FieldValue::F32(7.0),
        )
        .expect("the array-shaped health writes");

    let source = source_file();
    let exported = export_source(&world, &registry, &source);
    let transform = component(&exported, 1, "Transform");
    assert_eq!(transform["tag"], json!(7), "unknown component fields stay");
    let translation = transform["translation"]
        .as_array()
        .expect("the array shape stays an array");
    assert_eq!(translation.len(), 2);
    assert_eq!(translation[0].as_f64(), Some(110.0));
    assert_eq!(
        translation[1].as_i64(),
        Some(360),
        "an untouched integer stays an integer"
    );
    assert_eq!(transform["scale"], json!([2, 1]), "untouched leaves stay");
    assert_eq!(
        component(&exported, 1, "Team").as_i64(),
        Some(3),
        "the bare-number authoring shape stays"
    );
    assert_eq!(
        component(&exported, 2, "Health"),
        &json!([7.0, 6]),
        "the array authoring shape stays an array"
    );
    assert_eq!(
        component(&exported, 1, "Health"),
        &json!({ "current": 80, "max": 80 }),
        "the untouched object shape stays an object"
    );
    assert_eq!(
        node(&exported, 1).extra,
        node(&source, 1).extra,
        "node extra stays"
    );
}

#[test]
fn a_missing_leaf_slot_is_added_on_edit() {
    let registry = registry();
    let mut world = load_fixture();
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "rotation",
            FieldValue::F32(0.25),
        )
        .expect("the rotation writes");

    let exported = export(&world, &registry);
    let transform = component(&exported, 1, "Transform");
    assert_eq!(
        transform["rotation"].as_f64(),
        Some(0.25),
        "a leaf without a source slot is added"
    );
    assert_eq!(transform["tag"], json!(7));
    assert_eq!(transform["translation"], json!([640, 360]));
    assert_eq!(transform["scale"], json!([2, 1]));
}

#[test]
fn component_additions_and_removals_reach_the_file() {
    let registry = registry();
    let mut world = load_fixture();
    world
        .remove_component(&registry, EntityHandle::Local(2), "Velocity")
        .expect("the velocity removes");
    world
        .add_component(&registry, EntityHandle::Local(5), "Health")
        .expect("the health adds");
    world
        .add_component(&registry, EntityHandle::Local(5), "Monster")
        .expect("the tag adds");

    let exported = export(&world, &registry);
    assert!(
        !components(&exported, 2).contains_key("Velocity"),
        "a removed component leaves the file"
    );
    assert_eq!(
        component(&exported, 5, "Health"),
        &json!([10.0, 10.0]),
        "an added component starts at its default"
    );
    assert_eq!(
        component(&exported, 5, "Monster"),
        &Value::Null,
        "an added label writes its canonical null"
    );
}

#[test]
fn implicit_components_only_materialize_when_edited() {
    let registry = registry();
    let mut world = load_fixture();

    let untouched = export(&world, &registry);
    assert!(
        components(&untouched, 5).is_empty(),
        "implicit defaults never inflate an untouched row"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(5),
            "Transform",
            "translation.x",
            FieldValue::F32(5.0),
        )
        .expect("the implicit transform writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "RenderOrder",
            "z",
            FieldValue::I32(9),
        )
        .expect("the implicit render order writes");
    let edited = export(&world, &registry);
    let transform = component(&edited, 5, "Transform");
    assert_eq!(transform["translation"][0].as_f64(), Some(5.0));
    assert_eq!(transform["translation"][1].as_f64(), Some(0.0));
    assert_eq!(transform["rotation"].as_f64(), Some(0.0));
    assert_eq!(transform["scale"], json!([1.0, 1.0]));
    assert_eq!(
        component(&edited, 2, "RenderOrder"),
        &json!({ "layer": 0, "z": 9, "y_sort": false }),
        "an edited implicit component writes its canonical shape"
    );

    // An explicit team is a real file key, so its removal deletes it.
    world
        .remove_component(&registry, EntityHandle::Local(1), "Team")
        .expect("the explicit team removes from the live world");
    assert!(
        !components(&export(&world, &registry), 1).contains_key("Team"),
        "removing an explicit team deletes the file key"
    );
}

#[test]
fn unknown_data_survives_an_edit() {
    let registry = registry();
    let mut world = load_fixture();
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.y",
            FieldValue::F32(42.0),
        )
        .expect("the local y writes");

    let source = source_file();
    let exported = export_source(&world, &registry, &source);
    assert_eq!(exported.extra, source.extra, "top-level extra stays");
    assert_eq!(
        node(&exported, 1).extra,
        node(&source, 1).extra,
        "node extra stays"
    );
    assert_eq!(
        component(&exported, 8, "Future"),
        component(&source, 8, "Future"),
        "an unknown component stays"
    );
    assert_eq!(
        node(&exported, 6).prefab,
        node(&source, 6).prefab,
        "prefab guid, overrides and extra stay"
    );
    assert_eq!(
        component(&exported, 2, "Monster"),
        &Value::Null,
        "a label component stays"
    );
}

#[test]
fn a_sprite_color_round_trips_and_writes_each_channel() {
    const COLOR_SCENE: &str = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 2,
      "nodes": [
        {
          "id": 1,
          "parent": null,
          "order": 0,
          "name": "Tinted",
          "components": {
            "Transform": { "translation": [3, 4] },
            "SpriteColor": { "r": 10, "g": 20, "b": 30, "a": 40 }
          }
        }
      ]
    }"#;
    let registry = registry();
    let source = SceneFile::from_json_str(COLOR_SCENE).expect("the color scene parses");
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(COLOR_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the color scene loads");

    let untouched = export_source(&world, &registry, &source);
    assert_eq!(
        component(&untouched, 1, "SpriteColor"),
        &json!({ "r": 10, "g": 20, "b": 30, "a": 40 }),
        "all four fields read back from the scene file"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteColor",
            "a",
            FieldValue::U8(128),
        )
        .expect("the alpha channel writes");
    let edited = export_source(&world, &registry, &source);
    assert_eq!(
        component(&edited, 1, "SpriteColor"),
        &json!({ "r": 10, "g": 20, "b": 30, "a": 128 }),
        "an edit rewrites exactly the changed channel"
    );
}

#[test]
fn malformed_source_values_stay_verbatim_until_edited() {
    let registry = registry();
    let source = SceneFile::from_json_str(MALFORMED).expect("the malformed fixture parses");
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(MALFORMED, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("malformed component values still load");

    let untouched = export_source(&world, &registry, &source);
    assert_eq!(
        components(&untouched, 1),
        &node(&source, 1).components,
        "degraded source values stay verbatim while untouched"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(2.0),
        )
        .expect("the malformed transform is editable through its default");
    world
        .add_component(&registry, EntityHandle::Local(1), "Health")
        .expect("health adds over the malformed value");
    world
        .add_component(&registry, EntityHandle::Local(1), "SpriteTexture")
        .expect("the sprite texture adds over the malformed value");

    let edited = export_source(&world, &registry, &source);
    assert_eq!(
        component(&edited, 1, "Transform"),
        &json!({
            "translation": [2.0, 0.0],
            "rotation": 0.0,
            "scale": [1.0, 1.0],
        }),
        "an edited malformed component is rewritten in canonical shape"
    );
    assert_eq!(component(&edited, 1, "Health"), &json!([10.0, 10.0]));
    assert_eq!(
        component(&edited, 1, "SpriteTexture"),
        &json!({
            "guid": "00000000-0000-0000-0000-000000000000",
            "region": 0,
        })
    );
    assert_eq!(
        component(&edited, 1, "Team"),
        &json!(1),
        "adding a sprite also writes the default team"
    );
}

#[test]
fn source_rows_without_live_entities_stay_verbatim() {
    let registry = registry();
    let mut world = load_fixture();
    let source = source_file();
    world
        .despawn_node(EntityHandle::Local(2))
        .expect("the child despawns");

    let exported = export_source(&world, &registry, &source);
    assert_eq!(
        exported.nodes.len(),
        source.nodes.len(),
        "no row disappears"
    );
    assert_eq!(
        node(&exported, 2),
        node(&source, 2),
        "a row without a live entity stays whole"
    );
    assert_eq!(
        node(&exported, 1).components,
        node(&source, 1).components,
        "other live rows still export unchanged"
    );
}

#[test]
fn new_nodes_append_in_order_and_carry_their_metadata() {
    let registry = registry();
    let mut world = load_fixture();
    // Spawn in reverse so the append sort cannot come from spawn order.
    world
        .spawn_node(
            NewNode {
                id: 13,
                name: "Later".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the first generated node spawns");
    world
        .spawn_node(
            NewNode {
                id: 12,
                name: "Earlier".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the second generated node spawns");
    world
        .set_field(
            &registry,
            EntityHandle::Local(13),
            "Transform",
            "translation.x",
            FieldValue::F32(7.5),
        )
        .expect("the generated transform writes");

    let parent = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root 1 is live");
    let child = resolve_handle(world.world(), EntityHandle::Local(12)).expect("node 12 is live");
    world.world_mut().entity_mut(child).insert(ChildOf(parent));

    let source = source_file();
    let exported = export_source(&world, &registry, &source);
    assert_eq!(exported.nodes.len(), source.nodes.len() + 2);
    let appended: Vec<u32> = exported.nodes[source.nodes.len()..]
        .iter()
        .map(|node| node.id)
        .collect();
    assert_eq!(appended, vec![13, 12], "append order is (order, id)");

    let later = node(&exported, 13);
    assert_eq!(later.name, "Later");
    assert_eq!(later.order, 4, "one past the largest live root order");
    assert_eq!(later.parent, None);
    let transform = component(&exported, 13, "Transform");
    assert_eq!(transform["translation"][0].as_f64(), Some(7.5));
    assert_eq!(
        component(&exported, 13, "RenderOrder"),
        &json!({ "layer": 0, "z": 0, "y_sort": false })
    );
    assert_eq!(component(&exported, 13, "VisibilityLayer"), &json!(0));

    let earlier = node(&exported, 12);
    assert_eq!(earlier.parent, Some(1), "the child link is written");
    assert_eq!(earlier.order, 5);
    assert_eq!(
        exported.next_local_id, 14,
        "max(allocator 14, source 12, max id + 1)"
    );
}

#[test]
fn source_less_worlds_export_only_authoring_nodes() {
    let registry = registry();
    let mut world = EngineWorld::new();
    world
        .spawn_node(
            NewNode {
                id: 1,
                name: "Only".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    // A runtime entity carries no authoring metadata and is not a node.
    let runtime = world.world_mut().spawn_empty().id();
    world
        .world_mut()
        .entity_mut(runtime)
        .insert(LocalTransform::default());

    let exported = export_scene_file(world.world(), &registry, None, AssetGuid::nil())
        .expect("a source-less export succeeds");
    assert_eq!(exported.kind, SceneKind::Scene);
    assert_eq!(exported.nodes.len(), 1, "runtime entities never export");
    assert_eq!(node(&exported, 1).name, "Only");
    assert_eq!(exported.next_local_id, 2);

    let text = world
        .export_scene_text(&registry)
        .expect("export text succeeds");
    assert!(text.ends_with('\n'), "the text ends with one newline");
    let parsed = SceneFile::from_json_str(&text).expect("the exported text parses");
    assert_eq!(parsed.nodes.len(), 1);
}

#[test]
fn f32_leaves_use_shortest_round_trip_text() {
    let registry = registry();
    let cases: &[(f32, &str)] = &[(0.2, "0.2"), (0.1, "0.1"), (1.0 / 3.0, "0.33333334")];

    for &(value, expected) in cases {
        let mut world = load_fixture();
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "Transform",
                "translation.x",
                FieldValue::F32(value),
            )
            .expect("the local x writes");
        let text = world
            .export_scene_text(&registry)
            .expect("export text succeeds");
        assert!(
            text.contains(expected),
            "{value:?} serializes as {expected}"
        );
        let widened = f64::from(value).to_string();
        if widened != expected {
            assert!(
                !text.contains(&widened),
                "{value:?} must not serialize as the widened {widened}"
            );
        }

        let reloaded = SceneFile::from_json_str(&text).expect("the exported text parses");
        let round_tripped = component(&reloaded, 1, "Transform")["translation"][0]
            .as_f64()
            .expect("the leaf is a number") as f32;
        assert_eq!(round_tripped, value, "the text reads back as the same f32");
    }
}

#[test]
fn export_never_panics_and_returns_a_valid_document() {
    let registry = registry();
    let source = source_file();

    // A world that never loaded the document keeps every source row.
    let empty = EngineWorld::new();
    let passthrough = export_scene_file(empty.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("untouched source rows stay valid");
    passthrough
        .validate()
        .expect("the untouched source document is valid");

    // Duplicate ids are refused instead of written.
    let mut duplicate = SceneFile::new(SceneKind::Scene);
    duplicate.next_local_id = 2;
    let row = SceneNode {
        id: 1,
        parent: None,
        order: 0,
        name: "Twice".to_owned(),
        visible: true,
        locked: false,
        components: serde_json::Map::new(),
        cells: None,
        prefab: None,
        extra: serde_json::Map::new(),
    };
    duplicate.nodes.push(row.clone());
    duplicate.nodes.push(row);
    assert!(matches!(
        export_scene_file(empty.world(), &registry, Some(&duplicate), AssetGuid::nil()),
        Err(SceneError::DuplicateNodeId(1))
    ));

    // A non-finite live leaf degrades to a null slot instead of a panic.
    let mut nan_world = load_fixture();
    let entity = resolve_handle(nan_world.world(), EntityHandle::Local(1)).expect("node 1 is live");
    nan_world
        .world_mut()
        .get_mut::<LocalTransform>(entity)
        .expect("the node has a local transform")
        .translation
        .x = f32::NAN;
    match export_scene_file(
        nan_world.world(),
        &registry,
        Some(&source),
        AssetGuid::nil(),
    ) {
        Ok(file) => file
            .validate()
            .expect("the NaN export is still a valid file"),
        Err(error) => assert!(!error.to_string().is_empty()),
    }

    // A self-parent on a generated node degrades to a root.
    let mut cyclic = EngineWorld::new();
    cyclic
        .spawn_node(
            NewNode {
                id: 1,
                name: "Loop".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    let entity = resolve_handle(cyclic.world(), EntityHandle::Local(1)).expect("node 1 is live");
    cyclic
        .world_mut()
        .entity_mut(entity)
        .insert(ChildOf(entity));
    let exported = export_scene_file(cyclic.world(), &registry, None, AssetGuid::nil())
        .expect("a self-parenting node still exports");
    exported
        .validate()
        .expect("the exported document drops the self-parent");
    assert_eq!(node(&exported, 1).parent, None);
}

#[test]
fn next_local_id_takes_the_largest_of_three_sources() {
    let registry = registry();
    let source = source_file();

    // The source document's mark wins.
    let mut world = load_fixture();
    world
        .world_mut()
        .insert_resource(LocalIdAllocator { next: 3 });
    assert_eq!(export_source(&world, &registry, &source).next_local_id, 12);

    // The live allocator wins.
    world
        .world_mut()
        .insert_resource(LocalIdAllocator { next: 20 });
    assert_eq!(export_source(&world, &registry, &source).next_local_id, 20);

    // The largest node id + 1 wins.
    let mut generated = EngineWorld::new();
    generated
        .spawn_node(
            NewNode {
                id: 5,
                name: "Five".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    generated
        .world_mut()
        .insert_resource(LocalIdAllocator { next: 1 });
    let exported = export_scene_file(generated.world(), &registry, None, AssetGuid::nil())
        .expect("the source-less export succeeds");
    assert_eq!(exported.next_local_id, 6);
}

#[test]
fn a_scene_row_wins_over_a_prefab_internal_id_on_export() {
    let registry = registry();
    let prefab_guid = AssetGuid::parse("018f0000-0000-7000-8000-0000000000aa")
        .expect("the fixed prefab guid parses");
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PrefabRoot");
    let child = prefab.add_child(root, "PrefabChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("the prefab child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the prefab registers");

    let mut world = EngineWorld::new();
    let scene = r#"{
        "format":"colina","version":1,"kind":"scene","next_local_id":3,
        "nodes":[{"id":2,"parent":null,"order":0,"name":"SceneRow",
                  "components":{"Transform":{"translation":[10.0,20.0]}}}]
    }"#;
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    // The instance is spawned after the scene, so an id-only lookup that picks
    // the smallest entity bits lands on the colliding prefab child.
    world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Instance".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");

    let text = world
        .export_scene_text(&registry)
        .expect("the export succeeds");
    let exported = SceneFile::from_json_str(&text).expect("the exported text parses");
    let row = node(&exported, 2);
    assert_eq!(
        row.name, "SceneRow",
        "the row keeps the scene entity, not the colliding prefab child"
    );
    assert_eq!(
        component(&exported, 2, "Transform")["translation"][0],
        json!(10.0),
        "the row carries the scene entity's live transform"
    );
}

/// A one-node scene with a user-component block (`block` is the bare JSON of
/// the block).
fn user_scene(block: &str) -> String {
    format!(
        r#"{{
            "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
            "nodes": [
                {{ "id": 1, "parent": null, "order": 0, "name": "Hero",
                   "components": {{ "Transform": {{ "translation": [0, 0] }},
                                    "UserFields": {block} }} }}
            ]
        }}"#
    )
}

fn load_user_scene(block: &str) -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&user_scene(block), AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the user scene loads");
    world
}

#[test]
fn user_fields_round_trip_verbatim_and_edit_only_the_changed_leaf() {
    let registry = registry();
    let source_text = user_scene(
        r#"{ "hero": { "score": 1, "name": "run" }, "future": { "n": 4, "flag": true } }"#,
    );
    let source = SceneFile::from_json_str(&source_text).expect("the source parses");
    let mut world = load_user_scene(
        r#"{ "hero": { "score": 1, "name": "run" }, "future": { "n": 4, "flag": true } }"#,
    );
    let untouched = export_source(&world, &registry, &source);
    assert_eq!(
        component(&untouched, 1, "UserFields"),
        component(&source, 1, "UserFields"),
        "an untouched block stays verbatim, unknown schemas included"
    );

    world
        .set_user_field(
            EntityHandle::Local(1),
            "hero",
            "score",
            UserValue::Number(2.5),
        )
        .expect("the user leaf writes");
    let edited = export_source(&world, &registry, &source);
    assert_eq!(
        component(&edited, 1, "UserFields"),
        &json!({
            "hero": { "score": 2.5, "name": "run" },
            "future": { "n": 4, "flag": true },
        }),
        "only the changed leaf moves; the sibling values and unknown schemas stay"
    );
}

#[test]
fn a_new_empty_user_block_is_written_to_the_file() {
    let registry = registry();
    let block = r#"{ "hero": { "score": 1 }, "future": { "n": 4, "flag": true } }"#;
    let source = SceneFile::from_json_str(&user_scene(block)).expect("the source parses");
    let mut world = load_user_scene(block);
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("node 1 is live");
    world
        .world_mut()
        .get_mut::<UserFields>(entity)
        .expect("the user component is live")
        .entries
        .insert("empty".into(), BTreeMap::new());

    let exported = export_source(&world, &registry, &source);
    assert_eq!(
        component(&exported, 1, "UserFields"),
        &json!({
            "hero": { "score": 1 },
            "future": { "n": 4, "flag": true },
            "empty": {},
        }),
        "a live empty block is written beside the untouched source blocks"
    );
}

#[test]
fn a_degraded_user_block_survives_a_save_and_repairs_on_edit() {
    let registry = registry();
    let source_text = user_scene(r#"{ "hero": { "score": [700] } }"#);
    let source = SceneFile::from_json_str(&source_text).expect("the source parses");
    let mut world = load_user_scene(r#"{ "hero": { "score": [700] } }"#);

    let untouched = export_source(&world, &registry, &source);
    assert_eq!(
        component(&untouched, 1, "UserFields"),
        &json!({ "hero": { "score": [700] } }),
        "the bad block the loader degraded is kept verbatim on save"
    );

    world
        .set_user_field(
            EntityHandle::Local(1),
            "hero",
            "score",
            UserValue::Number(5.5),
        )
        .expect("the repaired leaf writes");
    let edited = export_source(&world, &registry, &source);
    assert_eq!(
        component(&edited, 1, "UserFields"),
        &json!({ "hero": { "score": 5.5 } }),
        "editing the block rewrites the bad leaf in place"
    );
}

#[test]
fn a_removed_user_component_leaves_the_file() {
    let registry = registry();
    let block = r#"{ "hero": { "score": 1 }, "loot": { "value": 2 } }"#;
    let source = SceneFile::from_json_str(&user_scene(block)).expect("the source parses");
    let mut world = load_user_scene(block);
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("node 1 is live");
    let id = entity.to_bits() as i64;
    world
        .user_detach(id, "hero")
        .expect("the first schema detaches");
    world
        .user_detach(id, "loot")
        .expect("the last schema removes the component");
    let exported = export_source(&world, &registry, &source);
    assert!(
        !components(&exported, 1).contains_key("UserFields"),
        "a component the file declared and the live entity lost removes its key"
    );
}

#[test]
fn a_detached_user_schema_leaves_the_file_and_stays_gone() {
    let registry = registry();
    let block = r#"{ "hero": { "score": 1 }, "loot": { "value": 2 } }"#;
    let source = SceneFile::from_json_str(&user_scene(block)).expect("the source parses");
    let mut world = load_user_scene(block);
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("node 1 is live");
    world
        .user_detach(entity.to_bits() as i64, "hero")
        .expect("the hero schema detaches");
    let exported = export_source(&world, &registry, &source);
    assert_eq!(
        component(&exported, 1, "UserFields"),
        &json!({ "loot": { "value": 2 } }),
        "the detached schema leaves the block, the live one stays"
    );

    let text = exported
        .to_json_string_pretty()
        .expect("the exported document serializes");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported scene reloads");
    let fields = reloaded
        .user_fields(EntityHandle::Local(1))
        .expect("the reloaded node keeps a block");
    assert!(
        !fields.entries.contains_key("hero"),
        "the detached schema does not come back on load"
    );
    assert_eq!(
        fields.entries["loot"]["value"],
        UserValue::Number(2.0),
        "the live schema's value survives the round trip"
    );
}

#[test]
fn a_new_node_writes_its_user_block_canonically() {
    let registry = registry();
    let mut world = EngineWorld::new();
    world
        .spawn_node(
            NewNode {
                id: 1,
                name: "Generated".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    world
        .set_user_field(
            EntityHandle::Local(1),
            "alpha",
            "beta",
            UserValue::Number(12.0),
        )
        .expect("the user leaf writes");
    world
        .set_user_field(
            EntityHandle::Local(1),
            "alpha",
            "run",
            UserValue::Bool(true),
        )
        .expect("a second leaf writes");

    let exported = export_scene_file(world.world(), &registry, None, AssetGuid::nil())
        .expect("the source-less export succeeds");
    assert_eq!(
        component(&exported, 1, "UserFields"),
        &json!({ "alpha": { "beta": 12.0, "run": true } }),
        "a generated node writes its block in canonical shape"
    );

    // The exported text reads back into the same component.
    let text = world
        .export_scene_text(&registry)
        .expect("the export text succeeds");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported scene loads");
    assert_eq!(
        reloaded
            .user_fields(EntityHandle::Local(1))
            .expect("the node is live")
            .entries["alpha"]["beta"],
        UserValue::Number(12.0)
    );
}

#[test]
fn untouched_scene_with_gaps_and_duplicate_orders_exports_byte_for_byte() {
    let registry = registry();
    let mut source = SceneFile::new(SceneKind::Scene);
    let a = source.add_root("A");
    let b = source.add_root("B");
    let c = source.add_root("C");
    let a1 = source.add_child(a, "A1");
    let a2 = source.add_child(a, "A2");
    source.node_mut(a).expect("row a").order = 5;
    source.node_mut(b).expect("row b").order = 5;
    source.node_mut(c).expect("row c").order = 17;
    source.node_mut(a1).expect("row a1").order = 3;
    source.node_mut(a2).expect("row a2").order = 3;
    let text = format!(
        "{}\n",
        source
            .to_json_string_pretty()
            .expect("the source serializes")
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the source scene loads");
    assert_eq!(
        world
            .export_scene_text(&registry)
            .expect("the export succeeds"),
        text,
        "parent and order stay verbatim while nothing moved"
    );
}

#[test]
fn move_node_export_reloads_with_the_same_parent_and_order() {
    let registry = registry();
    let mut world = load_fixture();
    world
        .move_node(EntityHandle::Local(5), Some(EntityHandle::Local(6)), 0)
        .expect("the backdrop moves under the ghost");

    let exported = export(&world, &registry);
    assert_eq!(node(&exported, 5).parent, Some(6));
    assert_eq!(node(&exported, 5).order, 0);
    assert_eq!(node(&exported, 1).order, 0);
    assert_eq!(node(&exported, 6).order, 1);
    assert_eq!(node(&exported, 8).order, 2);

    let text = world
        .export_scene_text(&registry)
        .expect("the export text succeeds");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported scene reloads");
    let rows = colina_engine::inspect::node_rows(reloaded.world());
    let row = |handle: &str| {
        rows.iter()
            .find(|row| row.handle == handle)
            .unwrap_or_else(|| panic!("{handle} is in the reloaded table"))
    };
    assert_eq!(row("local:5").parent.as_deref(), Some("local:6"));
    assert_eq!(row("local:5").order, 0);
    assert_eq!(row("local:6").order, 1);
    assert_eq!(row("local:6").children, 1);
    assert_eq!(row("local:1").order, 0);
    assert_eq!(row("local:1").children, 1);
    assert_eq!(row("local:2").parent.as_deref(), Some("local:1"));
    assert_eq!(row("local:2").order, 0);
    assert_eq!(row("local:8").order, 2);
    assert_eq!(row("local:8").children, 0);
}

#[test]
fn a_new_node_under_a_prefab_internal_parent_exports_in_added_nodes() {
    let registry = registry();
    let prefab_guid = AssetGuid::parse("018f0000-0000-7000-8000-0000000000aa")
        .expect("the fixed prefab guid parses");
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PrefabRoot");
    let child = prefab.add_child(root, "PrefabChild");
    assert_eq!((root, child), (1, 2));
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the prefab registers");
    let library = Arc::new(library);

    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    scene.node_mut(instance).expect("instance row").prefab = Some(PrefabRef {
        guid: prefab_guid,
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let scene_row = scene.add_root("SceneRow");
    assert_eq!((instance, scene_row), (1, 2));
    let mut world = EngineWorld::new();
    world
        .spawn_scene_document(scene, AssetGuid::nil(), &library)
        .expect("the scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::new(),
    });

    // The prefab child declares source id 2, which collides with the scene
    // row id 2; the asset-aware lookup finds the prefab child behind it.
    let prefab_parent = resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2))
        .expect("the prefab child is live");
    world
        .spawn_node(
            NewNode {
                id: 4,
                name: "New".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("the new root spawns");
    world
        .move_node(
            EntityHandle::Local(4),
            Some(EntityHandle::Runtime(EntityId::from_entity(prefab_parent))),
            0,
        )
        .expect("a scene node parents under a prefab-internal node");
    let node4 = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(4))
        .expect("the new node is live");
    assert_eq!(
        world.world().get::<ChildOf>(node4).map(ChildOf::parent),
        Some(prefab_parent)
    );

    let exported = world
        .export_scene_file(&registry)
        .expect("the export succeeds");
    assert!(
        exported.node(4).is_none(),
        "an added node under an internal node leaves the top-level rows"
    );
    let instance_row = node(&exported, 1);
    let prefab = instance_row
        .prefab
        .as_ref()
        .expect("the root stays an instance");
    let added = prefab
        .added_nodes
        .iter()
        .find(|row| row.id == 4)
        .expect("the new node is an added node of the instance");
    assert_eq!(added.name, "New");
    assert_eq!(
        added.parent,
        Some(2),
        "the added node parent names the prefab-local internal node"
    );
    assert!(exported.node(2).is_some(), "the scene row stays top-level");

    // The exported text reloads with the node under the internal child.
    let text = exported.to_json_string_pretty().expect("export serializes");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("the exported scene reloads");
    let added_root = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(4))
        .expect("the added node reloads as a scene row");
    let reloaded_internal =
        resolve_handle_in(reloaded.world(), prefab_guid, EntityHandle::Local(2))
            .expect("the internal child reloads");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(added_root)
            .map(ChildOf::parent),
        Some(reloaded_internal)
    );
}

#[test]
fn export_subtree_emits_single_root_dfs_rows_and_reloads_components_identically() {
    let registry = registry();
    let mut source = SceneFile::new(SceneKind::Scene);
    let _root2 = source.add_root("Root2");
    let parent = source.add_root("Parent"); // id 2
    let child_c = source.add_child(parent, "C"); // id 3
    let child_a = source.add_child(parent, "A"); // id 4
    let child_b = source.add_child(parent, "B"); // id 5
    assert_eq!((parent, child_c, child_a, child_b), (2, 3, 4, 5));
    source.node_mut(parent).expect("parent row").visible = false;
    source.node_mut(parent).expect("parent row").locked = true;
    source.node_mut(parent).expect("parent row").order = 1;
    source.node_mut(child_c).expect("row c").order = 2;
    source.node_mut(child_a).expect("row a").order = 0;
    source.node_mut(child_b).expect("row b").order = 0;
    source
        .node_mut(child_a)
        .expect("row a")
        .extra
        .insert("future_node".to_owned(), json!(7));
    source
        .node_mut(child_a)
        .expect("row a")
        .components
        .insert("Health".to_owned(), json!({ "current": 12, "max": 30 }));
    source
        .node_mut(child_a)
        .expect("row a")
        .components
        .insert("UserFields".to_owned(), json!({ "hero": { "score": 7 } }));

    let mut world = EngineWorld::new();
    world
        .spawn_scene_document(source.clone(), AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "SceneNode",
            "name",
            FieldValue::String("Live Parent".to_owned()),
        )
        .expect("the root renames");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "SceneNode",
            "visible",
            FieldValue::Bool(true),
        )
        .expect("the root becomes visible");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "SceneNode",
            "locked",
            FieldValue::Bool(false),
        )
        .expect("the root unlocks");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "Transform",
            "translation.x",
            FieldValue::F32(11.5),
        )
        .expect("the root moves");
    world
        .set_field(
            &registry,
            EntityHandle::Local(4),
            "SceneNode",
            "name",
            FieldValue::String("Live A".to_owned()),
        )
        .expect("the child renames");

    let exported = world
        .export_subtree(&registry, EntityHandle::Local(2))
        .expect("the subtree exports");
    let direct = colina_engine::scene_export::export_subtree(
        world.world(),
        &registry,
        EntityHandle::Local(2),
        Some(&source),
    )
    .expect("the direct export matches");
    assert_eq!(exported, direct);
    assert_eq!(exported.format, "colina");
    assert_eq!(exported.version, 1);
    assert_eq!(exported.kind, SceneKind::Scene);
    assert_eq!(exported.next_local_id, 5, "n + 1 for four rows");
    assert_eq!(exported.nodes.len(), 4);

    let rows: Vec<(u32, Option<u32>, &str)> = exported
        .nodes
        .iter()
        .map(|row| (row.id, row.parent, row.name.as_str()))
        .collect();
    // DFS pre-order: Local2 (root), then children sorted by (order, id):
    // Local4 (order 0), Local5 (order 0), Local3 (order 2).
    assert_eq!(
        rows,
        vec![
            (1, None, "Live Parent"),
            (2, Some(1), "Live A"),
            (3, Some(1), "B"),
            (4, Some(1), "C"),
        ]
    );
    let root = node(&exported, 1);
    assert_eq!(root.order, 1, "live order follows the world");
    assert!(root.visible, "live eye flag follows the world");
    assert!(!root.locked, "live lock flag follows the world");
    let transform = root.components.get("Transform").expect("root transform");
    assert_eq!(transform["translation"][0], json!(11.5));
    let a = node(&exported, 2);
    assert_eq!(a.extra.get("future_node"), Some(&json!(7)));
    assert_eq!(
        a.components.get("Health"),
        Some(&json!([12.0, 30.0])),
        "plain rows export canonical components"
    );
    assert_eq!(
        a.components.get("UserFields"),
        Some(&json!({ "hero": { "score": 7.0 } }))
    );

    let text = exported.to_json_string().expect("the subtree serializes");
    assert!(
        text.starts_with("{\"format\":\"colina\""),
        "the compact export text starts with the format field: {}",
        &text[..text.len().min(40)]
    );
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported subtree loads");
    let reexported = export_scene_file(
        reloaded.world(),
        &registry,
        Some(&exported),
        AssetGuid::nil(),
    )
    .expect("the reloaded subtree exports");
    assert_eq!(
        reexported, exported,
        "components survive the export text round trip identically"
    );
}

#[test]
fn export_subtree_keeps_instance_rows_and_refuses_internal_or_dead_handles() {
    let registry = registry();
    let prefab_guid = AssetGuid::parse("018f0000-0000-7000-8000-0000000000aa")
        .expect("the fixed prefab guid parses");
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let prefab_root = prefab.add_root("Turret");
    prefab
        .set_component(
            prefab_root,
            "Transform",
            json!({ "translation": [0.0, 0.0], "rotation": 0.5 }),
        )
        .expect("prefab root transform");
    let prefab_child = prefab.add_child(prefab_root, "Barrel");
    prefab
        .set_component(
            prefab_child,
            "Transform",
            json!({ "translation": [10.0, 0.0] }),
        )
        .expect("prefab child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the prefab registers");
    let library = Arc::new(library);

    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Inst");
    let extra_child = scene.add_child(instance, "Extra");
    assert_eq!((instance, extra_child), (1, 2));
    let row = scene.node_mut(instance).expect("instance row");
    row.components
        .insert("Transform".to_owned(), json!({ "translation": [5.0, 5.0] }));
    row.extra.insert("future_node".to_owned(), json!("keep"));
    let mut prefab_extra = Map::new();
    prefab_extra.insert("prefab_tag".to_owned(), json!("keep2"));
    row.prefab = Some(PrefabRef {
        guid: prefab_guid,
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: prefab_extra,
    });

    let mut world = EngineWorld::new();
    world
        .spawn_scene_document(scene.clone(), AssetGuid::nil(), &library)
        .expect("the instance scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let root_entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root live");
    let internal = world
        .world()
        .get::<Children>(root_entity)
        .and_then(|children| {
            children.iter().find(|child| {
                world
                    .world()
                    .get::<SceneNodeMeta>(*child)
                    .is_some_and(|meta| meta.source_asset == prefab_guid)
            })
        })
        .expect("the prefab-internal child is live");
    world
        .set_field(
            &registry,
            handle_of(world.world(), internal),
            "Transform",
            "translation.x",
            FieldValue::F32(42.0),
        )
        .expect("the child override lands");

    let exported = world
        .export_subtree(&registry, EntityHandle::Local(1))
        .expect("the instance subtree exports");
    assert_eq!(
        exported.nodes.len(),
        2,
        "internal rows stay out of the file"
    );
    assert_eq!(exported.next_local_id, 3);
    let root = node(&exported, 1);
    assert_eq!(root.parent, None);
    assert_eq!(root.name, "Inst");
    assert_eq!(
        root.components,
        Map::from_iter([("Transform".to_owned(), json!({ "translation": [5.0, 5.0] }))]),
        "the base components come from the scene source row"
    );
    let prefab = root.prefab.as_ref().expect("the row stays an instance");
    assert_eq!(prefab.guid, prefab_guid);
    assert_eq!(prefab.extra.get("prefab_tag"), Some(&json!("keep2")));
    assert_eq!(root.extra.get("future_node"), Some(&json!("keep")));
    assert_eq!(prefab.overrides.len(), 1);
    let over = &prefab.overrides[0];
    assert_eq!(
        (over.node, over.component.as_str(), over.field.as_str()),
        (2, "Transform", "translation.x")
    );
    assert_eq!(over.value, json!(42.0));
    let child = node(&exported, 2);
    assert_eq!(child.parent, Some(1));
    assert_eq!(child.name, "Extra");
    assert!(child.prefab.is_none());

    // Reloading the exported text expands the instance again, never flattened.
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_document(exported.clone(), AssetGuid::nil(), &library)
        .expect("the exported subtree loads");
    let reloaded_root =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("reloaded root live");
    assert_eq!(
        reloaded
            .world()
            .get::<SceneNodeMeta>(reloaded_root)
            .and_then(|meta| meta.instance_of),
        Some(prefab_guid)
    );
    let reloaded_internal = reloaded
        .world()
        .get::<Children>(reloaded_root)
        .and_then(|children| {
            children.iter().find(|child| {
                reloaded
                    .world()
                    .get::<SceneNodeMeta>(*child)
                    .is_some_and(|meta| meta.source_asset == prefab_guid)
            })
        })
        .expect("the reloaded instance expands its prefab child");
    assert_eq!(
        reloaded
            .world()
            .get::<LocalTransform>(reloaded_internal)
            .expect("the internal child has a transform")
            .translation
            .x,
        42.0
    );

    assert_eq!(
        world.export_subtree(&registry, EntityHandle::Local(999)),
        Err(EditError::NoLiveEntity(EntityHandle::Local(999)))
    );
    let internal_refusal = world
        .export_subtree(&registry, handle_of(world.world(), internal))
        .expect_err("a prefab-internal node refuses");
    assert!(
        internal_refusal
            .to_string()
            .contains("prefab node structure is read-only"),
        "{internal_refusal}"
    );
    let runtime = world.world_mut().spawn(OrderSerial(9999)).id();
    let runtime_refusal = world
        .export_subtree(
            &registry,
            EntityHandle::Runtime(EntityId::from_entity(runtime)),
        )
        .expect_err("a runtime entity refuses");
    assert!(
        runtime_refusal.to_string().contains("authoring scene node"),
        "{runtime_refusal}"
    );
    assert_eq!(
        world
            .export_subtree(&registry, EntityHandle::Local(1))
            .expect("the export is unchanged by refusals"),
        exported
    );
}

#[test]
fn export_subtree_keeps_declared_overrides_when_the_prefab_is_missing() {
    let registry = registry();
    let missing_guid = AssetGuid::parse("018f0000-0000-7000-8000-0000000000fe")
        .expect("the missing prefab guid parses");
    let mut source = SceneFile::new(SceneKind::Scene);
    let root = source.add_root("Ghost");
    let row = source.node_mut(root).expect("the instance row");
    row.components
        .insert("Transform".to_owned(), json!({ "translation": [4.0, 5.0] }));
    let mut override_extra = Map::new();
    override_extra.insert("note".to_owned(), json!("keep"));
    row.prefab = Some(PrefabRef {
        guid: missing_guid,
        overrides: vec![PropertyOverride {
            node: 1,
            component: "Transform".to_owned(),
            field: "translation.x".to_owned(),
            value: json!(9.0),
            extra: override_extra,
        }],
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::from_iter([("prefab_tag".to_owned(), json!("keep2"))]),
    });
    let expected_components = row.components.clone();
    let expected_prefab = row.prefab.clone().expect("the source prefab");
    let mut world = EngineWorld::new();
    world
        .spawn_scene_document(source.clone(), AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the placeholder scene loads");
    let exported = world
        .export_subtree(&registry, EntityHandle::Local(1))
        .expect("the missing-prefab subtree exports");
    let exported_row = node(&exported, 1);
    assert_eq!(exported_row.components, expected_components);
    let prefab = exported_row
        .prefab
        .as_ref()
        .expect("the row stays an instance");
    assert_eq!(prefab.guid, missing_guid);
    assert_eq!(
        prefab.overrides, expected_prefab.overrides,
        "the source row's declared overrides survive a missing prefab"
    );
    assert_eq!(
        prefab.extra.get("prefab_tag"),
        Some(&json!("keep2")),
        "the prefab extra survives"
    );
}

#[test]
fn untouched_instances_export_byte_identically_with_the_prefab_loaded() {
    let registry = registry();
    let prefab_guid =
        AssetGuid::parse("018f0000-0000-7000-8000-0000000000ab").expect("the prefab guid parses");
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let prefab_root = prefab.add_root("Turret");
    prefab
        .set_component(
            prefab_root,
            "Transform",
            json!({ "translation": [0.0, 0.0], "rotation": 0.5 }),
        )
        .expect("the prefab root transform");
    let prefab_child = prefab.add_child(prefab_root, "Barrel");
    prefab
        .set_component(
            prefab_child,
            "Transform",
            json!({ "translation": [10.0, 0.0] }),
        )
        .expect("the prefab child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the prefab registers");
    let mut source = SceneFile::new(SceneKind::Scene);
    let instance = source.add_root("Inst");
    let row = source.node_mut(instance).expect("the instance row");
    row.components.insert(
        "Transform".to_owned(),
        json!({ "translation": [5.0, 5.0], "tag": 7 }),
    );
    row.prefab = Some(PrefabRef {
        guid: prefab_guid,
        overrides: vec![PropertyOverride {
            node: 2,
            component: "Transform".to_owned(),
            field: "translation.x".to_owned(),
            value: json!(12.0),
            extra: Map::new(),
        }],
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let pretty = source
        .to_json_string_pretty()
        .expect("the source serializes")
        + "\n";
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&pretty, AssetGuid::nil(), &library)
        .expect("the instance scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(library),
        paths: BTreeMap::new(),
    });
    let text = world
        .export_scene_text(&registry)
        .expect("the export succeeds");
    assert_eq!(
        text, pretty,
        "an untouched instance exports byte-identically with its prefab loaded"
    );
}

#[test]
fn export_subtree_carries_recomputed_added_nodes_and_components() {
    let registry = registry();
    let prefab_guid = AssetGuid::parse("018f0000-0000-7000-8000-0000000000aa")
        .expect("the fixed prefab guid parses");
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    let child = prefab.add_child(root, "PChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the prefab registers");
    let library = Arc::new(library);

    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 7,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "addedNodes": [ {{ "id": 3, "parent": 2, "order": 0, "name": "Visitor",
            "components": {{}} }} ],
         "addedComponents": [ {{ "node": 1, "component": "SpriteColor",
            "value": {{ "r": 1, "g": 2, "b": 3, "a": 255 }} }} ] }} }}
  ]
}}"#,
        p = prefab_guid
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let subtree = world
        .export_subtree(&registry, EntityHandle::Local(1))
        .expect("subtree exports");
    let row = subtree.node(1).expect("instance row");
    let prefab = row.prefab.as_ref().expect("instance stays an instance");
    assert_eq!(prefab.added_nodes.len(), 1, "{:?}", prefab.added_nodes);
    assert_eq!(prefab.added_nodes[0].name, "Visitor");
    assert_eq!(prefab.added_nodes[0].parent, Some(2));
    assert_eq!(
        prefab.added_components.len(),
        1,
        "{:?}",
        prefab.added_components
    );
    assert_eq!(prefab.added_components[0].component, "SpriteColor");
    let text = subtree.to_json_string().expect("serializes");
    let mut reloaded = EngineWorld::new();
    let report = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("subtree reloads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let visitor = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(3))
        .expect("Visitor reloads");
    let root_after = resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("root");
    let internal = reloaded
        .world()
        .get::<Children>(root_after)
        .and_then(|children| {
            children.iter().find(|child| {
                reloaded
                    .world()
                    .get::<SceneNodeMeta>(*child)
                    .is_some_and(|meta| meta.source_asset == prefab_guid)
            })
        })
        .expect("internal child");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor)
            .map(ChildOf::parent),
        Some(internal)
    );
}
