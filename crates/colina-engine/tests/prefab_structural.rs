//! Structural overrides on prefab instances: added components, removed
//! components and added nodes resolve, export, reload and merge.

use std::collections::BTreeMap;
use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map, Value};

use colina_engine::anim::Animator;
use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::inspect;
use colina_engine::pick::{handle_of, resolve_handle, resolve_handle_in};
use colina_engine::scene::{
    AddedComponent, PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, RemovedComponent,
    SceneFile, SceneKind, SceneNode,
};
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, EntityHandle, EntityId, LocalIdAllocator, LocalTransform,
    NewNode, PrefabRemovedComponents, SceneNodeMeta, UserValue,
};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";
const Q_PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000bb";
const CLIP_A: &str = "018f0000-0000-7000-8000-0000000000c1";
const CLIP_B: &str = "018f0000-0000-7000-8000-0000000000c2";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid parses")
}

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_builtins()
}

fn animator(clip: &str, speed: u16) -> Value {
    json!({ "clip": clip, "speed": speed, "playing": true })
}

fn base_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Root");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    prefab
        .set_component(root, "Animator", animator(CLIP_A, 1))
        .expect("root animator");
    let child = prefab.add_child(root, "Child");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
        .set_component(child, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .expect("child health");
    prefab
}

fn library() -> Arc<PrefabLibrary> {
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), base_prefab())
        .expect("prefab registers");
    Arc::new(library)
}

fn scene_json(extra_prefab: &str) -> String {
    format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [] {extra} }} }}
  ]
}}"#,
        guid = PREFAB_GUID,
        extra = extra_prefab
    )
}

fn spawn_world(json: &str, library: &Arc<PrefabLibrary>) -> (EngineWorld, Vec<String>) {
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(json, AssetGuid::nil(), library)
        .expect("scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(library),
        paths: BTreeMap::from([("prefabs/base.prefab".to_owned(), guid(PREFAB_GUID))]),
    });
    (world, report.warnings)
}

fn child_entity(world: &EngineWorld) -> Entity {
    colina_engine::pick::resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(2))
        .expect("prefab child entity exists")
}

fn reload_export(text: &str, library: &Arc<PrefabLibrary>) -> EngineWorld {
    let (world, warnings) = spawn_world(text, library);
    assert!(warnings.is_empty(), "{warnings:?}");
    world
}

fn assert_byte_round_trip(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    library: &Arc<PrefabLibrary>,
) -> String {
    let text = world.export_scene_text(registry).expect("scene exports");
    let reloaded = reload_export(&text, library);
    let again = reloaded
        .export_scene_text(registry)
        .expect("reloaded scene exports");
    assert_eq!(text, again, "export -> reload -> export is byte identical");
    text
}

#[test]
fn structural_override_kinds_round_trip_and_reload() {
    let registry = registry();
    let library = library();

    // 1. Add a component on the instance root.
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    world
        .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
        .expect("component adds on the instance root");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteColor",
            "r",
            FieldValue::U8(7),
        )
        .expect("added component field writes");
    let state = world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("prefab state reads");
    assert_eq!(state.added_components, vec!["SpriteColor".to_owned()]);
    let exported = world.export_scene_file(&registry).expect("exports");
    let root = exported.node(1).expect("root row");
    let prefab = root.prefab.as_ref().expect("instance row");
    assert_eq!(prefab.added_components.len(), 1);
    assert_eq!(prefab.added_components[0].node, 1);
    assert_eq!(prefab.added_components[0].component, "SpriteColor");
    assert_eq!(prefab.added_components[0].value["r"], json!(7));
    assert!(prefab.removed_components.is_empty());
    assert!(prefab.added_nodes.is_empty());
    assert_byte_round_trip(&world, &registry, &library);
    let reloaded = reload_export(
        &world.export_scene_text(&registry).expect("exports"),
        &library,
    );
    let components =
        inspect::entity_components(reloaded.world(), &registry, EntityHandle::Local(1))
            .expect("root live");
    let color = components
        .iter()
        .find(|entry| entry.id == "SpriteColor")
        .expect("added component reloads");
    assert_eq!(color.fields.get("r"), Some(&Some(FieldValue::U8(7))));

    // 2. Remove a prefab-declared component on the root and restore it.
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let untouched_text = world.export_scene_text(&registry).expect("exports");
    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("prefab component removes");
    assert!(world
        .world()
        .get::<PrefabRemovedComponents>(
            colina_engine::pick::resolve_handle(world.world(), EntityHandle::Local(1)).unwrap()
        )
        .is_some_and(|marker| marker.0.contains("Animator")));
    let state = world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("prefab state reads");
    assert_eq!(state.removed_components, vec!["Animator".to_owned()]);
    let rows = inspect::node_rows(world.world());
    let root_row = rows
        .iter()
        .find(|row| row.name.as_deref() == Some("Inst"))
        .expect("root row");
    assert_eq!(root_row.removed_components, vec!["Animator".to_owned()]);
    let exported = world.export_scene_file(&registry).expect("exports");
    let prefab = exported.node(1).expect("root").prefab.clone().expect("row");
    assert!(
        prefab
            .removed_components
            .iter()
            .any(|entry| entry.node == 1 && entry.component == "Animator"),
        "{:?}",
        prefab.removed_components
    );
    assert!(prefab.added_components.is_empty());
    assert_byte_round_trip(&world, &registry, &library);
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = reload_export(&text, &library);
    let root_entity =
        colina_engine::pick::resolve_handle(reloaded.world(), EntityHandle::Local(1)).unwrap();
    assert!(reloaded.world().get::<Animator>(root_entity).is_none());
    assert!(reloaded
        .world()
        .get::<PrefabRemovedComponents>(root_entity)
        .is_some_and(|marker| marker.0.contains("Animator")));
    reloaded
        .add_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("restoring the removed component succeeds");
    let components =
        inspect::entity_components(reloaded.world(), &registry, EntityHandle::Local(1)).unwrap();
    let animator = components
        .iter()
        .find(|entry| entry.id == "Animator")
        .expect("restored component is live");
    assert_eq!(
        animator.fields.get("clip"),
        Some(&Some(FieldValue::String(CLIP_A.to_owned())))
    );
    assert_eq!(
        animator.fields.get("speed"),
        Some(&Some(FieldValue::I32(1)))
    );
    assert!(reloaded
        .world()
        .get::<PrefabRemovedComponents>(root_entity)
        .is_none());
    let restored_text = reloaded.export_scene_text(&registry).expect("exports");
    assert_eq!(
        restored_text, untouched_text,
        "restoring returns the instance to its untouched export"
    );

    // 3. Remove a prefab-declared component on an internal node.
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    let child_handle = handle_of(world.world(), child);
    world
        .remove_component(&registry, child_handle, "Health")
        .expect("internal prefab component removes");
    let exported = world.export_scene_file(&registry).expect("exports");
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(prefab
        .removed_components
        .iter()
        .any(|entry| entry.node == 2 && entry.component == "Health"));
    assert_byte_round_trip(&world, &registry, &library);
    let reloaded = reload_export(&world.export_scene_text(&registry).unwrap(), &library);
    let reloaded_child = child_entity(&reloaded);
    assert!(reloaded
        .world()
        .get::<colina_engine::components::Health>(reloaded_child)
        .is_none());

    // 4. Add a child node under a prefab-internal node.
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .spawn_node(
            colina_engine::NewNode {
                id: 5,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("new node spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(child))),
            0,
        )
        .expect("new node moves under the internal node");
    let exported = world.export_scene_file(&registry).expect("exports");
    assert!(
        exported.node(5).is_none(),
        "added node stays out of top-level rows"
    );
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    let added = prefab
        .added_nodes
        .iter()
        .find(|node| node.id == 5)
        .expect("added node exported");
    assert_eq!(added.name, "Extra");
    assert_eq!(added.parent, Some(2));
    assert_byte_round_trip(&world, &registry, &library);
    let reloaded = reload_export(&world.export_scene_text(&registry).unwrap(), &library);
    let extra = colina_engine::pick::resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(5),
    )
    .expect("added node reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(extra).map(ChildOf::parent),
        Some(child_entity(&reloaded))
    );

    // 5. Add a component on an internal node.
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .add_component(&registry, handle_of(world.world(), child), "SpriteColor")
        .expect("component adds on an internal node");
    let exported = world.export_scene_file(&registry).expect("exports");
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(prefab
        .added_components
        .iter()
        .any(|entry| entry.node == 2 && entry.component == "SpriteColor"));
    let reloaded = reload_export(&world.export_scene_text(&registry).unwrap(), &library);
    assert!(reloaded
        .world()
        .get::<colina_engine::components::SpriteColor>(child_entity(&reloaded))
        .is_some());
    assert_byte_round_trip(&world, &registry, &library);
}

#[test]
fn malformed_structural_override_entries_are_skipped_with_warnings() {
    let registry = registry();
    let library = library();
    let added_color =
        r#"{"node": 1, "component": "SpriteColor", "value": {"r": 7, "g": 8, "b": 9, "a": 255}}"#;
    let cases: Vec<(&str, String, usize, &str)> = vec![
        (
            "added component unknown target",
            scene_json(&format!(
                r#", "addedComponents": [{}, {{"node": 99, "component": "SpriteColor", "value": {{"r": 1, "g": 2, "b": 3, "a": 4}}}}]"#,
                added_color
            )),
            1,
            "target node is not in the prefab",
        ),
        (
            "added component unknown id",
            scene_json(&format!(
                r#", "addedComponents": [{}, {{"node": 1, "component": "Nope", "value": {{}}}}]"#,
                added_color
            )),
            1,
            "unknown component",
        ),
        (
            "added component bad schema",
            scene_json(&format!(
                r#", "addedComponents": [{}, {{"node": 1, "component": "SpriteColor", "value": {{"r": "x"}}}}]"#,
                added_color
            )),
            1,
            "does not match its schema",
        ),
        (
            "removed component unknown target",
            scene_json(r#", "removedComponents": [{"node": 99, "component": "Animator"}]"#),
            1,
            "target node is not in the prefab",
        ),
        (
            "removed component unknown id",
            scene_json(r#", "removedComponents": [{"node": 1, "component": "Nope"}]"#),
            1,
            "unknown component",
        ),
        (
            "added node duplicate id",
            scene_json(
                r#", "addedNodes": [
                    {"id": 7, "parent": 2, "order": 0, "name": "First", "components": {}},
                    {"id": 7, "parent": 2, "order": 1, "name": "Second", "components": {}}
                ]"#,
            ),
            1,
            "duplicate added node id",
        ),
        (
            "added node unknown parent",
            scene_json(
                r#", "addedNodes": [{"id": 7, "parent": 99, "order": 0, "name": "Orphan", "components": {}}]"#,
            ),
            1,
            "not a prefab node or added node",
        ),
    ];
    for (name, json, expected_warnings, expected_text) in cases {
        let (world, warnings) = spawn_world(&json, &library);
        assert_eq!(
            warnings.len(),
            expected_warnings,
            "{name}: warnings {warnings:?}"
        );
        assert!(warnings[0].contains(expected_text), "{name}: {warnings:?}");
        // The same scene still resolves and exports without panicking.
        let _ = world.export_scene_file(&registry).expect("scene exports");
    }

    // Valid entries next to bad ones still apply.
    let (world, warnings) = spawn_world(
        &scene_json(&format!(
            r#", "addedComponents": [{}, {{"node": 99, "component": "SpriteColor", "value": {{"r": 1, "g": 2, "b": 3, "a": 4}}}}],
                "addedNodes": [
                    {{"id": 7, "parent": 2, "order": 0, "name": "First", "components": {{}}}},
                    {{"id": 7, "parent": 2, "order": 1, "name": "Second", "components": {{}}}}
                ]"#,
            added_color
        )),
        &library,
    );
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    let root = colina_engine::pick::resolve_handle(world.world(), EntityHandle::Local(1)).unwrap();
    assert!(world
        .world()
        .get::<colina_engine::components::SpriteColor>(root)
        .is_some());
    let first = colina_engine::pick::resolve_handle_in(
        world.world(),
        AssetGuid::nil(),
        EntityHandle::Local(7),
    )
    .unwrap();
    assert_eq!(
        world.world().get::<ChildOf>(first).map(ChildOf::parent),
        Some(child_entity(&world))
    );

    // An added node whose id collides with a declared scene row is skipped.
    let collision_scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 6,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedNodes": [{{"id": 5, "parent": 2, "order": 0, "name": "Clash", "components": {{}}}}] }} }},
    {{ "id": 5, "parent": null, "order": 1, "name": "Row", "components": {{}} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&collision_scene, &library);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("collides with a declared node id"));
    let row = colina_engine::pick::resolve_handle(world.world(), EntityHandle::Local(5)).unwrap();
    assert_eq!(world.world().get::<ChildOf>(row).map(ChildOf::parent), None);
}

#[test]
fn a_removed_component_missing_from_the_prefab_stays_declared_without_warning() {
    let library = library();
    let json = scene_json(r#", "removedComponents": [{"node": 1, "component": "SpriteColor"}]"#);
    let (world, warnings) = spawn_world(&json, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = registry();
    let exported = world.export_scene_file(&registry).expect("exports");
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert_eq!(
        prefab.removed_components,
        vec![RemovedComponent {
            node: 1,
            component: "SpriteColor".to_owned(),
            extra: Map::new(),
        }]
    );
}

#[test]
fn added_node_ids_colliding_with_prefab_ids_are_renumbered_on_export() {
    let registry = registry();
    let library = library();
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .spawn_node(
            colina_engine::NewNode {
                id: 2,
                name: "Clash".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("new node 2 spawns in the scene id space");
    world
        .move_node(
            EntityHandle::Local(2),
            Some(EntityHandle::Runtime(EntityId::from_entity(child))),
            0,
        )
        .expect("moves under internal child");
    let (exported, warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("exports");
    assert!(
        warnings
            .iter()
            .any(|line| line.contains("collides with a prefab node id")),
        "{warnings:?}"
    );
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert_eq!(prefab.added_nodes.len(), 1);
    let added = &prefab.added_nodes[0];
    assert_ne!(added.id, 2, "the exported id avoids the prefab node id");
    assert_ne!(added.id, 1);
    assert_eq!(added.parent, Some(2), "the parent stays the prefab node id");
    let mut text = exported.to_json_string_pretty().expect("serializes");
    text.push('\n');
    let reloaded = reload_export(&text, &library);
    let live = colina_engine::pick::resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(added.id),
    )
    .expect("renumbered added node reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(live).map(ChildOf::parent),
        Some(child_entity(&reloaded))
    );
    let again = reloaded.export_scene_text(&registry).expect("exports");
    assert_eq!(
        text, again,
        "renumbered export round-trips byte identically"
    );
}

#[test]
fn old_prefab_refs_round_trip_without_the_new_fields() {
    let source = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Inst",
      "components": {},
      "prefab": {
        "guid": "018f0000-0000-7000-8000-0000000000aa",
        "overrides": []
      }
    }
  ]
}"#;
    let file = SceneFile::from_json_str(source).expect("old scene parses");
    let text = file.to_json_string_pretty().expect("serializes");
    assert!(!text.contains("addedComponents"));
    assert!(!text.contains("removedComponents"));
    assert!(!text.contains("addedNodes"));
    let reparsed = SceneFile::from_json_str(&text).expect("serialized old scene parses");
    assert_eq!(file, reparsed);
}

#[test]
fn merge_keeps_structural_overrides_and_follows_other_defaults() {
    let registry = registry();
    let library = library();
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("Animator removed");
    world
        .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
        .expect("SpriteColor added");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteColor",
            "r",
            FieldValue::U8(7),
        )
        .expect("color edited");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(42.0),
        )
        .expect("transform overridden");
    world
        .spawn_node(
            colina_engine::NewNode {
                id: 5,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Extra spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(child))),
            0,
        )
        .expect("Extra moves under internal");

    // New prefab: Animator defaults changed, Health changed, root gains Velocity.
    let mut new_prefab = base_prefab();
    new_prefab
        .set_component(1, "Animator", animator(CLIP_B, 9))
        .expect("root animator updated");
    new_prefab
        .set_component(1, "Velocity", json!([3.0, 4.0]))
        .expect("root velocity added");
    new_prefab
        .set_component(2, "Health", json!({ "current": 9.0, "max": 9.0 }))
        .expect("child health updated");
    let mut new_library = PrefabLibrary::new();
    new_library
        .insert(guid(PREFAB_GUID), new_prefab)
        .expect("new prefab registers");
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &library, &new_library);
    assert_eq!(report.instances, 1);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let root = colina_engine::pick::resolve_handle(world.world(), EntityHandle::Local(1)).unwrap();
    assert!(
        world
            .world()
            .get::<colina_engine::anim::Animator>(root)
            .is_none(),
        "removed component is not re-added"
    );
    assert!(world
        .world()
        .get::<PrefabRemovedComponents>(root)
        .is_some_and(|marker| marker.0.contains("Animator")));
    assert_eq!(
        world
            .world()
            .get::<colina_engine::components::SpriteColor>(root)
            .map(|color| color.r),
        Some(7),
        "added component keeps its live value"
    );
    assert!(
        world
            .world()
            .get::<colina_engine::components::Velocity>(root)
            .is_some(),
        "a component added by the new prefab lands"
    );
    let components =
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(1)).unwrap();
    let translation_x = components
        .iter()
        .find(|entry| entry.id == "Transform")
        .and_then(|entry| entry.fields.get("translation.x").cloned())
        .flatten();
    assert_eq!(translation_x, Some(FieldValue::F32(42.0)));
    let new_child = child_entity(&world);
    let health = components
        .iter()
        .find(|entry| entry.id == "Health")
        .cloned();
    let _ = health;
    let child_components = inspect::entity_components(
        world.world(),
        &registry,
        handle_of(world.world(), new_child),
    )
    .unwrap();
    let child_health = child_components
        .iter()
        .find(|entry| entry.id == "Health")
        .expect("child health");
    assert_eq!(
        child_health.fields.get("current"),
        Some(&Some(FieldValue::F32(9.0))),
        "other fields follow the new prefab default"
    );
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(new_library),
        paths: BTreeMap::from([("prefabs/base.prefab".to_owned(), guid(PREFAB_GUID))]),
    });
    let exported = world.export_scene_file(&registry).expect("exports");
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(prefab
        .added_components
        .iter()
        .any(|entry| entry.node == 1 && entry.component == "SpriteColor"));
    assert!(prefab
        .removed_components
        .iter()
        .any(|entry| entry.node == 1 && entry.component == "Animator"));
    assert_eq!(prefab.added_nodes.len(), 1);
    assert_eq!(prefab.added_nodes[0].id, 5);
}

#[test]
fn spawn_prefab_applies_structural_overrides_deterministically() {
    let mut library = PrefabLibrary::new();
    let q_guid = guid("018f0000-0000-7000-8000-0000000000d1");
    let p_guid = guid("018f0000-0000-7000-8000-0000000000d2");
    let mut q = SceneFile::new(SceneKind::Prefab);
    let q_root = q.add_root("QRoot");
    q.set_component(q_root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .unwrap();
    q.set_component(q_root, "Animator", animator(CLIP_A, 2))
        .unwrap();
    q.set_component(q_root, "Health", json!({ "current": 3.0, "max": 4.0 }))
        .unwrap();
    let q_child = q.add_child(q_root, "QChild");
    q.set_component(q_child, "Transform", json!({ "translation": [2.0, 0.0] }))
        .unwrap();
    library.insert(q_guid, q).expect("Q registers");

    let mut p = SceneFile::new(SceneKind::Prefab);
    let p_root = p.add_root("PRoot");
    p.set_component(p_root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .unwrap();
    let nested = p.add_child(p_root, "QInst");
    p.set_component(nested, "Transform", json!({ "translation": [0.0, 0.0] }))
        .unwrap();
    let mut prefab = PrefabRef {
        guid: q_guid,
        overrides: Vec::new(),
        added_components: vec![AddedComponent {
            node: 1,
            component: "SpriteColor".to_owned(),
            value: json!({ "r": 1, "g": 2, "b": 3, "a": 4 }),
            extra: Map::new(),
        }],
        removed_components: vec![RemovedComponent {
            node: 1,
            component: "Animator".to_owned(),
            extra: Map::new(),
        }],
        added_nodes: vec![SceneNode {
            id: 9,
            parent: Some(1),
            order: 0,
            name: "Extra".to_owned(),
            visible: true,
            locked: false,
            components: Map::from_iter([(
                "Transform".to_owned(),
                json!({ "translation": [4.0, 5.0] }),
            )]),
            cells: None,
            prefab: None,
            extra: Map::new(),
        }],
        extra: Map::new(),
    };
    prefab.extra.insert("tag".to_owned(), json!("keep"));
    p.node_mut(nested).unwrap().prefab = Some(prefab);
    library.insert(p_guid, p).expect("P registers");

    let spawn = || {
        let mut world = EngineWorld::new();
        let root = colina_engine::spawn_prefab(world.world_mut(), &library, p_guid, 10.0, 20.0)
            .expect("spawn_prefab succeeds");
        (world, root)
    };
    let (world_a, root_a) = spawn();
    let (world_b, root_b) = spawn();
    assert_eq!(
        state_hash(world_a.world()).expect("world A hashes"),
        state_hash(world_b.world()).expect("world B hashes"),
        "two spawns of the same prefab share the state hash"
    );
    let mut names_a = Vec::new();
    let mut stack = vec![root_a];
    while let Some(entity) = stack.pop() {
        let name = world_a
            .world()
            .get::<colina_engine::SceneNodeMeta>(entity)
            .map(|meta| meta.name.clone());
        names_a.push(name);
        if let Some(children) = world_a.world().get::<Children>(entity) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    let mut names_b = Vec::new();
    let mut stack = vec![root_b];
    while let Some(entity) = stack.pop() {
        let name = world_b
            .world()
            .get::<colina_engine::SceneNodeMeta>(entity)
            .map(|meta| meta.name.clone());
        names_b.push(name);
        if let Some(children) = world_b.world().get::<Children>(entity) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    assert_eq!(names_a, names_b);

    // Walk the subtree: QInst has SpriteColor, no Animator, Extra under it.
    let mut found_extra = false;
    let mut found_q_inst_color = false;
    let mut found_animator = false;
    let mut stack = vec![root_a];
    while let Some(entity) = stack.pop() {
        let entity_ref = world_a.world().get_entity(entity).unwrap();
        if entity_ref
            .get::<colina_engine::components::SpriteColor>()
            .is_some()
            && entity_ref
                .get::<colina_engine::components::Health>()
                .is_some()
        {
            found_q_inst_color = true;
        }
        if entity_ref.get::<colina_engine::anim::Animator>().is_some() {
            found_animator = true;
        }
        if let Some(transform) = entity_ref.get::<colina_engine::LocalTransform>() {
            if (transform.translation.x - 4.0).abs() < 1e-4
                && (transform.translation.y - 5.0).abs() < 1e-4
            {
                found_extra = true;
            }
        }
        if let Some(children) = world_a.world().get::<Children>(entity) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    assert!(
        found_q_inst_color,
        "added SpriteColor applied; Health baseline present"
    );
    assert!(!found_animator, "removed Animator stays absent");
    assert!(
        found_extra,
        "added node Extra spawned under the nested instance"
    );
}

#[test]
fn removed_component_marker_stays_out_of_the_hash_and_save() {
    let library = library();
    let json = scene_json(r#", "removedComponents": [{"node": 1, "component": "Animator"}]"#);
    let (mut world, warnings) = spawn_world(&json, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    world
        .world_mut()
        .insert_resource(colina_engine::LocalIdAllocator { next: 10 });
    let root = colina_engine::pick::resolve_handle(world.world(), EntityHandle::Local(1)).unwrap();
    assert!(world.world().get::<PrefabRemovedComponents>(root).is_some());
    let hash_with_marker = state_hash(world.world()).expect("hashes");
    let body_with_marker = world.save_body().expect("saves");
    world
        .world_mut()
        .entity_mut(root)
        .remove::<PrefabRemovedComponents>();
    assert_eq!(
        state_hash(world.world()).expect("hashes"),
        hash_with_marker,
        "the authoring marker does not enter the state hash"
    );
    assert_eq!(
        world.save_body().expect("saves"),
        body_with_marker,
        "the authoring marker does not enter the save format"
    );
}

#[test]
fn deleted_added_node_restores_under_its_parent_from_the_saved_source() {
    let registry = registry();
    let library = library();
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .spawn_node(
            colina_engine::NewNode {
                id: 5,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Extra spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(child))),
            0,
        )
        .expect("Extra moves under internal");
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = reload_export(&text, &library);
    let extra = colina_engine::pick::resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(5),
    )
    .expect("added node reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(extra).map(ChildOf::parent),
        Some(child_entity(&reloaded))
    );
    reloaded
        .despawn_node(EntityHandle::Local(5))
        .expect("added node despawns");
    assert!(colina_engine::pick::resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(5),
    )
    .is_none());
    let exported = reloaded.export_scene_file(&registry).expect("exports");
    assert!(exported
        .node(1)
        .unwrap()
        .prefab
        .as_ref()
        .unwrap()
        .added_nodes
        .is_empty());
    reloaded
        .restore_node(EntityHandle::Local(5), &library)
        .expect("added node restores");
    let restored = colina_engine::pick::resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(5),
    )
    .expect("added node is live again");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(restored)
            .map(ChildOf::parent),
        Some(child_entity(&reloaded)),
        "the restored added node returns under its prefab-internal parent"
    );
    let again = reloaded.export_scene_text(&registry).expect("exports");
    assert_eq!(text, again, "restoring shows the same exported scene again");
}

// ---------------------------------------------------------------------------
// Nested instances, parent resolution and structural round trips
// ---------------------------------------------------------------------------

fn empty_structural_prefab_ref(guid: AssetGuid) -> PrefabRef {
    PrefabRef {
        guid,
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    }
}

/// Prefab P: Root(1: Transform, Animator, Health) -> Child(2: Transform,
/// Health) -> Grand(3: Transform, Health).
fn two_level_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Root");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .unwrap();
    prefab
        .set_component(root, "Animator", animator(CLIP_A, 1))
        .unwrap();
    prefab
        .set_component(root, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .unwrap();
    let child = prefab.add_child(root, "Child");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .unwrap();
    prefab
        .set_component(child, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .unwrap();
    let grand = prefab.add_child(child, "Grand");
    prefab
        .set_component(grand, "Transform", json!({ "translation": [0.0, 3.0] }))
        .unwrap();
    prefab
        .set_component(grand, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .unwrap();
    prefab
}

/// Prefab Q: QRoot(1: Transform, Health) -> QChild(2: Transform, Health).
fn two_level_q_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("QRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .unwrap();
    prefab
        .set_component(root, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .unwrap();
    let child = prefab.add_child(root, "QChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [2.0, 0.0] }))
        .unwrap();
    prefab
        .set_component(child, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .unwrap();
    prefab
}

fn two_level_library() -> Arc<PrefabLibrary> {
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), two_level_prefab())
        .expect("P registers");
    library
        .insert(guid(Q_PREFAB_GUID), two_level_q_prefab())
        .expect("Q registers");
    Arc::new(library)
}

fn nested_scene_json() -> String {
    format!(
        r#"{{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {{
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Inst",
      "components": {{}},
      "prefab": {{
        "guid": "{p}",
        "overrides": [],
        "addedNodes": [
          {{
            "id": 5,
            "parent": 2,
            "order": 0,
            "name": "Nest",
            "components": {{}},
            "prefab": {{
              "guid": "{q}",
              "overrides": [],
              "addedNodes": [
                {{
                  "id": 6,
                  "parent": 2,
                  "order": 0,
                  "name": "Zed",
                  "components": {{ "Transform": {{ "translation": [3.0, 4.0] }} }}
                }}
              ]
            }}
          }}
        ]
      }}
    }}
  ]
}}"#,
        p = PREFAB_GUID,
        q = Q_PREFAB_GUID
    )
}

fn instance_internal_child_of(
    world: &EngineWorld,
    root: Entity,
    wanted: AssetGuid,
    label: &str,
) -> Entity {
    let children = world
        .world()
        .get::<Children>(root)
        .unwrap_or_else(|| panic!("{label}: root has children"))
        .to_vec();
    children
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_asset == wanted)
        })
        .unwrap_or_else(|| panic!("{label}: no internal child"))
}

fn nested_root_child(world: &EngineWorld, root: Entity, source_id: u32) -> Entity {
    let mut stack: Vec<Entity> = world
        .world()
        .get::<Children>(root)
        .map(|children| children.to_vec())
        .unwrap_or_default();
    while let Some(entity) = stack.pop() {
        if world
            .world()
            .get::<SceneNodeMeta>(entity)
            .is_some_and(|meta| {
                meta.source_asset == AssetGuid::nil() && meta.source_id == source_id
            })
        {
            return entity;
        }
        if let Some(children) = world.world().get::<Children>(entity) {
            stack.extend(children.to_vec());
        }
    }
    panic!("no scene-declared child {source_id} under the nested instance");
}

fn prefab_internal_child(world: &EngineWorld, root: Entity) -> Entity {
    let children = world
        .world()
        .get::<Children>(root)
        .expect("instance root has children")
        .to_vec();
    children
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_asset == guid(PREFAB_GUID))
        })
        .expect("instance has a prefab-internal child")
}

#[test]
fn nested_instance_added_nodes_recompute_from_the_live_world_on_export() {
    let registry = registry();
    let library = two_level_library();
    let (mut world, warnings) = spawn_world(&nested_scene_json(), &library);
    assert!(warnings.is_empty(), "load warnings: {warnings:?}");

    let nest_root = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("nested instance Nest exists");
    let q_child = instance_internal_child_of(
        &world,
        nest_root,
        guid(Q_PREFAB_GUID),
        "nested instance's internal QChild",
    );
    world
        .set_field(
            &registry,
            handle_of(world.world(), nested_root_child(&world, nest_root, 6)),
            "Transform",
            "translation.x",
            FieldValue::F32(99.0),
        )
        .expect("Zed edit applies");
    world
        .spawn_node(
            NewNode {
                id: 7,
                name: "Fresh".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Fresh spawns");
    world
        .move_node(
            EntityHandle::Local(7),
            Some(EntityHandle::Runtime(EntityId::from_entity(q_child))),
            0,
        )
        .expect("Fresh moves under the nested internal node");

    let text = world
        .export_scene_text(&registry)
        .expect("scene with nested instance exports");
    let file: Value = serde_json::from_str(&text).expect("export parses");
    let inst = file["nodes"][0]["prefab"]["addedNodes"]
        .as_array()
        .expect("outer addedNodes");
    assert_eq!(inst.len(), 1, "Nest is the only outer added node");
    let nest_added = inst[0]["prefab"]["addedNodes"]
        .as_array()
        .expect("the nested instance exports its own addedNodes");
    let zed_row = nest_added
        .iter()
        .find(|row| row["id"] == 6)
        .expect("Zed's row survives");
    assert_eq!(
        zed_row["components"]["Transform"]["translation"][0],
        json!(99.0),
        "the live edit of the nested instance's declared added node exports"
    );
    assert!(
        nest_added.iter().any(|row| row["id"] == 7),
        "the node added live under the nested instance's internal node exports"
    );

    let reloaded = reload_export(&text, &library);
    assert!(
        resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(7)).is_some(),
        "Fresh exists after reopen"
    );
    let text_again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(text, text_again, "re-export is stable");
}

#[test]
fn nested_instance_component_overrides_export_on_the_nested_row() {
    let registry = registry();
    let library = two_level_library();
    let (mut world, warnings) = spawn_world(&nested_scene_json(), &library);
    assert!(warnings.is_empty(), "load warnings: {warnings:?}");
    let nest_root = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("nested instance Nest exists");
    let q_child = instance_internal_child_of(
        &world,
        nest_root,
        guid(Q_PREFAB_GUID),
        "nested instance's internal QChild",
    );
    let q_child_handle = handle_of(world.world(), q_child);
    world
        .add_component(&registry, q_child_handle, "SpriteColor")
        .expect("SpriteColor adds on the nested internal node");
    world
        .remove_component(&registry, q_child_handle, "Health")
        .expect("Health removes from the nested internal node");
    let text = world.export_scene_text(&registry).expect("exports");
    let file: Value = serde_json::from_str(&text).expect("export parses");
    let nest_prefab = &file["nodes"][0]["prefab"]["addedNodes"][0]["prefab"];
    assert_eq!(
        nest_prefab["addedComponents"].clone(),
        json!([{ "node": 2, "component": "SpriteColor", "value": { "r": 255, "g": 255, "b": 255, "a": 255 } }]),
        "component adds under the nested instance export, got {nest_prefab}"
    );
    assert_eq!(
        nest_prefab["removedComponents"].clone(),
        json!([{ "node": 2, "component": "Health" }]),
        "component removals under the nested instance export, got {nest_prefab}"
    );
}

#[test]
fn deleted_nested_instance_added_node_exports_absent() {
    let registry = registry();
    let library = two_level_library();
    let (mut world, _) = spawn_world(&nested_scene_json(), &library);
    world
        .despawn_node(EntityHandle::Local(6))
        .expect("Zed despawns");
    assert!(
        resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(6)).is_none(),
        "Zed is gone from the live world"
    );
    let text = world.export_scene_text(&registry).expect("exports");
    let file: Value = serde_json::from_str(&text).expect("export parses");
    let nest_added = file["nodes"][0]["prefab"]["addedNodes"][0]["prefab"]["addedNodes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        nest_added.iter().all(|row| row["id"] != 6),
        "the deleted nested added node must leave the file, got {nest_added:?}"
    );
}

fn old_style_scene_text() -> String {
    let mut file = SceneFile::new(SceneKind::Scene);
    let inst = file.add_root("Inst");
    file.node_mut(inst).unwrap().prefab = Some(PrefabRef {
        overrides: vec![PropertyOverride {
            node: 2,
            component: "Health".to_owned(),
            field: "current".to_owned(),
            value: json!(42.0),
            extra: Map::new(),
        }],
        ..empty_structural_prefab_ref(guid(PREFAB_GUID))
    });
    let kid = file.add_child(inst, "SceneKid");
    file.set_component(kid, "Transform", json!({ "translation": [5.0, 6.0] }))
        .unwrap();
    let inst2 = file.add_root("Inst2");
    file.node_mut(inst2).unwrap().prefab = Some(empty_structural_prefab_ref(guid(PREFAB_GUID)));
    let nested = file.add_child(inst2, "QInst");
    file.node_mut(nested).unwrap().prefab = Some(PrefabRef {
        overrides: vec![PropertyOverride {
            node: 1,
            component: "Health".to_owned(),
            field: "current".to_owned(),
            value: json!(7.0),
            extra: Map::new(),
        }],
        ..empty_structural_prefab_ref(guid(Q_PREFAB_GUID))
    });
    let mut text = file.to_json_string_pretty().expect("serializes");
    text.push('\n');
    text
}

#[test]
fn old_style_scene_with_nested_instances_round_trips_byte_for_byte() {
    let registry = registry();
    let library = two_level_library();
    let source = old_style_scene_text();
    let (world, warnings) = spawn_world(&source, &library);
    assert!(warnings.is_empty(), "load warnings: {warnings:?}");
    let exported = world.export_scene_text(&registry).expect("exports");
    assert!(
        !exported.contains("addedComponents")
            && !exported.contains("removedComponents")
            && !exported.contains("addedNodes"),
        "old file gains no structural fields:\n{exported}"
    );
    assert_eq!(
        exported, source,
        "untouched old file exports byte-identical"
    );
    let reloaded = reload_export(&exported, &library);
    let again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(again, exported, "reopen -> export is byte identical");
}

fn flat_instance_scene() -> String {
    format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    )
}

#[test]
fn structural_override_kinds_round_trip_on_a_two_level_internal_node() {
    let registry = registry();
    let library = two_level_library();
    let scene = flat_instance_scene();

    let (mut world, _) = spawn_world(&scene, &library);
    let grand = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("Grand exists");
    world
        .add_component(&registry, handle_of(world.world(), grand), "SpriteColor")
        .expect("SpriteColor adds on Grand");
    let text = assert_byte_round_trip(&world, &registry, &library);
    let file: Value = serde_json::from_str(&text).expect("parses");
    let added = &file["nodes"][0]["prefab"]["addedComponents"];
    assert_eq!(
        added,
        &json!([{ "node": 3, "component": "SpriteColor", "value": { "r": 255, "g": 255, "b": 255, "a": 255 } }]),
        "added component exports on the two-level internal node, got {added}"
    );
    let reloaded = reload_export(&text, &library);
    let grand_after =
        resolve_handle_in(reloaded.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
            .expect("Grand reloads");
    assert!(
        reloaded
            .world()
            .get::<colina_engine::components::SpriteColor>(grand_after)
            .is_some(),
        "added component is live after reopen"
    );

    let (mut world, _) = spawn_world(&scene, &library);
    let grand = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("Grand exists");
    world
        .remove_component(&registry, handle_of(world.world(), grand), "Health")
        .expect("Health removes from Grand");
    let text = assert_byte_round_trip(&world, &registry, &library);
    let file: Value = serde_json::from_str(&text).expect("parses");
    let removed = &file["nodes"][0]["prefab"]["removedComponents"];
    assert_eq!(
        removed,
        &json!([{ "node": 3, "component": "Health" }]),
        "removed component exports on the two-level internal node, got {removed}"
    );
    let reloaded = reload_export(&text, &library);
    let grand_after =
        resolve_handle_in(reloaded.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
            .expect("Grand reloads");
    assert!(
        reloaded
            .world()
            .get::<colina_engine::components::Health>(grand_after)
            .is_none(),
        "removed component stays absent after reopen"
    );

    let (mut world, _) = spawn_world(&scene, &library);
    let grand = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("Grand exists");
    world
        .spawn_node(
            NewNode {
                id: 5,
                name: "Leaf".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Leaf spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(grand))),
            0,
        )
        .expect("Leaf moves under Grand");
    let text = assert_byte_round_trip(&world, &registry, &library);
    let file: Value = serde_json::from_str(&text).expect("parses");
    let added_nodes = &file["nodes"][0]["prefab"]["addedNodes"];
    let leaf_row = added_nodes
        .as_array()
        .and_then(|rows| rows.first())
        .expect("added node exports under the two-level internal node");
    assert_eq!(leaf_row["id"], json!(5), "{leaf_row}");
    assert_eq!(leaf_row["parent"], json!(3), "{leaf_row}");
    assert_eq!(leaf_row["name"], json!("Leaf"), "{leaf_row}");
    assert!(
        leaf_row["components"]["Transform"].is_object(),
        "live-created rows export canonical components: {leaf_row}"
    );
    let reloaded = reload_export(&text, &library);
    let grand_after =
        resolve_handle_in(reloaded.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
            .expect("Grand reloads");
    let leaf = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("Leaf reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(leaf).map(|c| c.parent()),
        Some(grand_after),
        "Leaf hangs under Grand after reopen"
    );
}

#[test]
fn combined_structural_overrides_stay_stable_two_levels_deep() {
    let registry = registry();
    let library = two_level_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [
          {{ "node": 3, "component": "Transform", "field": "translation.y", "value": 30.0 }}
       ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (mut world, warnings) = spawn_world(&scene, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let grand = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("Grand exists");
    let grand_handle = handle_of(world.world(), grand);
    world
        .add_component(&registry, grand_handle, "SpriteColor")
        .expect("SpriteColor adds");
    world
        .set_field(
            &registry,
            grand_handle,
            "SpriteColor",
            "r",
            FieldValue::U8(9),
        )
        .expect("color edit");
    world
        .remove_component(&registry, grand_handle, "Health")
        .expect("Health removes");
    world
        .spawn_node(
            NewNode {
                id: 5,
                name: "Leaf".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Leaf spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(grand))),
            0,
        )
        .expect("Leaf moves under Grand");

    let text = assert_byte_round_trip(&world, &registry, &library);
    let text2 = world.export_scene_text(&registry).expect("second save");
    assert_eq!(text, text2, "saving twice from one world is byte identical");
    let file: Value = serde_json::from_str(&text).expect("parses");
    let prefab = &file["nodes"][0]["prefab"];
    let added = prefab["addedComponents"].as_array().expect("added list");
    assert_eq!(added.len(), 1, "{added:?}");
    assert_eq!(added[0]["node"], json!(3));
    assert_eq!(
        prefab["removedComponents"].clone(),
        json!([{ "node": 3, "component": "Health" }])
    );
    let added_nodes = prefab["addedNodes"].as_array().expect("added nodes list");
    assert_eq!(added_nodes.len(), 1);
    assert_eq!(added_nodes[0]["parent"], json!(3));
    assert_eq!(
        prefab["overrides"].clone(),
        json!([{ "node": 3, "component": "Transform", "field": "translation.y", "value": 30.0 }]),
        "property override coexists with structural overrides"
    );
}

#[test]
fn added_node_parent_resolution_prefers_added_ids_and_normalizes_orphans() {
    let registry = registry();
    let library = two_level_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedNodes": [
           {{ "id": 6, "parent": 2, "order": 0, "name": "Vee", "components": {{}} }},
           {{ "id": 2, "parent": 3, "order": 1, "name": "U", "components": {{}} }},
           {{ "id": 8, "parent": 99, "order": 2, "name": "Orphan", "components": {{}} }}
         ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&scene, &library);
    assert!(
        warnings.len() == 1 && warnings[0].contains("99"),
        "only the orphan parent warns: {warnings:?}"
    );

    let u = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(2))
        .expect("U resolves in the scene id space");
    let vee = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("Vee resolves");
    let prefab_child = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(2))
        .expect("prefab Child resolves");
    assert_ne!(u, prefab_child);
    assert_eq!(
        world.world().get::<ChildOf>(vee).map(|c| c.parent()),
        Some(u),
        "parent 2 picks the added node over the prefab node"
    );
    let grand = resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(3))
        .expect("Grand resolves");
    assert_eq!(
        world.world().get::<ChildOf>(u).map(|c| c.parent()),
        Some(grand),
        "U hangs under the prefab Grand"
    );

    let (exported, export_warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("exports");
    assert!(
        export_warnings
            .iter()
            .any(|line| line.contains("collides with a prefab node id")),
        "the renumber warns: {export_warnings:?}"
    );
    let file: Value = serde_json::from_str(&exported).expect("parses");
    let added = file["nodes"][0]["prefab"]["addedNodes"]
        .as_array()
        .expect("addedNodes list");
    let u_row = added.iter().find(|row| row["name"] == "U").expect("U row");
    let u_id = u_row["id"].as_u64().expect("id");
    assert_ne!(u_id, 2, "the exported U id avoids the prefab node id");
    assert_eq!(u_row["parent"], json!(3), "U stays under Grand");
    let vee_row = added
        .iter()
        .find(|row| row["name"] == "Vee")
        .expect("Vee row");
    assert_eq!(
        vee_row["parent"],
        json!(u_id),
        "Vee follows the renumbered parent id"
    );
    let orphan_in_added = added.iter().any(|row| row["name"] == "Orphan");
    assert!(!orphan_in_added, "the orphan leaves addedNodes: {added:?}");
    let rows = file["nodes"].as_array().expect("rows");
    let orphan_row = rows
        .iter()
        .find(|row| row["name"] == "Orphan")
        .expect("orphan row");
    assert_eq!(orphan_row["id"], json!(8));
    assert_eq!(
        orphan_row["parent"],
        json!(1),
        "the orphan is an ordinary row under the instance root"
    );

    let u_meta = world.world().get::<SceneNodeMeta>(u).expect("meta");
    assert_eq!(u_meta.source_id, 2, "the live world keeps its scene id");

    let again = world.export_scene_text(&registry).expect("second save");
    assert_eq!(exported, again, "saving twice is byte identical");
    let reloaded = reload_export(&exported, &library);
    let third = reloaded.export_scene_text(&registry).expect("third save");
    assert_eq!(exported, third, "reopen -> export is byte identical");
    let vee_after = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("Vee reloads");
    let u_after = resolve_handle_in(
        reloaded.world(),
        AssetGuid::nil(),
        EntityHandle::Local(u_id as u32),
    )
    .expect("renumbered U reloads");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(vee_after)
            .map(|c| c.parent()),
        Some(u_after),
        "Vee hangs under the renumbered U after reopen"
    );
}

#[test]
fn prefab_growth_into_an_added_node_id_renumbers_export_stably() {
    let registry = registry();
    let library = two_level_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedNodes": [
           {{ "id": 5, "parent": 2, "order": 0, "name": "Extra", "components": {{}} }},
           {{ "id": 6, "parent": 5, "order": 1, "name": "Leaf", "components": {{}} }}
         ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (mut world, warnings) = spawn_world(&scene, &library);
    assert!(warnings.is_empty(), "{warnings:?}");

    let mut grown = two_level_prefab();
    let four = grown.add_child(3, "New4");
    assert_eq!(four, 4);
    let five = grown.add_child(four, "New5");
    assert_eq!(five, 5, "the prefab now declares node id 5");
    let mut grown_library = PrefabLibrary::new();
    grown_library
        .insert(guid(PREFAB_GUID), grown)
        .expect("grown registers");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(grown_library),
        paths: BTreeMap::from([("prefabs/p.prefab".to_owned(), guid(PREFAB_GUID))]),
    });

    let (exported, export_warnings) = world
        .export_scene_text_with_warnings(&registry)
        .expect("exports");
    assert!(
        export_warnings
            .iter()
            .any(|line| line.contains("collides with a prefab node id")),
        "the collision warns: {export_warnings:?}"
    );
    let file: Value = serde_json::from_str(&exported).expect("parses");
    let added = file["nodes"][0]["prefab"]["addedNodes"]
        .as_array()
        .expect("addedNodes list");
    let extra_row = added
        .iter()
        .find(|row| row["name"] == "Extra")
        .expect("Extra row");
    let extra_id = extra_row["id"].as_u64().expect("id");
    assert_ne!(
        extra_id, 5,
        "Extra is renumbered away from the grown prefab id"
    );
    let leaf = added
        .iter()
        .find(|row| row["name"] == "Leaf")
        .expect("Leaf row");
    assert_eq!(
        leaf["parent"],
        json!(extra_id),
        "the child reference follows the renumber"
    );

    let extra = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("Extra still live under its scene id");
    let meta = world.world().get::<SceneNodeMeta>(extra).expect("meta");
    assert_eq!(meta.source_id, 5, "the live world keeps scene id 5");

    let again = world.export_scene_text(&registry).expect("second save");
    assert_eq!(exported, again, "saving twice is byte identical");
    let reloaded = reload_export(&exported, &library);
    let third = reloaded.export_scene_text(&registry).expect("third save");
    assert_eq!(exported, third, "reopen -> export is byte identical");
}

#[test]
fn added_component_value_edges_are_fail_soft_and_stable() {
    let registry = registry();
    let library = two_level_library();

    let unknown_key = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedComponents": [
           {{ "node": 1, "component": "SpriteColor", "value": {{ "r": 1, "g": 2, "b": 3, "a": 4, "bogus": true }} }}
         ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&unknown_key, &library);
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root resolves");
    let color = world
        .world()
        .get::<colina_engine::components::SpriteColor>(root)
        .expect("added component applies despite the unknown key");
    assert_eq!((color.r, color.a), (1, 4));
    let text = world.export_scene_text(&registry).expect("exports");
    let reloaded = reload_export(&text, &library);
    let again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(text, again, "export is stable across reopen");
    let root_after =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("root reloads");
    let color_after = reloaded
        .world()
        .get::<colina_engine::components::SpriteColor>(root_after)
        .expect("added component reloads");
    assert_eq!((color_after.r, color_after.a), (1, 4));
    let _ = warnings;

    let whitespace = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedComponents": [
           {{ "node": 1,
              "component": "SpriteColor",
              "value" :
                {{ "r" : 7 ,
                   "g" : 8,
                   "b" : 9,
                   "a" : 255 }} }}
         ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&whitespace, &library);
    assert!(warnings.is_empty(), "whitespace alone warns: {warnings:?}");
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root resolves");
    let color = world
        .world()
        .get::<colina_engine::components::SpriteColor>(root)
        .expect("added component applies");
    assert_eq!((color.r, color.b), (7, 9));
    let text = world.export_scene_text(&registry).expect("exports");
    let reloaded = reload_export(&text, &library);
    let again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(text, again, "whitespace normalizes once and then stays");

    let wrong_type = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "addedComponents": [
           {{ "node": 1, "component": "SpriteColor", "value": {{ "r": "x" }} }}
         ] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (_world, warnings) = spawn_world(&wrong_type, &library);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("does not match its schema"),
        "{warnings:?}"
    );
}

#[test]
fn stale_removed_component_entry_survives_export_and_blocks_a_readd() {
    let registry = registry();
    let library = two_level_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "removedComponents": [{{ "node": 1, "component": "Animator" }}] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&scene, &library);
    assert!(warnings.is_empty(), "{warnings:?}");

    let mut slim = two_level_prefab();
    if let Some(root) = slim.node_mut(1) {
        root.components.remove("Animator");
    }
    let mut slim_library = PrefabLibrary::new();
    slim_library
        .insert(guid(PREFAB_GUID), slim)
        .expect("slim registers");
    let mut world = world;
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(slim_library),
        paths: BTreeMap::from([("prefabs/p.prefab".to_owned(), guid(PREFAB_GUID))]),
    });
    let text = world.export_scene_text(&registry).expect("exports");
    let file: Value = serde_json::from_str(&text).expect("parses");
    assert_eq!(
        file["nodes"][0]["prefab"]["removedComponents"].clone(),
        json!([{ "node": 1, "component": "Animator" }]),
        "the stale removal entry survives the export"
    );
    let reloaded = reload_export(&text, &library);
    let again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(text, again, "stale removal round trips byte-identically");

    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::from([("prefabs/p.prefab".to_owned(), guid(PREFAB_GUID))]),
    });
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &library, &library);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root resolves");
    assert!(
        world
            .world()
            .get::<colina_engine::anim::Animator>(root)
            .is_none(),
        "the re-added Animator is blocked by the removal"
    );
    let text = world.export_scene_text(&registry).expect("exports");
    let file: Value = serde_json::from_str(&text).expect("parses");
    assert_eq!(
        file["nodes"][0]["prefab"]["removedComponents"].clone(),
        json!([{ "node": 1, "component": "Animator" }]),
        "the removal entry survives the prefab re-adding the component"
    );
    let reloaded = reload_export(&text, &library);
    let root_after =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("root reloads");
    assert!(
        reloaded
            .world()
            .get::<colina_engine::anim::Animator>(root_after)
            .is_none(),
        "reopen keeps the removal in force"
    );
}

#[test]
fn touching_one_instance_keeps_its_sibling_byte_identical() {
    let registry = registry();
    let library = two_level_library();
    let mut file = SceneFile::new(SceneKind::Scene);
    let a = file.add_root("A");
    file.node_mut(a).unwrap().prefab = Some(empty_structural_prefab_ref(guid(PREFAB_GUID)));
    let b = file.add_root("B");
    file.node_mut(b).unwrap().prefab = Some(empty_structural_prefab_ref(guid(PREFAB_GUID)));
    let mut source = file.to_json_string_pretty().expect("serializes");
    source.push('\n');

    let clean = spawn_world(&source, &library).0;
    let clean_text = clean.export_scene_text(&registry).expect("clean exports");
    assert_eq!(
        clean_text, source,
        "two untouched instances export as written"
    );

    let (mut world, _) = spawn_world(&source, &library);
    world
        .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
        .expect("SpriteColor adds on A");
    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("Animator removes on A");
    let a_root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("A root");
    let a_child = prefab_internal_child(&world, a_root);
    world
        .spawn_node(
            NewNode {
                id: 4,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Extra spawns");
    world
        .move_node(
            EntityHandle::Local(4),
            Some(EntityHandle::Runtime(EntityId::from_entity(a_child))),
            0,
        )
        .expect("Extra moves under A's internal child");
    let touched_text = world.export_scene_text(&registry).expect("touched exports");

    let clean_file: Value = serde_json::from_str(&clean_text).expect("parses");
    let touched_file: Value = serde_json::from_str(&touched_text).expect("parses");
    let clean_rows = clean_file["nodes"].as_array().expect("rows");
    let touched_rows = touched_file["nodes"].as_array().expect("rows");
    assert_eq!(
        &clean_rows[1].to_string(),
        &touched_rows[1].to_string(),
        "untouched instance B is byte-identical while A gains structural overrides"
    );
    let b_prefab = &touched_rows[1]["prefab"];
    assert_eq!(
        b_prefab.as_object().map(|object| object.len()),
        Some(2),
        "B carries only guid and overrides: {b_prefab}"
    );
    assert!(b_prefab.get("addedComponents").is_none());
    assert!(b_prefab.get("removedComponents").is_none());
    assert!(b_prefab.get("addedNodes").is_none());

    let reloaded = reload_export(&touched_text, &library);
    let again = reloaded.export_scene_text(&registry).expect("re-export");
    assert_eq!(again, touched_text, "touched file round trips");
    let again_file: Value = serde_json::from_str(&again).expect("parses");
    assert_eq!(
        again_file["nodes"][1].to_string(),
        touched_rows[1].to_string(),
        "B stays untouched across the reopen"
    );
}

// ---------------------------------------------------------------------------
// Fail-soft bounds, load cost and determinism of structural overrides
// ---------------------------------------------------------------------------

#[test]
fn structural_override_json_type_errors_fail_soft_without_panicking() {
    let library = library();
    let cases: Vec<(&str, String, bool)> = vec![
        (
            "removedComponents node negative",
            scene_json(r#", "removedComponents": [{"node": -1, "component": "Animator"}]"#),
            false,
        ),
        (
            "removedComponents component not a string",
            scene_json(r#", "removedComponents": [{"node": 1, "component": 5}]"#),
            false,
        ),
        (
            "removedComponents list null",
            scene_json(r#", "removedComponents": null"#),
            false,
        ),
        (
            "addedComponents list null",
            scene_json(r#", "addedComponents": null"#),
            false,
        ),
        (
            "addedComponents node float",
            scene_json(
                r#", "addedComponents": [{"node": 1.5, "component": "SpriteColor", "value": {}}]"#,
            ),
            false,
        ),
        (
            "addedComponents value null",
            scene_json(
                r#", "addedComponents": [{"node": 1, "component": "SpriteColor", "value": null}]"#,
            ),
            true,
        ),
        (
            "addedNodes entry id float",
            scene_json(
                r#", "addedNodes": [{"id": 7.5, "parent": 2, "order": 0, "name": "X", "components": {}}]"#,
            ),
            false,
        ),
        (
            "addedNodes parent negative",
            scene_json(
                r#", "addedNodes": [{"id": 7, "parent": -2, "order": 0, "name": "X", "components": {}}]"#,
            ),
            false,
        ),
        (
            "addedComponents huge array",
            scene_json(&format!(
                r#", "addedComponents": [{}]"#,
                (0..200_000)
                    .map(|_| r#"{"node": 99, "component": "Animator"}"#)
                    .collect::<Vec<_>>()
                    .join(",")
            )),
            false,
        ),
        (
            "addedNodes huge array",
            scene_json(&format!(
                r#", "addedNodes": [{}]"#,
                (0..70_000)
                    .map(|i| format!(
                        r#"{{"id": {}, "parent": 2, "order": {}, "name": "N", "components": {{}}}}"#,
                        10 + i,
                        i
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            )),
            false,
        ),
    ];
    let registry = registry();
    for (name, json, expect_load) in cases {
        let mut world = EngineWorld::new();
        let outcome = world.spawn_scene_file(&json, AssetGuid::nil(), &library);
        assert_eq!(
            outcome.is_ok(),
            expect_load,
            "{name}: unexpected outcome {outcome:?}"
        );
        if let Ok(report) = outcome {
            assert_eq!(report.warnings.len(), 1, "{name}: {:?}", report.warnings);
            world.world_mut().insert_resource(PrefabStore {
                library: Arc::clone(&library),
                paths: BTreeMap::from([("prefabs/base.prefab".to_owned(), guid(PREFAB_GUID))]),
            });
            let _ = world
                .export_scene_text(&registry)
                .expect("the loaded scene still exports");
        }
    }

    // A self-referencing added prefab terminates through the cycle guard and
    // leaves a loadable scene.
    let json = scene_json(
        r#", "addedNodes": [{"id": 7, "parent": 2, "order": 0, "name": "Loop", "components": {},
             "prefab": {"guid": "018f0000-0000-7000-8000-0000000000aa", "overrides": []}}]"#,
    );
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(&json, AssetGuid::nil(), &library)
        .expect("self reference loads");
    assert_eq!(report.nodes, 4);
}

#[test]
fn added_node_chain_load_is_independent_of_declaration_order() {
    let library = library();
    let chain = |count: u32, reversed: bool| {
        let mut rows: Vec<String> = Vec::new();
        for i in 0..count {
            let parent = if i + 1 < count {
                (10 + i + 1).to_string()
            } else {
                "2".to_owned()
            };
            rows.push(format!(
                r#"{{"id": {}, "parent": {}, "order": {}, "name": "N", "components": {{}}}}"#,
                10 + i,
                parent,
                i
            ));
        }
        if reversed {
            rows.reverse();
        }
        scene_json(&format!(r#", "addedNodes": [{}]"#, rows.join(",")))
    };
    let timed = |count: u32, reversed: bool| {
        let json = chain(count, reversed);
        let mut world = EngineWorld::new();
        let start = std::time::Instant::now();
        let outcome = world.spawn_scene_file(&json, AssetGuid::nil(), &library);
        let elapsed = start.elapsed();
        (outcome.is_ok(), elapsed)
    };
    let (ok_child_small, _) = timed(2_000, false);
    let (ok_parent_small, _) = timed(2_000, true);
    let (ok_child_big, child_big) = timed(16_000, false);
    let (ok_parent_big, parent_big) = timed(16_000, true);
    assert!(
        ok_child_small && ok_parent_small && ok_child_big && ok_parent_big,
        "both orders must load"
    );
    assert!(
        child_big < std::time::Duration::from_secs(2),
        "16k child-before-parent chain took {child_big:?}"
    );
    assert!(
        parent_big < std::time::Duration::from_secs(2),
        "16k parent-before-child chain took {parent_big:?}"
    );
}

#[test]
fn removed_implicit_component_entry_is_skipped_with_warning_and_kept() {
    let registry = registry();
    let library = library();
    let json = scene_json(r#", "removedComponents": [{"node": 2, "component": "Transform"}]"#);
    let (world, warnings) = spawn_world(&json, &library);
    assert!(
        !warnings.is_empty(),
        "removing the implicit Transform is skipped with a warning; got {warnings:?}"
    );
    let child = child_entity(&world);
    let translation = world
        .world()
        .get::<LocalTransform>(child)
        .expect("the child still carries a LocalTransform")
        .translation;
    assert_eq!(
        (translation.x, translation.y),
        (10.0, 0.0),
        "the declared translation (10, 0) survives"
    );
    let text = world.export_scene_text(&registry).expect("exports");
    assert!(
        text.contains("removedComponents"),
        "the save does not silently rewrite the file; got:\n{text}"
    );
}

fn nested_outer_prefab_library() -> Arc<PrefabLibrary> {
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [3.0, 0.0] }),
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
        Some(empty_structural_prefab_ref(guid(Q_PREFAB_GUID)));
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), outer)
        .expect("outer registers");
    library
        .insert(guid(Q_PREFAB_GUID), inner)
        .expect("inner registers");
    Arc::new(library)
}

#[test]
fn scene_child_under_prefab_declared_nested_instance_reloads_under_it() {
    let registry = registry();
    let library = nested_outer_prefab_library();
    let scene = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":null,"order":0,"name":"OuterInst","components":{},"prefab":{"guid":"018f0000-0000-7000-8000-0000000000aa","overrides":[]}}]}"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &library)
        .expect("loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let internal = resolve_handle_in(world.world(), guid(Q_PREFAB_GUID), EntityHandle::Local(2))
        .expect("nested instance internal child");
    world
        .spawn_node(
            NewNode {
                id: 5,
                name: "Extra".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Extra spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(internal))),
            0,
        )
        .expect("Extra moves under the nested instance's internal node");
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("reloads");
    let extra = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("Extra reloads");
    let mut reloaded_internal = None;
    let mut stack =
        vec![resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("outer root again")];
    while let Some(entity) = stack.pop() {
        if let Some(meta) = reloaded.world().get::<SceneNodeMeta>(entity) {
            if meta.source_asset == guid(Q_PREFAB_GUID) && meta.source_id == 2 {
                reloaded_internal = Some(entity);
            }
        }
        if let Some(children) = reloaded.world().get::<Children>(entity) {
            stack.extend(children.iter());
        }
    }
    let reloaded_internal = reloaded_internal.expect("nested internal reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(extra).map(ChildOf::parent),
        Some(reloaded_internal),
        "Extra is under the nested instance's internal node again"
    );
}

fn plain_outer_prefab_library() -> Arc<PrefabLibrary> {
    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer
        .set_component(
            outer_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("outer root transform");
    let outer_child = outer.add_child(outer_root, "OuterChild");
    outer
        .set_component(
            outer_child,
            "Transform",
            json!({ "translation": [5.0, 0.0] }),
        )
        .expect("outer child transform");
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [3.0, 0.0] }),
        )
        .expect("inner child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), outer)
        .expect("outer registers");
    library
        .insert(guid(Q_PREFAB_GUID), inner)
        .expect("inner registers");
    Arc::new(library)
}

#[test]
fn scene_child_under_added_nested_instance_reloads_under_it() {
    let registry = registry();
    let library = plain_outer_prefab_library();
    let scene = format!(
        r#"{{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{{"id":1,"parent":null,"order":0,"name":"OuterInst","components":{{}},"prefab":{{"guid":"{PREFAB_GUID}","overrides":[]}}}}]}}"#
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let outer_internal =
        resolve_handle_in(world.world(), guid(PREFAB_GUID), EntityHandle::Local(2))
            .expect("outer internal child");
    world
        .spawn_node(
            NewNode {
                id: 5,
                name: "AddedNested".to_owned(),
                prefab: Some(guid(Q_PREFAB_GUID)),
            },
            &library,
        )
        .expect("AddedNested spawns");
    world
        .move_node(
            EntityHandle::Local(5),
            Some(EntityHandle::Runtime(EntityId::from_entity(outer_internal))),
            0,
        )
        .expect("AddedNested moves under the outer internal node");
    let added_nested_internal =
        resolve_handle_in(world.world(), guid(Q_PREFAB_GUID), EntityHandle::Local(2))
            .expect("added nested internal child");
    world
        .spawn_node(
            NewNode {
                id: 6,
                name: "Deep".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Deep spawns");
    world
        .move_node(
            EntityHandle::Local(6),
            Some(EntityHandle::Runtime(EntityId::from_entity(
                added_nested_internal,
            ))),
            0,
        )
        .expect("Deep moves under the added nested instance's internal node");
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("reloads");
    let deep = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("Deep reloads");
    let reloaded_nested_internal = resolve_handle_in(
        reloaded.world(),
        guid(Q_PREFAB_GUID),
        EntityHandle::Local(2),
    )
    .expect("added nested internal reloads");
    assert_eq!(
        reloaded.world().get::<ChildOf>(deep).map(ChildOf::parent),
        Some(reloaded_nested_internal),
        "Deep is under the added nested instance's internal node again"
    );
}

#[test]
fn structural_overrides_keep_save_body_and_hash_round_trip() {
    let library = library();
    let json = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 8,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{guid}", "overrides": [],
         "removedComponents": [{{"node": 1, "component": "Animator"}}],
         "addedComponents": [{{"node": 1, "component": "SpriteColor", "value": {{"r": 7, "g": 8, "b": 9, "a": 255}}}}],
         "addedNodes": [{{"id": 7, "parent": 2, "order": 0, "name": "Extra", "components": {{}}}}] }} }}
  ]
}}"#,
        guid = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&json, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let hash1 = state_hash(world.world()).expect("hashes");
    let hash2 = state_hash(world.world()).expect("hashes");
    assert_eq!(hash1, hash2, "hashing twice is stable");
    let body = world.save_body().expect("saves");
    let text = String::from_utf8_lossy(&body).to_string();
    assert!(
        !text.contains("PrefabRemovedComponents"),
        "the marker never enters the save format"
    );
    let restored =
        EngineWorld::load_body(colina_engine::WORLD_SAVE_VERSION, &body).expect("loads back");
    let restored_hash = state_hash(restored.world()).expect("restored hashes");
    assert_eq!(
        hash1, restored_hash,
        "save -> load preserves the state hash"
    );
}

#[test]
fn spawn_prefab_with_nested_structural_overrides_is_deterministic() {
    let mut library = PrefabLibrary::new();
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("transform");
    prefab
        .set_component(root, "Animator", animator(CLIP_A, 2))
        .expect("animator");
    prefab
        .set_component(root, "Health", json!({ "current": 3.0, "max": 4.0 }))
        .expect("health");
    let nested = prefab.add_child(root, "Q");
    prefab.node_mut(nested).expect("nested row").prefab = Some(PrefabRef {
        guid: guid(Q_PREFAB_GUID),
        overrides: Vec::new(),
        added_components: vec![AddedComponent {
            node: 1,
            component: "SpriteColor".to_owned(),
            value: json!({ "r": 1, "g": 2, "b": 3, "a": 4 }),
            extra: Map::new(),
        }],
        removed_components: vec![RemovedComponent {
            node: 1,
            component: "Animator".to_owned(),
            extra: Map::new(),
        }],
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("Inner");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [2.0, 0.0] }),
        )
        .expect("transform");
    inner
        .set_component(inner_root, "Health", json!({ "current": 1.0, "max": 2.0 }))
        .expect("health");
    library.insert(guid(PREFAB_GUID), prefab).expect("outer");
    library.insert(guid(Q_PREFAB_GUID), inner).expect("inner");

    let spawn_session = |x: f32| -> (EngineWorld, Vec<Entity>) {
        let mut world = EngineWorld::new();
        let first =
            colina_engine::spawn_prefab(world.world_mut(), &library, guid(PREFAB_GUID), x, 0.0)
                .expect("first spawn");
        let second =
            colina_engine::spawn_prefab(world.world_mut(), &library, guid(PREFAB_GUID), x, 40.0)
                .expect("second spawn");
        (world, vec![first, second])
    };
    let summarize =
        |world: &EngineWorld, roots: &[Entity]| -> Vec<(String, bool, bool, [f32; 2], bool)> {
            let mut out = Vec::new();
            for root in roots {
                let mut stack = vec![*root];
                while let Some(entity) = stack.pop() {
                    let name = world
                        .world()
                        .get::<SceneNodeMeta>(entity)
                        .map(|meta| meta.name.clone())
                        .unwrap_or_else(|| format!("entity-{}", entity.index()));
                    let has_color = world
                        .world()
                        .get::<colina_engine::components::SpriteColor>(entity)
                        .is_some();
                    let has_animator = world.world().get::<Animator>(entity).is_some();
                    let translation = world
                        .world()
                        .get::<LocalTransform>(entity)
                        .map(|t| [t.translation.x, t.translation.y])
                        .unwrap_or([f32::NAN, f32::NAN]);
                    let marker = world
                        .world()
                        .get::<PrefabRemovedComponents>(entity)
                        .map(|marker| marker.0.contains("Animator"))
                        .unwrap_or(false);
                    out.push((name, has_color, has_animator, translation, marker));
                    if let Some(children) = world.world().get::<Children>(entity) {
                        stack.extend(children.iter());
                    }
                }
            }
            out
        };
    let (world_a, roots_a) = spawn_session(0.0);
    let summary_a = summarize(&world_a, &roots_a);
    let (world_b, roots_b) = spawn_session(0.0);
    let summary_b = summarize(&world_b, &roots_b);
    assert_eq!(
        summary_a, summary_b,
        "two sessions spawn identical subtrees"
    );
    let (world_c, roots_c) = spawn_session(100.0);
    let summary_c = summarize(&world_c, &roots_c);
    let signature =
        |rows: &[(String, bool, bool, [f32; 2], bool)]| -> Vec<(String, bool, bool, bool)> {
            rows.iter()
                .map(|(name, color, animator, _, marker)| {
                    (name.clone(), *color, *animator, *marker)
                })
                .collect()
        };
    assert_eq!(
        signature(&summary_c),
        signature(&summary_a),
        "a different position still spawns the same subtree signature"
    );
    assert_eq!(
        summary_a[1].3,
        [2.0, 0.0],
        "the nested instance keeps its prefab-local offset"
    );
    assert_eq!(
        summary_c[1].3,
        [2.0, 0.0],
        "the nested instance keeps its prefab-local offset"
    );
    assert_eq!(
        summary_c[0].3,
        [100.0, 0.0],
        "the first root sits at the asked position"
    );
    assert_eq!(
        summary_a[0].3,
        [0.0, 0.0],
        "the first root sits at the asked position"
    );
    assert_eq!(
        summary_c[2].3,
        [100.0, 40.0],
        "the second root sits at the asked position"
    );
    assert_eq!(
        summary_a[2].3,
        [0.0, 40.0],
        "the second root sits at the asked position"
    );
    let q_rows = summary_a
        .iter()
        .filter(|(_, _, _, t, _)| t == &[2.0, 0.0])
        .count();
    assert_eq!(q_rows, 2, "each spawn carries one nested instance row");
    for (name, has_color, has_animator, translation, marker) in &summary_a {
        if translation == &[2.0, 0.0] {
            assert!(has_color, "added SpriteColor on {name}");
            assert!(!has_animator, "removed Animator stays absent on {name}");
            assert!(*marker, "the marker lists Animator on {name}");
        }
    }
}

#[test]
fn structural_add_remove_cycles_do_not_drift() {
    let registry = registry();
    let library = library();
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root");

    let hash_after_removal = |world: &EngineWorld| {
        let text = world.export_scene_text(&registry).expect("exports");
        (state_hash(world.world()).expect("hashes"), text)
    };

    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("remove 1");
    let (hash_r1, text_r1) = hash_after_removal(&world);
    world
        .add_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("restore 1");
    let components =
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(1)).expect("read");
    let animator = components
        .iter()
        .find(|entry| entry.id == "Animator")
        .expect("Animator back");
    assert_eq!(
        animator.fields.get("clip"),
        Some(&Some(FieldValue::String(CLIP_A.to_owned()))),
        "restored Animator carries the prefab default"
    );
    assert!(world.world().get::<PrefabRemovedComponents>(root).is_none());
    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("remove 2");
    world
        .add_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("restore 2");
    world
        .remove_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("remove 3");
    let (hash_r3, text_r3) = hash_after_removal(&world);
    assert_eq!(
        hash_r1, hash_r3,
        "the third removal lands on the first removal's hash"
    );
    assert_eq!(
        text_r1, text_r3,
        "the third removal lands on the first removal's export"
    );
    let marker = world
        .world()
        .get::<PrefabRemovedComponents>(root)
        .expect("marker present");
    let entries: Vec<_> = marker.0.iter().cloned().collect();
    assert_eq!(
        entries,
        vec!["Animator".to_owned()],
        "no duplicate marker entries"
    );

    for round in 0..3 {
        world
            .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
            .unwrap_or_else(|error| panic!("add round {round}: {error}"));
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "SpriteColor",
                "r",
                FieldValue::U8(round as u8 + 1),
            )
            .expect("field");
        world
            .remove_component(&registry, EntityHandle::Local(1), "SpriteColor")
            .expect("remove");
    }
    let marker_after = world
        .world()
        .get::<PrefabRemovedComponents>(root)
        .expect("the Animator removal record is still there");
    let entries_after: Vec<_> = marker_after.0.iter().cloned().collect();
    assert_eq!(
        entries_after,
        vec!["Animator".to_owned()],
        "no drift, no duplicates"
    );
    let (_, text_final) = hash_after_removal(&world);
    assert_eq!(
        text_final, text_r3,
        "SpriteColor add/remove cycles leave no trace in the export"
    );

    let json = scene_json(
        r#", "addedComponents": [{"node": 1, "component": "Animator", "value": {"clip": 123, "speed": 1, "playing": true}}]"#,
    );
    let (_, warnings) = spawn_world(&json, &library);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("does not match its schema"),
        "{warnings:?}"
    );

    let json = scene_json(
        r#", "removedComponents": [{"node": 1, "component": "UserFields"}, {"node": 1, "component": "SceneNode"}]"#,
    );
    let (world, warnings) = spawn_world(&json, &library);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("SceneNode"), "{warnings:?}");
    let _ = world.export_scene_text(&registry).expect("exports");
    let _ = child_entity(&world);
}

#[test]
fn explicit_add_after_a_stale_removal_inserts_the_default() {
    let registry = registry();
    let mut prefab = base_prefab();
    if let Some(root_row) = prefab.node_mut(1) {
        root_row.components.remove("Animator");
    }
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), prefab)
        .expect("prefab registers");
    let library = Arc::new(library);
    let json = scene_json(r#", "removedComponents": [{"node": 1, "component": "Animator"}]"#);
    let (mut world, warnings) = spawn_world(&json, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("root");
    assert!(world.world().get::<Animator>(root).is_none());
    world
        .add_component(&registry, EntityHandle::Local(1), "Animator")
        .expect("the explicit add succeeds");
    let components =
        inspect::entity_components(world.world(), &registry, EntityHandle::Local(1)).expect("read");
    assert!(
        components.iter().any(|entry| entry.id == "Animator"),
        "the explicit add puts an Animator on the node"
    );
    assert!(
        world.world().get::<PrefabRemovedComponents>(root).is_none(),
        "the stale removal record is cleared"
    );
}

#[test]
fn restoring_added_node_subtree_clears_the_highest_id_from_the_allocator() {
    let registry = registry();
    let library = library();
    let (mut world, _) = spawn_world(&scene_json(""), &library);
    let child = child_entity(&world);
    world
        .spawn_node(
            NewNode {
                id: 100,
                name: "Tall".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Tall spawns");
    world
        .move_node(
            EntityHandle::Local(100),
            Some(EntityHandle::Runtime(EntityId::from_entity(child))),
            0,
        )
        .expect("Tall moves under internal");
    let tall = resolve_handle(world.world(), EntityHandle::Local(100)).expect("Tall live");
    world
        .spawn_node(
            NewNode {
                id: 8,
                name: "Short".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Short spawns");
    world
        .move_node(
            EntityHandle::Local(8),
            Some(EntityHandle::Runtime(EntityId::from_entity(tall))),
            0,
        )
        .expect("Short moves under Tall");
    world
        .move_node(
            EntityHandle::Local(8),
            Some(EntityHandle::Runtime(EntityId::from_entity(tall))),
            0,
        )
        .expect("Short stays the first child of Tall");
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("reloads");
    reloaded
        .world_mut()
        .insert_resource(LocalIdAllocator { next: 3 });
    reloaded
        .despawn_node(EntityHandle::Local(100))
        .expect("Tall despawns");
    reloaded
        .restore_node(EntityHandle::Local(100), &library)
        .expect("Tall restores");
    let next = reloaded.next_node_id();
    assert!(
        next > 100,
        "the allocator cleared the subtree's highest id (100), got {next}"
    );
}

// ---------------------------------------------------------------------------
// Nested added instances, restore and node rows
// ---------------------------------------------------------------------------

/// Prefab Q: QRoot(1: Transform) -> QChild(2: Transform [4, 0]).
fn q_simple_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("QRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("q root transform");
    let child = prefab.add_child(root, "QChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [4.0, 0.0] }))
        .expect("q child transform");
    prefab
}

fn two_simple_prefab_library() -> Arc<PrefabLibrary> {
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), base_prefab())
        .expect("P registers");
    library
        .insert(guid(Q_PREFAB_GUID), q_simple_prefab())
        .expect("Q registers");
    Arc::new(library)
}

fn nested_added_instance_scene() -> String {
    format!(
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
        q = Q_PREFAB_GUID
    )
}

fn entity_with(world: &EngineWorld, asset: AssetGuid, source_id: u32) -> Entity {
    resolve_handle_in(world.world(), asset, EntityHandle::Local(source_id))
        .unwrap_or_else(|| panic!("entity {source_id} of {asset:?} exists"))
}

fn move_scene_node_under(world: &mut EngineWorld, id: u32, parent: Entity) {
    world
        .move_node(
            EntityHandle::Local(id),
            Some(EntityHandle::Runtime(EntityId::from_entity(parent))),
            0,
        )
        .expect("scene node moves under the target");
}

#[test]
fn scene_child_under_nested_added_instance_round_trips() {
    let library = two_simple_prefab_library();
    let (mut world, warnings) = spawn_world(&nested_added_instance_scene(), &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let q_child = entity_with(&world, guid(Q_PREFAB_GUID), 2);
    world
        .spawn_node(
            NewNode {
                id: 6,
                name: "Visitor".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Visitor spawns");
    move_scene_node_under(&mut world, 6, q_child);
    let live_parent = world
        .world()
        .get::<ChildOf>(entity_with(&world, AssetGuid::nil(), 6))
        .map(ChildOf::parent);
    assert_eq!(live_parent, Some(q_child), "live structure before save");

    let text = world.export_scene_text(&registry()).expect("scene exports");
    assert!(
        text.contains("Visitor"),
        "the visitor node must be exported somewhere:\n{text}"
    );
    let (reloaded, reload_warnings) = spawn_world(&text, &library);
    assert!(
        reload_warnings.is_empty(),
        "reload warnings: {reload_warnings:?}"
    );
    let visitor = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("visitor node must survive save/reload");
    let q_child_after = entity_with(&reloaded, guid(Q_PREFAB_GUID), 2);
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor)
            .map(ChildOf::parent),
        Some(q_child_after),
        "the visitor comes back under the nested instance's internal node"
    );
}

#[test]
fn node_rows_order_added_nodes_among_siblings() {
    let library = two_simple_prefab_library();
    let (mut world, warnings) = spawn_world(&nested_added_instance_scene(), &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let p_child = child_entity(&world);
    world
        .spawn_node(
            NewNode {
                id: 6,
                name: "Alpha".to_owned(),
                prefab: None,
            },
            &library,
        )
        .expect("Alpha spawns");
    move_scene_node_under(&mut world, 6, p_child);
    let rows = inspect::node_rows(world.world());
    let p_child_handle = handle_of(world.world(), p_child).to_text();
    let mut seen_child = false;
    let mut names_under: Vec<Option<String>> = Vec::new();
    for row in &rows {
        if seen_child && row.parent.as_deref() != Some(p_child_handle.as_str()) {
            break;
        }
        if row.handle == p_child_handle {
            seen_child = true;
            continue;
        }
        if seen_child {
            names_under.push(row.name.clone());
        }
    }
    assert!(
        names_under.contains(&Some("Alpha".to_owned())),
        "the added node appears among its prefab siblings: {names_under:?}"
    );
    let alpha_row = rows
        .iter()
        .find(|row| row.name.as_deref() == Some("Alpha"))
        .expect("alpha row");
    assert!(alpha_row.prefab.is_none(), "an added node is a plain row");
    assert!(alpha_row.removed_components.is_empty());
    assert_eq!(rows, inspect::node_rows(world.world()));
}

#[test]
fn stale_removed_component_for_deleted_node_warns_and_cleans() {
    let mut root_only = SceneFile::new(SceneKind::Prefab);
    let root = root_only.add_root("PRoot");
    root_only
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    root_only
        .set_component(root, "Animator", animator(CLIP_A, 1))
        .expect("root animator");
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_GUID), root_only)
        .expect("P registers");
    let library = Arc::new(library);
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "removedComponents": [ {{ "node": 2, "component": "Health" }} ] }} }}
  ]
}}"#,
        p = PREFAB_GUID
    );
    let (world, warnings) = spawn_world(&scene, &library);
    assert!(
        warnings
            .iter()
            .any(|line| line.contains("target node is not in the prefab")),
        "the stale node entry warns: {warnings:?}"
    );
    let (exported, export_warnings) = world
        .export_scene_file_with_warnings(&registry())
        .expect("exports");
    assert!(
        export_warnings.is_empty(),
        "export warnings: {export_warnings:?}"
    );
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(
        prefab.removed_components.is_empty(),
        "the dead entry is cleaned on export: {:?}",
        prefab.removed_components
    );
}

#[test]
fn restore_added_node_after_parent_merge_delete_attaches_to_instance_root() {
    let library = two_simple_prefab_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 7,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "addedNodes": [ {{ "id": 5, "parent": 2, "order": 0, "name": "Nest",
            "components": {{ "Transform": {{ "translation": [3.0, 0.0] }} }},
            "prefab": {{ "guid": "{q}", "overrides": [],
              "addedNodes": [ {{ "id": 6, "parent": 2, "order": 0, "name": "Visitor",
                  "components": {{}} }} ] }} }} ] }} }}
  ]
}}"#,
        p = PREFAB_GUID,
        q = Q_PREFAB_GUID
    );
    let (mut reloaded, warnings) = spawn_world(&scene, &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = registry();

    let nest = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(5))
        .expect("the nested instance is live");
    let visitor_before =
        resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(6))
            .expect("the declared nested-added node is live");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor_before)
            .map(ChildOf::parent),
        Some(entity_with(&reloaded, guid(Q_PREFAB_GUID), 2)),
        "the visitor loads under the nested instance's internal node"
    );

    reloaded
        .despawn_node(EntityHandle::Local(6))
        .expect("Visitor despawns");
    let mut new_q = SceneFile::new(SceneKind::Prefab);
    let q_root = new_q.add_root("QRoot");
    new_q
        .set_component(q_root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("q root transform");
    let new_library = Arc::new({
        let mut library = PrefabLibrary::new();
        library
            .insert(guid(PREFAB_GUID), base_prefab())
            .expect("P registers");
        library
            .insert(guid(Q_PREFAB_GUID), new_q)
            .expect("new Q registers");
        library
    });
    let report =
        reloaded.merge_prefab_instances(&registry, guid(Q_PREFAB_GUID), &library, &new_library);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);
    reloaded
        .restore_node(EntityHandle::Local(6), &library)
        .expect("the added node restores after its parent was deleted");
    let visitor = resolve_handle_in(reloaded.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("Visitor is live again");
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor)
            .map(ChildOf::parent),
        Some(nest),
        "the restored node attaches to the nearest surviving ancestor"
    );
    let _ = state_hash(reloaded.world()).expect("world still hashes");
}

#[test]
fn restore_nested_added_node_resolves_parent_in_the_owning_prefab() {
    let library = two_simple_prefab_library();
    let scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 7,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "addedNodes": [ {{ "id": 5, "parent": 2, "order": 0, "name": "Nest",
            "components": {{ "Transform": {{ "translation": [3.0, 0.0] }} }},
            "prefab": {{ "guid": "{q}", "overrides": [],
              "addedNodes": [ {{ "id": 6, "parent": 2, "order": 0, "name": "Visitor",
                  "components": {{}} }} ] }} }} ] }} }}
  ]
}}"#,
        p = PREFAB_GUID,
        q = Q_PREFAB_GUID
    );
    let (mut world, warnings) = spawn_world(&scene, &library);
    assert!(warnings.is_empty(), "{warnings:?}");

    let q_child = entity_with(&world, guid(Q_PREFAB_GUID), 2);
    let p_child = entity_with(&world, guid(PREFAB_GUID), 2);
    assert_ne!(q_child, p_child, "both prefabs declare a node id 2");

    world
        .despawn_node(EntityHandle::Local(6))
        .expect("Visitor despawns");
    world
        .restore_node(EntityHandle::Local(6), &library)
        .expect("the added node restores");
    let visitor = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(6))
        .expect("Visitor is live again");
    let parent = world.world().get::<ChildOf>(visitor).map(ChildOf::parent);
    assert_eq!(
        parent,
        Some(q_child),
        "the visitor was declared under Q's node 2 inside the nested instance"
    );
    assert_ne!(parent, Some(p_child));
}

#[test]
fn paste_under_internal_parent_stale_restore_and_user_fields_round_trip() {
    let library = two_simple_prefab_library();
    let (mut world, warnings) = spawn_world(&nested_added_instance_scene(), &library);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = registry();

    let p_child = child_entity(&world);
    let doc = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":10,
      "nodes":[{"id":9,"parent":null,"order":0,"name":"Pasted","components":{}}]
    }"#;
    world
        .paste_nodes(
            &registry,
            doc,
            Some(EntityHandle::Runtime(EntityId::from_entity(p_child))),
            0,
            9,
        )
        .expect("paste under an internal parent is allowed");
    let pasted = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(9))
        .expect("the pasted node is live");
    assert_eq!(
        world.world().get::<ChildOf>(pasted).map(ChildOf::parent),
        Some(p_child),
    );
    let (exported, export_warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("exports");
    assert!(
        export_warnings.is_empty(),
        "export warnings: {export_warnings:?}"
    );
    assert!(
        exported
            .node(1)
            .unwrap()
            .prefab
            .as_ref()
            .unwrap()
            .added_nodes
            .iter()
            .any(|node| node.id == 9 && node.parent == Some(2)),
        "the pasted node exports as an addedNodes row"
    );

    let stale_scene = format!(
        r#"{{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {{ "id": 1, "parent": null, "order": 0, "name": "Inst", "components": {{}},
       "prefab": {{ "guid": "{p}", "overrides": [],
         "removedComponents": [ {{ "node": 1, "component": "SpriteColor" }} ] }} }}
  ]
}}"#,
        p = PREFAB_GUID
    );
    let (mut stale_world, stale_warnings) = spawn_world(&stale_scene, &library);
    assert!(stale_warnings.is_empty(), "{stale_warnings:?}");
    let state = stale_world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("prefab state reads");
    assert_eq!(state.removed_components, vec!["SpriteColor".to_owned()]);
    stale_world
        .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
        .expect("restore succeeds");
    let root = resolve_handle(stale_world.world(), EntityHandle::Local(1)).unwrap();
    let color = stale_world
        .world()
        .get::<colina_engine::components::SpriteColor>(root)
        .expect("the stale removal is cleared and the registry default is inserted");
    assert_eq!((color.r, color.g, color.b, color.a), (255, 255, 255, 255));
    let state = stale_world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("prefab state reads");
    assert!(state.removed_components.is_empty());
    assert_eq!(state.added_components, vec!["SpriteColor".to_owned()]);

    world
        .set_user_field(
            handle_of(world.world(), p_child),
            "stats",
            "hp",
            UserValue::Number(3.0),
        )
        .expect("user field writes on an internal node");
    let (exported, _) = world
        .export_scene_file_with_warnings(&registry)
        .expect("exports");
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(
        prefab
            .added_components
            .iter()
            .any(|entry| entry.node == 2 && entry.component == "UserFields"),
        "the user block exports as a structural add: {:?}",
        prefab.added_components
    );
    let text = {
        let mut text = exported.to_json_string_pretty().expect("serializes");
        text.push('\n');
        text
    };
    let (reloaded, reload_warnings) = spawn_world(&text, &library);
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let fields = reloaded
        .user_fields(handle_of(reloaded.world(), child_entity(&reloaded)))
        .expect("entity live");
    assert!(
        fields
            .entries
            .get("stats")
            .is_some_and(|entry| entry.get("hp").is_some()),
        "the user field reloads on the internal node"
    );
}

#[test]
fn structural_edits_hash_deterministically() {
    let library = two_simple_prefab_library();
    let build = || {
        let (mut world, warnings) = spawn_world(&nested_added_instance_scene(), &library);
        assert!(warnings.is_empty(), "{warnings:?}");
        let registry = registry();
        let q_child = entity_with(&world, guid(Q_PREFAB_GUID), 2);
        world
            .remove_component(&registry, handle_of(world.world(), q_child), "Transform")
            .expect_err("Transform stays");
        let p_child = child_entity(&world);
        world
            .remove_component(&registry, handle_of(world.world(), p_child), "Health")
            .expect("Health removed");
        world
            .add_component(&registry, handle_of(world.world(), p_child), "SpriteColor")
            .expect("SpriteColor added");
        let digest = state_hash(world.world()).expect("hashes");
        let text = world.export_scene_text(&registry).expect("exports");
        (digest, text)
    };
    let (hash_a, text_a) = build();
    let (hash_b, text_b) = build();
    assert_eq!(hash_a, hash_b, "same edits, same hash");
    assert_eq!(text_a, text_b, "same edits, same export");
}
