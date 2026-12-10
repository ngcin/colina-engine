//! Sprite anchor: the authoring value, its place outside the digest, and the
//! play snapshot copy.

use glam::Vec2;
use serde_json::json;

use colina_engine::components::SpriteAnchor;
use colina_engine::pick::resolve_handle;
use colina_engine::{
    export_scene_file, state_hash, AssetGuid, ComponentRegistry, EngineWorld, EntityHandle,
    FieldValue, LocalTransform, PrefabLibrary, SceneFile,
};

fn scene_json(anchor: &str) -> String {
    format!(
        r#"{{
          "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
          "nodes": [{{
            "id": 1, "parent": null, "order": 0, "name": "Sprite",
            "components": {{
              "Transform": {{"translation": [4.0, 5.0], "rotation": 0.0, "scale": [1.0, 1.0]}},
              "Team": 0,
              "SpriteAnchor": {anchor}
            }}
          }}]
        }}"#
    )
}

fn anchor_of(world: &EngineWorld, entity: bevy_ecs::entity::Entity) -> Option<SpriteAnchor> {
    world.world().get::<SpriteAnchor>(entity).copied()
}

#[test]
fn a_scene_anchor_loads_writes_and_exports() {
    let json = scene_json("[0.5, 1.0]");
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&json, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    assert_eq!(
        anchor_of(&world, entity),
        Some(SpriteAnchor(Vec2::new(0.5, 1.0)))
    );

    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteAnchor",
            "anchor.x",
            FieldValue::F32(0.25),
        )
        .expect("the anchor axis is writable");
    assert_eq!(
        anchor_of(&world, entity),
        Some(SpriteAnchor(Vec2::new(0.25, 1.0)))
    );

    let source = SceneFile::from_json_str(&json).expect("the source parses");
    let exported = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the scene exports");
    assert_eq!(
        exported
            .node(1)
            .and_then(|node| node.components.get("SpriteAnchor")),
        Some(&json!([0.25, 1.0])),
        "the exported anchor follows the live value"
    );
}

#[test]
fn a_malformed_anchor_degrades_to_the_centre_with_a_warning() {
    let json = scene_json("\"feet\"");
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(&json, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("a malformed component still spawns the node");
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("SpriteAnchor")),
        "the malformed anchor is reported: {:?}",
        report.warnings
    );
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    assert_eq!(
        anchor_of(&world, entity),
        Some(SpriteAnchor::default()),
        "the malformed anchor keeps the centred default"
    );
}

#[test]
fn changing_the_anchor_does_not_change_the_digest() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let baseline = state_hash(world.world()).expect("the world hashes");

    world
        .world_mut()
        .entity_mut(player)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));
    assert_eq!(
        state_hash(world.world()).expect("the anchored world hashes"),
        baseline,
        "adding a presentation anchor must not change simulation state"
    );

    {
        let mut anchor = world.world_mut().get_mut::<SpriteAnchor>(player).unwrap();
        anchor.0 = Vec2::new(0.0, 0.0);
    }
    assert_eq!(
        state_hash(world.world()).expect("the edited world hashes"),
        baseline,
        "moving the anchor must not change simulation state"
    );
}

#[test]
fn the_play_snapshot_carries_the_anchor() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    world
        .world_mut()
        .entity_mut(player)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));
    world.tick(1.0 / 60.0);

    let mut copy = world.snapshot_world().expect("the world snapshots");
    let mut query = copy
        .world_mut()
        .query::<(bevy_ecs::entity::Entity, &SpriteAnchor)>();
    let anchors: Vec<[f32; 2]> = query
        .iter(copy.world())
        .map(|(_, anchor)| anchor.0.to_array())
        .collect();
    assert_eq!(anchors, vec![[0.5, 1.0]]);
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        state_hash(world.world()).expect("the source hashes")
    );
    // The copy owns its component: an anchor edit there does not reach the
    // source.
    let copied = query
        .iter(copy.world())
        .map(|(entity, _)| entity)
        .next()
        .expect("the copy carries the sprite");
    copy.world_mut()
        .get_mut::<SpriteAnchor>(copied)
        .unwrap()
        .0
        .x = 0.0;
    assert_eq!(
        anchor_of(&world, player),
        Some(SpriteAnchor(Vec2::new(0.5, 1.0)))
    );
}

#[test]
fn an_attached_anchor_defaults_to_the_centre() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let handle = EntityHandle::Runtime(colina_engine::EntityId::from_entity(player));
    world
        .add_component(&registry, handle, "SpriteAnchor")
        .expect("SpriteAnchor is attachable");
    assert_eq!(anchor_of(&world, player), Some(SpriteAnchor::default()));
    assert_eq!(
        world
            .world()
            .get::<LocalTransform>(player)
            .map(|local| local.scale),
        Some(Vec2::ONE),
        "attaching an anchor leaves the transform scale alone"
    );
    world
        .remove_component(&registry, handle, "SpriteAnchor")
        .expect("SpriteAnchor is removable");
    assert_eq!(anchor_of(&world, player), None);
}
