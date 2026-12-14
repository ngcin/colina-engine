//! Optional world wrap: root entities carrying `WorldWrap` fold back into
//! their own extents, roots without it keep moving freely, and the component
//! travels through the digest, the play snapshot, the scene and edits.

use bevy_ecs::prelude::{ChildOf, Entity};
use glam::Vec2;
use serde_json::json;

use colina_engine::collision::query_overlaps;
use colina_engine::components::{Collider, ColliderShape, WorldWrap};
use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, SceneFile};
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{
    export_scene_file, state_hash, AssetGuid, ComponentRegistry, EngineWorld, EntityHandle,
    FieldValue,
};

const STEP: f32 = 1.0 / 60.0;

fn translation(world: &EngineWorld, entity: Entity) -> Vec2 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("the entity has a local transform")
        .translation
}

#[test]
fn world_wrap_extents_must_be_positive_and_finite() {
    assert_eq!(
        WorldWrap::DEFAULT,
        WorldWrap {
            width: 1280.0,
            height: 720.0,
        }
    );
    assert!(WorldWrap::default().is_valid());
    for wrap in [
        WorldWrap {
            width: 0.0,
            height: 720.0,
        },
        WorldWrap {
            width: 1280.0,
            height: 0.0,
        },
        WorldWrap {
            width: -1.0,
            height: 720.0,
        },
        WorldWrap {
            width: f32::NAN,
            height: 720.0,
        },
        WorldWrap {
            width: 1280.0,
            height: f32::INFINITY,
        },
    ] {
        assert!(!wrap.is_valid(), "{wrap:?} is not usable for wrapping");
    }
}

#[test]
fn a_root_without_the_component_does_not_wrap() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(-100.0, 900.0);
    world.tick(STEP);
    assert_eq!(
        translation(&world, player),
        Vec2::new(-100.0, 900.0),
        "no component, no fold: outside the old arena is a plain coordinate"
    );

    let high = world.spawn_player(5000.0, -250.0);
    world.tick(STEP);
    assert_eq!(
        translation(&world, high),
        Vec2::new(5000.0, -250.0),
        "the default is no wrap on both axes"
    );
}

#[test]
fn world_wrap_boundaries_fold_once_like_the_old_if_chain() {
    let cases: [(f32, f32, f32, f32, f32, f32); 6] = [
        // (x, y, width, height, expected x, expected y)
        (0.0, 0.0, 100.0, 50.0, 0.0, 0.0),
        (100.0, 50.0, 100.0, 50.0, 100.0, 50.0),
        (-0.5, -0.25, 100.0, 50.0, 99.5, 49.75),
        (100.5, 50.25, 100.0, 50.0, 0.5, 0.25),
        (-150.0, 125.0, 100.0, 50.0, -50.0, 75.0),
        (250.0, -125.0, 100.0, 50.0, 150.0, -75.0),
    ];
    for (x, y, width, height, expected_x, expected_y) in cases {
        let mut world = EngineWorld::new();
        let root = world.spawn_player(x, y);
        world
            .world_mut()
            .entity_mut(root)
            .insert(WorldWrap { width, height });
        world.tick(STEP);
        assert_eq!(
            translation(&world, root),
            Vec2::new(expected_x, expected_y),
            "({x}, {y}) in a {width} x {height} world"
        );
    }
}

#[test]
fn each_root_wraps_by_its_own_extents() {
    let mut world = EngineWorld::new();
    let small = world.spawn_player(-10.0, 75.0);
    let large = world.spawn_player(-10.0, 75.0);
    world.world_mut().entity_mut(small).insert(WorldWrap {
        width: 100.0,
        height: 50.0,
    });
    world.world_mut().entity_mut(large).insert(WorldWrap {
        width: 200.0,
        height: 100.0,
    });
    world.tick(STEP);
    assert_eq!(
        translation(&world, small),
        Vec2::new(90.0, 25.0),
        "the 100 x 50 root folds on both axes"
    );
    assert_eq!(
        translation(&world, large),
        Vec2::new(190.0, 75.0),
        "the 200 x 100 root folds x only; y stays inside its own height"
    );
}

#[test]
fn a_child_carrying_the_component_is_never_folded() {
    let mut world = EngineWorld::new();
    let parent = world.spawn_player(10.0, 20.0);
    world.world_mut().entity_mut(parent).insert(WorldWrap {
        width: 100.0,
        height: 100.0,
    });
    let child = world
        .world_mut()
        .spawn((
            LocalTransform::from_translation(Vec2::new(-50.0, 120.0)),
            GlobalTransform::default(),
            WorldWrap {
                width: 100.0,
                height: 100.0,
            },
            ChildOf(parent),
        ))
        .id();
    world.tick(STEP);

    assert_eq!(
        translation(&world, child),
        Vec2::new(-50.0, 120.0),
        "a child's local transform is authoring data, wrapped or not"
    );
    let global = world
        .world()
        .get::<GlobalTransform>(child)
        .expect("the child has a global transform")
        .translation();
    assert_eq!(
        global,
        Vec2::new(-40.0, 140.0),
        "the subtree follows its parent"
    );
}

#[test]
fn collisions_overlap_at_out_of_domain_coordinates() {
    let mut world = EngineWorld::new();
    let wrap = WorldWrap {
        width: 2000.0,
        height: 1200.0,
    };
    let collider = Collider {
        shape: ColliderShape::Aabb {
            half: Vec2::splat(8.0),
        },
        offset: Vec2::ZERO,
    };
    let first = world.spawn_player(1500.0, 900.0);
    let second = world.spawn_player(1510.0, 905.0);
    let far = world.spawn_player(1950.0, 100.0);
    for entity in [first, second, far] {
        world
            .world_mut()
            .entity_mut(entity)
            .insert((collider, wrap));
    }
    world.tick(STEP);

    assert_eq!(
        translation(&world, first),
        Vec2::new(1500.0, 900.0),
        "inside the 2000 x 1200 extents is left alone"
    );
    let mut pairs = query_overlaps(world.world_mut()).expect("the query accepts the coordinates");
    pairs.sort_unstable_by_key(|entity| entity.to_bits());
    let mut expected = vec![first, second];
    expected.sort_unstable_by_key(|entity| entity.to_bits());
    assert_eq!(pairs, expected, "only the overlapping pair");
    assert_eq!(
        query_overlaps(world.world_mut())
            .expect("the query stays valid")
            .len(),
        2,
        "the far collider shares no pair"
    );
}

#[test]
fn adding_and_removing_world_wrap_moves_the_digest() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let baseline = state_hash(world.world()).expect("the world hashes");
    world
        .world_mut()
        .entity_mut(player)
        .insert(WorldWrap::default());
    let with_wrap = state_hash(world.world()).expect("the world hashes");
    assert_ne!(
        with_wrap, baseline,
        "the wrap changes the simulation, so it changes the digest"
    );
    world.world_mut().entity_mut(player).remove::<WorldWrap>();
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        baseline,
        "removing the component restores the digest"
    );
}

#[test]
fn the_play_snapshot_carries_the_world_wrap() {
    let wrap = WorldWrap {
        width: 2000.0,
        height: 1200.0,
    };
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    world.world_mut().entity_mut(player).insert(wrap);
    world.tick(STEP);

    let mut copy = world.snapshot_world().expect("the world snapshots");
    let mut query = copy.world_mut().query::<(Entity, &WorldWrap)>();
    let wraps: Vec<WorldWrap> = query.iter(copy.world()).map(|(_, value)| *value).collect();
    assert_eq!(wraps, vec![wrap], "the wrap travels into the play copy");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        state_hash(world.world()).expect("the source hashes")
    );

    let copied = query
        .iter(copy.world())
        .map(|(entity, _)| entity)
        .next()
        .expect("the copy carries the wrap");
    copy.world_mut()
        .get_mut::<WorldWrap>(copied)
        .expect("the copied wrap is mutable")
        .width = 640.0;
    assert_eq!(
        world.world().get::<WorldWrap>(player),
        Some(&wrap),
        "editing the play copy never reaches the author world"
    );
}

#[test]
fn a_scene_world_wrap_round_trips_and_edits_through_the_registry() {
    const SCENE: &str = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 2,
      "nodes": [
        {
          "id": 1,
          "parent": null,
          "order": 0,
          "name": "Hero",
          "components": {
            "Transform": { "translation": [200, 360] },
            "WorldWrap": { "width": 1280, "height": 720 }
          }
        }
      ]
    }"#;
    let registry = ComponentRegistry::with_builtins();
    let source = SceneFile::from_json_str(SCENE).expect("the scene parses");
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    assert_eq!(
        world.world().get::<WorldWrap>(entity),
        Some(&WorldWrap::default()),
        "the authored 1280 x 720 block loads into the component"
    );

    let untouched = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(untouched, source, "an untouched world exports verbatim");

    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "WorldWrap",
            "width",
            FieldValue::F32(640.0),
        )
        .expect("the width writes");
    let edited = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(
        edited.node(1).expect("the node stays").components["WorldWrap"],
        json!({ "width": 640.0, "height": 720 }),
        "the edit rewrites only the changed extent"
    );

    let text = edited
        .to_json_string_pretty()
        .expect("the export serializes");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported scene loads");
    let reloaded_entity =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("the node is live");
    assert_eq!(
        reloaded.world().get::<WorldWrap>(reloaded_entity),
        Some(&WorldWrap {
            width: 640.0,
            height: 720.0,
        }),
        "the reloaded scene runs with the edited extents"
    );
}
