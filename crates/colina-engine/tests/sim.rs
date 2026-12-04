//! Engine core integration tests: prefabs, systems, observers, despawns.

use std::sync::{Arc, Mutex};

use bevy_ecs::prelude::{ChildOf, On, Remove, Res};
use bevy_ecs::relationship::Relationship;
use colina_engine::components::{Health, Monster};
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::world::EngineWorld;
use colina_engine::SimTick;
use glam::Vec2;

#[test]
fn bsn_prefabs_spawn_full_hierarchies() {
    let mut world = EngineWorld::new();

    let player = world.spawn_player(100.0, 200.0);
    assert!(world
        .world()
        .get::<colina_engine::components::Player>(player)
        .is_some());
    assert!(world
        .world()
        .get::<colina_engine::components::Health>(player)
        .is_some());

    // the player prefab spawned a Hitbox child via the ChildOf relationship
    let mut children = world.world_mut().query::<&ChildOf>();
    let parent_of_child: Vec<_> = children.iter(world.world()).map(|c| c.get()).collect();
    assert!(
        parent_of_child.contains(&player),
        "expected a Hitbox child parented to the player"
    );

    assert_eq!(world.count_players(), 1);
}

#[test]
fn monsters_move_and_wrap() {
    let mut world = EngineWorld::new();
    let monster = world.spawn_monster(100.0, 100.0);
    for _ in 0..120 {
        world.tick(1.0 / 60.0);
    }
    let pos = world
        .world()
        .get::<colina_engine::transform::LocalTransform>(monster)
        .unwrap()
        .translation;
    // velocity is (-24, 18) px/s; after 2s: y = 100 + 36
    assert!((pos.y - 136.0).abs() < 0.01, "y was {pos}");
}

#[test]
fn observers_track_spawns_and_despawns() {
    let mut world = EngineWorld::new();
    for i in 0..10 {
        world.spawn_monster(i as f32, 0.0);
    }
    assert_eq!(world.count_monsters(), 10);
    assert_eq!(world.count_players(), 0);

    world.clear_monsters();
    // Remove observers fire during the command flush on the next tick
    world.tick(1.0 / 60.0);
    assert_eq!(world.count_monsters(), 0);
}

#[test]
fn dead_entities_are_despawned() {
    let mut world = EngineWorld::new();
    let monster = world.spawn_monster(0.0, 0.0);
    world
        .world_mut()
        .get_mut::<colina_engine::components::Health>(monster)
        .unwrap()
        .0 = 0.0;
    world.tick(1.0 / 60.0);
    assert!(world.world().get_entity(monster).is_err());
    assert_eq!(world.count_monsters(), 0);
}

#[test]
fn child_locals_are_not_wrapped() {
    // A child's local translation is authoring data relative to its parent.
    // Only roots wrap (their local translation is the world position); wrapping
    // a child by arena bounds used to rewrite it every tick and shift the subtree.
    let mut world = EngineWorld::new();
    let parent = world.spawn_player(100.0, 100.0);
    let child = world
        .world_mut()
        .spawn((
            LocalTransform::from_translation(Vec2::new(0.0, -50.0)),
            GlobalTransform::default(),
            ChildOf(parent),
        ))
        .id();
    for _ in 0..5 {
        world.tick(1.0 / 60.0);
    }
    assert_eq!(
        world
            .world()
            .get::<LocalTransform>(child)
            .unwrap()
            .translation,
        Vec2::new(0.0, -50.0),
        "a negative local y is not an arena exit"
    );
    let global = world
        .world()
        .get::<GlobalTransform>(child)
        .unwrap()
        .translation();
    assert!(
        (global - Vec2::new(100.0, 50.0)).length() < 1e-3,
        "child world position {global}"
    );
}

#[test]
fn systems_in_tick_n_see_counter_n() {
    // Systems running inside tick n must read counter n. `despawn_dead` queues
    // its despawn during the Sim schedule and the command flush runs the Remove
    // observer inside that same schedule, so the observer must see tick 3, not 2.
    let mut world = EngineWorld::with_seed(7);
    let seen = Arc::new(Mutex::new(u32::MAX));
    let recorder = Arc::clone(&seen);
    world
        .world_mut()
        .add_observer(move |_: On<Remove<Monster>>, tick: Res<SimTick>| {
            *recorder.lock().expect("recorder lock") = tick.tick;
        });
    let monster = world.spawn_monster(10.0, 10.0);
    world.tick(1.0 / 60.0);
    world.tick(1.0 / 60.0);
    assert_eq!(
        *seen.lock().expect("recorder lock"),
        u32::MAX,
        "the observer must not fire before the health reaches zero"
    );
    world
        .world_mut()
        .get_mut::<Health>(monster)
        .expect("monster has health")
        .0 = 0.0;
    world.tick(1.0 / 60.0);
    assert_eq!(
        *seen.lock().expect("recorder lock"),
        3,
        "a system running inside tick 3 must read counter 3, not 2"
    );
    assert_eq!(world.sim_tick().tick, 3);
}
