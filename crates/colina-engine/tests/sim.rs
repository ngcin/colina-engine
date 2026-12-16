//! Engine core integration tests: prefabs, systems, observers, despawns.

use std::sync::{Arc, Mutex};

use bevy_ecs::prelude::{ChildOf, On, Remove, Res};
use bevy_ecs::relationship::Relationship;
use colina_engine::components::{Health, Monster, Velocity};
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::world::EngineWorld;
use colina_engine::{SimTick, SpriteTexture};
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

#[test]
fn tick_refuses_a_non_finite_or_non_positive_dt() {
    let mut world = EngineWorld::new();
    world.spawn_monster(10.0, 10.0);
    let generation = world.sprites().generation();
    let tick = world.sim_tick();
    let elapsed = world.elapsed();

    for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
        assert_eq!(
            world.tick(dt),
            colina_engine::Refresh::Steady(generation),
            "dt {dt} must not run the simulation"
        );
        assert_eq!(world.sim_tick(), tick, "dt {dt} must not advance the tick");
        assert_eq!(world.elapsed(), elapsed, "dt {dt} must not touch elapsed");
    }

    world.tick(1.0 / 60.0);
    assert_eq!(world.sim_tick().tick, tick.tick + 1);
    assert_eq!(world.elapsed(), elapsed + 1.0 / 60.0);
}

fn spawn_moving_sprite(
    world: &mut EngineWorld,
    scale: Vec2,
    velocity: Vec2,
    textured: bool,
) -> bevy_ecs::entity::Entity {
    let mut entity = world.world_mut().spawn((
        LocalTransform {
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale,
        },
        Velocity(velocity),
    ));
    if textured {
        entity.insert(SpriteTexture::default());
    }
    entity.id()
}

fn local_scale(world: &EngineWorld, entity: bevy_ecs::entity::Entity) -> Vec2 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("entity keeps its local transform")
        .scale
}

#[test]
fn textured_sprites_flip_with_velocity_sign_and_keep_scale_magnitude() {
    let mut world = EngineWorld::new();
    let entity = spawn_moving_sprite(&mut world, Vec2::new(2.0, 3.0), Vec2::new(24.0, 0.0), true);

    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(2.0, 3.0),
        "moving right keeps the positive facing and the y scale"
    );

    world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = -24.0;
    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(-2.0, 3.0),
        "moving left mirrors scale.x and preserves its magnitude"
    );

    world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = 24.0;
    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(2.0, 3.0),
        "moving right again restores the positive facing"
    );

    // Zero horizontal velocity keeps the current facing; non-finite velocity
    // and a zero scale leave the authored scale alone.
    world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = 0.0;
    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(2.0, 3.0),
        "zero horizontal velocity keeps the current facing"
    );

    world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = -24.0;
    world.tick(1.0 / 60.0);
    world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = f32::NAN;
    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(-2.0, 3.0),
        "non-finite horizontal velocity keeps the current facing"
    );

    let zero = spawn_moving_sprite(&mut world, Vec2::new(0.0, 3.0), Vec2::new(-24.0, 0.0), true);
    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, zero),
        Vec2::new(0.0, 3.0),
        "a zero scale is not turned into a negative zero or flipped"
    );
}

#[test]
fn untextured_sprites_do_not_flip_with_velocity() {
    let mut world = EngineWorld::new();
    let entity = spawn_moving_sprite(
        &mut world,
        Vec2::new(2.0, 3.0),
        Vec2::new(-24.0, 0.0),
        false,
    );

    world.tick(1.0 / 60.0);
    assert_eq!(
        local_scale(&world, entity),
        Vec2::new(2.0, 3.0),
        "an untextured entity keeps its authored scale"
    );
}

#[test]
fn textured_sprite_facing_is_deterministic_for_the_same_input() {
    let run = || {
        let mut world = EngineWorld::with_seed(11);
        let entity =
            spawn_moving_sprite(&mut world, Vec2::new(2.0, 3.0), Vec2::new(-24.0, 0.0), true);
        world.tick(1.0 / 60.0);
        let first = local_scale(&world, entity);
        world.world_mut().get_mut::<Velocity>(entity).unwrap().0.x = 24.0;
        world.tick(1.0 / 60.0);
        let second = local_scale(&world, entity);
        (first, second)
    };
    assert_eq!(run(), run(), "same input produces the same facing");
}

#[test]
fn despawn_all_with_clears_a_nested_marked_parent_and_child() {
    // Parent and child both carry the marker. An unmarked helper child gives
    // the parent its `Children` table before the marked child's archetype
    // exists, so the query visits the parent first: despawning it recursively
    // takes the marked child, and the later list entry must then be skipped
    // rather than hit with a panicking lookup.
    let mut world = EngineWorld::new();
    let root = world.world_mut().spawn_empty().id();
    let parent = world.world_mut().spawn((Monster, ChildOf(root))).id();
    let helper = world.world_mut().spawn(ChildOf(parent)).id();
    let child = world
        .world_mut()
        .spawn((Monster, ChildOf(parent), Health(1.0, 1.0)))
        .id();

    world.clear_monsters();

    assert!(
        world.world().get_entity(root).is_ok(),
        "an unmarked root stays"
    );
    assert!(
        world.world().get_entity(helper).is_err(),
        "the recursive despawn takes the unmarked helper child too"
    );
    assert!(
        world.world().get_entity(parent).is_err(),
        "the parent is gone"
    );
    assert!(
        world.world().get_entity(child).is_err(),
        "the child is gone"
    );
}
