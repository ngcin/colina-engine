//! Swarm behaviour: the 10 Hz beat, combat events, meters and determinism.

use std::collections::HashMap;

use bevy_ecs::prelude::*;
use glam::Vec2;

use colina_engine::components::{
    SpriteAnchor, SpriteRect, SwarmMember, SwarmProfile, SwarmStatus, SwarmStatusSlot, SwarmTally,
    Team, Velocity,
};
use colina_engine::identity::OrderSerialAllocator;
use colina_engine::state_hash::state_hash;
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{
    EngineWorld, OrderSerial, ScriptApi, SwarmEvent, SwarmEventKind, SwarmEvents, SwarmMeters,
    SwarmProfileStats, SwarmScratch, SwarmStatusValues, SwarmTeamLive, SWARM_CELL,
    SWARM_EVENT_CAPACITY, WORLD_SAVE_VERSION,
};

const STEP: f32 = 1.0 / 60.0;

fn tick(world: &mut EngineWorld, ticks: u32) {
    for _ in 0..ticks {
        world.tick(STEP);
    }
}

#[allow(clippy::too_many_arguments)]
fn swarm_profile(
    speed: f32,
    health: f32,
    damage: f32,
    reach: f32,
    attack_ticks: i32,
    separation: f32,
    sight: f32,
) -> SwarmProfile {
    SwarmProfile {
        speed,
        health,
        damage,
        reach,
        attack_ticks,
        radius: 8.0,
        separation,
        sight,
        ..SwarmProfile::DEFAULT
    }
}

fn remember_serial(world: &mut EngineWorld, serial: u64) {
    let mut allocator = world.world_mut().resource_mut::<OrderSerialAllocator>();
    if allocator.next_value() <= serial {
        *allocator = OrderSerialAllocator::with_next(serial + 1);
    }
}

fn spawn_profile(world: &mut EngineWorld, serial: u64, profile: SwarmProfile) -> Entity {
    remember_serial(world, serial);
    world.world_mut().spawn((OrderSerial(serial), profile)).id()
}

fn spawn_member(
    world: &mut EngineWorld,
    serial: u64,
    team: u8,
    profile_serial: u64,
    x: f32,
    y: f32,
    hp: f32,
) -> Entity {
    remember_serial(world, serial);
    let local = LocalTransform::from_translation(Vec2::new(x, y));
    world
        .world_mut()
        .spawn((
            local,
            GlobalTransform::from_local(local),
            OrderSerial(serial),
            Team(team),
            Velocity(Vec2::ZERO),
            SwarmMember {
                profile: profile_serial,
                hp,
                cooldown: 0,
            },
        ))
        .id()
}

fn members(world: &EngineWorld) -> Vec<(u64, Entity)> {
    let mut rows: Vec<(u64, Entity)> = world
        .world()
        .iter_entities()
        .filter(|entity| entity.contains::<SwarmMember>())
        .map(|entity| {
            (
                entity.get::<OrderSerial>().expect("a member is keyed").0,
                entity.id(),
            )
        })
        .collect();
    rows.sort_unstable_by_key(|(serial, _)| *serial);
    rows
}

fn member(world: &EngineWorld, entity: Entity) -> SwarmMember {
    *world
        .world()
        .get::<SwarmMember>(entity)
        .expect("the member is live")
}

fn entity_with_serial(world: &EngineWorld, serial: u64) -> Entity {
    world
        .world()
        .iter_entities()
        .find(|entity| {
            entity
                .get::<OrderSerial>()
                .is_some_and(|order| order.0 == serial)
        })
        .map(|entity| entity.id())
        .expect("the serial is keyed")
}

fn live_readings(stats: SwarmProfileStats) -> (u32, u32, f64, f64) {
    (
        stats.live_team0,
        stats.live_team1,
        stats.hp_team0,
        stats.hp_team1,
    )
}

fn velocity(world: &EngineWorld, entity: Entity) -> Vec2 {
    world
        .world()
        .get::<Velocity>(entity)
        .expect("the member has a velocity")
        .0
}

fn position(world: &EngineWorld, entity: Entity) -> Vec2 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("the member has a local transform")
        .translation
}

fn global_position(world: &EngineWorld, entity: Entity) -> Vec2 {
    world
        .world()
        .get::<GlobalTransform>(entity)
        .expect("the member has a global transform")
        .translation()
}

#[derive(Resource, Default)]
struct RemovalLog {
    /// Removed entity plus the queued event count at the moment of removal.
    entries: Vec<(Entity, usize)>,
}

fn log_removal(
    trigger: On<Remove<SwarmMember>>,
    events: Res<SwarmEvents>,
    mut log: ResMut<RemovalLog>,
) {
    log.entries.push((trigger.event().entity, events.len()));
}

#[test]
fn sim_schedule_lists_six_audited_systems() {
    let engine = EngineWorld::new();
    assert_eq!(engine.sim_order_violation(), None);
    assert_eq!(
        engine.sim_system_order(),
        [
            "movement",
            "wrap_bounds",
            "propagate_transforms",
            "animate",
            "swarm",
            "despawn_dead",
        ]
    );
}

#[test]
fn two_armies_advance_make_contact_damage_and_reap_with_profile_kept() {
    let mut world = EngineWorld::new();
    let profile = swarm_profile(120.0, 2.0, 1.0, 16.0, 1, 0.0, 512.0);
    let profile_entity = spawn_profile(&mut world, 1, profile);
    world
        .spawn_swarm(profile_entity, 0, 1, -30.0, 0.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(profile_entity, 1, 1, 30.0, 0.0, None, None)
        .expect("team 1 spawns");
    let opened = members(&world);
    assert_eq!(opened.len(), 2);
    let team0 = opened[0].1;
    let team1 = opened[1].1;
    assert_eq!(opened[0].0, 2);
    assert_eq!(opened[1].0, 3);

    tick(&mut world, 12);
    assert!(
        position(&world, team0).x > -30.0 && position(&world, team1).x < 30.0,
        "both sides advance toward each other"
    );
    let gap = global_position(&world, team1).x - global_position(&world, team0).x;
    assert!(gap < 60.0, "the gap closed before contact: {gap}");
    assert_eq!(member(&world, team0).hp, 2.0);
    assert_eq!(member(&world, team1).hp, 2.0);
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));

    // Contact lands in a later beat; the lower serial bucket strikes first and
    // kills the enemy, whose dead row takes no action on its own phase.
    tick(&mut world, 23);
    assert!(
        world.world().get_entity(team1).is_err(),
        "the later bucket is reaped at beat end"
    );
    assert!(
        world.world().get_entity(team0).is_ok(),
        "the earlier bucket survives the lethal beat"
    );
    assert_eq!(member(&world, team0).hp, 1.0);
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    let kinds: Vec<SwarmEventKind> = events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            SwarmEventKind::Damage,
            SwarmEventKind::Damage,
            SwarmEventKind::Damage,
            SwarmEventKind::Death,
        ]
    );
    let teams: Vec<u8> = events.iter().map(|event| event.team).collect();
    assert_eq!(teams, vec![1, 0, 1, 1]);
    let amounts: Vec<f32> = events.iter().map(|event| event.amount).collect();
    assert_eq!(amounts, vec![1.0, 1.0, 1.0, 0.0]);
    assert!(events.iter().all(|event| event.profile == 1));
    assert!(world.take_swarm_events().0.is_empty(), "drained once");

    assert!(
        world.world().get_entity(profile_entity).is_ok(),
        "the profile node is never reaped"
    );
    assert_eq!(
        world.world().get::<SwarmProfile>(profile_entity),
        Some(&profile)
    );
}

#[test]
fn phases_process_matching_rows_from_the_first_tick() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(10.0, 10.0, 1.0, 32.0, 2, 0.0, 256.0),
    );
    // Serials 10 and 11 sit in phases 4 and 5.
    let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let target = spawn_member(&mut world, 11, 1, 1, 20.0, 0.0, 10.0);

    // Ticks 1..=3 are phases 1..=3: neither row matches, so nothing moves or
    // fires, while the meters still report the live rows.
    for _ in 0..3 {
        world.tick(STEP);
        assert_eq!(velocity(&world, attacker), Vec2::ZERO);
        assert_eq!(velocity(&world, target), Vec2::ZERO);
        for entity in [attacker, target] {
            assert_eq!(member(&world, entity).hp, 10.0);
            assert_eq!(member(&world, entity).cooldown, 0);
        }
        assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
        assert_eq!(
            world.take_swarm_meters(),
            SwarmMeters {
                beats: 0,
                live: 2,
                unresolved: 0,
                candidate_tests: 0,
                dropped: 0,
            }
        );
    }

    // Tick 4 is phase 4: the attacker acts and its hit lands in the component
    // immediately. The target is already inside reach, so the attacker holds
    // position instead of chasing.
    world.tick(STEP);
    assert_eq!(velocity(&world, attacker), Vec2::ZERO);
    assert_eq!(velocity(&world, target), Vec2::ZERO);
    assert_eq!(member(&world, attacker).hp, 10.0);
    assert_eq!(member(&world, attacker).cooldown, 1);
    assert_eq!(member(&world, target).hp, 9.0);
    assert_eq!(member(&world, target).cooldown, 0);
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].team, 1);
    assert_eq!(events[0].amount, 1.0);
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 0,
            live: 2,
            unresolved: 0,
            candidate_tests: 1,
            dropped: 0,
        }
    );

    // Tick 5 is phase 5: the target acts on the already damaged row, and both
    // rows stay put inside reach.
    world.tick(STEP);
    assert_eq!(velocity(&world, attacker), Vec2::ZERO);
    assert_eq!(velocity(&world, target), Vec2::ZERO);
    for entity in [attacker, target] {
        assert_eq!(member(&world, entity).hp, 9.0);
        assert_eq!(member(&world, entity).cooldown, 1);
    }
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].team, 0);
    assert_eq!(events[0].amount, 1.0);
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 0,
            live: 2,
            unresolved: 0,
            candidate_tests: 1,
            dropped: 0,
        }
    );

    // Tick 6 is phase 0: the beat counter advances, but neither serial belongs
    // to phase 0.
    world.tick(STEP);
    assert_eq!(velocity(&world, attacker), Vec2::ZERO);
    assert_eq!(velocity(&world, target), Vec2::ZERO);
    for entity in [attacker, target] {
        assert_eq!(member(&world, entity).hp, 9.0);
        assert_eq!(member(&world, entity).cooldown, 1);
    }
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    let meters = *world.world().resource::<SwarmMeters>();
    assert_eq!(meters.beats, 1);
    assert_eq!(meters.live, 2);

    // The next beat's phases 4 and 5 only tick the cooldowns down.
    tick(&mut world, 5);
    for entity in [attacker, target] {
        assert_eq!(member(&world, entity).hp, 9.0);
        assert_eq!(member(&world, entity).cooldown, 0);
    }
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    let meters = world.take_swarm_meters();
    assert_eq!(meters.beats, 1, "one phase 0 elapsed in these ticks");
    assert_eq!(meters.live, 2);
    assert_eq!(meters.candidate_tests, 2);
}

#[test]
fn cooldown_spacing_attack_ticks_and_idle_cases_keep_it_ready() {
    // Attacker-only fixture: the target carries no resolvable profile, so it is
    // hit but never acts itself.
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 20.0, 1.0, 32.0, 3, 0.0, 256.0),
    );
    let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 20.0);
    let target = spawn_member(&mut world, 11, 1, 999, 10.0, 0.0, 20.0);
    for beat in 1..=6 {
        tick(&mut world, 6);
        let state = member(&world, attacker);
        let (events, dropped) = world.take_swarm_events();
        assert_eq!(dropped, 0);
        match beat {
            1 | 4 => {
                assert_eq!(state.cooldown, 2);
                assert_eq!(events.len(), 1, "the hit lands into a surviving target");
                assert_eq!(events[0].kind, SwarmEventKind::Damage);
                assert_eq!(events[0].amount, 1.0);
            }
            2 | 5 => {
                assert_eq!(state.cooldown, 1);
                assert!(events.is_empty(), "a cooling attacker never hits");
            }
            _ => {
                assert_eq!(state.cooldown, 0);
                assert!(events.is_empty());
            }
        }
    }
    assert_eq!(
        member(&world, target).hp,
        18.0,
        "one hit per attack_ticks beats"
    );

    // No target at all: the cooldown stays ready and nothing fires.
    let mut lonely = EngineWorld::new();
    let _profile = spawn_profile(
        &mut lonely,
        1,
        swarm_profile(60.0, 10.0, 1.0, 32.0, 3, 0.0, 256.0),
    );
    let solo = spawn_member(&mut lonely, 10, 0, 1, 0.0, 0.0, 10.0);
    for _ in 0..3 {
        tick(&mut lonely, 6);
        assert_eq!(member(&lonely, solo).cooldown, 0);
        assert_eq!(velocity(&lonely, solo), Vec2::ZERO);
        assert_eq!(lonely.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    }

    // Target in sight but outside reach: the cooldown stays ready.
    let mut far = EngineWorld::new();
    let _profile = spawn_profile(
        &mut far,
        1,
        swarm_profile(0.0, 10.0, 1.0, 16.0, 3, 0.0, 256.0),
    );
    let watcher = spawn_member(&mut far, 10, 0, 1, 0.0, 0.0, 10.0);
    let bystander = spawn_member(&mut far, 11, 1, 1, 100.0, 0.0, 10.0);
    for _ in 0..3 {
        tick(&mut far, 6);
        assert_eq!(member(&far, watcher).cooldown, 0);
        assert_eq!(member(&far, bystander).cooldown, 0);
        assert_eq!(member(&far, bystander).hp, 10.0);
        assert_eq!(far.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    }

    // A target killed earlier in the same beat does not consume the later
    // attacker's cooldown.
    let mut dead = EngineWorld::new();
    let _profile = spawn_profile(
        &mut dead,
        1,
        swarm_profile(0.0, 10.0, 5.0, 32.0, 2, 0.0, 256.0),
    );
    let first = spawn_member(&mut dead, 10, 0, 1, 0.0, 0.0, 10.0);
    let second = spawn_member(&mut dead, 11, 0, 1, 4.0, 0.0, 10.0);
    let victim = spawn_member(&mut dead, 12, 1, 999, 10.0, 0.0, 3.0);
    tick(&mut dead, 5);
    assert_eq!(member(&dead, first).cooldown, 1);
    assert_eq!(member(&dead, second).cooldown, 0);
    assert!(
        dead.world().get_entity(victim).is_err(),
        "the victim is reaped"
    );
    let (events, _) = dead.take_swarm_events();
    assert_eq!(events.len(), 2, "one hit and one death, never a second hit");
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 5.0);
    assert_eq!(events[1].kind, SwarmEventKind::Death);
    assert_eq!(events[1].amount, 0.0);
}

#[test]
fn same_seed_and_parameters_give_the_same_hash() {
    fn build() -> EngineWorld {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(60.0, 3.0, 1.0, 20.0, 2, 0.0, 256.0),
        );
        let specs = [
            (10u64, 0u8, -20.0f32, 0.0f32),
            (11, 0, -15.0, 0.0),
            (12, 1, 20.0, 0.0),
            (13, 1, 15.0, 0.0),
        ];
        for (serial, team, x, y) in specs {
            spawn_member(&mut world, serial, team, 1, x, y, 3.0);
        }
        world
    }
    let mut first = build();
    let mut second = build();
    tick(&mut first, 90);
    tick(&mut second, 90);
    assert_eq!(
        state_hash(first.world()).expect("first hashes"),
        state_hash(second.world()).expect("second hashes")
    );
    let (first_events, first_dropped) = first.take_swarm_events();
    let (second_events, second_dropped) = second.take_swarm_events();
    assert!(!first_events.is_empty(), "the armies fought");
    assert_eq!(first_events, second_events);
    assert_eq!(first_dropped, second_dropped);
}

#[derive(Component)]
struct LayoutTagA;

#[derive(Component)]
struct LayoutTagB;

struct Built {
    world: EngineWorld,
    serials: HashMap<Entity, u64>,
}

fn build_layout_world(varied: bool) -> Built {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(40.0, 5.0, 1.0, 24.0, 2, 8.0, 256.0),
    );
    let specs: [(u64, u8, f32, f32, f32); 4] = [
        (10, 0, 0.0, 0.0, 5.0),
        (11, 1, 34.0, 0.0, 1.0),
        (12, 0, 5.0, 0.0, 5.0),
        (13, 1, 39.0, 0.0, 1.0),
    ];
    let order: [usize; 4] = if varied { [3, 1, 0, 2] } else { [0, 1, 2, 3] };
    let mut serials = HashMap::new();
    for index in order {
        let (serial, team, x, y, hp) = specs[index];
        let entity = spawn_member(&mut world, serial, team, 1, x, y, hp);
        if varied {
            match serial {
                10 => {
                    world.world_mut().entity_mut(entity).insert(LayoutTagA);
                }
                11 => {
                    world.world_mut().entity_mut(entity).insert(LayoutTagB);
                }
                12 => {
                    world
                        .world_mut()
                        .entity_mut(entity)
                        .insert((LayoutTagA, LayoutTagB));
                }
                _ => {}
            }
        }
        serials.insert(entity, serial);
    }
    world.world_mut().insert_resource(RemovalLog::default());
    world.world_mut().add_observer(log_removal);
    Built { world, serials }
}

#[derive(Debug, PartialEq)]
struct Observables {
    alive: Vec<(u64, Vec2, Vec2, SwarmMember, Vec2)>,
    removed: Vec<u64>,
    events: Vec<SwarmEvent>,
    dropped: u64,
    meters: SwarmMeters,
}

fn observe(built: &mut Built) -> Observables {
    let entities: Vec<Entity> = built
        .world
        .world()
        .iter_entities()
        .filter(|entity| entity.contains::<SwarmMember>())
        .map(|entity| entity.id())
        .collect();
    let mut alive: Vec<(u64, Vec2, Vec2, SwarmMember, Vec2)> = entities
        .into_iter()
        .map(|entity| {
            let serial = *built.serials.get(&entity).expect("a spawned member");
            (
                serial,
                position(&built.world, entity),
                global_position(&built.world, entity),
                member(&built.world, entity),
                velocity(&built.world, entity),
            )
        })
        .collect();
    alive.sort_unstable_by_key(|row| row.0);
    let entries = std::mem::take(&mut built.world.world_mut().resource_mut::<RemovalLog>().entries);
    let removed: Vec<u64> = entries
        .into_iter()
        .map(|(entity, _)| *built.serials.get(&entity).expect("a spawned member"))
        .collect();
    let (events, dropped) = built.world.take_swarm_events();
    let meters = built.world.take_swarm_meters();
    Observables {
        alive,
        removed,
        events,
        dropped,
        meters,
    }
}

#[test]
fn layout_and_spawn_order_do_not_change_the_beat_result() {
    let mut plain = build_layout_world(false);
    let mut varied = build_layout_world(true);
    tick(&mut plain.world, 120);
    tick(&mut varied.world, 120);
    let expected = observe(&mut plain);
    let actual = observe(&mut varied);
    assert!(!expected.events.is_empty(), "the armies fought");
    assert!(!expected.removed.is_empty(), "at least one member died");
    assert_eq!(expected, actual);
}

#[test]
fn death_reap_order_is_serial_at_phase_five() {
    let mut world = EngineWorld::new();
    let profile_entity = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 1.0, 5.0, 32.0, 5, 0.0, 64.0),
    );
    let mut serials = HashMap::new();
    let specs = [
        (5u64, 0u8, 0.0f32, 10.0f32, 1u64),
        (6, 0, 1000.0, 10.0, 1),
        (7, 0, 2000.0, 10.0, 1),
        (30, 1, 10.0, 1.0, 999),
        (10, 1, 1010.0, 1.0, 999),
        (20, 1, 2010.0, 1.0, 999),
    ];
    for (serial, team, x, hp, profile_serial) in specs {
        let entity = spawn_member(&mut world, serial, team, profile_serial, x, 0.0, hp);
        serials.insert(entity, serial);
    }
    let victims: Vec<Entity> = serials
        .iter()
        .filter(|(_, serial)| matches!(serial, 10 | 20 | 30))
        .map(|(entity, _)| *entity)
        .collect();
    assert_eq!(victims.len(), 3);
    world.world_mut().insert_resource(RemovalLog::default());
    world.world_mut().add_observer(log_removal);

    tick(&mut world, 11);

    for (entity, serial) in &serials {
        if matches!(serial, 5..=7) {
            assert!(world.world().get_entity(*entity).is_ok());
        } else {
            assert!(
                world.world().get_entity(*entity).is_err(),
                "victim {serial} is reaped"
            );
        }
    }
    assert!(world.world().get_entity(profile_entity).is_ok());

    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    let kinds: Vec<SwarmEventKind> = events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            SwarmEventKind::Damage,
            SwarmEventKind::Death,
            SwarmEventKind::Damage,
            SwarmEventKind::Death,
            SwarmEventKind::Damage,
            SwarmEventKind::Death,
        ]
    );
    let xs: Vec<f32> = events.iter().map(|event| event.x).collect();
    assert_eq!(xs, vec![2010.0, 2010.0, 10.0, 10.0, 1010.0, 1010.0]);
    let amounts: Vec<f32> = events.iter().map(|event| event.amount).collect();
    assert_eq!(amounts, vec![5.0, 0.0, 5.0, 0.0, 5.0, 0.0]);
    assert!(events
        .iter()
        .all(|event| event.team == 1 && event.profile == 999 && event.y == 0.0));

    let entries = std::mem::take(&mut world.world_mut().resource_mut::<RemovalLog>().entries);
    assert_eq!(entries.len(), 3);
    assert!(
        entries[0].1 == 4 && entries[1].1 == 4 && entries[2].1 == 6,
        "events are queued before each phase-five reap"
    );
    let removed: Vec<u64> = entries.iter().map(|(entity, _)| serials[entity]).collect();
    assert_eq!(
        removed,
        vec![20, 30, 10],
        "phase-five reaps run in ascending serial order"
    );

    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 3,
            unresolved: 0,
            candidate_tests: 6,
            dropped: 0,
        }
    );
}

#[test]
fn separation_zero_and_single_team_stay_put() {
    let mut still = EngineWorld::new();
    let _profile = spawn_profile(
        &mut still,
        1,
        swarm_profile(60.0, 10.0, 0.0, 16.0, 10, 0.0, 256.0),
    );
    let left = spawn_member(&mut still, 10, 0, 1, 0.0, 0.0, 10.0);
    let right = spawn_member(&mut still, 11, 0, 1, 10.0, 0.0, 10.0);
    tick(&mut still, 30);
    assert_eq!(position(&still, left), Vec2::new(0.0, 0.0));
    assert_eq!(position(&still, right), Vec2::new(10.0, 0.0));
    assert_eq!(velocity(&still, left), Vec2::ZERO);
    assert_eq!(velocity(&still, right), Vec2::ZERO);
    assert_eq!(still.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    let meters = still.take_swarm_meters();
    assert_eq!(meters.beats, 5);
    assert_eq!(meters.live, 2);
    assert_eq!(meters.candidate_tests, 0);

    let mut pushed = EngineWorld::new();
    let _profile = spawn_profile(
        &mut pushed,
        1,
        swarm_profile(60.0, 10.0, 0.0, 16.0, 10, 16.0, 256.0),
    );
    let left = spawn_member(&mut pushed, 10, 0, 1, 0.0, 0.0, 10.0);
    let right = spawn_member(&mut pushed, 11, 0, 1, 10.0, 0.0, 10.0);
    tick(&mut pushed, 5);
    let left_velocity = velocity(&pushed, left);
    let right_velocity = velocity(&pushed, right);
    assert!(
        left_velocity.x < 0.0 && left_velocity.y == 0.0,
        "the smaller serial is pushed to -x: {left_velocity:?}"
    );
    assert!(
        right_velocity.x > 0.0 && right_velocity.y == 0.0,
        "the larger serial is pushed to +x: {right_velocity:?}"
    );
    assert!(
        left_velocity.length() <= 0.5 * 60.0 && right_velocity.length() <= 0.5 * 60.0,
        "steering caps the separation push at half speed"
    );
    tick(&mut pushed, 12);
    let left_after = position(&pushed, left);
    let right_after = position(&pushed, right);
    assert!(
        left_after.x < -3.0 && right_after.x > 12.5,
        "separation kept pushing apart: {left_after:?} {right_after:?}"
    );
    assert!(
        right_after.x - left_after.x > 15.5,
        "the pair approaches its separation radius: {:?}",
        right_after.x - left_after.x
    );
    let left_velocity = velocity(&pushed, left);
    let right_velocity = velocity(&pushed, right);
    assert!(
        left_velocity.x <= 0.0 && left_velocity.x >= -30.0,
        "left velocity stays a bounded outward push: {left_velocity:?}"
    );
    assert!(
        right_velocity.x >= 0.0 && right_velocity.x <= 30.0,
        "right velocity stays a bounded outward push: {right_velocity:?}"
    );
    assert_eq!(pushed.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));

    let mut apart = EngineWorld::new();
    let _profile = spawn_profile(
        &mut apart,
        1,
        swarm_profile(60.0, 10.0, 0.0, 16.0, 10, 16.0, 256.0),
    );
    let left = spawn_member(&mut apart, 10, 0, 1, 0.0, 0.0, 10.0);
    let right = spawn_member(&mut apart, 11, 0, 1, 20.0, 0.0, 10.0);
    tick(&mut apart, 30);
    assert_eq!(position(&apart, left), Vec2::new(0.0, 0.0));
    assert_eq!(position(&apart, right), Vec2::new(20.0, 0.0));
    assert_eq!(velocity(&apart, left), Vec2::ZERO);
    assert_eq!(velocity(&apart, right), Vec2::ZERO);
}

#[test]
fn missing_or_invalid_profile_skips_behaviour_and_counts_unresolved() {
    // Deleted profile node: both members skip their own behaviour.
    let mut deleted = EngineWorld::new();
    let profile_entity = spawn_profile(
        &mut deleted,
        1,
        swarm_profile(60.0, 10.0, 1.0, 16.0, 10, 16.0, 256.0),
    );
    let a = spawn_member(&mut deleted, 10, 0, 1, 0.0, 0.0, 10.0);
    let b = spawn_member(&mut deleted, 11, 1, 1, 20.0, 0.0, 10.0);
    deleted.world_mut().entity_mut(profile_entity).despawn();
    tick(&mut deleted, 11);
    assert_eq!(position(&deleted, a), Vec2::new(0.0, 0.0));
    assert_eq!(position(&deleted, b), Vec2::new(20.0, 0.0));
    assert_eq!(velocity(&deleted, a), Vec2::ZERO);
    assert_eq!(velocity(&deleted, b), Vec2::ZERO);
    assert_eq!(member(&deleted, a).hp, 10.0);
    assert_eq!(member(&deleted, a).cooldown, 0);
    assert_eq!(deleted.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    assert_eq!(
        deleted.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 2,
            unresolved: 2,
            candidate_tests: 0,
            dropped: 0,
        }
    );

    // Invalid profile: excluded from the table, so the member is unresolved.
    let mut invalid = EngineWorld::new();
    let _profile = spawn_profile(
        &mut invalid,
        1,
        SwarmProfile {
            speed: -1.0,
            ..SwarmProfile::DEFAULT
        },
    );
    let member_entity = spawn_member(&mut invalid, 10, 0, 1, 5.0, 5.0, 10.0);
    tick(&mut invalid, 11);
    assert_eq!(velocity(&invalid, member_entity), Vec2::ZERO);
    assert_eq!(position(&invalid, member_entity), Vec2::new(5.0, 5.0));
    let meters = invalid.take_swarm_meters();
    assert_eq!(meters.live, 1);
    assert_eq!(meters.unresolved, 1);
    assert_eq!(meters.candidate_tests, 0);

    // An unresolved member still enters the grid: it can be targeted, hit and
    // reaped, even though it never acts.
    let mut targeted = EngineWorld::new();
    let _profile = spawn_profile(
        &mut targeted,
        1,
        swarm_profile(0.0, 10.0, 10.0, 32.0, 2, 0.0, 256.0),
    );
    let attacker = spawn_member(&mut targeted, 10, 0, 1, 0.0, 0.0, 10.0);
    let victim = spawn_member(&mut targeted, 11, 1, 999, 10.0, 0.0, 3.0);
    tick(&mut targeted, 11);
    assert!(targeted.world().get_entity(attacker).is_ok());
    assert!(targeted.world().get_entity(victim).is_err());
    assert_eq!(
        member(&targeted, attacker).cooldown,
        0,
        "the hit landed on the first phase 4 and the second phase 4 ticked it down"
    );
    let (events, dropped) = targeted.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 10.0);
    assert_eq!(events[0].team, 1);
    assert_eq!(events[0].profile, 999);
    assert_eq!(events[0].x, 10.0);
    assert_eq!(events[1].kind, SwarmEventKind::Death);
    assert_eq!(events[1].amount, 0.0);
    assert_eq!(
        targeted.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 1,
            unresolved: 0,
            candidate_tests: 1,
            dropped: 0,
        }
    );
    tick(&mut targeted, 6);
    let meters = targeted.take_swarm_meters();
    assert_eq!(meters.live, 1);
    assert_eq!(meters.unresolved, 0);
    assert_eq!(member(&targeted, attacker).cooldown, 0);
}

#[test]
fn unusable_members_are_skipped_and_removed_from_the_grid() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(30.0, 10.0, 1.0, 16.0, 10, 0.0, 256.0),
    );
    let good = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    // Missing Team.
    remember_serial(&mut world, 11);
    let local = LocalTransform::from_translation(Vec2::new(4.0, 0.0));
    let missing_team = world
        .world_mut()
        .spawn((
            local,
            GlobalTransform::from_local(local),
            OrderSerial(11),
            Velocity(Vec2::ZERO),
            SwarmMember {
                profile: 1,
                hp: 10.0,
                cooldown: 0,
            },
        ))
        .id();
    // Missing GlobalTransform (and LocalTransform, so propagation cannot add it).
    remember_serial(&mut world, 12);
    let missing_transform = world
        .world_mut()
        .spawn((
            OrderSerial(12),
            Team(1),
            SwarmMember {
                profile: 1,
                hp: 10.0,
                cooldown: 0,
            },
        ))
        .id();
    // Non-finite position.
    remember_serial(&mut world, 13);
    let nan_local = LocalTransform::from_translation(Vec2::new(f32::NAN, 0.0));
    let non_finite = world
        .world_mut()
        .spawn((
            nan_local,
            GlobalTransform::from_local(nan_local),
            OrderSerial(13),
            Team(1),
            Velocity(Vec2::ZERO),
            SwarmMember {
                profile: 1,
                hp: 10.0,
                cooldown: 0,
            },
        ))
        .id();

    tick(&mut world, 11);
    assert_eq!(position(&world, good), Vec2::new(0.0, 0.0));
    assert_eq!(velocity(&world, good), Vec2::ZERO);
    assert_eq!(position(&world, missing_team), Vec2::new(4.0, 0.0));
    assert_eq!(velocity(&world, missing_team), Vec2::ZERO);
    assert!(position(&world, non_finite).x.is_nan());
    for entity in [good, missing_team, missing_transform, non_finite] {
        assert!(world.world().get_entity(entity).is_ok());
    }
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 1,
            unresolved: 0,
            candidate_tests: 0,
            dropped: 0,
        }
    );

    // A huge finite position clamps its cell coordinate without panicking and
    // stays out of every reachable candidate set.
    let mut far = EngineWorld::new();
    let _profile = spawn_profile(
        &mut far,
        1,
        swarm_profile(0.0, 10.0, 1.0, 16.0, 10, 0.0, 256.0),
    );
    let near = spawn_member(&mut far, 10, 0, 1, 0.0, 0.0, 10.0);
    let distant = spawn_member(&mut far, 11, 1, 1, 1.0e30, 0.0, 10.0);
    tick(&mut far, 11);
    assert_eq!(position(&far, near), Vec2::new(0.0, 0.0));
    assert_eq!(velocity(&far, near), Vec2::ZERO);
    assert_eq!(velocity(&far, distant), Vec2::ZERO);
    assert!(far.world().get_entity(distant).is_ok());
    let meters = far.take_swarm_meters();
    assert_eq!(meters.live, 2);
    assert_eq!(meters.unresolved, 0);
    assert_eq!(
        meters.candidate_tests, 4,
        "the direct path computes every live enemy pair even beyond sight"
    );
}

#[test]
fn no_target_chases_the_enemy_centroid() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(50.0, 10.0, 1.0, 16.0, 10, 0.0, 50.0),
    );
    let hunter = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let _enemy_a = spawn_member(&mut world, 11, 1, 1, 100.0, 0.0, 10.0);
    let _enemy_b = spawn_member(&mut world, 12, 1, 1, 100.0, 40.0, 10.0);
    // Tick 4 is the hunter's first phase, before anything has moved.
    tick(&mut world, 4);
    let length = (100.0f32 * 100.0 + 20.0f32 * 20.0).sqrt();
    let expected = Vec2::new(100.0 / length * 50.0, 20.0 / length * 50.0);
    let actual = velocity(&world, hunter);
    assert!(
        (actual.x - expected.x).abs() < 1e-3 && (actual.y - expected.y).abs() < 1e-3,
        "velocity {actual:?} should head for the enemy centroid: {expected:?}"
    );
    assert!(actual.x > 0.0 && actual.y > 0.0);
}

#[test]
fn swarm_events_capacity_rejects_newest_and_clears_on_take() {
    assert_eq!(SWARM_EVENT_CAPACITY, 8_192);
    assert_eq!(SWARM_CELL, 64.0);
    let mut world = EngineWorld::new();
    assert!(world.world().get_resource::<SwarmScratch>().is_some());
    assert_eq!(
        world.world().get_resource::<SwarmMeters>().copied(),
        Some(SwarmMeters::default())
    );
    {
        let mut events = world.world_mut().resource_mut::<SwarmEvents>();
        for i in 0..SWARM_EVENT_CAPACITY {
            let event = SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: i as f32,
                y: 0.0,
                amount: i as f32,
                team: 0,
                profile: 1,
            };
            assert!(events.push(event), "slot {i} is free");
        }
        let newest = SwarmEvent {
            kind: SwarmEventKind::Death,
            x: -1.0,
            y: -1.0,
            amount: 0.0,
            team: 1,
            profile: 2,
        };
        assert!(!events.push(newest));
        assert!(!events.push(newest));
        assert_eq!(events.len(), SWARM_EVENT_CAPACITY);
    }
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(events.len(), SWARM_EVENT_CAPACITY);
    assert_eq!(dropped, 2);
    assert_eq!(events[0].amount, 0.0);
    assert_eq!(events[SWARM_EVENT_CAPACITY - 1].amount, 8191.0);
    assert!(events
        .iter()
        .all(|event| event.kind == SwarmEventKind::Damage));
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));

    // The beat's own events are refused into a full queue and counted in the
    // meters as well.
    let mut attacking = EngineWorld::new();
    let _profile = spawn_profile(
        &mut attacking,
        1,
        swarm_profile(0.0, 10.0, 5.0, 32.0, 2, 0.0, 256.0),
    );
    let _attacker = spawn_member(&mut attacking, 10, 0, 1, 0.0, 0.0, 10.0);
    let target = spawn_member(&mut attacking, 11, 1, 999, 10.0, 0.0, 1.0);
    {
        let mut events = attacking.world_mut().resource_mut::<SwarmEvents>();
        for i in 0..SWARM_EVENT_CAPACITY {
            assert!(events.push(SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: i as f32,
                y: 0.0,
                amount: 7.0,
                team: 0,
                profile: 1,
            }));
        }
    }
    tick(&mut attacking, 11);
    assert!(attacking.world().get_entity(target).is_err());
    let (events, dropped) = attacking.take_swarm_events();
    assert_eq!(events.len(), SWARM_EVENT_CAPACITY);
    assert_eq!(dropped, 2);
    assert!(events.iter().all(|event| event.amount == 7.0));
    let meters = attacking.take_swarm_meters();
    assert_eq!(
        meters,
        SwarmMeters {
            beats: 1,
            live: 1,
            unresolved: 0,
            candidate_tests: 1,
            dropped: 2,
        }
    );
    let again = attacking.take_swarm_meters();
    assert_eq!(
        again,
        SwarmMeters {
            beats: 0,
            live: 1,
            unresolved: 0,
            candidate_tests: 0,
            dropped: 0,
        }
    );
}

#[test]
fn events_stay_out_of_digest_save_and_snapshot_and_reload_empty() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 1.0, 32.0, 5, 0.0, 256.0),
    );
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let _target = spawn_member(&mut world, 11, 1, 1, 10.0, 0.0, 10.0);
    tick(&mut world, 11);
    assert_eq!(
        world.world().resource::<SwarmEvents>().len(),
        2,
        "both sides hit once"
    );
    let digest = state_hash(world.world()).expect("the world hashes");
    let body = world.save_body().expect("the world saves");
    let mut copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(state_hash(copy.world()).expect("the copy hashes"), digest);
    assert_eq!(copy.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    assert_eq!(copy.take_swarm_meters(), SwarmMeters::default());
    assert_eq!(copy.save_body().expect("the copy saves"), body);

    let (events, dropped) = world.take_swarm_events();
    assert_eq!(events.len(), 2);
    assert_eq!(dropped, 0);
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        digest,
        "the event queue never enters the digest"
    );
    assert_eq!(
        world.save_body().expect("the world saves"),
        body,
        "or the save body"
    );
    let _ = world.take_swarm_meters();
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        digest,
        "meters never enter the digest"
    );

    let mut loaded = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(state_hash(loaded.world()).expect("the load hashes"), digest);
    assert_eq!(loaded.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    assert_eq!(loaded.take_swarm_meters(), SwarmMeters::default());
    assert_eq!(loaded.save_body().expect("the load saves"), body);
}

#[test]
fn meters_report_accumulate_reset_and_keep_latest_readings() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 1.0, 32.0, 10, 0.0, 256.0),
    );
    let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let target = spawn_member(&mut world, 11, 1, 999, 10.0, 0.0, 10.0);
    assert_eq!(world.take_swarm_meters(), SwarmMeters::default());

    tick(&mut world, 11);
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 2,
            unresolved: 1,
            candidate_tests: 2,
            dropped: 0,
        }
    );
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 0,
            live: 2,
            unresolved: 1,
            candidate_tests: 0,
            dropped: 0,
        },
        "live and unresolved survive the take, the counters reset"
    );

    tick(&mut world, 12);
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 2,
            live: 2,
            unresolved: 1,
            candidate_tests: 2,
            dropped: 0,
        }
    );
    assert_eq!(member(&world, attacker).cooldown, 6);
    assert_eq!(member(&world, target).hp, 9.0);

    let mut empty = EngineWorld::new();
    tick(&mut empty, 6);
    assert_eq!(
        empty.take_swarm_meters(),
        SwarmMeters {
            beats: 1,
            live: 0,
            unresolved: 0,
            candidate_tests: 0,
            dropped: 0,
        }
    );
    assert_eq!(empty.take_swarm_meters(), SwarmMeters::default());
}

#[test]
fn empty_and_memberless_worlds_keep_their_digest_and_save() {
    let empty = EngineWorld::new();
    assert!(empty.world().get_resource::<SwarmScratch>().is_some());
    assert!(empty.world().get_resource::<SwarmEvents>().is_some());
    assert_eq!(
        empty.world().get_resource::<SwarmMeters>().copied(),
        Some(SwarmMeters::default())
    );
    assert_eq!(
        state_hash(empty.world())
            .expect("the empty world hashes")
            .to_hex(),
        "c18af07042a1bc3313da134763efaa7c"
    );
    assert_eq!(
        empty.save_body().expect("the empty world saves"),
        vec![
            0x00, 0x00, 0xb1, 0xe0, 0xb0, 0x8b, 0xd6, 0xcc, 0xdc, 0xb7, 0x6d, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x0f,
            0xfc, 0xd4, 0xbe, 0x9f, 0xf6, 0xe8, 0x84, 0xed, 0x93, 0xe6, 0xf0, 0x8d, 0xaa, 0x88,
            0x9c, 0xf8, 0x8a, 0x83, 0x03, 0x00, 0x00,
        ]
    );

    let mut old = EngineWorld::new();
    old.spawn_player(10.0, 20.0);
    old.tick(STEP);
    assert!(members(&old).is_empty());
    assert_eq!(
        state_hash(old.world())
            .expect("the old world hashes")
            .to_hex(),
        "046e605dd5017a364799576978a1e692"
    );
    assert_eq!(
        old.save_body().expect("the old world saves"),
        vec![
            0x01, 0x00, 0xb1, 0xe0, 0xb0, 0x8b, 0xd6, 0xcc, 0xdc, 0xb7, 0x6d, 0x89, 0x88, 0x88,
            0x3c, 0x89, 0x88, 0x88, 0x3c, 0x01, 0x01, 0x00, 0x01, 0xff, 0xff, 0xff, 0xff, 0x0f,
            0x92, 0xcd, 0x87, 0xc5, 0x97, 0xed, 0xd5, 0xcc, 0xc7, 0xec, 0xe8, 0x8b, 0xd0, 0xba,
            0x97, 0xb0, 0xee, 0x08, 0x00, 0x02, 0x01, 0x00, 0x01, 0x00, 0x00, 0x20, 0x41, 0x00,
            0x00, 0xa0, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80,
            0x3f, 0x01, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
            0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x20, 0x41, 0x00, 0x00, 0xa0, 0x41, 0x00, 0x01,
            0x00, 0x01, 0x00, 0x00, 0xc8, 0x42, 0x00, 0x00, 0xc8, 0x42, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        ]
    );
}

#[test]
fn phase_rows_process_each_member_once_per_six_ticks_staggered_across_frames() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(10.0, 10.0, 1.0, 32.0, 10, 0.0, 512.0),
    );
    // One member per phase: serial 6 sits in phase 0, serial 11 in phase 5.
    let mut phased = Vec::new();
    for serial in 6..=11u64 {
        phased.push(spawn_member(&mut world, serial, 0, 1, 0.0, 0.0, 10.0));
    }
    // An unresolved enemy is a target that never acts itself.
    let _enemy = spawn_member(&mut world, 12, 1, 999, 200.0, 0.0, 100.0);

    for step in 1..=6u32 {
        let phase = (step % 6) as usize;
        world.tick(STEP);
        for (index, &entity) in phased.iter().enumerate() {
            let expected = if index == phase {
                Vec2::new(10.0, 0.0)
            } else {
                Vec2::ZERO
            };
            assert_eq!(
                velocity(&world, entity),
                expected,
                "tick {step} processes only phase {phase}'s row"
            );
        }
        // Clear the processed row's velocity: it must stay clear until the next
        // beat revisits its phase.
        let processed = phased[phase];
        world.world_mut().get_mut::<Velocity>(processed).unwrap().0 = Vec2::ZERO;
    }
    assert_eq!(world.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    let meters = world.take_swarm_meters();
    assert_eq!(meters.beats, 1);
    assert_eq!(meters.live, 7);

    // Next beat phase 1 revisits the phase-1 member and only it.
    world.tick(STEP);
    assert_eq!(velocity(&world, phased[1]), Vec2::new(10.0, 0.0));
    for (index, &entity) in phased.iter().enumerate() {
        if index != 1 {
            assert_eq!(
                velocity(&world, entity),
                Vec2::ZERO,
                "other phases are not revisited on phase 1"
            );
        }
    }
}

fn build_save_roundtrip_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    let light = spawn_profile(
        &mut world,
        1,
        swarm_profile(120.0, 24.0, 2.0, 20.0, 4, 16.0, 512.0),
    );
    let heavy = spawn_profile(
        &mut world,
        2,
        swarm_profile(90.0, 36.0, 3.0, 22.0, 6, 20.0, 512.0),
    );
    world
        .spawn_swarm(light, 0, 12, -30.0, 0.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(heavy, 1, 12, 30.0, 0.0, None, None)
        .expect("team 1 spawns");
    world
}

#[test]
fn a_save_from_any_phase_continues_to_the_same_hash() {
    const TOTAL_TICKS: u32 = 180;
    for save_tick in [60u32, 61, 62, 63, 64, 65] {
        let mut original = build_save_roundtrip_world();
        tick(&mut original, save_tick);
        let saved_digest = state_hash(original.world()).expect("the session hashes");
        let body = original.save_body().expect("the session world saves");
        let mut restored =
            EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the saved body loads");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            saved_digest,
            "restore at tick {save_tick} preserves the digest"
        );
        assert!(
            restored.entity_count() > 2,
            "the save at tick {save_tick} keeps live swarm members"
        );
        let remaining = TOTAL_TICKS - save_tick;
        tick(&mut original, remaining);
        tick(&mut restored, remaining);
        assert_eq!(
            state_hash(restored.world()).expect("the restored continuation hashes"),
            state_hash(original.world()).expect("the uninterrupted run hashes"),
            "a save from tick {save_tick} continues identically"
        );
    }
}

#[test]
fn tracked_profiles_tally_damage_kills_and_deaths_by_team() {
    let mut world = EngineWorld::new();
    let profile_a = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 5.0, 32.0, 2, 0.0, 64.0),
    );
    let profile_b = spawn_profile(
        &mut world,
        2,
        swarm_profile(0.0, 10.0, 7.0, 32.0, 2, 0.0, 64.0),
    );
    world
        .track_swarm_profile(profile_a)
        .expect("profile A tracks");
    world
        .track_swarm_profile(profile_b)
        .expect("profile B tracks");

    // Pair 1 around x=0: team 0 (profile A) kills a team 1 (profile B) member
    // at serial 10's phase (4). Pair 2 around x=1000: team 1 (profile B)
    // kills a team 0 (profile A) member at serial 13's phase (1). The two
    // victims' own phases are later in the tick order, so neither acts.
    let _a_attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let b_victim = spawn_member(&mut world, 11, 1, 2, 10.0, 0.0, 1.0);
    let a_victim = spawn_member(&mut world, 12, 0, 1, 1010.0, 0.0, 1.0);
    let _b_attacker = spawn_member(&mut world, 13, 1, 2, 1000.0, 0.0, 10.0);

    tick(&mut world, 4);
    assert_eq!(
        member(&world, b_victim).hp,
        -4.0,
        "the 5 damage hit lands raw on a 1 hp member"
    );
    assert_eq!(
        member(&world, a_victim).hp,
        -6.0,
        "the 7 damage hit lands raw on a 1 hp member"
    );
    assert_eq!(
        world.world().get::<SwarmTally>(profile_a).copied(),
        Some(SwarmTally {
            kills: [1, 0],
            deaths: [1, 0],
            leaks: [0, 0],
            damage: [5.0, 0.0],
        }),
        "profile A records its team 0 hit, kill and victim death only"
    );
    assert_eq!(
        world.world().get::<SwarmTally>(profile_b).copied(),
        Some(SwarmTally {
            kills: [0, 1],
            deaths: [0, 1],
            leaks: [0, 0],
            damage: [0.0, 7.0],
        }),
        "profile B records its team 1 hit, kill and victim death only"
    );
}

#[test]
fn untracked_profiles_record_nothing_and_recycle_is_not_a_death() {
    let mut world = EngineWorld::new();
    let tracked = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 5.0, 32.0, 2, 0.0, 64.0),
    );
    let untracked = spawn_profile(
        &mut world,
        2,
        swarm_profile(0.0, 10.0, 7.0, 32.0, 2, 0.0, 64.0),
    );
    world
        .track_swarm_profile(tracked)
        .expect("the attacker profile tracks");
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let victim = spawn_member(&mut world, 11, 1, 2, 10.0, 0.0, 1.0);
    tick(&mut world, 4);
    assert_eq!(member(&world, victim).hp, -4.0);
    assert!(
        world.world().get::<SwarmTally>(untracked).is_none(),
        "an untracked profile keeps no tally component"
    );
    assert_eq!(
        world.world().get::<SwarmTally>(tracked).copied(),
        Some(SwarmTally {
            kills: [1, 0],
            damage: [5.0, 0.0],
            ..SwarmTally::default()
        }),
        "the untracked victim records no death and never affects the attacker's deaths"
    );

    let mut recycled = EngineWorld::new();
    let profile = spawn_profile(
        &mut recycled,
        1,
        swarm_profile(60.0, 10.0, 5.0, 32.0, 2, 0.0, 64.0),
    );
    recycled
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    recycled
        .spawn_swarm(profile, 0, 3, 0.0, 0.0, None, None)
        .expect("team 0 spawns");
    recycled
        .spawn_swarm(profile, 1, 2, 100.0, 0.0, None, None)
        .expect("team 1 spawns");
    assert_eq!(recycled.recycle_swarm(None), 5);
    assert_eq!(
        recycled.world().get::<SwarmTally>(profile).copied(),
        Some(SwarmTally::default()),
        "recycling members is not a death"
    );
}

#[test]
fn swarm_stats_split_live_counts_and_profile_stats_read_tracked_tallies() {
    let mut world = EngineWorld::new();
    let tracked = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 1.0, 32.0, 10, 0.0, 256.0),
    );
    let untracked = spawn_profile(
        &mut world,
        2,
        swarm_profile(0.0, 10.0, 1.0, 32.0, 10, 0.0, 256.0),
    );
    world
        .track_swarm_profile(tracked)
        .expect("the profile tracks");
    spawn_member(&mut world, 10, 0, 1, -10.0, 0.0, 10.0);
    spawn_member(&mut world, 11, 0, 1, -20.0, 0.0, 10.0);
    spawn_member(&mut world, 12, 1, 2, 10.0, 0.0, 10.0);
    tick(&mut world, 6);

    let digest = state_hash(world.world()).expect("the world hashes");
    let stats = world.api_swarm_stats();
    assert_eq!(
        (
            stats.live,
            stats.live_team0,
            stats.live_team1,
            stats.beats,
            stats.unresolved,
            stats.dropped,
        ),
        (3, 2, 1, 1, 0, 0),
        "stats reports both team live counts and the beat meters"
    );
    let meters = *world.world().resource::<SwarmMeters>();
    assert_eq!(
        stats.candidate_tests, meters.candidate_tests,
        "stats copies the meters without taking them"
    );
    assert_eq!(
        *world.world().resource::<SwarmTeamLive>(),
        SwarmTeamLive { team0: 2, team1: 1 }
    );

    let profile_stats = world.api_swarm_profile_stats(tracked.to_bits() as i64);
    assert_eq!(
        profile_stats,
        SwarmProfileStats {
            kills_team0: 0,
            deaths_team0: 0,
            leaks_team0: 0,
            damage_team0: 2.0,
            live_team0: 2,
            hp_team0: 19.0,
            kills_team1: 0,
            deaths_team1: 0,
            leaks_team1: 0,
            damage_team1: 0.0,
            live_team1: 0,
            hp_team1: 0.0,
        },
        "profile stats reads the tracked tally and live fields in order"
    );
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        digest,
        "stats reads leave the state digest unchanged"
    );

    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(state_hash(copy.world()).expect("the copy hashes"), digest);
    assert_eq!(
        *copy.world().resource::<SwarmTeamLive>(),
        SwarmTeamLive::default(),
        "the per-team live display resource stays out of the snapshot"
    );
    let body = world.save_body().expect("the world saves");
    let loaded = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(state_hash(loaded.world()).expect("the load hashes"), digest);
    assert_eq!(
        *loaded.world().resource::<SwarmTeamLive>(),
        SwarmTeamLive::default(),
        "the per-team live display resource stays out of the save"
    );

    assert_eq!(
        world.api_swarm_profile_stats(0),
        SwarmProfileStats::default(),
        "the zero id answers all zeros"
    );
    assert_eq!(
        world.api_swarm_profile_stats(untracked.to_bits() as i64),
        SwarmProfileStats::default(),
        "an untracked profile answers all zeros"
    );
    let dead = spawn_member(&mut world, 20, 0, 1, 500.0, 0.0, 10.0);
    let dead_id = dead.to_bits() as i64;
    world.world_mut().entity_mut(dead).despawn();
    assert_eq!(
        world.api_swarm_profile_stats(dead_id),
        SwarmProfileStats::default(),
        "a dead entity answers all zeros"
    );
}

#[test]
fn profile_live_readings_follow_hits_reaping_tracking_and_reload() {
    let mut world = EngineWorld::new();
    let attacker = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 4.0, 40.0, 1, 0.0, 100.0),
    );
    let victim = spawn_profile(
        &mut world,
        2,
        swarm_profile(0.0, 10.0, 0.0, 0.0, 1, 0.0, 100.0),
    );
    let untracked = spawn_profile(
        &mut world,
        3,
        swarm_profile(0.0, 10.0, 0.0, 0.0, 1, 0.0, 100.0),
    );
    let later = spawn_profile(
        &mut world,
        4,
        swarm_profile(0.0, 10.0, 0.0, 0.0, 1, 0.0, 100.0),
    );
    world
        .track_swarm_profile(attacker)
        .expect("attacker tracks");
    world.track_swarm_profile(victim).expect("victim tracks");
    world
        .spawn_swarm(attacker, 0, 1, 0.0, 0.0, None, None)
        .expect("attacker spawns");
    world
        .spawn_swarm(victim, 1, 2, 10.0, 0.0, None, None)
        .expect("victim team 1 spawns");
    world
        .spawn_swarm(victim, 0, 2, 500.0, 0.0, None, None)
        .expect("victim team 0 spawns");
    world
        .spawn_swarm(untracked, 0, 3, 1000.0, 0.0, None, None)
        .expect("untracked spawns");
    world
        .spawn_swarm(later, 1, 2, 2000.0, 0.0, None, None)
        .expect("later profile spawns");
    let attacker_id = attacker.to_bits() as i64;
    let victim_id = victim.to_bits() as i64;
    let untracked_id = untracked.to_bits() as i64;
    let later_id = later.to_bits() as i64;
    assert_eq!(
        live_readings(world.api_swarm_profile_stats(attacker_id)),
        (0, 0, 0.0, 0.0),
        "no tick ran yet"
    );

    tick(&mut world, 1);
    assert_eq!(
        live_readings(world.api_swarm_profile_stats(attacker_id)),
        (1, 0, 10.0, 0.0),
        "attacker reports its own team 0 member"
    );
    assert_eq!(
        live_readings(world.api_swarm_profile_stats(victim_id)),
        (2, 2, 20.0, 20.0),
        "victim splits both teams at full health"
    );
    assert_eq!(
        world.api_swarm_profile_stats(untracked_id),
        SwarmProfileStats::default(),
        "an untracked profile with members answers all zeros"
    );
    assert_eq!(
        world.api_swarm_profile_stats(later_id),
        SwarmProfileStats::default(),
        "a profile tracked later answers all zeros before its track"
    );

    tick(&mut world, 4);
    let attacker_stats = world.api_swarm_profile_stats(attacker_id);
    assert_eq!(attacker_stats.damage_team0, 4.0);
    assert_eq!(
        live_readings(world.api_swarm_profile_stats(victim_id)),
        (2, 2, 20.0, 16.0),
        "one hit lowers team 1 health without dropping the live count"
    );
    tick(&mut world, 1);

    let digest = state_hash(world.world()).expect("the world hashes");
    let mut copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes").to_hex(),
        digest.to_hex()
    );
    let copy_attacker = entity_with_serial(&copy, 1);
    let copy_stats = copy.api_swarm_profile_stats(copy_attacker.to_bits() as i64);
    assert_eq!(copy_stats.damage_team0, 4.0);
    assert_eq!(
        live_readings(copy_stats),
        (0, 0, 0.0, 0.0),
        "the live readings stay out of the play snapshot"
    );

    let body = world.save_body().expect("the world saves");
    let mut loaded = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    let loaded_attacker = entity_with_serial(&loaded, 1).to_bits() as i64;
    let loaded_victim = entity_with_serial(&loaded, 2).to_bits() as i64;
    let loaded_before = loaded.api_swarm_profile_stats(loaded_attacker);
    assert_eq!(loaded_before.damage_team0, 4.0);
    assert_eq!(
        live_readings(loaded_before),
        (0, 0, 0.0, 0.0),
        "the live readings stay out of the save"
    );
    tick(&mut loaded, 1);
    assert_eq!(
        live_readings(loaded.api_swarm_profile_stats(loaded_attacker)),
        (1, 0, 10.0, 0.0)
    );
    assert_eq!(
        live_readings(loaded.api_swarm_profile_stats(loaded_victim)),
        (2, 2, 20.0, 16.0),
        "one tick rebuilds the readings after a load"
    );

    tick(&mut world, 11);
    let victim_stats = world.api_swarm_profile_stats(victim_id);
    assert_eq!(victim_stats.deaths_team1, 1);
    assert_eq!(
        live_readings(victim_stats),
        (2, 1, 20.0, 10.0),
        "the reaped member leaves both the live count and the health sum"
    );
    let attacker_stats = world.api_swarm_profile_stats(attacker_id);
    assert_eq!(
        (attacker_stats.kills_team0, attacker_stats.damage_team0),
        (1, 12.0)
    );

    world.track_swarm_profile(later).expect("later tracks");
    assert_eq!(
        world.api_swarm_profile_stats(later_id),
        SwarmProfileStats::default(),
        "tracking alone waits for the next tick"
    );
    tick(&mut world, 1);
    let later_stats = world.api_swarm_profile_stats(later_id);
    assert_eq!(
        live_readings(later_stats),
        (0, 2, 0.0, 20.0),
        "the next tick after track fills the readings"
    );
    assert_eq!(
        (
            later_stats.kills_team0,
            later_stats.kills_team1,
            later_stats.damage_team0,
            later_stats.damage_team1
        ),
        (0, 0, 0.0, 0.0)
    );
}

#[test]
fn target_inside_reach_stops_chase_while_target_outside_reach_chases() {
    for (reach, target_x, expected) in [(16.0f32, 10.0f32, 6.0f32), (100.0, 90.0, 6.0)] {
        let mut inside = EngineWorld::new();
        let _profile = spawn_profile(
            &mut inside,
            1,
            swarm_profile(60.0, 10.0, 4.0, reach, 1, 0.0, 512.0),
        );
        let attacker = spawn_member(&mut inside, 4, 0, 1, 0.0, 0.0, 10.0);
        let target = spawn_member(&mut inside, 5, 1, 1, target_x, 0.0, 10.0);
        tick(&mut inside, 4);
        assert_eq!(
            velocity(&inside, attacker),
            Vec2::ZERO,
            "in-reach reach {reach} holds position"
        );
        assert_eq!(velocity(&inside, target), Vec2::ZERO);
        assert_eq!(member(&inside, target).hp, expected);
        assert_eq!(member(&inside, attacker).cooldown, 0);
        inside.tick(STEP);
        assert_eq!(velocity(&inside, target), Vec2::ZERO);
        assert_eq!(member(&inside, attacker).hp, expected);
        let (events, dropped) = inside.take_swarm_events();
        assert_eq!(dropped, 0);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].kind, SwarmEventKind::Damage);
        assert_eq!(events[0].team, 1);
        assert_eq!(events[1].kind, SwarmEventKind::Damage);
        assert_eq!(events[1].team, 0);
    }

    for (reach, target_x) in [(16.0f32, 20.0f32), (100.0, 120.0)] {
        let mut outside = EngineWorld::new();
        let _profile = spawn_profile(
            &mut outside,
            1,
            swarm_profile(60.0, 10.0, 4.0, reach, 1, 0.0, 512.0),
        );
        let attacker = spawn_member(&mut outside, 4, 0, 1, 0.0, 0.0, 10.0);
        let target = spawn_member(&mut outside, 5, 1, 1, target_x, 0.0, 10.0);
        tick(&mut outside, 4);
        assert_eq!(
            velocity(&outside, attacker),
            Vec2::new(60.0, 0.0),
            "outside reach {reach} chases the target"
        );
        assert_eq!(member(&outside, target).hp, 10.0);
        assert_eq!(member(&outside, attacker).cooldown, 0);
        assert_eq!(outside.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
    }

    let mut boundary = EngineWorld::new();
    let _profile = spawn_profile(
        &mut boundary,
        1,
        swarm_profile(60.0, 10.0, 4.0, 16.0, 1, 0.0, 512.0),
    );
    let attacker = spawn_member(&mut boundary, 4, 0, 1, 0.0, 0.0, 10.0);
    let target = spawn_member(&mut boundary, 5, 1, 1, 16.0, 0.0, 10.0);
    tick(&mut boundary, 4);
    assert_eq!(velocity(&boundary, attacker), Vec2::ZERO);
    assert_eq!(member(&boundary, target).hp, 6.0);
    let (events, _) = boundary.take_swarm_events();
    assert_eq!(events.len(), 1, "only the phase-4 attacker acted");
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
}

#[test]
fn steering_removes_backward_push_and_keeps_forward_motion() {
    let mut world = EngineWorld::new();
    let _attacker_profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(100.0, 10.0, 1.0, 16.0, 10, 32.0, 512.0),
    );
    let _blocker_profile = spawn_profile(
        &mut world,
        2,
        swarm_profile(0.0, 10.0, 1.0, 16.0, 10, 32.0, 512.0),
    );
    let row = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 10.0);
    let _enemy = spawn_member(&mut world, 5, 1, 1, 200.0, 0.0, 10.0);
    for serial in 6..=8u64 {
        spawn_member(&mut world, serial, 0, 2, 10.0, 0.0, 10.0);
    }
    tick(&mut world, 4);
    assert_eq!(
        velocity(&world, row),
        Vec2::new(100.0, 0.0),
        "a backward push ahead of the row is removed instead of reversing chase"
    );
}

#[test]
fn zero_chase_separation_is_capped_at_half_speed() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(60.0, 10.0, 0.0, 16.0, 10, 32.0, 256.0),
    );
    let left = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 10.0);
    let right = spawn_member(&mut world, 5, 0, 1, 10.0, 0.0, 10.0);
    tick(&mut world, 4);
    let pushed = velocity(&world, left);
    assert!(
        (pushed.x + 30.0).abs() < 1e-3 && pushed.y == 0.0,
        "zero chase moves by the capped push: {pushed:?}"
    );
    assert!(pushed.length() <= 30.0 + 1e-3);
    assert_eq!(velocity(&world, right), Vec2::ZERO);
}

#[test]
fn heading_preference_picks_targets_from_previous_velocity() {
    let profile = |reach: f32| swarm_profile(60.0, 10.0, 1.0, reach, 10, 0.0, 512.0);

    let mut front_first = EngineWorld::new();
    let _profile = spawn_profile(&mut front_first, 9, profile(200.0));
    let unit = spawn_member(&mut front_first, 1, 0, 9, 0.0, 0.0, 10.0);
    let front = spawn_member(&mut front_first, 4, 1, 9, 100.0, 0.0, 10.0);
    let behind = spawn_member(&mut front_first, 5, 1, 9, -90.0, 0.0, 10.0);
    front_first.world_mut().get_mut::<Velocity>(unit).unwrap().0 = Vec2::new(1.0, 0.0);
    front_first.tick(STEP);
    assert_eq!(
        member(&front_first, front).hp,
        9.0,
        "the slightly closer behind target loses to the front target"
    );
    assert_eq!(member(&front_first, behind).hp, 10.0);

    let mut closer_behind = EngineWorld::new();
    let _profile = spawn_profile(&mut closer_behind, 9, profile(200.0));
    let unit = spawn_member(&mut closer_behind, 1, 0, 9, 0.0, 0.0, 10.0);
    let front = spawn_member(&mut closer_behind, 4, 1, 9, 100.0, 0.0, 10.0);
    let behind = spawn_member(&mut closer_behind, 5, 1, 9, -60.0, 0.0, 10.0);
    closer_behind
        .world_mut()
        .get_mut::<Velocity>(unit)
        .unwrap()
        .0 = Vec2::new(1.0, 0.0);
    closer_behind.tick(STEP);
    assert_eq!(member(&closer_behind, front).hp, 10.0);
    assert_eq!(
        member(&closer_behind, behind).hp,
        9.0,
        "a clearly closer behind target is still selected"
    );

    let mut zero_heading = EngineWorld::new();
    let _profile = spawn_profile(&mut zero_heading, 9, profile(200.0));
    let _unit = spawn_member(&mut zero_heading, 1, 0, 9, 0.0, 0.0, 10.0);
    let front = spawn_member(&mut zero_heading, 4, 1, 9, 100.0, 0.0, 10.0);
    let behind = spawn_member(&mut zero_heading, 5, 1, 9, -90.0, 0.0, 10.0);
    zero_heading.tick(STEP);
    assert_eq!(member(&zero_heading, front).hp, 10.0);
    assert_eq!(
        member(&zero_heading, behind).hp,
        9.0,
        "a zero heading picks the nearest target"
    );

    let mut tie = EngineWorld::new();
    let _profile = spawn_profile(&mut tie, 9, profile(200.0));
    let _unit = spawn_member(&mut tie, 1, 0, 9, 0.0, 0.0, 10.0);
    let first = spawn_member(&mut tie, 4, 1, 9, 100.0, 0.0, 10.0);
    let second = spawn_member(&mut tie, 5, 1, 9, 0.0, 100.0, 10.0);
    tie.tick(STEP);
    assert_eq!(
        member(&tie, first).hp,
        9.0,
        "equal scores prefer the smaller row index"
    );
    assert_eq!(member(&tie, second).hp, 10.0);
}

#[test]
fn same_tick_death_skips_chase_but_stays_in_direct_separation() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(60.0, 10.0, 5.0, 16.0, 5, 32.0, 256.0),
    );
    let first = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 10.0);
    let victim = spawn_member(&mut world, 5, 1, 1, 10.0, 0.0, 5.0);
    let second = spawn_member(&mut world, 10, 0, 1, 0.0, 1.0, 10.0);
    let far_enemy = spawn_member(&mut world, 11, 1, 1, 0.0, 200.0, 10.0);
    tick(&mut world, 4);
    assert_eq!(member(&world, victim).hp, 0.0);
    assert!(world.world().get_entity(far_enemy).is_ok());
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 5.0);
    assert_eq!(events[1].kind, SwarmEventKind::Death);
    assert_eq!(events[1].amount, 0.0);
    let first_velocity = velocity(&world, first);
    assert!(first_velocity.x < 0.0 && first_velocity.y < 0.0);
    assert!(first_velocity.length() <= 30.0 + 1e-3);
    let second_velocity = velocity(&world, second);
    assert!(
        second_velocity.x < -1.0 && second_velocity.y > 0.0,
        "the dead victim still contributes a separation push: {second_velocity:?}"
    );
    assert!(
        (second_velocity.length() - 60.0).abs() < 1e-3,
        "a chasing row keeps full speed: {second_velocity:?}"
    );
    assert_eq!(
        world.take_swarm_meters(),
        SwarmMeters {
            beats: 0,
            live: 3,
            unresolved: 0,
            candidate_tests: 9,
            dropped: 0,
        }
    );
}

#[test]
fn damage_types_and_victim_armor_scale_main_hits_tally_and_events() {
    const MODIFIERS: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.25, 0.75],
        [1.0, 1.25, 0.75, 1.0],
        [1.0, 1.0, 1.0, 1.25],
    ];
    for damage_type in 0..4u8 {
        for armor in 0..4u8 {
            let mut world = EngineWorld::new();
            let attacker_profile = spawn_profile(
                &mut world,
                1,
                SwarmProfile {
                    damage_type,
                    ..swarm_profile(0.0, 20.0, 4.0, 32.0, 2, 0.0, 256.0)
                },
            );
            world
                .track_swarm_profile(attacker_profile)
                .expect("the attacker profile tracks");
            let _victim_profile = spawn_profile(
                &mut world,
                2,
                SwarmProfile {
                    armor,
                    ..swarm_profile(0.0, 20.0, 0.0, 16.0, 10, 0.0, 256.0)
                },
            );
            let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 20.0);
            let victim = spawn_member(&mut world, 11, 1, 2, 10.0, 0.0, 20.0);
            tick(&mut world, 4);
            let expected = 4.0f32 * MODIFIERS[damage_type as usize][armor as usize];
            assert_eq!(
                member(&world, victim).hp.to_bits(),
                (20.0f32 - expected).to_bits(),
                "damage type {damage_type} against armor {armor}"
            );
            let tally = world
                .world()
                .get::<SwarmTally>(attacker_profile)
                .copied()
                .expect("the attacker tally");
            assert_eq!(
                tally.damage[0],
                f64::from(expected),
                "tally records the settled damage for type {damage_type} armor {armor}"
            );
            let (events, dropped) = world.take_swarm_events();
            assert_eq!(dropped, 0);
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].kind, SwarmEventKind::Damage);
            assert_eq!(events[0].amount.to_bits(), expected.to_bits());
            assert_eq!(events[0].team, 1);
            assert_eq!(events[0].profile, 2);
        }
    }

    let mut world = EngineWorld::new();
    let attacker_profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            damage: 8.0,
            damage_type: 1,
            ..swarm_profile(0.0, 20.0, 8.0, 32.0, 2, 0.0, 256.0)
        },
    );
    world
        .track_swarm_profile(attacker_profile)
        .expect("the attacker profile tracks");
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 20.0);
    let victim = spawn_member(&mut world, 11, 1, 999, 10.0, 0.0, 20.0);
    tick(&mut world, 4);
    assert_eq!(
        member(&world, victim).hp,
        12.0,
        "an unresolved victim counts as unarmored"
    );
    let (events, _) = world.take_swarm_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].amount, 8.0);
    assert_eq!(events[0].profile, 999);
}

#[test]
fn splash_damage_follows_falloff_kills_and_records_tally() {
    let mut world = EngineWorld::new();
    let attacker_profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            splash: 64.0,
            damage_type: 2,
            ..swarm_profile(0.0, 100.0, 10.0, 64.0, 2, 0.0, 512.0)
        },
    );
    let victim_profile = spawn_profile(
        &mut world,
        2,
        SwarmProfile {
            armor: 2,
            ..swarm_profile(0.0, 100.0, 0.0, 16.0, 10, 0.0, 256.0)
        },
    );
    let light_profile = spawn_profile(
        &mut world,
        3,
        SwarmProfile {
            armor: 1,
            ..swarm_profile(0.0, 100.0, 0.0, 16.0, 10, 0.0, 256.0)
        },
    );
    world
        .track_swarm_profile(attacker_profile)
        .expect("the attacker profile tracks");
    world
        .track_swarm_profile(victim_profile)
        .expect("the heavy profile tracks");
    world
        .track_swarm_profile(light_profile)
        .expect("the light profile tracks");
    let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 100.0);
    let main = spawn_member(&mut world, 11, 1, 2, 10.0, 0.0, 100.0);
    let near = spawn_member(&mut world, 17, 1, 2, 20.0, 0.0, 0.5);
    let mid = spawn_member(&mut world, 23, 1, 3, 30.0, 0.0, 100.0);
    let far = spawn_member(&mut world, 29, 1, 2, 73.0, 0.0, 100.0);
    let edge = spawn_member(&mut world, 35, 1, 2, 74.0, 0.0, 100.0);
    let ally = spawn_member(&mut world, 41, 0, 2, 20.0, 10.0, 100.0);
    let dead = spawn_member(&mut world, 47, 1, 2, 15.0, 0.0, 0.0);
    tick(&mut world, 4);

    let acid_heavy = 0.75f32;
    let acid_light = 1.25f32;
    let main_damage = 10.0f32 * acid_heavy;
    let near_dist = libm::sqrtf(10.0f32 * 10.0);
    let near_damage = 10.0f32 * (1.0 - 0.5 * near_dist / 64.0) * acid_heavy;
    let mid_dist = libm::sqrtf(20.0f32 * 20.0);
    let mid_damage = 10.0f32 * (1.0 - 0.5 * mid_dist / 64.0) * acid_light;
    let far_dist = libm::sqrtf(63.0f32 * 63.0);
    let far_damage = 10.0f32 * (1.0 - 0.5 * far_dist / 64.0) * acid_heavy;
    assert_eq!(
        member(&world, main).hp.to_bits(),
        (100.0f32 - main_damage).to_bits()
    );
    assert_eq!(
        member(&world, near).hp.to_bits(),
        (0.5f32 - near_damage).to_bits()
    );
    assert_eq!(
        member(&world, mid).hp.to_bits(),
        (100.0f32 - mid_damage).to_bits()
    );
    assert_eq!(
        member(&world, far).hp.to_bits(),
        (100.0f32 - far_damage).to_bits()
    );
    assert_eq!(
        member(&world, edge).hp,
        100.0,
        "a target on the splash edge is excluded"
    );
    assert_eq!(
        member(&world, ally).hp,
        100.0,
        "a same-team row is excluded from splash"
    );
    assert_eq!(member(&world, dead).hp, 0.0, "a dead row takes no splash");

    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    let kinds: Vec<SwarmEventKind> = events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            SwarmEventKind::Damage,
            SwarmEventKind::Damage,
            SwarmEventKind::Death,
            SwarmEventKind::Damage,
            SwarmEventKind::Damage,
        ]
    );
    let amounts: Vec<f32> = events.iter().map(|event| event.amount).collect();
    assert_eq!(amounts[0].to_bits(), main_damage.to_bits());
    assert_eq!(amounts[1].to_bits(), near_damage.to_bits());
    assert_eq!(amounts[2], 0.0);
    assert_eq!(amounts[3].to_bits(), mid_damage.to_bits());
    assert_eq!(amounts[4].to_bits(), far_damage.to_bits());
    let xs: Vec<f32> = events.iter().map(|event| event.x).collect();
    assert_eq!(
        xs,
        vec![10.0, 20.0, 20.0, 30.0, 73.0],
        "secondaries settle near to far"
    );
    let profiles: Vec<u64> = events.iter().map(|event| event.profile).collect();
    assert_eq!(profiles, vec![2, 2, 2, 3, 2]);
    assert!(events.iter().all(|event| event.team == 1));

    let tally = world
        .world()
        .get::<SwarmTally>(attacker_profile)
        .copied()
        .expect("the attacker tally");
    let expected_total = f64::from(main_damage)
        + f64::from(near_damage)
        + f64::from(mid_damage)
        + f64::from(far_damage);
    assert_eq!(tally.damage[0], expected_total);
    assert_eq!(tally.damage[1], 0.0);
    assert_eq!(tally.kills, [1, 0]);
    assert_eq!(tally.deaths, [0, 0]);
    let victim_tally = world
        .world()
        .get::<SwarmTally>(victim_profile)
        .copied()
        .expect("the victim tally");
    assert_eq!(
        victim_tally.deaths,
        [0, 1],
        "a lethal splash secondary dies on its team"
    );
    let light_tally = world
        .world()
        .get::<SwarmTally>(light_profile)
        .copied()
        .expect("the light tally");
    assert_eq!(light_tally.deaths, [0, 0]);
    assert_eq!(member(&world, attacker).cooldown, 1);
}

#[test]
fn splash_zero_leaves_other_enemies_untouched() {
    let mut world = EngineWorld::new();
    let attacker_profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 20.0, 4.0, 64.0, 2, 0.0, 256.0),
    );
    world
        .track_swarm_profile(attacker_profile)
        .expect("the attacker profile tracks");
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 20.0);
    let main = spawn_member(&mut world, 11, 1, 999, 10.0, 0.0, 20.0);
    let other = spawn_member(&mut world, 17, 1, 999, 20.0, 0.0, 20.0);
    tick(&mut world, 4);
    assert_eq!(member(&world, main).hp, 16.0);
    assert_eq!(
        member(&world, other).hp,
        20.0,
        "splash = 0 hits only the main target"
    );
    let (events, _) = world.take_swarm_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 4.0);
    let tally = world
        .world()
        .get::<SwarmTally>(attacker_profile)
        .copied()
        .expect("the attacker tally");
    assert_eq!(tally.damage[0], 4.0);
    assert_eq!(tally.kills, [0, 0]);
}

#[test]
fn splash_settles_at_most_thirty_two_secondaries() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            splash: 128.0,
            ..swarm_profile(0.0, 20.0, 1.0, 64.0, 2, 0.0, 512.0)
        },
    );
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 20.0);
    let main = spawn_member(&mut world, 11, 1, 999, 10.0, 0.0, 100.0);
    let mut secondaries = Vec::new();
    for i in 0..40u64 {
        let entity = spawn_member(&mut world, 12 + i, 1, 999, 15.0 + i as f32, 0.0, 100.0);
        secondaries.push(entity);
    }
    tick(&mut world, 4);
    assert_eq!(member(&world, main).hp, 99.0);
    for (index, &entity) in secondaries.iter().enumerate() {
        let hp = member(&world, entity).hp;
        if index < 32 {
            assert!(
                hp < 100.0 && hp > 99.0,
                "secondary {index} lies among the nearest 32: hp {hp}"
            );
        } else {
            assert_eq!(hp, 100.0, "secondary {index} is outside the 32 cap");
        }
    }
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 33, "the main hit plus 32 secondaries");
    assert!(events
        .iter()
        .all(|event| event.kind == SwarmEventKind::Damage));
    let meters = world.take_swarm_meters();
    assert_eq!(
        meters.candidate_tests, 41,
        "the splash queries add no candidate tests"
    );
}

#[test]
fn leak_line_zeros_velocity_queues_event_reaps_without_death_and_blocks_attack() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            leak_damage: 2.5,
            leak_x: 100.0,
            ..swarm_profile(60.0, 10.0, 5.0, 32.0, 2, 0.0, 256.0)
        },
    );
    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    let leaker = spawn_member(&mut world, 10, 1, 1, 90.0, 0.0, 10.0);
    let enemy = spawn_member(&mut world, 11, 0, 999, 110.0, 0.0, 100.0);
    tick(&mut world, 3);
    world.world_mut().get_mut::<Velocity>(leaker).unwrap().0 = Vec2::new(60.0, 0.0);
    world.tick(STEP);
    let expected_x = position(&world, leaker).x;
    assert!(expected_x > 90.0, "the row moved before its phase");
    assert_eq!(
        velocity(&world, leaker),
        Vec2::ZERO,
        "leaking stops the row"
    );
    assert_eq!(member(&world, leaker).hp, 0.0, "the leaked row hp is zero");
    assert_eq!(
        member(&world, enemy).hp,
        100.0,
        "a leaked row never attacks"
    );
    assert_eq!(member(&world, enemy).cooldown, 0);
    assert!(
        world.world().get_entity(leaker).is_ok(),
        "the leaked row stays live until phase five"
    );
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0],
        SwarmEvent {
            kind: SwarmEventKind::Leak,
            x: expected_x,
            y: 0.0,
            amount: 2.5,
            team: 1,
            profile: 1,
        }
    );
    let tally = world
        .world()
        .get::<SwarmTally>(profile)
        .copied()
        .expect("the profile tally");
    assert_eq!(tally.leaks, [0, 1]);
    assert_eq!(tally.kills, [0, 0]);
    assert_eq!(tally.deaths, [0, 0]);
    assert_eq!(tally.damage, [0.0, 0.0]);
    let meters = world.take_swarm_meters();
    assert_eq!(meters.candidate_tests, 0, "a leaking row runs no queries");

    world.tick(STEP);
    assert!(
        world.world().get_entity(leaker).is_err(),
        "the leaked row is reaped at the beat end"
    );
    assert!(world.world().get_entity(enemy).is_ok());
    assert!(
        world.take_swarm_events().0.is_empty(),
        "no death event on reap"
    );
    let tally = world
        .world()
        .get::<SwarmTally>(profile)
        .copied()
        .expect("the profile tally");
    assert_eq!(tally.leaks, [0, 1]);
    assert_eq!(tally.deaths, [0, 0], "a leak is not a death");
}

#[test]
fn leak_line_direction_and_enable_follow_team_and_damage() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            leak_damage: 1.5,
            leak_x: 10.0,
            ..swarm_profile(0.0, 10.0, 0.0, 16.0, 10, 0.0, 256.0)
        },
    );
    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    let team1_on = spawn_member(&mut world, 10, 1, 1, 10.0, 1000.0, 10.0);
    let team1_off = spawn_member(&mut world, 16, 1, 1, 10.1, 1000.0, 10.0);
    let team0_on = spawn_member(&mut world, 22, 0, 1, 10.0, 2000.0, 10.0);
    let team0_off = spawn_member(&mut world, 28, 0, 1, 9.9, 2000.0, 10.0);
    tick(&mut world, 4);
    assert_eq!(
        member(&world, team1_on).hp,
        0.0,
        "team 1 leaks at x <= leak_x"
    );
    assert_eq!(
        member(&world, team0_on).hp,
        0.0,
        "team 0 leaks at x >= leak_x"
    );
    assert_eq!(member(&world, team1_off).hp, 10.0);
    assert_eq!(member(&world, team0_off).hp, 10.0);
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 2, "only the two crossed rows leak");
    assert_eq!(events[0].kind, SwarmEventKind::Leak);
    assert_eq!(events[0].team, 1);
    assert_eq!(events[0].amount, 1.5);
    assert_eq!(events[0].profile, 1);
    assert_eq!(events[1].kind, SwarmEventKind::Leak);
    assert_eq!(events[1].team, 0);
    assert_eq!(events[1].amount, 1.5);
    let tally = world
        .world()
        .get::<SwarmTally>(profile)
        .copied()
        .expect("the profile tally");
    assert_eq!(tally.leaks, [1, 1]);

    let mut disabled = EngineWorld::new();
    let _profile = spawn_profile(
        &mut disabled,
        1,
        swarm_profile(0.0, 10.0, 0.0, 16.0, 10, 0.0, 256.0),
    );
    let team1 = spawn_member(&mut disabled, 10, 1, 1, -1000.0, 0.0, 10.0);
    let team0 = spawn_member(&mut disabled, 16, 0, 1, 1000.0, 0.0, 10.0);
    tick(&mut disabled, 4);
    assert_eq!(member(&disabled, team1).hp, 10.0);
    assert_eq!(member(&disabled, team0).hp, 10.0);
    assert_eq!(disabled.take_swarm_events(), (Vec::<SwarmEvent>::new(), 0));
}

#[test]
fn a_row_killed_earlier_in_the_phase_does_not_leak() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            leak_damage: 1.0,
            leak_x: 50.0,
            ..swarm_profile(0.0, 10.0, 5.0, 32.0, 5, 0.0, 256.0)
        },
    );
    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    let killer = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 10.0);
    let victim = spawn_member(&mut world, 10, 1, 1, 10.0, 0.0, 3.0);
    tick(&mut world, 4);
    assert_eq!(member(&world, killer).hp, 10.0);
    assert_eq!(member(&world, victim).hp, -2.0);
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    let kinds: Vec<SwarmEventKind> = events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![SwarmEventKind::Damage, SwarmEventKind::Death],
        "a row killed earlier in the phase does not leak"
    );
    let tally = world
        .world()
        .get::<SwarmTally>(profile)
        .copied()
        .expect("the profile tally");
    assert_eq!(tally.leaks, [0, 0]);
    assert_eq!(tally.kills, [1, 0]);
    assert_eq!(tally.deaths, [0, 1]);
    assert_eq!(tally.damage[0], 5.0);
}

#[test]
fn effective_reach_holds_and_attacks_at_pair_separation_on_all_three_paths() {
    for (label, fillers, filler_x) in [
        ("direct", 0u32, 0.0f32),
        ("flat", 255, 0.0),
        ("hash", 255, 10_000_000.0),
    ] {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(60.0, 100.0, 1.0, 8.0, 10, 40.0, 512.0),
        );
        let attacker = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 100.0);
        let target = spawn_member(&mut world, 5, 1, 1, 30.0, 0.0, 100.0);
        for i in 0..fillers {
            let col = i % 16;
            let row = i / 16;
            let x = filler_x + col as f32 * 2.0;
            let y = if filler_x == 0.0 {
                1000.0 + row as f32 * 2.0
            } else {
                row as f32 * 2.0
            };
            spawn_member(&mut world, 100 + u64::from(i), 0, 999, x, y, 100.0);
        }
        tick(&mut world, 4);
        let speed = velocity(&world, attacker);
        assert!(
            speed.x < 0.0 && speed.y == 0.0,
            "{label}: the holder is pushed away without chasing: {speed:?}"
        );
        assert_eq!(
            member(&world, target).hp,
            99.0,
            "{label}: pair separation counts as reach so the hit lands"
        );
    }

    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(60.0, 100.0, 1.0, 32.0, 10, 16.0, 512.0),
    );
    let attacker = spawn_member(&mut world, 4, 0, 1, 0.0, 0.0, 100.0);
    let target = spawn_member(&mut world, 5, 1, 1, 20.0, 0.0, 100.0);
    tick(&mut world, 4);
    assert_eq!(
        velocity(&world, attacker),
        Vec2::ZERO,
        "reach >= separation keeps the old hold inside reach"
    );
    assert_eq!(member(&world, target).hp, 99.0);
}

fn build_combat_layout_world(varied: bool) -> Built {
    let mut world = EngineWorld::new();
    let profile_a = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            splash: 40.0,
            damage_type: 1,
            ..swarm_profile(60.0, 5.0, 2.0, 16.0, 2, 20.0, 256.0)
        },
    );
    let profile_b = spawn_profile(
        &mut world,
        2,
        SwarmProfile {
            armor: 2,
            leak_damage: 1.0,
            leak_x: 35.0,
            ..swarm_profile(60.0, 5.0, 2.0, 16.0, 2, 12.0, 256.0)
        },
    );
    world
        .track_swarm_profile(profile_a)
        .expect("profile A tracks");
    world
        .track_swarm_profile(profile_b)
        .expect("profile B tracks");
    let specs: [(u64, u8, u64, f32, f32, f32); 7] = [
        (10, 0, 1, 0.0, 0.0, 5.0),
        (11, 0, 1, 4.0, 0.0, 5.0),
        (12, 1, 2, 34.0, 0.0, 5.0),
        (13, 1, 2, 36.0, 0.0, 5.0),
        (14, 0, 1, 8.0, 2.0, 5.0),
        (15, 1, 2, 44.0, 2.0, 5.0),
        (16, 1, 2, 50.0, -2.0, 5.0),
    ];
    let order: [usize; 7] = if varied {
        [6, 2, 0, 5, 1, 4, 3]
    } else {
        [0, 1, 2, 3, 4, 5, 6]
    };
    let mut serials = HashMap::new();
    for index in order {
        let (serial, team, profile_serial, x, y, hp) = specs[index];
        let entity = spawn_member(&mut world, serial, team, profile_serial, x, y, hp);
        if varied {
            match serial {
                10 => {
                    world.world_mut().entity_mut(entity).insert(LayoutTagA);
                }
                12 => {
                    world.world_mut().entity_mut(entity).insert(LayoutTagB);
                }
                14 => {
                    world
                        .world_mut()
                        .entity_mut(entity)
                        .insert((LayoutTagA, LayoutTagB));
                }
                _ => {}
            }
        }
        serials.insert(entity, serial);
    }
    world.world_mut().insert_resource(RemovalLog::default());
    world.world_mut().add_observer(log_removal);
    Built { world, serials }
}

#[test]
fn combat_outcomes_are_reproducible_and_ignore_layout_and_spawn_order() {
    let mut first = build_combat_layout_world(false);
    let mut second = build_combat_layout_world(false);
    let mut varied = build_combat_layout_world(true);
    tick(&mut first.world, 120);
    tick(&mut second.world, 120);
    tick(&mut varied.world, 120);
    assert_eq!(
        state_hash(first.world.world()).expect("the first world hashes"),
        state_hash(second.world.world()).expect("the second world hashes"),
        "the same seed and parameters hash identically"
    );
    let expected = observe(&mut first);
    let repeated = observe(&mut second);
    let actual = observe(&mut varied);
    assert!(!expected.events.is_empty(), "the combat layout fought");
    assert_eq!(expected, repeated, "the combat layout replays identically");
    assert_eq!(
        expected, actual,
        "layout and spawn order do not change the combat result"
    );
}

const fn status_slot(state: u8, expires: u32) -> SwarmStatusSlot {
    SwarmStatusSlot { state, expires }
}

fn define_status(world: &mut EngineWorld, slot: u8, values: SwarmStatusValues) {
    world
        .define_swarm_status(slot, values)
        .expect("the status defines");
}

fn attach_status(world: &mut EngineWorld, entity: Entity, slots: &[SwarmStatusSlot]) {
    let mut status = SwarmStatus::EMPTY;
    for (index, &slot) in slots.iter().take(SwarmStatus::MAX_SLOTS).enumerate() {
        status.slots[index] = slot;
    }
    world.world_mut().entity_mut(entity).insert(status);
}

#[test]
fn effective_status_attributes_clamp_and_fall_back() {
    let chase_speed = |multiplier: f32| -> Vec2 {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(100.0, 10.0, 1.0, 16.0, 10, 0.0, 512.0),
        );
        let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
        let _enemy = spawn_member(&mut world, 11, 1, 999, 100.0, 0.0, 10.0);
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                speed: multiplier,
                ..SwarmStatusValues::default()
            },
        );
        attach_status(&mut world, attacker, &[status_slot(1, 1_000)]);
        tick(&mut world, 4);
        velocity(&world, attacker)
    };
    assert_eq!(chase_speed(2.0), Vec2::new(200.0, 0.0));
    assert_eq!(
        chase_speed(1e30),
        Vec2::new(2000.0, 0.0),
        "speed clamps to the profile ceiling"
    );
    assert_eq!(
        chase_speed(1e38),
        Vec2::new(100.0, 0.0),
        "a non-finite speed product falls back to the profile"
    );

    let hit_damage = |multiplier: f32| -> f32 {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(0.0, 10.0, 10.0, 32.0, 2, 0.0, 256.0),
        );
        let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
        let _victim = spawn_member(&mut world, 11, 1, 999, 5.0, 0.0, 100.0);
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                damage: multiplier,
                ..SwarmStatusValues::default()
            },
        );
        attach_status(&mut world, attacker, &[status_slot(1, 1_000)]);
        tick(&mut world, 4);
        let (events, _) = world.take_swarm_events();
        assert_eq!(events[0].kind, SwarmEventKind::Damage);
        events[0].amount
    };
    assert_eq!(hit_damage(3.0), 30.0);
    assert_eq!(
        hit_damage(1e30),
        10_000_000.0,
        "damage clamps to the profile ceiling"
    );
    assert_eq!(
        hit_damage(1e38),
        10.0,
        "a non-finite damage product falls back to the profile"
    );

    let reach_outcome = |multiplier: f32| -> (Vec2, f32) {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(100.0, 10.0, 10.0, 16.0, 2, 0.0, 512.0),
        );
        let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
        let victim = spawn_member(&mut world, 11, 1, 999, 20.0, 0.0, 100.0);
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                reach: multiplier,
                ..SwarmStatusValues::default()
            },
        );
        attach_status(&mut world, attacker, &[status_slot(1, 1_000)]);
        tick(&mut world, 4);
        (velocity(&world, attacker), member(&world, victim).hp)
    };
    assert_eq!(
        reach_outcome(2.0),
        (Vec2::ZERO, 90.0),
        "doubled reach stops and attacks at distance 20"
    );
    assert_eq!(
        reach_outcome(1e38),
        (Vec2::new(100.0, 0.0), 100.0),
        "a non-finite reach product falls back to the profile"
    );

    let cooldown_after = |rate: f32| -> u16 {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            swarm_profile(0.0, 10.0, 4.0, 32.0, 10, 0.0, 256.0),
        );
        let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
        let _victim = spawn_member(&mut world, 11, 1, 999, 5.0, 0.0, 20.0);
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                attack_rate: rate,
                ..SwarmStatusValues::default()
            },
        );
        attach_status(&mut world, attacker, &[status_slot(1, 1_000)]);
        tick(&mut world, 4);
        member(&world, attacker).cooldown
    };
    assert_eq!(cooldown_after(2.0), 4, "attack interval halves to 5 ticks");
    assert_eq!(
        cooldown_after(1e30),
        0,
        "attack interval clamps to one tick"
    );
    assert_eq!(
        cooldown_after(0.0001),
        65_534,
        "attack interval clamps to the profile ceiling"
    );
    assert_eq!(
        cooldown_after(1e-38),
        9,
        "a non-finite attack interval falls back to the profile"
    );
}

#[test]
fn victim_effective_armor_uses_the_latest_override_and_expired_slots() {
    let hit_victim = |slots: &[SwarmStatusSlot]| -> f32 {
        let mut world = EngineWorld::new();
        let _profile = spawn_profile(
            &mut world,
            1,
            SwarmProfile {
                damage_type: 1,
                ..swarm_profile(0.0, 10.0, 10.0, 32.0, 2, 0.0, 256.0)
            },
        );
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                armor: 2,
                ..SwarmStatusValues::default()
            },
        );
        define_status(
            &mut world,
            2,
            SwarmStatusValues {
                armor: 3,
                ..SwarmStatusValues::default()
            },
        );
        define_status(
            &mut world,
            3,
            SwarmStatusValues {
                armor: -1,
                ..SwarmStatusValues::default()
            },
        );
        let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
        let victim = spawn_member(&mut world, 11, 1, 999, 5.0, 0.0, 20.0);
        attach_status(&mut world, victim, slots);
        tick(&mut world, 4);
        member(&world, victim).hp
    };

    assert_eq!(
        hit_victim(&[status_slot(1, 100), status_slot(2, 100)]),
        12.5,
        "the latest slot (armor 3) applies to a piercing hit"
    );
    assert_eq!(
        hit_victim(&[status_slot(2, 100), status_slot(1, 100)]),
        7.5,
        "reordering the slots changes which armor is latest"
    );
    assert_eq!(
        hit_victim(&[status_slot(1, 100), status_slot(3, 100)]),
        7.5,
        "a neutral armor override leaves the earlier override in force"
    );

    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        SwarmProfile {
            damage_type: 1,
            ..swarm_profile(0.0, 10.0, 10.0, 32.0, 2, 0.0, 256.0)
        },
    );
    define_status(
        &mut world,
        1,
        SwarmStatusValues {
            armor: 2,
            ..SwarmStatusValues::default()
        },
    );
    let _attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let victim = spawn_member(&mut world, 11, 1, 999, 5.0, 0.0, 20.0);
    attach_status(&mut world, victim, &[status_slot(1, 4)]);
    tick(&mut world, 4);
    assert_eq!(
        member(&world, victim).hp,
        7.5,
        "an expired slot still counts before the victim's own phase"
    );
    assert!(world.world().get::<SwarmStatus>(victim).is_some());
    tick(&mut world, 1);
    assert!(
        world.world().get::<SwarmStatus>(victim).is_none(),
        "the slot expires in the victim's own phase"
    );
}

#[test]
fn status_expires_in_its_own_phase_within_one_phase() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 0.0, 16.0, 10, 0.0, 256.0),
    );
    let resolved = spawn_member(&mut world, 11, 0, 1, 0.0, 0.0, 10.0);
    let unresolved = spawn_member(&mut world, 17, 0, 999, 10.0, 0.0, 10.0);
    attach_status(&mut world, resolved, &[status_slot(1, 8)]);
    attach_status(&mut world, unresolved, &[status_slot(1, 8)]);
    tick(&mut world, 10);
    assert!(
        world.world().get::<SwarmStatus>(resolved).is_some(),
        "the phase-5 row has not run since expires"
    );
    assert!(
        world.world().get::<SwarmStatus>(unresolved).is_some(),
        "the unresolved profile still holds its status until its phase"
    );
    tick(&mut world, 1);
    assert!(
        world.world().get::<SwarmStatus>(resolved).is_none(),
        "expiry runs at tick 11, the row's own phase"
    );
    assert!(
        world.world().get::<SwarmStatus>(unresolved).is_none(),
        "expiry runs even when the profile is unresolved"
    );
}

#[test]
fn undeclared_status_slot_is_ignored_and_logged_once() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(
        &mut world,
        1,
        swarm_profile(0.0, 10.0, 10.0, 32.0, 2, 0.0, 512.0),
    );
    let attacker = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let other = spawn_member(&mut world, 16, 0, 1, -1_000.0, 0.0, 10.0);
    let victim = spawn_member(&mut world, 11, 1, 999, 5.0, 0.0, 100.0);
    attach_status(&mut world, attacker, &[status_slot(9, 1_000)]);
    attach_status(&mut world, other, &[status_slot(9, 1_000)]);
    tick(&mut world, 4);
    assert_eq!(
        member(&world, victim).hp,
        90.0,
        "an undeclared slot does not change any attribute"
    );
    let log = world.drain_script_log();
    assert_eq!(log.len(), 1, "{log:?}");
    assert!(
        log[0].contains('9') && log[0].contains("not declared"),
        "{log:?}"
    );
    tick(&mut world, 12);
    assert!(
        world.drain_script_log().is_empty(),
        "the undeclared slot is reported once per slot number"
    );
    assert!(world.world().get::<SwarmStatus>(attacker).is_some());
}

#[test]
fn status_behavior_is_reproducible_and_layout_independent() {
    fn build(varied: bool) -> EngineWorld {
        let mut world = EngineWorld::new();
        let _p0 = spawn_profile(
            &mut world,
            1,
            swarm_profile(80.0, 20.0, 2.0, 24.0, 2, 8.0, 256.0),
        );
        let _p1 = spawn_profile(
            &mut world,
            2,
            swarm_profile(80.0, 20.0, 2.0, 24.0, 2, 8.0, 256.0),
        );
        define_status(
            &mut world,
            1,
            SwarmStatusValues {
                speed: 2.0,
                damage: 1.5,
                attack_rate: 2.0,
                reach: 1.5,
                armor: 1,
            },
        );
        define_status(
            &mut world,
            2,
            SwarmStatusValues {
                speed: 1.5,
                damage: 2.0,
                attack_rate: 1.0,
                reach: 1.0,
                armor: 2,
            },
        );
        #[derive(Clone, Copy)]
        struct StatusSpec {
            serial: u64,
            team: u8,
            profile: u64,
            x: f32,
            y: f32,
            hp: f32,
            slots: [SwarmStatusSlot; 2],
            slot_count: usize,
        }
        let empty = SwarmStatusSlot::EMPTY;
        let specs = [
            StatusSpec {
                serial: 10,
                team: 0,
                profile: 1,
                x: 0.0,
                y: 0.0,
                hp: 20.0,
                slots: [status_slot(1, 200), status_slot(2, 150)],
                slot_count: 2,
            },
            StatusSpec {
                serial: 11,
                team: 1,
                profile: 2,
                x: 34.0,
                y: 0.0,
                hp: 20.0,
                slots: [status_slot(1, 200), empty],
                slot_count: 1,
            },
            StatusSpec {
                serial: 12,
                team: 0,
                profile: 1,
                x: 5.0,
                y: 0.0,
                hp: 20.0,
                slots: [status_slot(2, 150), empty],
                slot_count: 1,
            },
            StatusSpec {
                serial: 13,
                team: 1,
                profile: 2,
                x: 39.0,
                y: 0.0,
                hp: 20.0,
                slots: [status_slot(2, 12), empty],
                slot_count: 1,
            },
        ];
        let order = if varied { [3, 1, 0, 2] } else { [0, 1, 2, 3] };
        for index in order {
            let spec = specs[index];
            let entity = spawn_member(
                &mut world,
                spec.serial,
                spec.team,
                spec.profile,
                spec.x,
                spec.y,
                spec.hp,
            );
            attach_status(&mut world, entity, &spec.slots[..spec.slot_count]);
            if varied {
                match spec.serial {
                    10 => {
                        world
                            .world_mut()
                            .entity_mut(entity)
                            .insert(SpriteRect::square(8.0));
                    }
                    11 => {
                        world
                            .world_mut()
                            .entity_mut(entity)
                            .insert(SpriteAnchor(Vec2::new(0.25, 0.75)));
                    }
                    12 => {
                        world
                            .world_mut()
                            .entity_mut(entity)
                            .insert((SpriteRect::square(8.0), SpriteAnchor(Vec2::new(0.25, 0.75))));
                    }
                    _ => {}
                }
            }
        }
        world
    }
    let mut first = build(false);
    let mut second = build(false);
    let mut varied = build(true);
    tick(&mut first, 45);
    tick(&mut second, 45);
    tick(&mut varied, 45);
    let first_hash = state_hash(first.world()).expect("the first world hashes");
    assert_eq!(
        state_hash(second.world()).expect("the second world hashes"),
        first_hash,
        "the same seed and statuses hash the same twice"
    );
    assert_eq!(
        state_hash(varied.world()).expect("the varied world hashes"),
        first_hash,
        "archetype layout does not change the status hash"
    );
    let first_events = first.take_swarm_events();
    assert!(!first_events.0.is_empty(), "the armies fought");
    assert_eq!(second.take_swarm_events(), first_events);
    assert_eq!(varied.take_swarm_events(), first_events);
}
