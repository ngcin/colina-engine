//! Swarm batch entry points: strict JSON filters, hit/heal/query/densest,
//! the script event ring, profile and lineage reads, and their script wrappers.

use bevy_ecs::prelude::*;
use glam::Vec2;

use colina_engine::components::{
    SwarmMember, SwarmProfile, SwarmTally, SwarmVariant, Team, Velocity,
};
use colina_engine::identity::OrderSerialAllocator;
use colina_engine::state_hash::state_hash;
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{
    EngineWorld, OrderSerial, ScriptApi, SwarmDensest, SwarmEventKind, SwarmFilter, SwarmHeal,
    SwarmHit, SwarmProfileValues, SwarmQuery, SwarmStatusValues,
};

const STEP: f32 = 1.0 / 60.0;

fn remember_serial(world: &mut EngineWorld, serial: u64) {
    let mut allocator = world.world_mut().resource_mut::<OrderSerialAllocator>();
    if allocator.next_value() <= serial {
        *allocator = OrderSerialAllocator::with_next(serial + 1);
    }
}

fn test_profile(health: f32, armor: u8) -> SwarmProfile {
    SwarmProfile {
        health,
        armor,
        ..SwarmProfile::DEFAULT
    }
}

fn spawn_profile(world: &mut EngineWorld, serial: u64, profile: SwarmProfile) -> Entity {
    remember_serial(world, serial);
    world.world_mut().spawn((OrderSerial(serial), profile)).id()
}

fn spawn_serial_entity(world: &mut EngineWorld, serial: u64) -> Entity {
    remember_serial(world, serial);
    world.world_mut().spawn(OrderSerial(serial)).id()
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

fn member_hp(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<SwarmMember>(entity)
        .expect("the member is live")
        .hp
}

fn script_id(entity: Entity) -> i64 {
    entity.to_bits() as i64
}

#[test]
fn swarm_filter_and_status_values_parse_strict_json_fail_soft() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(&mut world, 7, test_profile(10.0, 0));
    let non_profile = spawn_serial_entity(&mut world, 8);
    let dead_profile = spawn_profile(&mut world, 9, test_profile(10.0, 0));
    let dead_id = script_id(dead_profile);
    world.world_mut().entity_mut(dead_profile).despawn();

    let valid = format!(
        r#"{{"team":0,"profile":{},"lineage":false,"circles":[[1,2,3.5],[4,5,6]],"cap":2}}"#,
        script_id(profile)
    );
    let filter = SwarmFilter::from_json(world.world(), &valid).expect("the filter parses");
    assert_eq!(
        filter,
        SwarmFilter {
            team: 0,
            profile: Some(7),
            lineage: false,
            circles: vec![(1.0, 2.0, 3.5), (4.0, 5.0, 6.0)],
            cap: Some(2),
        }
    );
    let minimal = SwarmFilter::from_json(world.world(), r#"{"team":1}"#).expect("team alone");
    assert_eq!(
        minimal,
        SwarmFilter {
            team: 1,
            lineage: true,
            ..SwarmFilter::default()
        }
    );

    let mut many = String::from(r#"{"team":0,"circles":["#);
    for index in 0..17 {
        if index > 0 {
            many.push(',');
        }
        many.push_str("[0,0,1]");
    }
    many.push_str("]}");
    let bad_filters = vec![
        "not json".to_owned(),
        "[]".to_owned(),
        "{}".to_owned(),
        r#"{"team":2}"#.to_owned(),
        r#"{"team":-1}"#.to_owned(),
        r#"{"team":"0"}"#.to_owned(),
        r#"{"team":0,"extra":1}"#.to_owned(),
        r#"{"team":0,"lineage":"true"}"#.to_owned(),
        r#"{"team":0,"profile":"1"}"#.to_owned(),
        r#"{"team":0,"profile":1.5}"#.to_owned(),
        format!(
            r#"{{"team":0,"profile":{}}}"#,
            script_id(profile) + 1_000_000
        ),
        format!(r#"{{"team":0,"profile":{}}}"#, script_id(non_profile)),
        format!(r#"{{"team":0,"profile":{dead_id}}}"#),
        r#"{"team":0,"circles":[[0,0]]}"#.to_owned(),
        r#"{"team":0,"circles":[[0,0,0]]}"#.to_owned(),
        r#"{"team":0,"circles":[[0,0,1e39]]}"#.to_owned(),
        r#"{"team":0,"circles":[[0,0,2000000]]}"#.to_owned(),
        r#"{"team":0,"cap":0}"#.to_owned(),
        r#"{"team":0,"cap":-1}"#.to_owned(),
        r#"{"team":0,"cap":1.5}"#.to_owned(),
        many,
    ];
    for bad in bad_filters {
        assert!(
            SwarmFilter::from_json(world.world(), &bad).is_err(),
            "filter must be refused: {bad}"
        );
    }

    assert_eq!(
        SwarmStatusValues::from_json("{}").expect("defaults parse"),
        SwarmStatusValues::default()
    );
    let values = SwarmStatusValues::from_json(
        r#"{"speed":2.5,"damage":1.5,"attackRate":2,"reach":1.25,"armor":3}"#,
    )
    .expect("explicit values parse");
    assert_eq!(
        values,
        SwarmStatusValues {
            speed: 2.5,
            damage: 1.5,
            attack_rate: 2.0,
            reach: 1.25,
            armor: 3,
        }
    );
    for bad in [
        "not json",
        "[]",
        r#"{"unknown":1}"#,
        r#"{"speed":"1"}"#,
        r#"{"speed":0}"#,
        r#"{"damage":-1}"#,
        r#"{"attackRate":1e39}"#,
        r#"{"reach":null}"#,
        r#"{"armor":4}"#,
        r#"{"armor":-2}"#,
        r#"{"armor":1.5}"#,
        r#"{"armor":"1"}"#,
    ] {
        assert!(
            SwarmStatusValues::from_json(bad).is_err(),
            "status values must be refused: {bad}"
        );
    }
}

#[test]
fn swarm_hit_uses_effective_armor_records_events_and_tallies_and_reaps() {
    let mut world = EngineWorld::new();
    let caster = spawn_profile(&mut world, 1, test_profile(10.0, 0));
    world.track_swarm_profile(caster).expect("caster tracks");
    let victim_profile = spawn_profile(&mut world, 2, test_profile(10.0, 0));
    world
        .track_swarm_profile(victim_profile)
        .expect("victim profile tracks");
    let victim = spawn_member(&mut world, 10, 1, 2, 5.0, 6.0, 10.0);
    world
        .define_swarm_status(
            1,
            SwarmStatusValues {
                armor: 2,
                ..SwarmStatusValues::default()
            },
        )
        .expect("slot 1 defines");
    let filter = SwarmFilter {
        team: 1,
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&filter, 1, 100), Ok(1));

    let hit = SwarmHit {
        damage: 4.0,
        pct: 0.1,
        damage_type: 1,
        by: Some(1),
        by_team: Some(0),
    };
    assert_eq!(world.swarm_hit(&filter, &hit), Ok(1));
    assert_eq!(
        member_hp(&world, victim),
        3.75,
        "pierce against armor 2 scales 5 by 1.25"
    );
    let (events, dropped) = world.take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 6.25);
    assert_eq!((events[0].x, events[0].y), (5.0, 6.0));
    assert_eq!(events[0].team, 1);
    assert_eq!(events[0].profile, 2);
    let caster_tally = *world.world().get::<SwarmTally>(caster).expect("tracked");
    assert_eq!(caster_tally.damage[0], 6.25);
    assert_eq!(caster_tally.kills[0], 0);
    let victim_tally = *world
        .world()
        .get::<SwarmTally>(victim_profile)
        .expect("tracked");
    assert_eq!(victim_tally.deaths[1], 0);

    assert_eq!(world.swarm_hit(&filter, &hit), Ok(1));
    let (events, _) = world.take_swarm_events();
    assert_eq!(events.len(), 2, "a lethal hit queues damage then death");
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[1].kind, SwarmEventKind::Death);
    assert_eq!(events[1].amount, 0.0);
    let caster_tally = *world.world().get::<SwarmTally>(caster).expect("tracked");
    assert_eq!(caster_tally.damage[0], 12.5);
    assert_eq!(caster_tally.kills[0], 1);
    let victim_tally = *world
        .world()
        .get::<SwarmTally>(victim_profile)
        .expect("tracked");
    assert_eq!(victim_tally.deaths[1], 1);
    assert!(
        world.world().get_entity(victim).is_ok(),
        "the batch hit leaves the corpse for the beat-end reap"
    );
    for _ in 0..5 {
        world.tick(STEP);
    }
    assert!(
        world.world().get_entity(victim).is_err(),
        "the phase-five reap removes the lethal victim"
    );

    let victim2_profile = spawn_profile(&mut world, 3, test_profile(5.0, 0));
    world
        .track_swarm_profile(victim2_profile)
        .expect("second victim profile tracks");
    let _victim2 = spawn_member(&mut world, 20, 1, 3, 0.0, 0.0, 5.0);
    let no_caster = SwarmHit {
        damage: 5.0,
        pct: 0.0,
        damage_type: 0,
        by: None,
        by_team: None,
    };
    assert_eq!(world.swarm_hit(&filter, &no_caster), Ok(1));
    let victim2_tally = *world
        .world()
        .get::<SwarmTally>(victim2_profile)
        .expect("tracked");
    assert_eq!(
        victim2_tally.deaths[1], 1,
        "a hit without a caster still records the victim death"
    );
    let caster_tally = *world.world().get::<SwarmTally>(caster).expect("tracked");
    assert_eq!(
        (caster_tally.damage[0], caster_tally.kills[0]),
        (12.5, 1),
        "a hit without a caster credits no attacker tally"
    );
}

#[test]
fn swarm_hit_and_heal_reject_bad_arguments_without_changing_the_world() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(&mut world, 1, test_profile(10.0, 0));
    let _serial_only = spawn_serial_entity(&mut world, 3);
    let _member = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10.0);
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    let good_hit = SwarmHit {
        damage: 1.0,
        pct: 0.0,
        damage_type: 0,
        by: None,
        by_team: None,
    };
    let before_hash = state_hash(world.world()).expect("the world hashes");
    let before_page = world.swarm_event_page(None);

    let bad_filters = [
        SwarmFilter {
            team: 2,
            ..SwarmFilter::default()
        },
        SwarmFilter {
            cap: Some(0),
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: vec![(0.0, 0.0, 0.0)],
            ..SwarmFilter::default()
        },
    ];
    for bad in &bad_filters {
        assert!(world.swarm_hit(bad, &good_hit).is_err());
        assert!(world
            .swarm_heal(
                bad,
                &SwarmHeal {
                    damage: 1.0,
                    pct: 0.0,
                },
            )
            .is_err());
        assert!(world.swarm_query(bad).is_err());
    }
    let bad_hits = [
        SwarmHit {
            damage: f32::NAN,
            ..good_hit
        },
        SwarmHit {
            damage: f32::INFINITY,
            ..good_hit
        },
        SwarmHit {
            pct: f32::NAN,
            ..good_hit
        },
        SwarmHit {
            damage: -1.0,
            ..good_hit
        },
        SwarmHit {
            pct: -0.1,
            ..good_hit
        },
        SwarmHit {
            damage: 0.0,
            pct: 0.0,
            ..good_hit
        },
        SwarmHit {
            damage_type: 4,
            ..good_hit
        },
        SwarmHit {
            by: Some(1),
            by_team: None,
            ..good_hit
        },
        SwarmHit {
            by: Some(1),
            by_team: Some(2),
            ..good_hit
        },
        SwarmHit {
            by: None,
            by_team: Some(0),
            ..good_hit
        },
        SwarmHit {
            by: Some(999),
            by_team: Some(0),
            ..good_hit
        },
        SwarmHit {
            by: Some(3),
            by_team: Some(0),
            ..good_hit
        },
    ];
    for bad in &bad_hits {
        assert!(
            world.swarm_hit(&filter, bad).is_err(),
            "hit must be refused: {bad:?}"
        );
    }
    for bad in [
        SwarmHeal {
            damage: f32::NAN,
            pct: 0.0,
        },
        SwarmHeal {
            damage: f32::INFINITY,
            pct: 0.0,
        },
        SwarmHeal {
            damage: 0.0,
            pct: f32::NAN,
        },
        SwarmHeal {
            damage: -1.0,
            pct: 0.0,
        },
        SwarmHeal {
            damage: 0.0,
            pct: -1.0,
        },
        SwarmHeal {
            damage: 0.0,
            pct: 0.0,
        },
    ] {
        assert!(
            world.swarm_heal(&filter, &bad).is_err(),
            "heal must be refused: {bad:?}"
        );
    }
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        before_hash,
        "refused calls leave the world untouched"
    );
    assert_eq!(world.swarm_event_page(None), before_page);
}

#[test]
fn swarm_heal_caps_at_profile_health_and_leaves_dead_members() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(&mut world, 1, test_profile(10.0, 0));
    world.track_swarm_profile(profile).expect("profile tracks");
    let hurt = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 2.0);
    let full = spawn_member(&mut world, 11, 0, 1, 0.0, 0.0, 10.0);
    let dead = spawn_member(&mut world, 12, 0, 1, 0.0, 0.0, 0.0);
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    assert_eq!(
        world.swarm_heal(
            &filter,
            &SwarmHeal {
                damage: 5.0,
                pct: 1.0,
            },
        ),
        Ok(2),
        "only live members are treated"
    );
    assert_eq!(
        member_hp(&world, hurt),
        10.0,
        "the heal is capped at health"
    );
    assert_eq!(member_hp(&world, full), 10.0, "a full member stays capped");
    assert_eq!(member_hp(&world, dead), 0.0, "a dead member does not move");
    assert!(world.swarm_event_page(None).events.is_empty());
    let tally = *world.world().get::<SwarmTally>(profile).expect("tracked");
    assert_eq!(tally, SwarmTally::default(), "heal records no tally");

    let hurt2 = spawn_member(&mut world, 13, 0, 1, 0.0, 0.0, 1.0);
    assert_eq!(
        world.swarm_heal(
            &filter,
            &SwarmHeal {
                damage: 0.0,
                pct: 10.0,
            },
        ),
        Ok(3)
    );
    assert_eq!(member_hp(&world, hurt2), 10.0, "pct healing caps too");
}

#[test]
fn swarm_query_matches_the_brute_force_readings() {
    let mut world = EngineWorld::new();
    let _profile = spawn_profile(&mut world, 1, test_profile(10.0, 0));
    let _a = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 6.0);
    let _b = spawn_member(&mut world, 11, 0, 1, 4.0, 2.0, 4.0);
    let _c = spawn_member(&mut world, 12, 0, 1, 10.0, 0.0, 8.0);
    let _other = spawn_member(&mut world, 13, 1, 1, 1.0, 1.0, 9.0);
    let _dead = spawn_member(&mut world, 14, 0, 1, 1.0, 1.0, 0.0);
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    let query = world.swarm_query(&filter).expect("the query runs");
    assert_eq!(query.count, 3);
    assert_eq!(query.hp, 18.0);
    assert!((query.x - 14.0 / 3.0).abs() < 1e-12, "{}", query.x);
    assert!((query.y - 2.0 / 3.0).abs() < 1e-12, "{}", query.y);

    let capped = world
        .swarm_query(&SwarmFilter {
            cap: Some(2),
            ..filter.clone()
        })
        .expect("the capped query runs");
    assert_eq!(
        capped,
        SwarmQuery {
            count: 2,
            hp: 10.0,
            x: 2.0,
            y: 1.0,
        }
    );
    let circled = world
        .swarm_query(&SwarmFilter {
            circles: vec![(0.0, 0.0, 1.0), (10.0, 0.0, 1.0)],
            ..filter.clone()
        })
        .expect("the circle union query runs");
    assert_eq!(
        circled,
        SwarmQuery {
            count: 2,
            hp: 14.0,
            x: 5.0,
            y: 0.0,
        }
    );
    let empty = world
        .swarm_query(&SwarmFilter {
            circles: vec![(1000.0, 1000.0, 1.0)],
            ..filter
        })
        .expect("the empty query runs");
    assert_eq!(
        empty,
        SwarmQuery {
            count: 0,
            hp: 0.0,
            x: 0.0,
            y: 0.0,
        }
    );
}

#[test]
fn swarm_densest_breaks_ties_counts_neighbors_and_matches_both_paths() {
    let world = EngineWorld::new();
    assert_eq!(
        world.swarm_densest(0, 10.0),
        Ok(SwarmDensest {
            x: 0.0,
            y: 0.0,
            count: 0,
        })
    );
    for bad in [
        world.swarm_densest(2, 10.0),
        world.swarm_densest(0, 0.0),
        world.swarm_densest(0, -1.0),
        world.swarm_densest(0, f32::NAN),
        world.swarm_densest(0, f32::INFINITY),
    ] {
        assert!(bad.is_err());
    }

    let mut tied = EngineWorld::new();
    spawn_member(&mut tied, 10, 0, 9, 0.0, 0.0, 1.0);
    spawn_member(&mut tied, 11, 0, 9, 10.0, 10.0, 1.0);
    spawn_member(&mut tied, 12, 0, 9, 200.0, 0.0, 1.0);
    spawn_member(&mut tied, 13, 0, 9, 210.0, 10.0, 1.0);
    assert_eq!(
        tied.swarm_densest(0, 10.0),
        Ok(SwarmDensest {
            x: 32.0,
            y: 32.0,
            count: 2,
        }),
        "ties prefer the smaller cell x"
    );

    let mut y_tied = EngineWorld::new();
    spawn_member(&mut y_tied, 10, 0, 9, 150.0, 70.0, 1.0);
    spawn_member(&mut y_tied, 11, 0, 9, 160.0, 80.0, 1.0);
    spawn_member(&mut y_tied, 12, 0, 9, 150.0, 340.0, 1.0);
    spawn_member(&mut y_tied, 13, 0, 9, 160.0, 350.0, 1.0);
    assert_eq!(
        y_tied.swarm_densest(0, 10.0),
        Ok(SwarmDensest {
            x: 160.0,
            y: 96.0,
            count: 2,
        }),
        "ties with the same cell x prefer the smaller cell y"
    );

    let mut neighborhood = EngineWorld::new();
    spawn_member(&mut neighborhood, 10, 0, 9, 0.0, 0.0, 1.0);
    spawn_member(&mut neighborhood, 11, 0, 9, 70.0, 0.0, 1.0);
    spawn_member(&mut neighborhood, 12, 0, 9, 80.0, 0.0, 1.0);
    assert_eq!(
        neighborhood.swarm_densest(0, 10.0),
        Ok(SwarmDensest {
            x: 32.0,
            y: 32.0,
            count: 3,
        }),
        "adjacent cells add into the 3 x 3 neighborhood"
    );

    let mut large = EngineWorld::new();
    for index in 0..270u64 {
        let (x, y) = if index < 150 {
            (0.0, 0.0)
        } else {
            (200.0, 0.0)
        };
        spawn_member(&mut large, 1_000 + index, 0, 9, x, y, 1.0);
    }
    let direct = large.swarm_densest(0, 10.0).expect("visible path");
    assert_eq!(
        direct,
        SwarmDensest {
            x: 32.0,
            y: 32.0,
            count: 150,
        }
    );
    large.tick(STEP);
    assert_eq!(
        large.swarm_densest(0, 10.0),
        Ok(direct),
        "the grid path and the direct query agree"
    );
}

#[test]
fn swarm_event_log_pages_sequences_caps_and_dropped_events_without_consuming() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(&mut world, 1, test_profile(10_000_000.0, 0));
    let _member = spawn_member(&mut world, 10, 0, 1, 12.5, -4.0, 10_000_000.0);
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    let hit = SwarmHit {
        damage: 1.0,
        pct: 0.0,
        damage_type: 0,
        by: None,
        by_team: None,
    };
    for _ in 0..3 {
        assert_eq!(world.swarm_hit(&filter, &hit), Ok(1));
    }
    let page = world.swarm_event_page(None);
    assert_eq!(page.events.len(), 3);
    assert_eq!(page.next, 4);
    assert_eq!(page.dropped, 0);
    for event in &page.events {
        assert_eq!(event.kind, SwarmEventKind::Damage);
        assert_eq!(event.amount, 1.0);
        assert_eq!((event.x, event.y), (12.5, -4.0));
        assert_eq!(event.team, 0);
        assert_eq!(event.profile, script_id(profile));
    }
    assert_eq!(
        world.swarm_event_page(None),
        page,
        "reading the ring never consumes it"
    );
    let (host_events, _) = world.take_swarm_events();
    assert_eq!(host_events.len(), 3);
    assert_eq!(
        world.swarm_event_page(None),
        page,
        "taking host events leaves the script ring untouched"
    );
    world.world_mut().entity_mut(profile).despawn();
    assert!(
        world
            .swarm_event_page(None)
            .events
            .iter()
            .all(|event| event.profile == 0),
        "a missing profile node resolves to entity id zero"
    );

    let mut world = EngineWorld::new();
    let _profile = spawn_profile(&mut world, 1, test_profile(10_000_000.0, 0));
    let _member = spawn_member(&mut world, 10, 0, 1, 0.0, 0.0, 10_000_000.0);
    for _ in 0..1025 {
        assert_eq!(world.swarm_hit(&filter, &hit), Ok(1));
    }
    let first = world.swarm_event_page(None);
    assert_eq!(first.events.len(), 1024);
    assert_eq!(first.next, 1025);
    assert_eq!(first.dropped, 0);
    let second = world.swarm_event_page(Some(first.next));
    assert_eq!(second.events.len(), 1);
    assert_eq!(second.next, 1026);
    assert_eq!(second.dropped, 0);
    let end = world.swarm_event_page(Some(second.next));
    assert!(end.events.is_empty());
    assert_eq!(end.next, 1026);
    assert_eq!(end.dropped, 0);

    let mut world = EngineWorld::new();
    let _profile = spawn_profile(&mut world, 1, test_profile(10_000_000.0, 0));
    for index in 0..100u64 {
        spawn_member(
            &mut world,
            10 + index,
            0,
            1,
            index as f32,
            0.0,
            10_000_000.0,
        );
    }
    for _ in 0..82 {
        assert_eq!(world.swarm_hit(&filter, &hit), Ok(100));
    }
    let dropped_page = world.swarm_event_page(Some(1));
    assert_eq!(dropped_page.dropped, 8, "sequences 1..=8 were overwritten");
    assert_eq!(dropped_page.events.len(), 1024);
    assert_eq!(dropped_page.next, 1033);
    let kept = world.swarm_event_page(None);
    assert_eq!(kept.dropped, 0);
    assert_eq!(kept.events.len(), 1024);
    assert_eq!(kept.next, 1033);
    let last = world.swarm_event_page(Some(8200));
    assert_eq!(last.events.len(), 1);
    assert_eq!(last.next, 8201);
    let past = world.swarm_event_page(Some(8201));
    assert!(past.events.is_empty());
    assert_eq!(past.next, 8201);
}

#[test]
fn swarm_profile_values_and_lineage_read_live_nodes() {
    let mut world = EngineWorld::new();
    let profile = SwarmProfile {
        speed: 120.0,
        health: 25.0,
        damage: 3.5,
        reach: 20.0,
        attack_ticks: 6,
        radius: 8.0,
        separation: 16.0,
        sight: 512.0,
        splash: 4.0,
        damage_type: 2,
        armor: 1,
        leak_damage: 1.5,
        leak_x: 340.0,
    };
    let root = spawn_profile(&mut world, 1, profile);
    remember_serial(&mut world, 30);
    let v20 = world
        .world_mut()
        .spawn((OrderSerial(20), SwarmVariant { base: 1 }))
        .id();
    let v21 = world
        .world_mut()
        .spawn((OrderSerial(21), SwarmVariant { base: 20 }))
        .id();
    let v22 = world
        .world_mut()
        .spawn((OrderSerial(22), SwarmVariant { base: 1 }))
        .id();
    let _v30 = world
        .world_mut()
        .spawn((OrderSerial(30), SwarmVariant { base: 99 }))
        .id();
    let plain = spawn_serial_entity(&mut world, 31);
    let dead = spawn_profile(&mut world, 32, profile);
    let dead_id = script_id(dead);
    world.world_mut().entity_mut(dead).despawn();

    assert_eq!(
        world.swarm_profile_values(script_id(root)),
        Some(SwarmProfileValues {
            speed: 120.0,
            health: 25.0,
            damage: 3.5,
            reach: 20.0,
            attack_ticks: 6,
            radius: 8.0,
            separation: 16.0,
            sight: 512.0,
            splash: 4.0,
            damage_type: 2,
            armor: 1,
            leak_damage: 1.5,
            leak_x: 340.0,
        })
    );
    assert_eq!(world.swarm_profile_values(script_id(plain)), None);
    assert_eq!(world.swarm_profile_values(0), None);
    assert_eq!(world.swarm_profile_values(dead_id), None);

    assert_eq!(
        world.swarm_lineage(script_id(root)),
        vec![script_id(v20), script_id(v21), script_id(v22)]
    );
    assert_eq!(
        world.swarm_lineage(script_id(v20)),
        vec![script_id(v21)],
        "lineage excludes the root and carries transitive depth"
    );
    assert_eq!(world.swarm_lineage(0), Vec::<i64>::new());
    assert_eq!(world.swarm_lineage(dead_id), Vec::<i64>::new());
}

#[test]
fn swarm_script_api_returns_shapes_and_logs_refusals() {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(&mut world, 1, test_profile(10.0, 0));
    let caster = spawn_profile(&mut world, 2, test_profile(10.0, 0));
    world.track_swarm_profile(caster).expect("caster tracks");
    let member = spawn_member(&mut world, 10, 0, 1, 3.0, 4.0, 6.0);
    let filter = r#"{"team":0}"#;

    assert!(world.api_swarm_status(1, r#"{"speed":1.5,"armor":-1}"#));
    assert!(!world.api_swarm_status(0, "{}"));
    let query: serde_json::Value =
        serde_json::from_str(&world.api_swarm_query(filter)).expect("query JSON");
    assert_eq!(query["count"], 1);
    assert_eq!(query["hp"], 6.0);
    assert_eq!(query["x"], 3.0);
    assert_eq!(query["y"], 4.0);
    let refused_query: serde_json::Value =
        serde_json::from_str(&world.api_swarm_query(r#"{"team":2}"#)).expect("query refusal JSON");
    assert_eq!(refused_query.as_object().expect("object").len(), 4);
    assert_eq!(refused_query["count"], 0);
    assert_eq!(refused_query["hp"], 0.0);
    assert_eq!(refused_query["x"], 0.0);
    assert_eq!(refused_query["y"], 0.0);
    let densest: serde_json::Value =
        serde_json::from_str(&world.api_swarm_densest(0, 10.0)).expect("densest JSON");
    assert_eq!(densest["x"], 32.0);
    assert_eq!(densest["y"], 32.0);
    assert_eq!(densest["count"], 1);
    let refused_densest: serde_json::Value =
        serde_json::from_str(&world.api_swarm_densest(2, 10.0)).expect("densest refusal JSON");
    assert_eq!(refused_densest.as_object().expect("object").len(), 3);
    assert_eq!(refused_densest["x"], 0.0);
    assert_eq!(refused_densest["y"], 0.0);
    assert_eq!(refused_densest["count"], 0);
    let profile_json: serde_json::Value =
        serde_json::from_str(&world.api_swarm_profile(script_id(profile))).expect("profile JSON");
    assert_eq!(profile_json.as_object().expect("object").len(), 13);
    assert_eq!(profile_json["health"], 10.0);
    assert_eq!(profile_json["attack_ticks"], 10);
    assert_eq!(world.api_swarm_profile(0), "null");
    assert_eq!(
        world.api_swarm_lineage(script_id(profile)),
        Vec::<i64>::new()
    );
    let (page_json, count) = world.api_swarm_events(-1, None);
    let page: serde_json::Value = serde_json::from_str(&page_json).expect("events JSON");
    assert_eq!(count, 0);
    assert!(page["events"].as_array().expect("events").is_empty());
    assert_eq!(page["next"], serde_json::json!(1));

    assert_eq!(world.api_swarm_apply(filter, 1, 100), 1);
    assert_eq!(world.api_swarm_clear(filter, Some(1)), 1);
    assert_eq!(world.api_swarm_hit(filter, 2.0, 0.0, 0, -1, -1), 1);
    assert_eq!(
        world.api_swarm_hit(filter, 1.0, 0.0, 0, script_id(caster), 0),
        1
    );
    assert_eq!(member_hp(&world, member), 3.0);
    let caster_tally = *world.world().get::<SwarmTally>(caster).expect("tracked");
    assert_eq!(caster_tally.damage[0], 1.0);
    let (page_json, count) = world.api_swarm_events(-1, None);
    let page: serde_json::Value = serde_json::from_str(&page_json).expect("events JSON");
    assert_eq!(count, 2);
    assert_eq!(page["events"].as_array().expect("events").len(), 2);
    assert_eq!(page["events"][0]["kind"], "damage");
    assert_eq!(page["events"][0]["profile"], script_id(profile));
    assert_eq!(page["next"], 3);
    assert_eq!(world.api_swarm_heal(filter, 3.0, 0.0), 1);
    assert_eq!(member_hp(&world, member), 6.0);

    let before = state_hash(world.world()).expect("the world hashes");
    assert_eq!(world.api_swarm_hit("{bad", 1.0, 0.0, 0, -1, -1), 0);
    assert_eq!(world.api_swarm_hit(filter, 1.0, 0.0, 4, -1, -1), 0);
    assert_eq!(world.api_swarm_hit(filter, 1.0, 0.0, 0, -2, -1), 0);
    assert_eq!(world.api_swarm_heal(filter, 0.0, 0.0), 0);
    assert_eq!(world.api_swarm_apply("{bad", 1, 10), 0);
    assert_eq!(world.api_swarm_clear("{bad", None), 0);
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        before
    );
    let log = world.drain_script_log();
    for prefix in [
        "engine.swarm.state:",
        "engine.swarm.query:",
        "engine.swarm.densest:",
        "engine.swarm.hit:",
        "engine.swarm.heal:",
        "engine.swarm.apply:",
        "engine.swarm.clear:",
    ] {
        assert!(
            log.iter().any(|line| line.starts_with(prefix)),
            "missing log line {prefix} in {log:?}"
        );
    }
}
