//! `engine.swarm.*` status and batch surface through the real QuickJS
//! binding: status definitions, apply / clear slots, neutral and scaled
//! attributes, batch hit / heal with tallies and host events, queries, the
//! script event ring, profile / lineage reads, refusals and watchdog charges.

use colina_binding::{AppSim, STEP};
use colina_engine::components::{
    SwarmMember, SwarmStatus, SwarmStatusSlot, SwarmTally, Team, Velocity,
};
use colina_engine::pick::resolve_handle;
use colina_engine::transform::GlobalTransform;
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, EntityHandle, OrderSerial, PrefabLibrary, SwarmEventKind,
    SwarmStatusDefs, SwarmStatusValues,
};

const STATIC_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 100, "damage": 0, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 100
       }}}
  ]
}"#;

const TWO_PROFILE_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 3,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Caster",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 10, "damage": 1, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 100
       }}},
    {"id": 2, "parent": null, "order": 1, "name": "Victim",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 10, "damage": 1, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 100
       }}}
  ]
}"#;

const ACTIVE_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 60, "health": 10, "damage": 1, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
       }}}
  ]
}"#;

const SPEED_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 100, "health": 1000, "damage": 4, "reach": 32,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 512
       }}}
  ]
}"#;

const BIG_HEALTH_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 10000000, "damage": 0, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 100
       }}}
  ]
}"#;

fn world_from(scene: &str) -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    world
}

fn world_hash(sim: &AppSim) -> String {
    state_hash(sim.engine.borrow().world())
        .expect("the world hashes cleanly")
        .to_hex()
}

fn slot(state: u8, expires: u32) -> SwarmStatusSlot {
    SwarmStatusSlot { state, expires }
}

fn status_at(sim: &AppSim, x: f32, y: f32) -> Option<SwarmStatus> {
    let engine = sim.engine.borrow();
    let world = engine.world();
    for entity in world.iter_entities() {
        if entity.get::<SwarmMember>().is_none() {
            continue;
        }
        let Some(global) = entity.get::<GlobalTransform>() else {
            continue;
        };
        let position = global.translation();
        if (position.x - x).abs() <= 0.01 && (position.y - y).abs() <= 0.01 {
            return entity.get::<SwarmStatus>().copied();
        }
    }
    None
}

fn slots_at(sim: &AppSim, x: f32, y: f32) -> Option<[SwarmStatusSlot; 3]> {
    status_at(sim, x, y).map(|status| status.slots)
}

fn team_member(sim: &AppSim, team: u8) -> (SwarmMember, Option<(f32, f32)>) {
    let engine = sim.engine.borrow();
    let found = engine.world().iter_entities().find_map(|entity| {
        let member_team = entity.get::<Team>()?;
        if member_team.0 != team {
            return None;
        }
        let member = *entity.get::<SwarmMember>()?;
        let velocity = entity
            .get::<Velocity>()
            .map(|velocity| (velocity.0.x, velocity.0.y));
        Some((member, velocity))
    });
    found.expect("the team member exists")
}

fn member_hps(sim: &AppSim) -> Vec<f32> {
    let engine = sim.engine.borrow();
    let mut hps: Vec<f32> = engine
        .world()
        .iter_entities()
        .filter_map(|entity| entity.get::<SwarmMember>().map(|member| member.hp))
        .collect();
    hps.sort_by(f32::total_cmp);
    hps
}

fn tally_of(sim: &AppSim, local_id: u32) -> SwarmTally {
    let engine = sim.engine.borrow();
    let world = engine.world();
    let entity =
        resolve_handle(world, EntityHandle::Local(local_id)).expect("the profile node is live");
    *world
        .get::<SwarmTally>(entity)
        .expect("the profile node is tracked")
}

fn total_members(sim: &AppSim) -> usize {
    let engine = sim.engine.borrow();
    engine
        .world()
        .iter_entities()
        .filter(|entity| entity.get::<SwarmMember>().is_some())
        .count()
}

fn member_bits(sim: &AppSim) -> Vec<(u64, u32, u32, u32, u16)> {
    let engine = sim.engine.borrow();
    let mut rows: Vec<(u64, u32, u32, u32, u16)> = engine
        .world()
        .iter_entities()
        .filter_map(|entity| {
            let member = entity.get::<SwarmMember>()?;
            let serial = entity.get::<OrderSerial>()?.0;
            let global = entity.get::<GlobalTransform>()?;
            let position = global.translation();
            Some((
                serial,
                position.x.to_bits(),
                position.y.to_bits(),
                member.hp.to_bits(),
                member.cooldown,
            ))
        })
        .collect();
    rows.sort_unstable();
    rows
}

type TallyBits = (u64, [u64; 2], [u64; 2], [u64; 2], [u64; 2]);

fn tally_bits(sim: &AppSim) -> Vec<TallyBits> {
    let engine = sim.engine.borrow();
    let mut rows: Vec<TallyBits> = engine
        .world()
        .iter_entities()
        .filter_map(|entity| {
            let tally = entity.get::<SwarmTally>()?;
            let serial = entity.get::<OrderSerial>()?.0;
            Some((
                serial,
                tally.kills,
                tally.deaths,
                tally.leaks,
                tally.damage.map(|value| value.to_bits()),
            ))
        })
        .collect();
    rows.sort_unstable();
    rows
}

#[test]
fn state_defines_defaults_and_refuses_bad_values_with_one_log_line() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        "globalThis.grunt = engine.find('Grunt');\nfunction update(dt) {}",
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.state(1) ? 1 : 0")
            .expect("state answers a boolean"),
        1.0
    );
    assert!(sim.drain_script_log().is_empty());
    {
        let engine = sim.engine.borrow();
        let defs = engine.world().resource::<SwarmStatusDefs>();
        assert_eq!(
            defs.get(1),
            Some(SwarmStatusValues::default()),
            "state() without values stores the neutral defaults"
        );
    }
    assert_eq!(
        sim.eval_script_f64(
            "engine.swarm.state(2, { speed: 1.5, damage: 2, attackRate: 0.5, reach: 3, armor: 2 }) ? 1 : 0"
        )
        .expect("state accepts explicit values"),
        1.0
    );
    {
        let engine = sim.engine.borrow();
        let defs = engine.world().resource::<SwarmStatusDefs>();
        assert_eq!(
            defs.get(2),
            Some(SwarmStatusValues {
                speed: 1.5,
                damage: 2.0,
                attack_rate: 0.5,
                reach: 3.0,
                armor: 2,
            })
        );
    }

    let before = world_hash(&sim);
    let entries = sim.engine.borrow().entity_count();
    for (expression, needle) in [
        ("engine.swarm.state(0)", "slot must be in 1..=255, got 0"),
        (
            "engine.swarm.state(256)",
            "slot must be in 1..=255, got 256",
        ),
        (
            "engine.swarm.state(1, { speed: 0 })",
            "swarm status speed must be finite and positive, got 0",
        ),
        (
            "engine.swarm.state(1, { damage: -1 })",
            "swarm status damage must be finite and positive, got -1",
        ),
        (
            "engine.swarm.state(1, { attackRate: 1 / 0 })",
            "swarm status attackRate must be a number",
        ),
        (
            "engine.swarm.state(1, { reach: 1e39 })",
            "swarm status reach must be finite and positive",
        ),
        (
            "engine.swarm.state(1, { armor: 4 })",
            "swarm status armor must be -1 or in 0..=3, got 4",
        ),
        (
            "engine.swarm.state(1, { armor: -2 })",
            "swarm status armor must be -1 or in 0..=3, got -2",
        ),
    ] {
        let answer = sim
            .eval_script_f64(&format!("({expression}) ? 1 : 0"))
            .unwrap_or_else(|error| panic!("{expression}: {error}"));
        assert_eq!(answer, 0.0, "{expression} must answer false");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{expression}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with("engine.swarm.state: ") && lines[0].contains(needle),
            "{expression}: {lines:?}"
        );
    }
    assert_eq!(sim.engine.borrow().entity_count(), entries);
    assert_eq!(world_hash(&sim), before, "refusals leave the digest alone");
}

#[test]
fn apply_and_clear_count_refresh_evict_and_filter_by_circle_and_lineage() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        r#"
globalThis.grunt = engine.find("Grunt");
globalThis.variant = engine.swarm.variant(grunt, { health: 50 });
engine.swarm.state(1);
engine.swarm.state(2);
engine.swarm.state(3);
engine.swarm.state(4);
engine.swarm.spawn(grunt, 0, 1, 0, 0);
engine.swarm.spawn(grunt, 0, 1, 300, 0);
engine.swarm.spawn(variant, 0, 1, 100, 0);
engine.swarm.spawn(grunt, 1, 1, 600, 0);
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(total_members(&sim), 4);
    let empty = SwarmStatusSlot::EMPTY;

    assert_eq!(
        sim.eval_script_f64(
            "engine.swarm.apply({ team: 0, circles: [[0, 0, 5], [100, 0, 5]] }, 1, 10)"
        )
        .expect("circle union apply answers"),
        2.0
    );
    assert_eq!(slots_at(&sim, 0.0, 0.0), Some([slot(1, 10), empty, empty]));
    assert_eq!(
        slots_at(&sim, 100.0, 0.0),
        Some([slot(1, 10), empty, empty])
    );
    assert_eq!(status_at(&sim, 300.0, 0.0), None);
    assert_eq!(status_at(&sim, 600.0, 0.0), None);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0 }, 1)")
            .expect("clear answers"),
        2.0
    );
    for (x, y) in [(0.0, 0.0), (100.0, 0.0), (300.0, 0.0), (600.0, 0.0)] {
        assert_eq!(status_at(&sim, x, y), None);
    }

    assert_eq!(
        sim.eval_script_f64(
            "engine.swarm.apply({ team: 0, profile: grunt, lineage: false }, 1, 10)"
        )
        .expect("lineage false apply answers"),
        2.0,
        "lineage false selects only members of the root profile"
    );
    assert!(status_at(&sim, 0.0, 0.0).is_some());
    assert!(status_at(&sim, 300.0, 0.0).is_some());
    assert_eq!(
        status_at(&sim, 100.0, 0.0),
        None,
        "lineage false excludes the derived variant"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0 }, 1)")
            .expect("clear answers"),
        2.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.apply({ team: 0, profile: grunt }, 1, 10)")
            .expect("lineage default apply answers"),
        3.0,
        "lineage defaults to true and carries the variant"
    );
    assert!(status_at(&sim, 100.0, 0.0).is_some());
    assert!(status_at(&sim, 600.0, 0.0).is_none(), "team 1 is untouched");
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0 })")
            .expect("clear all slots answers"),
        3.0
    );
    assert!(status_at(&sim, 0.0, 0.0).is_none());
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0 })")
            .expect("a second clear answers"),
        0.0
    );

    let apply = |sim: &mut AppSim, state: u32, ticks: u32| -> f64 {
        sim.eval_script_f64(&format!(
            "engine.swarm.apply({{ team: 0, circles: [[0, 0, 5]] }}, {state}, {ticks})"
        ))
        .expect("apply answers")
    };
    assert_eq!(apply(&mut sim, 1, 100), 1.0);
    assert_eq!(slots_at(&sim, 0.0, 0.0), Some([slot(1, 100), empty, empty]));
    assert_eq!(apply(&mut sim, 2, 200), 1.0);
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(1, 100), slot(2, 200), empty])
    );
    assert_eq!(apply(&mut sim, 3, 300), 1.0);
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(1, 100), slot(2, 200), slot(3, 300)])
    );
    assert_eq!(apply(&mut sim, 1, 400), 1.0);
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(2, 200), slot(3, 300), slot(1, 400)]),
        "refreshing a status moves it to the newest slot"
    );
    assert_eq!(apply(&mut sim, 4, 150), 1.0);
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(3, 300), slot(1, 400), slot(4, 150)]),
        "a fourth status evicts the earliest expires before being appended"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0, circles: [[0, 0, 5]] }, 1)")
            .expect("clear one slot answers"),
        1.0
    );
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(3, 300), slot(4, 150), empty]),
        "clearing a middle slot compacts the rest"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0, circles: [[0, 0, 5]] }, 9)")
            .expect("clearing an absent slot answers"),
        0.0
    );
    assert!(sim.drain_script_log().is_empty());
    assert_eq!(
        slots_at(&sim, 0.0, 0.0),
        Some([slot(3, 300), slot(4, 150), empty])
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0, circles: [[0, 0, 5]] })")
            .expect("clear all answers"),
        1.0
    );
    assert_eq!(status_at(&sim, 0.0, 0.0), None);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.clear({ team: 0, circles: [[0, 0, 5]] })")
            .expect("clear on a bare member answers"),
        0.0
    );
}

const NEUTRAL_STATUS_SCRIPT: &str = r#"
engine.swarm.state(1);
globalThis.grunt = engine.find("Grunt");
engine.swarm.track(grunt);
function update(dt) {
  if (engine.tick() !== 1) return;
  engine.swarm.spawn(grunt, 0, 8, 400, 300);
  engine.swarm.spawn(grunt, 1, 8, 440, 300);
  engine.swarm.apply({ team: 0 }, 1, 80);
  engine.swarm.apply({ team: 1 }, 1, 80);
}
"#;

const NEUTRAL_PLAIN_SCRIPT: &str = r#"
globalThis.grunt = engine.find("Grunt");
engine.swarm.track(grunt);
function update(dt) {
  if (engine.tick() !== 1) return;
  engine.swarm.spawn(grunt, 0, 8, 400, 300);
  engine.swarm.spawn(grunt, 1, 8, 440, 300);
}
"#;

#[test]
fn neutral_multipliers_match_a_statusless_world_while_active_and_after_expiry() {
    let mut with = AppSim::resume(world_from(ACTIVE_SCENE), NEUTRAL_STATUS_SCRIPT);
    let mut without = AppSim::resume(world_from(ACTIVE_SCENE), NEUTRAL_PLAIN_SCRIPT);
    for round in 0..120 {
        with.tick(STEP);
        without.tick(STEP);
        if round == 1 {
            assert!(
                with.engine
                    .borrow()
                    .world()
                    .iter_entities()
                    .any(|entity| entity.get::<SwarmStatus>().is_some()),
                "the neutral status is attached after tick 1"
            );
            assert!(
                without
                    .engine
                    .borrow()
                    .world()
                    .iter_entities()
                    .all(|entity| entity.get::<SwarmStatus>().is_none()),
                "the control world carries no statuses"
            );
        }
        if round == 30 || round == 60 {
            assert!(
                with.engine
                    .borrow()
                    .world()
                    .iter_entities()
                    .any(|entity| entity.get::<SwarmStatus>().is_some()),
                "the neutral status is still attached at round {round}"
            );
            let with_members = member_bits(&with);
            assert!(
                !with_members.is_empty(),
                "the swarm has members at round {round}"
            );
            assert_eq!(
                with_members,
                member_bits(&without),
                "member bit patterns match while the neutral status is active at round {round}"
            );
            let with_tallies = tally_bits(&with);
            assert!(
                !with_tallies.is_empty(),
                "the tracked profile carries a tally at round {round}"
            );
            assert_eq!(
                with_tallies,
                tally_bits(&without),
                "tally bit patterns match while the neutral status is active at round {round}"
            );
        }
    }
    assert_eq!(
        with.script_error_count(),
        0,
        "{:?}",
        with.last_script_error()
    );
    assert_eq!(
        without.script_error_count(),
        0,
        "{:?}",
        without.last_script_error()
    );
    assert!(
        with.engine
            .borrow()
            .world()
            .iter_entities()
            .all(|entity| entity.get::<SwarmStatus>().is_none()),
        "every neutral status expired by tick 120"
    );
    assert_eq!(
        world_hash(&with),
        world_hash(&without),
        "a neutral status world matches the statusless world bit for bit after expiry"
    );
}

#[test]
fn status_expires_in_the_members_own_phase() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        r#"
engine.swarm.state(1);
globalThis.grunt = engine.find("Grunt");
engine.swarm.spawn(grunt, 0, 1, 0, 0);
function update(dt) {
  if (engine.tick() === 1) engine.swarm.apply({ team: 0 }, 1, 2);
}
"#,
    );
    let serial = {
        let engine = sim.engine.borrow();
        let world = engine.world();
        let entity = world
            .iter_entities()
            .find(|entity| entity.get::<SwarmMember>().is_some())
            .expect("the member exists");
        entity.get::<OrderSerial>().expect("the member is keyed").0
    };
    sim.tick(STEP);
    assert!(
        status_at(&sim, 0.0, 0.0).is_some(),
        "the status applied at tick 1 is stored"
    );
    sim.tick(STEP);
    assert!(
        status_at(&sim, 0.0, 0.0).is_some(),
        "a slot past its expires tick stays until its own phase runs"
    );
    let expected_clear = (3u32..=8)
        .find(|tick| u64::from(*tick) % 6 == serial % 6)
        .expect("every phase appears within six ticks");
    let mut cleared_at = None;
    for tick in 3..=8 {
        sim.tick(STEP);
        if status_at(&sim, 0.0, 0.0).is_none() {
            cleared_at = Some(tick);
            break;
        }
    }
    assert_eq!(
        cleared_at,
        Some(expected_clear),
        "the status expires in the member's own phase"
    );
}

#[test]
fn attack_rate_clamps_to_one_tick_and_speed_clamps_to_2000() {
    let speed = |with_status: bool| -> (f32, f32) {
        let setup = if with_status {
            "engine.swarm.state(1, { speed: 1e30 });\n\
             globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.spawn(grunt, 0, 1, 0, 0);\n\
             engine.swarm.spawn(grunt, 1, 1, 500, 0);"
        } else {
            "globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.spawn(grunt, 0, 1, 0, 0);\n\
             engine.swarm.spawn(grunt, 1, 1, 500, 0);"
        };
        let mut sim = AppSim::resume(
            world_from(SPEED_SCENE),
            &format!("{setup}\nfunction update(dt) {{}}"),
        );
        if with_status {
            assert_eq!(
                sim.eval_script_f64("engine.swarm.apply({ team: 0 }, 1, 100)")
                    .expect("the speed status applies"),
                1.0
            );
        }
        for _ in 0..6 {
            sim.tick(STEP);
        }
        team_member(&sim, 0)
            .1
            .expect("the member carries a velocity")
    };
    assert_eq!(speed(false), (100.0, 0.0));
    assert_eq!(
        speed(true),
        (2000.0, 0.0),
        "a huge speed multiplier clamps to the 2000 ceiling"
    );

    let cooldown = |with_status: bool| -> u16 {
        let setup = if with_status {
            "engine.swarm.state(1, { attackRate: 1e30 });\n\
             globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.spawn(grunt, 0, 1, 0, 0);\n\
             engine.swarm.spawn(grunt, 1, 1, 5, 0);"
        } else {
            "globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.spawn(grunt, 0, 1, 0, 0);\n\
             engine.swarm.spawn(grunt, 1, 1, 5, 0);"
        };
        let mut sim = AppSim::resume(
            world_from(SPEED_SCENE),
            &format!("{setup}\nfunction update(dt) {{}}"),
        );
        if with_status {
            assert_eq!(
                sim.eval_script_f64("engine.swarm.apply({ team: 0 }, 1, 100)")
                    .expect("the attack-rate status applies"),
                1.0
            );
        }
        for _ in 0..6 {
            sim.tick(STEP);
        }
        let member = team_member(&sim, 0);
        assert_eq!(member.0.hp, 996.0, "one enemy attack landed");
        member.0.cooldown
    };
    assert_eq!(cooldown(false), 9, "the base interval is ten ticks");
    assert_eq!(
        cooldown(true),
        0,
        "a huge attack-rate multiplier clamps the interval to one tick"
    );
}

#[test]
fn hit_records_tallies_with_and_without_a_caster_and_reaches_host_events() {
    let mut sim = AppSim::resume(
        world_from(TWO_PROFILE_SCENE),
        r#"
globalThis.caster = engine.find("Caster");
globalThis.victim = engine.find("Victim");
engine.swarm.track(caster);
engine.swarm.track(victim);
engine.swarm.spawn(victim, 1, 1, 50, 50);
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());

    assert_eq!(
        sim.eval_script_f64("engine.swarm.hit({ team: 1 }, { damage: 2 })")
            .expect("a caster-free hit answers"),
        1.0
    );
    assert_eq!(
        tally_of(&sim, 1),
        SwarmTally::default(),
        "no caster, no attacker credit"
    );
    assert_eq!(
        tally_of(&sim, 2),
        SwarmTally::default(),
        "a living victim records no death"
    );
    assert_eq!(member_hps(&sim), vec![8.0]);

    assert_eq!(
        sim.eval_script_f64("engine.swarm.hit({ team: 1 }, { damage: 20, by: caster, byTeam: 0 })")
            .expect("a credited lethal hit answers"),
        1.0
    );
    let caster_tally = tally_of(&sim, 1);
    assert_eq!(caster_tally.damage[0], 20.0);
    assert_eq!(caster_tally.kills[0], 1);
    assert_eq!(caster_tally.damage[1], 0.0);
    assert_eq!(caster_tally.kills[1], 0);
    let victim_tally = tally_of(&sim, 2);
    assert_eq!(victim_tally.deaths[1], 1);
    assert_eq!(victim_tally.deaths[0], 0);
    assert!(member_hps(&sim)[0] <= 0.0);

    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(); const e = p.events; \
             return e.length === 3 && p.next === 4 && p.dropped === 0 && \
               e[0].kind === 'damage' && e[0].amount === 2 && e[0].team === 1 && \
               e[0].profile === victim && e[0].x === 50 && e[0].y === 50 && \
               e[1].kind === 'damage' && e[1].amount === 20 && e[1].profile === victim && \
               e[2].kind === 'death' && e[2].amount === 0 && e[2].profile === victim ? 1 : 0; })()"
        )
        .expect("the script ring reads the hit events"),
        1.0
    );

    let victim_serial = {
        let engine = sim.engine.borrow();
        let world = engine.world();
        let entity =
            resolve_handle(world, EntityHandle::Local(2)).expect("the victim profile is live");
        world.get::<OrderSerial>(entity).expect("keyed").0
    };
    let (events, dropped) = sim.engine.borrow_mut().take_swarm_events();
    assert_eq!(dropped, 0);
    assert_eq!(
        events.len(),
        3,
        "the presentation queue gets every hit event"
    );
    assert_eq!(events[0].kind, SwarmEventKind::Damage);
    assert_eq!(events[0].amount, 2.0);
    assert_eq!(events[1].kind, SwarmEventKind::Damage);
    assert_eq!(events[1].amount, 20.0);
    assert_eq!(events[2].kind, SwarmEventKind::Death);
    assert_eq!(events[2].amount, 0.0);
    for event in &events {
        assert_eq!(event.team, 1);
        assert_eq!(event.profile, victim_serial);
        assert_eq!((event.x, event.y), (50.0, 50.0));
    }
    assert!(sim.engine.borrow_mut().take_swarm_events().0.is_empty());
    assert_eq!(
        sim.eval_script_f64("engine.swarm.events().events.length === 3 ? 1 : 0")
            .expect("the script ring is unaffected by host drains"),
        1.0
    );
}

#[test]
fn heal_caps_at_profile_health_and_leaves_dead_members_alone() {
    let mut sim = AppSim::resume(
        world_from(TWO_PROFILE_SCENE),
        r#"
globalThis.victim = engine.find("Victim");
engine.swarm.spawn(victim, 0, 1, 0, 0);
engine.swarm.spawn(victim, 0, 1, 20, 0);
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());

    assert_eq!(
        sim.eval_script_f64("engine.swarm.hit({ team: 0 }, { damage: 5 })")
            .expect("the soft hit answers"),
        2.0
    );
    assert_eq!(member_hps(&sim), vec![5.0, 5.0]);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.query({ team: 0 }).hp")
            .expect("the query answers"),
        10.0
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.heal({ team: 0 }, { damage: 100, pct: 1 })")
            .expect("heal answers the live member count"),
        2.0
    );
    assert_eq!(
        member_hps(&sim),
        vec![10.0, 10.0],
        "healing never exceeds the profile health"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.query({ team: 0 }).hp")
            .expect("the query answers"),
        20.0
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.hit({ team: 0, circles: [[0, 0, 5]] }, { damage: 50 })")
            .expect("the lethal hit answers"),
        1.0
    );
    assert_eq!(member_hps(&sim), vec![-40.0, 10.0]);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.query({ team: 0 }).count")
            .expect("the query answers"),
        1.0,
        "the dead member leaves the live selection"
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.heal({ team: 0 }, { damage: 5 })")
            .expect("heal answers"),
        1.0,
        "only the live member is counted"
    );
    assert_eq!(
        member_hps(&sim),
        vec![-40.0, 10.0],
        "heal caps the live member and leaves the dead one untouched"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.events().events.length")
            .expect("the event count reads"),
        4.0,
        "healing queues no events"
    );
}

#[test]
fn query_densest_profile_and_lineage_round_trip() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        r#"
globalThis.grunt = engine.find("Grunt");
globalThis.v = engine.swarm.variant(grunt, { health: 50 });
globalThis.child = engine.swarm.variant(v, { damage: 2 });
engine.swarm.spawn(grunt, 0, 1, 0, 0);
engine.swarm.spawn(grunt, 0, 1, 4, 2);
engine.swarm.spawn(v, 0, 1, 10, 0);
engine.swarm.spawn(grunt, 1, 1, 600, 0);
globalThis.hero = engine.spawn("player", 0, 0);
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());

    assert_eq!(
        sim.eval_script_f64(
            "(() => { const q = engine.swarm.query({ team: 0 }); \
             return q.count === 3 && q.hp === 250 && \
               Math.abs(q.x - 14 / 3) < 1e-9 && Math.abs(q.y - 2 / 3) < 1e-9 ? 1 : 0; })()"
        )
        .expect("query answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const q = engine.swarm.query({ team: 0, circles: [[0, 0, 1], [10, 0, 1]] }); \
             return q.count === 2 && q.hp === 150 && q.x === 5 && q.y === 0 ? 1 : 0; })()"
        )
        .expect("the circle union query answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const q = engine.swarm.query({ team: 0, cap: 1 }); \
             return q.count === 1 && q.hp === 100 && q.x === 0 && q.y === 0 ? 1 : 0; })()"
        )
        .expect("the capped query answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const d = engine.swarm.densest(0, 10); \
             return d.x === 32 && d.y === 32 && d.count === 3 ? 1 : 0; })()"
        )
        .expect("densest answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const d = engine.swarm.densest(1, 10); \
             return d.x === 608 && d.y === 32 && d.count === 1 ? 1 : 0; })()"
        )
        .expect("the other team's densest cell answers"),
        1.0
    );

    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.profile(grunt); \
             return p !== null && Object.keys(p).length === 13 && \
               p.speed === 0 && p.health === 100 && p.damage === 0 && p.reach === 16 && \
               p.attack_ticks === 10 && p.radius === 8 && p.separation === 0 && \
               p.sight === 100 && p.splash === 0 && p.damage_type === 0 && p.armor === 0 && \
               p.leak_damage === 0 && p.leak_x === 0 ? 1 : 0; })()"
        )
        .expect("profile answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const pv = engine.swarm.profile(v); const pc = engine.swarm.profile(child); \
             return pv !== null && pv.health === 50 && pc !== null && \
               pc.health === 50 && pc.damage === 2 ? 1 : 0; })()"
        )
        .expect("variant profiles answer"),
        1.0
    );
    for expression in [
        "engine.swarm.profile(0) === null",
        "engine.swarm.profile(hero) === null",
        "(() => { const l = engine.swarm.lineage(grunt); \
          return l.length === 2 && l[0] === v && l[1] === child; })()",
        "(() => { const l = engine.swarm.lineage(v); \
          return l.length === 1 && l[0] === child; })()",
        "engine.swarm.lineage(child).length === 0",
        "engine.swarm.lineage(0).length === 0",
        "engine.swarm.lineage(hero).length === 0",
    ] {
        assert_eq!(
            sim.eval_script_f64(&format!("({expression}) ? 1 : 0"))
                .expect("the read expression evaluates"),
            1.0,
            "{expression}"
        );
    }
    assert!(sim.drain_script_log().is_empty());

    assert_eq!(
        sim.eval_script_f64("engine.swarm.hit({ team: 0 }, { damage: 1 })")
            .expect("the hit answers"),
        3.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(); const e = p.events; \
             return e.length === 3 && p.next === 4 && p.dropped === 0 && \
               e[0].kind === 'damage' && e[0].x === 0 && e[0].y === 0 && \
               e[0].amount === 1 && e[0].team === 0 && e[0].profile === grunt && \
               e[1].x === 4 && e[1].y === 2 && e[1].profile === grunt && \
               e[2].x === 10 && e[2].y === 0 && e[2].profile === v ? 1 : 0; })()"
        )
        .expect("events answer"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(2); \
             return p.events.length === 2 && p.events[0].x === 4 && \
               p.events[1].x === 10 && p.next === 4 && p.dropped === 0 ? 1 : 0; })()"
        )
        .expect("a cursor page answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(4); \
             return p.events.length === 0 && p.next === 4 && p.dropped === 0 ? 1 : 0; })()"
        )
        .expect("the end cursor answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "JSON.stringify(engine.swarm.events()) === JSON.stringify(engine.swarm.events()) ? 1 : 0"
        )
        .expect("two reads compare"),
        1.0,
        "reading the event ring never consumes it"
    );

    let _ = sim.take_script_metrics();
    sim.eval_script_f64("engine.swarm.events().events.length")
        .expect("one events read");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "one events page read is one entity call"
    );
    sim.eval_script_f64("engine.swarm.lineage(grunt).length")
        .expect("one lineage read");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "one lineage read is one entity call"
    );
}

#[test]
fn event_pages_cap_and_report_dropped_sequences() {
    let mut sim = AppSim::resume(
        world_from(BIG_HEALTH_SCENE),
        r#"
globalThis.grunt = engine.find("Grunt");
engine.swarm.spawn(grunt, 0, 100, 0, 0);
for (let i = 0; i < 82; i++) engine.swarm.hit({ team: 0 }, { damage: 1 });
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const a = engine.swarm.events(1); const b = engine.swarm.events(1); \
             return a.events.length === 1024 && a.next === 1033 && a.dropped === 8 && \
               b.events.length === 1024 && b.next === 1033 && b.dropped === 8 && \
               a.events[0].kind === 'damage' && a.events[0].amount === 1 && \
               a.events[0].profile === grunt ? 1 : 0; })()"
        )
        .expect("the dropped page answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(); \
             return p.events.length === 1024 && p.next === 1033 && p.dropped === 0 ? 1 : 0; })()"
        )
        .expect("the oldest retained page answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(8200); \
             return p.events.length === 1 && p.next === 8201 && p.dropped === 0 ? 1 : 0; })()"
        )
        .expect("the last sequence answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(8201); \
             return p.events.length === 0 && p.next === 8201 && p.dropped === 0 ? 1 : 0; })()"
        )
        .expect("the exhausted cursor answers"),
        1.0
    );
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        "globalThis.grunt = engine.find('Grunt');\nfunction update(dt) {}",
    );
    let cases: [(&str, &str); 31] = [
        (
            "engine.swarm.state('1')",
            "engine.swarm.state: slot must be a number",
        ),
        (
            "engine.swarm.state(1, [])",
            "engine.swarm.state: values must be an object",
        ),
        (
            "engine.swarm.state(1, null)",
            "engine.swarm.state: values must be an object",
        ),
        (
            "engine.swarm.state(1, { speed: '2' })",
            "engine.swarm.state: speed must be a number",
        ),
        (
            "engine.swarm.state(1, { armor: 1.5 })",
            "engine.swarm.state: armor must be an integer",
        ),
        (
            "engine.swarm.state(1, { bogus: 1 })",
            "engine.swarm.state: unknown status value field 'bogus'",
        ),
        (
            "engine.swarm.state(grunt + 0.5)",
            "engine.swarm.state: slot must be an integer",
        ),
        (
            "engine.swarm.apply('x', 1, 10)",
            "engine.swarm.apply: filter must be an object",
        ),
        (
            "engine.swarm.apply({ team: 0 }, '1', 10)",
            "engine.swarm.apply: slot must be a number",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 1, '10')",
            "engine.swarm.apply: ticks must be a number",
        ),
        (
            "engine.swarm.apply({ team: '0' }, 1, 10)",
            "engine.swarm.apply: team must be a number",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 1.5, 10)",
            "engine.swarm.apply: slot must be an integer",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 1, 10.5)",
            "engine.swarm.apply: ticks must be an integer",
        ),
        (
            "engine.swarm.apply({ team: 0, extra: 1 }, 1, 10)",
            "engine.swarm.apply: unknown filter field 'extra'",
        ),
        (
            "engine.swarm.apply({ team: 0, circles: [[0, 0]] }, 1, 10)",
            "engine.swarm.apply: circles must be an array of three numbers",
        ),
        (
            "engine.swarm.clear('x')",
            "engine.swarm.clear: filter must be an object",
        ),
        (
            "engine.swarm.clear({ team: 0 }, '1')",
            "engine.swarm.clear: slot must be a number",
        ),
        (
            "engine.swarm.clear({ team: 0 }, 1.5)",
            "engine.swarm.clear: slot must be an integer",
        ),
        (
            "engine.swarm.hit({ team: 0 }, 'x')",
            "engine.swarm.hit: hit must be an object",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: '1' })",
            "engine.swarm.hit: damage must be a number",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 1, by: 'x' })",
            "engine.swarm.hit: by must be a number",
        ),
        (
            "engine.swarm.heal({ team: 0 }, null)",
            "engine.swarm.heal: heal must be an object",
        ),
        (
            "engine.swarm.heal({ team: 0 }, { pct: '1' })",
            "engine.swarm.heal: pct must be a number",
        ),
        (
            "engine.swarm.heal({ team: 0 }, { damage: 1, bogus: 1 })",
            "engine.swarm.heal: unknown heal field 'bogus'",
        ),
        (
            "engine.swarm.query('x')",
            "engine.swarm.query: filter must be an object",
        ),
        (
            "engine.swarm.densest('0', 10)",
            "engine.swarm.densest: team must be a number",
        ),
        (
            "engine.swarm.densest(0, '10')",
            "engine.swarm.densest: radius must be a number",
        ),
        (
            "engine.swarm.densest(0.5, 10)",
            "engine.swarm.densest: team must be an integer",
        ),
        (
            "engine.swarm.events('1')",
            "engine.swarm.events: cursor must be a non-negative safe integer",
        ),
        (
            "engine.swarm.profile(grunt + 0.5)",
            "engine.swarm.profile: id must be an integer",
        ),
        (
            "engine.swarm.lineage('1')",
            "engine.swarm.lineage: id must be a number",
        ),
    ];
    for (snippet, needle) in cases {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    for snippet in [
        "engine.swarm.events(-1)",
        "engine.swarm.events(1.5)",
        "engine.swarm.events(1 / 0)",
        "engine.swarm.profile('1')",
        "engine.swarm.lineage(grunt + 0.5)",
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains("engine.swarm."), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "type throws never reach the engine call counter"
    );
}

#[test]
fn refused_values_answer_zero_or_all_zero_objects_with_one_log_line() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        r#"
globalThis.grunt = engine.find("Grunt");
engine.swarm.state(1);
engine.swarm.spawn(grunt, 0, 1, 0, 0);
function update(dt) {}
"#,
    );
    let _ = sim.drain_script_log();
    let before_hash = world_hash(&sim);
    let before_count = sim.engine.borrow().entity_count();
    let query_zero = |filter: &str| {
        format!(
            "(() => {{ const r = engine.swarm.query({filter}); \
             return Object.keys(r).length === 4 && r.count === 0 && r.hp === 0 && \
               r.x === 0 && r.y === 0 ? 0 : 99; }})()"
        )
    };
    let densest_zero = |team: &str, radius: &str| {
        format!(
            "(() => {{ const r = engine.swarm.densest({team}, {radius}); \
             return Object.keys(r).length === 3 && r.x === 0 && r.y === 0 && \
               r.count === 0 ? 0 : 99; }})()"
        )
    };
    let rows: Vec<(String, &str, &str)> = vec![
        (
            "engine.swarm.state(1, { speed: 0 })".to_owned(),
            "engine.swarm.state: ",
            "speed must be finite and positive, got 0",
        ),
        (
            "engine.swarm.state(1, { armor: 4 })".to_owned(),
            "engine.swarm.state: ",
            "armor must be -1 or in 0..=3, got 4",
        ),
        (
            "engine.swarm.apply({ team: 2 }, 1, 10)".to_owned(),
            "engine.swarm.apply: ",
            "team must be 0 or 1, got 2",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 9, 10)".to_owned(),
            "engine.swarm.apply: ",
            "slot 9 is not declared",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 1, 0)".to_owned(),
            "engine.swarm.apply: ",
            "ticks must be a positive integer, got 0",
        ),
        (
            "engine.swarm.apply({ team: 0 }, 0, 10)".to_owned(),
            "engine.swarm.apply: ",
            "slot must be in 1..=255, got 0",
        ),
        (
            "engine.swarm.apply({ team: 0, cap: 0 }, 1, 10)".to_owned(),
            "engine.swarm.apply: ",
            "cap must be a positive integer, got 0",
        ),
        (
            "engine.swarm.clear({ team: 2 })".to_owned(),
            "engine.swarm.clear: ",
            "team must be 0 or 1, got 2",
        ),
        (
            "engine.swarm.clear({ team: 0 }, 0)".to_owned(),
            "engine.swarm.clear: ",
            "slot must be in 1..=255, got 0",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 0, pct: 0 })".to_owned(),
            "engine.swarm.hit: ",
            "requires damage or pct greater than zero",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: -1 })".to_owned(),
            "engine.swarm.hit: ",
            "damage must be finite and non-negative, got -1",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 1, damageType: 4 })".to_owned(),
            "engine.swarm.hit: ",
            "damage_type must be an integer in 0..=3, got 4",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 1, by: grunt })".to_owned(),
            "engine.swarm.hit: ",
            "by requires by_team 0 or 1",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 1, byTeam: 0 })".to_owned(),
            "engine.swarm.hit: ",
            "by_team requires a caster profile",
        ),
        (
            "engine.swarm.hit({ team: 0 }, { damage: 1, by: 0, byTeam: 0 })".to_owned(),
            "engine.swarm.hit: ",
            "profile entity 0 is not an entity id",
        ),
        (
            "engine.swarm.heal({ team: 0 }, { damage: 0, pct: 0 })".to_owned(),
            "engine.swarm.heal: ",
            "requires damage or pct greater than zero",
        ),
        (
            "engine.swarm.heal({ team: 0 }, { pct: -1 })".to_owned(),
            "engine.swarm.heal: ",
            "pct must be finite and non-negative, got -1",
        ),
        (
            query_zero("{ team: 2 }"),
            "engine.swarm.query: ",
            "team must be 0 or 1, got 2",
        ),
        (
            query_zero("{ team: 0, cap: 0 }"),
            "engine.swarm.query: ",
            "cap must be a positive integer, got 0",
        ),
        (
            query_zero("{ team: 0, circles: [[0, 0, 0]] }"),
            "engine.swarm.query: ",
            "circle radius must be finite in (0, 1e6], got 0",
        ),
        (
            densest_zero("2", "10"),
            "engine.swarm.densest: ",
            "team must be 0 or 1, got 2",
        ),
        (
            densest_zero("0", "0"),
            "engine.swarm.densest: ",
            "radius must be finite and positive, got 0",
        ),
    ];
    for (expression, prefix, needle) in rows {
        let answer = sim
            .eval_script_f64(&format!("({expression}) ? 1 : 0"))
            .unwrap_or_else(|error| panic!("{expression}: {error}"));
        assert_eq!(answer, 0.0, "{expression} must answer 0/false/zeros");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{expression}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with(prefix) && lines[0].contains(needle),
            "{expression}: {lines:?}"
        );
        assert_eq!(
            sim.engine.borrow().entity_count(),
            before_count,
            "{expression}: entities changed"
        );
        assert_eq!(
            world_hash(&sim),
            before_hash,
            "{expression}: digest changed"
        );
    }
}

const BATCH_BUDGET: u64 = 5_000_000;

fn runaway_calls_from(world: EngineWorld, script: &str, budget: u64) -> f64 {
    let mut sim = AppSim::resume(world, script);
    assert_eq!(
        sim.script_error_count(),
        0,
        "the setup must not throw: {:?}",
        sim.last_script_error()
    );
    sim.set_script_step_budget(budget);
    sim.tick(STEP);
    assert!(
        sim.fuse_tripped(),
        "the cut must fuse, last error: {:?}",
        sim.last_script_error()
    );
    let line = sim.last_script_error().expect("the cut is reported in red");
    assert!(line.contains("step budget"), "{line}");
    sim.eval_script_f64("globalThis.calls").unwrap()
}

fn batch_charge_ratio(
    filter_zero: &str,
    filter_16: &str,
    filter_128: &str,
    call: &str,
) -> (f64, f64) {
    let source = |filter: &str| {
        format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.state(1);\n\
             engine.swarm.spawn(grunt, 0, 128, 0, 0);\n\
             globalThis.F = {filter};\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ {call}; globalThis.calls = i; }} }}"
        )
    };
    let base = runaway_calls_from(
        world_from(BIG_HEALTH_SCENE),
        &source(filter_zero),
        BATCH_BUDGET,
    );
    let calls16 = runaway_calls_from(
        world_from(BIG_HEALTH_SCENE),
        &source(filter_16),
        BATCH_BUDGET,
    );
    let calls128 = runaway_calls_from(
        world_from(BIG_HEALTH_SCENE),
        &source(filter_128),
        BATCH_BUDGET,
    );
    let inc16 = BATCH_BUDGET as f64 / calls16 - BATCH_BUDGET as f64 / base;
    let inc128 = BATCH_BUDGET as f64 / calls128 - BATCH_BUDGET as f64 / base;
    assert!(inc16 > 0.0 && inc128 > 0.0, "the batch charge must grow");
    (inc16, inc128)
}

#[test]
fn apply_and_hit_charge_steps_by_selected_member_count() {
    let filter_zero = "{ team: 0, circles: [[100000, 0, 1]], cap: 128 }";
    let filter_16 = "{ team: 0, circles: [[0, 0, 1000]], cap: 16 }";
    let filter_128 = "{ team: 0, circles: [[0, 0, 1000]], cap: 128 }";
    for (name, call) in [
        ("apply", "engine.swarm.apply(F, 1, 100)"),
        ("hit", "engine.swarm.hit(F, { damage: 1 })"),
    ] {
        let (inc16, inc128) = batch_charge_ratio(filter_zero, filter_16, filter_128, call);
        let ratio = inc16 / inc128;
        assert!(
            (0.08..0.20).contains(&ratio),
            "{name} 16/128 charge ratio {ratio} (inc16 {inc16}, inc128 {inc128})"
        );
    }
}

#[test]
fn events_and_lineage_charge_steps_by_returned_count() {
    const BUDGET: u64 = 1_000_000;
    let events_source = |count: usize| {
        format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             engine.swarm.spawn(grunt, 0, 1, 0, 0);\n\
             for (let i = 0; i < {count}; i++) engine.swarm.hit({{ team: 0 }}, {{ damage: 1 }});\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ engine.swarm.events(1); globalThis.calls = i; }} }}"
        )
    };
    let base = runaway_calls_from(world_from(BIG_HEALTH_SCENE), &events_source(0), BUDGET);
    let calls16 = runaway_calls_from(world_from(BIG_HEALTH_SCENE), &events_source(16), BUDGET);
    let calls128 = runaway_calls_from(world_from(BIG_HEALTH_SCENE), &events_source(128), BUDGET);
    let inc16 = BUDGET as f64 / calls16 - BUDGET as f64 / base;
    let inc128 = BUDGET as f64 / calls128 - BUDGET as f64 / base;
    let ratio = inc16 / inc128;
    assert!(
        (0.08..0.20).contains(&ratio),
        "events 16/128 charge ratio {ratio} (inc16 {inc16}, inc128 {inc128})"
    );

    let lineage_source = |count: usize| {
        format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             for (let i = 1; i <= {count}; i++) engine.swarm.variant(grunt, {{ speed: i }});\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ engine.swarm.lineage(grunt); globalThis.calls = i; }} }}"
        )
    };
    let base = runaway_calls_from(world_from(STATIC_SCENE), &lineage_source(0), BUDGET);
    let calls16 = runaway_calls_from(world_from(STATIC_SCENE), &lineage_source(16), BUDGET);
    let calls128 = runaway_calls_from(world_from(STATIC_SCENE), &lineage_source(128), BUDGET);
    let inc16 = BUDGET as f64 / calls16 - BUDGET as f64 / base;
    let inc128 = BUDGET as f64 / calls128 - BUDGET as f64 / base;
    let ratio = inc16 / inc128;
    assert!(
        (0.08..0.20).contains(&ratio),
        "lineage 16/128 charge ratio {ratio} (inc16 {inc16}, inc128 {inc128})"
    );
}

#[test]
fn batch_calls_keep_the_js_heap_and_entity_calls_flat() {
    let metrics = |count: u32, call: &str| -> (u64, u64) {
        let mut sim = AppSim::resume(
            world_from(BIG_HEALTH_SCENE),
            &format!(
                "globalThis.grunt = engine.find('Grunt');\n\
                 engine.swarm.state(1);\n\
                 engine.swarm.spawn(grunt, 0, {count}, 0, 0);\n\
                 globalThis.F = {{ team: 0 }};\n\
                 function update(dt) {{}}"
            ),
        );
        assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
        let _ = sim.take_script_metrics();
        let answer = sim.eval_script_f64(call).expect("the call answers");
        assert!(answer > 0.0, "{call} at {count} answered {answer}");
        let metrics = sim.take_script_metrics();
        (metrics.entity_calls, metrics.allocs)
    };
    for call in [
        "engine.swarm.apply(F, 1, 100)",
        "engine.swarm.hit(F, { damage: 1 })",
    ] {
        let (calls16, allocs16) = metrics(16, call);
        let (calls128, allocs128) = metrics(128, call);
        assert_eq!(calls16, 1, "{call}: one entity call at 16 members");
        assert_eq!(calls128, 1, "{call}: one entity call at 128 members");
        assert_eq!(
            allocs16, allocs128,
            "{call}: JS allocations do not grow with the member count"
        );
    }
}

#[test]
fn profile_and_lineage_reads_leave_the_world_untouched() {
    let mut sim = AppSim::resume(
        world_from(STATIC_SCENE),
        r#"
globalThis.grunt = engine.find("Grunt");
globalThis.v = engine.swarm.variant(grunt, { health: 50 });
engine.swarm.spawn(grunt, 0, 1, 0, 0);
function update(dt) {}
"#,
    );
    let before = world_hash(&sim);
    let count = sim.engine.borrow().entity_count();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.profile(grunt).health")
            .expect("profile reads"),
        100.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.profile(v).health")
            .expect("variant profile reads"),
        50.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.lineage(grunt).length")
            .expect("lineage reads"),
        1.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), count);
    assert_eq!(
        world_hash(&sim),
        before,
        "profile and lineage reads never move the digest"
    );
}
