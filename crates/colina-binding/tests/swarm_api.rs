//! `engine.swarm.spawn` / `engine.swarm.recycle` through the real QuickJS
//! binding: argument types are English throws, refused values answer `false`
//! with one log line and leave the world unchanged, recycling filters by team,
//! and both calls charge the watchdog linearly in their batch size without
//! growing the JS heap or the entity-call count.

use colina_binding::{AppSim, STEP};
use colina_engine::components::{SwarmMember, SwarmProfile, SwarmTally, SwarmVariant, Team};
use colina_engine::pick::resolve_handle;
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, EntityHandle, OrderSerial, PrefabLibrary, SceneNodeMeta,
    WORLD_SAVE_VERSION,
};

const SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 120, "health": 25, "damage": 3, "reach": 20,
         "attack_ticks": 6, "radius": 8, "separation": 16, "sight": 512
       }}}
  ]
}"#;

fn world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the swarm scene loads");
    world
}

const TWO_PROFILES_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 3,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 5, "damage": 3, "reach": 40,
         "attack_ticks": 2, "radius": 8, "separation": 0, "sight": 100
       }}},
    {"id": 2, "parent": null, "order": 1, "name": "Brute",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 5, "damage": 4, "reach": 40,
         "attack_ticks": 2, "radius": 8, "separation": 0, "sight": 100
       }}}
  ]
}"#;

fn two_profile_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(TWO_PROFILES_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the two-profile scene loads");
    world
}

fn sim() -> AppSim {
    AppSim::resume(
        world(),
        "globalThis.grunt = engine.find('Grunt');\nfunction update(dt) {}",
    )
}

fn two_profile_sim() -> AppSim {
    AppSim::resume(
        two_profile_world(),
        "globalThis.grunt = engine.find('Grunt');\nglobalThis.brute = engine.find('Brute');\nfunction update(dt) {}",
    )
}

fn world_hash(sim: &AppSim) -> String {
    state_hash(sim.engine.borrow().world())
        .expect("the swarm world hashes cleanly")
        .to_hex()
}

#[test]
fn spawn_builds_members_and_recycle_filters_by_team() {
    let mut sim = sim();
    let base = sim.engine.borrow().entity_count();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 4, 100, 100) ? 1 : 0")
            .expect("spawn answers a boolean"),
        1.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), base + 4);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 1, 3, 200, 100, 2, 10) ? 1 : 0")
            .expect("spawn with cols and gap answers a boolean"),
        1.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), base + 7);

    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle(0) ? 1 : 0")
            .expect("recycle answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.engine.borrow().entity_count(),
        base + 3,
        "team 0 is reaped, team 1 stays"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle(1) ? 1 : 0")
            .expect("recycle answers a boolean"),
        1.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), base);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle() ? 1 : 0")
            .expect("an empty recycle still answers true"),
        1.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), base);

    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 2, 0, 0) ? 1 : 0")
            .expect("spawn answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 1, 2, 0, 0) ? 1 : 0")
            .expect("spawn answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle() ? 1 : 0")
            .expect("recycle all answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.engine.borrow().entity_count(),
        base,
        "recycle() reaps both teams"
    );
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = sim();
    for (snippet, needle) in [
        (
            "engine.swarm.spawn('1', 0, 4, 0, 0)",
            "engine.swarm.spawn: profileId must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, '0', 4, 0, 0)",
            "engine.swarm.spawn: team must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, '4', 0, 0)",
            "engine.swarm.spawn: count must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, '0', 0)",
            "engine.swarm.spawn: x must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, null)",
            "engine.swarm.spawn: y must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, '2')",
            "engine.swarm.spawn: cols must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, null)",
            "engine.swarm.spawn: cols must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 2, '10')",
            "engine.swarm.spawn: gap must be a number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 2, null)",
            "engine.swarm.spawn: gap must be a number",
        ),
        (
            "engine.swarm.spawn(grunt + 0.5, 0, 4, 0, 0)",
            "engine.swarm.spawn: profileId must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0.5, 4, 0, 0)",
            "engine.swarm.spawn: team must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4.5, 0, 0)",
            "engine.swarm.spawn: count must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 0 / 0, 0, 0)",
            "engine.swarm.spawn: count must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 1 / 0, 0, 0)",
            "engine.swarm.spawn: count must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 9007199254740992, 0, 0)",
            "engine.swarm.spawn: count must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4294967296, 0, 0)",
            "engine.swarm.spawn: count must be at most 4294967295",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 1.5)",
            "engine.swarm.spawn: cols must be an integer",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 1 / 0)",
            "engine.swarm.spawn: cols must be an integer",
        ),
        (
            "engine.swarm.recycle('0')",
            "engine.swarm.recycle: team must be a number",
        ),
        (
            "engine.swarm.recycle(null)",
            "engine.swarm.recycle: team must be a number",
        ),
        (
            "engine.swarm.recycle(0.5)",
            "engine.swarm.recycle: team must be an integer",
        ),
        (
            "engine.swarm.recycle(1 / 0)",
            "engine.swarm.recycle: team must be an integer",
        ),
        (
            "engine.swarm.track('1')",
            "engine.swarm.track: profileId must be a number",
        ),
        (
            "engine.swarm.track(null)",
            "engine.swarm.track: profileId must be a number",
        ),
        (
            "engine.swarm.track(grunt + 0.5)",
            "engine.swarm.track: profileId must be an integer",
        ),
        (
            "engine.swarm.track(1 / 0)",
            "engine.swarm.track: profileId must be an integer",
        ),
        (
            "engine.swarm.track(0 / 0)",
            "engine.swarm.track: profileId must be an integer",
        ),
        (
            "engine.swarm.track(9007199254740992)",
            "engine.swarm.track: profileId must be an integer",
        ),
        (
            "engine.swarm.stats('1')",
            "engine.swarm.stats: profileId must be a number",
        ),
        (
            "engine.swarm.stats(null)",
            "engine.swarm.stats: profileId must be a number",
        ),
        (
            "engine.swarm.stats(grunt + 0.5)",
            "engine.swarm.stats: profileId must be an integer",
        ),
        (
            "engine.swarm.stats(1 / 0)",
            "engine.swarm.stats: profileId must be an integer",
        ),
        (
            "engine.swarm.stats(9007199254740992)",
            "engine.swarm.stats: profileId must be an integer",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
}

#[test]
fn event_limit_truncates_the_page_and_rejects_bad_limits() {
    let mut sim = AppSim::resume(
        world(),
        r#"
globalThis.grunt = engine.find("Grunt");
engine.swarm.spawn(grunt, 0, 1, 0, 0);
for (let i = 0; i < 5; i++) engine.swarm.hit({ team: 0 }, { damage: 1 });
function update(dt) {}
"#,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const p = engine.swarm.events(1, 2); \
             return p.events.length === 2 && p.next === 3 && p.dropped === 0 && \
               p.events[0].kind === 'damage' && p.events[0].profile === grunt ? 1 : 0; })()"
        )
        .expect("a limited page answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const a = engine.swarm.events(1); const b = engine.swarm.events(1, 1024); \
             return a.events.length === 5 && a.next === 6 && \
               JSON.stringify(a) === JSON.stringify(b) ? 1 : 0; })()"
        )
        .expect("the omitted limit keeps the full page"),
        1.0
    );
    for (snippet, needle) in [
        (
            "engine.swarm.events(1, 0)",
            "engine.swarm.events: limit must be a positive safe integer",
        ),
        (
            "engine.swarm.events(1, -1)",
            "engine.swarm.events: limit must be a positive safe integer",
        ),
        (
            "engine.swarm.events(1, 1.5)",
            "engine.swarm.events: limit must be a positive safe integer",
        ),
        (
            "engine.swarm.events(1, '2')",
            "engine.swarm.events: limit must be a positive safe integer",
        ),
        (
            "engine.swarm.events('1', 2)",
            "engine.swarm.events: cursor must be a non-negative safe integer",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
}

#[test]
fn refused_values_answer_false_with_one_log_line_and_leave_the_world_alone() {
    let mut sim = sim();
    sim.eval_script("globalThis.hero = engine.spawn('player', 0, 0);")
        .expect("the non-profile entity spawns");
    let _ = sim.drain_script_log();
    let before_entities = sim.engine.borrow().entity_count();
    let before_hash = world_hash(&sim);

    for (snippet, prefix, needle) in [
        (
            "engine.swarm.spawn(0, 0, 4, 0, 0)",
            "engine.swarm.spawn: ",
            "not live",
        ),
        (
            "engine.swarm.spawn(hero, 0, 4, 0, 0)",
            "engine.swarm.spawn: ",
            "no SwarmProfile",
        ),
        (
            "engine.swarm.spawn(grunt, 2, 4, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm team must be 0 or 1, got 2",
        ),
        (
            "engine.swarm.spawn(grunt, -1, 4, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm team must be 0 or 1, got -1",
        ),
        (
            "engine.swarm.spawn(grunt, 300, 4, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm team must be 0 or 1, got 300",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 0, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm count must be in 1..=65536, got 0",
        ),
        (
            "engine.swarm.spawn(grunt, 0, -1, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm count must be in 1..=65536, got -1",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 65537, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm count must be in 1..=65536, got 65537",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 0)",
            "engine.swarm.spawn: ",
            "swarm cols must be in 1..=4, got 0",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 5)",
            "engine.swarm.spawn: ",
            "swarm cols must be in 1..=4, got 5",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, -1)",
            "engine.swarm.spawn: ",
            "swarm cols must be in 1..=4, got -1",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 2, -1)",
            "engine.swarm.spawn: ",
            "swarm gap must be a non-negative finite number",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 1 / 0, 0)",
            "engine.swarm.spawn: ",
            "center",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0 / 0)",
            "engine.swarm.spawn: ",
            "center",
        ),
        (
            "engine.swarm.spawn(grunt, 0, 4, 0, 0, 2, 1 / 0)",
            "engine.swarm.spawn: ",
            "swarm gap must be a non-negative finite number",
        ),
        (
            "engine.swarm.recycle(2)",
            "engine.swarm.recycle: ",
            "swarm team must be 0 or 1, got 2",
        ),
        (
            "engine.swarm.recycle(-1)",
            "engine.swarm.recycle: ",
            "swarm team must be 0 or 1, got -1",
        ),
        ("engine.swarm.track(0)", "engine.swarm.track: ", "not live"),
        (
            "engine.swarm.track(hero)",
            "engine.swarm.track: ",
            "no SwarmProfile",
        ),
    ] {
        let accepted = sim
            .eval_script_f64(&format!("({snippet}) ? 1 : 0"))
            .unwrap_or_else(|error| panic!("{snippet}: {error}"));
        assert_eq!(accepted, 0.0, "{snippet} must answer false");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with(prefix) && lines[0].contains(needle),
            "{snippet}: {lines:?}"
        );
        assert_eq!(
            sim.engine.borrow().entity_count(),
            before_entities,
            "{snippet}: a refused call must not spawn or despawn"
        );
        assert_eq!(world_hash(&sim), before_hash, "{snippet}: digest changed");
    }
}

#[test]
fn a_profile_without_a_serial_is_refused_with_one_log_line() {
    let mut world = world();
    let profile =
        resolve_handle(world.world(), EntityHandle::Local(1)).expect("the profile node is live");
    world
        .world_mut()
        .entity_mut(profile)
        .remove::<OrderSerial>();
    let mut sim = AppSim::resume(
        world,
        "globalThis.grunt = engine.find('Grunt');\nfunction update(dt) {}",
    );
    let before = sim.engine.borrow().entity_count();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 4, 0, 0) ? 1 : 0")
            .expect("the refusal is an answer, not a throw"),
        0.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), before);
    let lines = sim.drain_script_log();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with("engine.swarm.spawn: ") && lines[0].contains("no OrderSerial"),
        "{lines:?}"
    );
}

#[test]
fn spawn_and_recycle_each_count_as_one_entity_call() {
    let mut sim = sim();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 12, 0, 0) ? 1 : 0")
            .expect("spawn answers a boolean"),
        1.0
    );
    assert_eq!(sim.take_script_metrics().entity_calls, 1);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(0, 0, 12, 0, 0) ? 1 : 0")
            .expect("a refused spawn answers a boolean"),
        0.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "a refused spawn still counts as one call"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle() ? 1 : 0")
            .expect("recycle answers a boolean"),
        1.0
    );
    assert_eq!(sim.take_script_metrics().entity_calls, 1);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.recycle(2) ? 1 : 0")
            .expect("a refused recycle answers a boolean"),
        0.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "a refused recycle still counts as one call"
    );
}

#[test]
fn swarm_stats_reports_seven_numbers_is_read_only_and_sees_the_first_beat() {
    let mut sim = sim();
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const s = engine.swarm.stats(); \
             const keys = ['live', 'live_team0', 'live_team1', 'beats', 'unresolved', \
               'candidate_tests', 'dropped']; \
             return Object.keys(s).length === keys.length && \
               keys.every((key) => typeof s[key] === 'number') ? 1 : 0; })()"
        )
        .expect("stats answers an object"),
        1.0,
        "stats returns seven number fields"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "stats is a read, not an entity call"
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 12, 0, 0) ? 1 : 0")
            .expect("spawn answers a boolean"),
        1.0
    );
    let _ = sim.take_script_metrics();
    for _ in 0..6 {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.eval_script_f64("engine.swarm.stats().live")
            .expect("stats answers live"),
        12.0,
        "the first beat sees the twelve spawned members"
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const s = engine.swarm.stats(); \
             return s.live_team0 === 12 && s.live_team1 === 0 ? 1 : 0; })()"
        )
        .expect("stats answers per-team live"),
        1.0,
        "team 0 holds all twelve members and team 1 none"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.stats().beats")
            .expect("stats answers beats"),
        1.0,
        "tick six runs the first beat"
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const a = engine.swarm.stats(); const b = engine.swarm.stats(); \
             return a.live === b.live && a.live_team0 === b.live_team0 && \
               a.live_team1 === b.live_team1 && a.beats === b.beats && \
               a.unresolved === b.unresolved && \
               a.candidate_tests === b.candidate_tests && a.dropped === b.dropped && \
               a.beats === 1 ? 1 : 0; })()"
        )
        .expect("two stats reads match"),
        1.0,
        "stats copies the meters without taking them"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "repeated stats reads never count as entity calls"
    );
}

#[test]
fn track_and_profile_stats_round_trip_without_disturbing_the_digest() {
    let mut sim = two_profile_sim();
    let untracked_hash = world_hash(&sim);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const s = engine.swarm.stats(grunt); \
             const keys = ['kills_team0', 'deaths_team0', 'leaks_team0', 'damage_team0', \
               'live_team0', 'hp_team0', 'kills_team1', 'deaths_team1', 'leaks_team1', \
               'damage_team1', 'live_team1', 'hp_team1']; \
             return Object.keys(s).length === keys.length && \
               keys.every((key) => typeof s[key] === 'number' && s[key] === 0) ? 1 : 0; })()"
        )
        .expect("profile stats answers an object"),
        1.0,
        "an untracked profile answers twelve zeros"
    );
    assert!(
        sim.drain_script_log().is_empty(),
        "reading an untracked profile logs nothing"
    );
    assert_eq!(
        world_hash(&sim),
        untracked_hash,
        "stats(profileId) never moves the world digest"
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(grunt) ? 1 : 0")
            .expect("track answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(brute) ? 1 : 0")
            .expect("track answers a boolean"),
        1.0
    );
    let tracked_hash = world_hash(&sim);
    assert_ne!(
        tracked_hash, untracked_hash,
        "tracking inserts the tally into the digest"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(grunt) ? 1 : 0")
            .expect("a second track answers a boolean"),
        1.0
    );
    assert_eq!(
        world_hash(&sim),
        tracked_hash,
        "tracking again is idempotent and leaves the digest alone"
    );
    assert!(sim.drain_script_log().is_empty(), "track logs nothing");

    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(grunt, 0, 1, 0, 0) ? 1 : 0")
            .expect("team 0 spawns"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(brute, 1, 1, 10, 0) ? 1 : 0")
            .expect("team 1 spawns"),
        1.0
    );
    for _ in 0..30 {
        sim.tick(STEP);
    }
    let read_stats = |sim: &mut AppSim| -> f64 {
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
             if (g.kills_team0 !== b.deaths_team1 || g.deaths_team0 !== b.kills_team1) return 0; \
             if (g.kills_team0 + g.kills_team1 + b.kills_team0 + b.kills_team1 !== 1) return 0; \
             if (!(g.damage_team0 > 0 && b.damage_team1 > 0)) return 0; \
             if (g.damage_team1 !== 0 || b.damage_team0 !== 0) return 0; \
             if (g.leaks_team0 !== 0 || g.leaks_team1 !== 0) return 0; \
             const s = engine.swarm.stats(); \
             return s.live === 1 && s.live_team0 + s.live_team1 === 1 ? 1 : 0; })()",
        )
        .expect("the stats expressions evaluate")
    };
    assert_eq!(
        read_stats(&mut sim),
        1.0,
        "kill/death tallies agree across teams and per-team live matches the survivor"
    );
    let before_counts = sim
        .eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
             return g.kills_team0 * 1000 + b.deaths_team1 * 100 + g.damage_team0 + b.damage_team1; })()",
        )
        .expect("the tallies add up");
    let digest_before_reads = world_hash(&sim);
    assert_eq!(read_stats(&mut sim), 1.0);
    assert_eq!(
        world_hash(&sim),
        digest_before_reads,
        "stats(profileId) leaves the world digest unchanged"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(grunt) ? 1 : 0")
            .expect("track answers a boolean after combat"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
             return g.kills_team0 * 1000 + b.deaths_team1 * 100 + g.damage_team0 + b.damage_team1; })()"
        )
        .expect("the tallies add up"),
        before_counts,
        "re-tracking a profile keeps its counts"
    );
    assert_eq!(
        world_hash(&sim),
        digest_before_reads,
        "only stats reads and an idempotent track ran"
    );
}

#[test]
fn track_counts_one_entity_call_and_profile_stats_count_none() {
    let mut sim = sim();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(grunt) ? 1 : 0")
            .expect("track answers a boolean"),
        1.0
    );
    assert_eq!(sim.take_script_metrics().entity_calls, 1);
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(grunt) ? 1 : 0")
            .expect("repeated track answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "a repeated track is still one entity call"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(0) ? 1 : 0")
            .expect("a refused track answers a boolean"),
        0.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "a refused track still counts as one call"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.stats(grunt).kills_team0")
            .expect("profile stats answers a number"),
        0.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "stats(profileId) is a read, not an entity call"
    );
}

fn spawn_allocs(count: u32) -> u64 {
    let mut sim = sim();
    sim.eval_script(&format!("globalThis.n = {count};"))
        .expect("sets n");
    let _ = sim.take_script_metrics();
    sim.eval_script("engine.swarm.spawn(grunt, 0, globalThis.n, 0, 0);")
        .expect("the spawn call runs");
    let metrics = sim.take_script_metrics();
    assert_eq!(metrics.entity_calls, 1, "one entity call for {count}");
    metrics.allocs
}

#[test]
fn allocs_do_not_grow_with_the_spawn_count() {
    assert_eq!(
        spawn_allocs(1),
        spawn_allocs(10_000),
        "the spawn passes scalars only, so the JS heap work is the same"
    );
}

fn runaway_calls(source: &str, budget: u64) -> f64 {
    let mut sim = AppSim::resume(world(), source);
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

#[test]
fn spawn_and_recycle_charge_steps_linearly_even_when_refused() {
    let script = |call: &str| {
        format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ {call}; globalThis.calls = i; }} }}"
        )
    };

    // A poll arrives every fixed slice of interpreter work, so the budget is
    // set high enough that a small per-call charge runs across several polls.
    const SPAWN_BUDGET: u64 = 5_000_000;
    let refused_100 = runaway_calls(&script("engine.swarm.spawn(0, 0, 100, 0, 0)"), SPAWN_BUDGET);
    let refused_1000 = runaway_calls(
        &script("engine.swarm.spawn(0, 0, 1000, 0, 0)"),
        SPAWN_BUDGET,
    );
    assert!(refused_1000 > 0.0, "the loop must have run");
    assert!(
        refused_100 > refused_1000 * 2.0,
        "count 1000 costs ten times count 100 per refused call: {refused_1000} vs {refused_100}"
    );

    const RECYCLE_BUDGET: u64 = 160_000;
    let refused_recycle = runaway_calls(&script("engine.swarm.recycle(2)"), RECYCLE_BUDGET);
    assert!(refused_recycle > 0.0);
    assert!(
        refused_recycle < 40_000.0,
        "a refused recycle still charges: {refused_recycle} calls"
    );

    let empty_recycle = runaway_calls(&script("engine.swarm.recycle()"), RECYCLE_BUDGET);
    let with_members = runaway_calls(
        "globalThis.grunt = engine.find('Grunt');\n\
         engine.swarm.spawn(grunt, 0, 2000, 0, 0);\n\
         function update(dt) { for (let i = 1; ; i++) { engine.swarm.recycle(0); globalThis.calls = i; } }",
        RECYCLE_BUDGET,
    );
    assert!(
        with_members > 0.0 && with_members < empty_recycle,
        "one call recycling 2000 members costs more than an empty call: {with_members} vs {empty_recycle}"
    );
    assert!(
        empty_recycle < 40_000.0,
        "an empty recycle still charges: {empty_recycle} calls"
    );
}

#[test]
fn refused_spawns_still_charge_the_base_step() {
    // Sixteen polls of 10k steps. One refused spawn costs about 8 interpreter
    // steps, so without the base charge this loop runs about 20k turns; with
    // the base charge the cut lands near 9k.
    const BUDGET: u64 = 160_000;
    const CEILING: f64 = 13_000.0;
    let rows: [(&str, &str); 2] = [
        ("count 0", "engine.swarm.spawn(grunt, 0, 0, 0, 0)"),
        ("negative count", "engine.swarm.spawn(grunt, 0, -4, 0, 0)"),
    ];
    for (name, call) in rows {
        let source = format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ {call}; globalThis.calls = i; }} }}"
        );
        let calls = runaway_calls(&source, BUDGET);
        assert!(calls > 0.0, "{name}: the loop must have run");
        assert!(
            calls < CEILING,
            "{name}: {calls} native calls before the cut, the base charge is missing"
        );
    }
}

#[test]
fn track_and_profile_stats_charge_their_structural_step() {
    // Sixteen polls of 10k steps. Each native call charges one base structural
    // step on top of the interpreter's loop work, so the cut lands well below
    // an unbounded no-charge loop.
    const BUDGET: u64 = 160_000;
    const CEILING: f64 = 13_500.0;
    for (name, call) in [
        ("profile stats", "engine.swarm.stats(grunt)"),
        ("track", "engine.swarm.track(grunt)"),
    ] {
        let source = format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ {call}; globalThis.calls = i; }} }}"
        );
        let calls = runaway_calls(&source, BUDGET);
        assert!(calls > 0.0, "{name}: the loop must have run");
        assert!(
            calls < CEILING,
            "{name}: {calls} native calls before the cut, the base charge is missing"
        );
    }
}

#[test]
fn a_single_max_spawn_fits_the_default_budget_and_two_in_one_callback_are_cut() {
    let source = |calls: usize| {
        format!(
            "globalThis.grunt = engine.find('Grunt');\n\
             function update(dt) {{\n\
               if (globalThis.done) return;\n\
               globalThis.done = 1;\n\
               for (let i = 0; i < {calls}; i++) engine.swarm.spawn(grunt, 0, 65536, 0, 0);\n\
               for (let i = 0; i < 10000; i++) {{}}\n\
             }}"
        )
    };
    let mut one = AppSim::resume(world(), &source(1));
    let base = one.engine.borrow().entity_count();
    one.tick(STEP);
    assert!(!one.fuse_tripped(), "{:?}", one.last_script_error());
    assert_eq!(
        one.engine.borrow().entity_count(),
        base + 65_536,
        "one max spawn creates its members"
    );

    let mut two = AppSim::resume(world(), &source(2));
    two.tick(STEP);
    assert!(
        two.fuse_tripped(),
        "two max spawns in one callback cross the default budget"
    );
    let line = two.last_script_error().expect("the cut is reported in red");
    assert!(line.contains("step budget"), "{line}");
}

#[test]
fn variant_round_trips_through_spawn_track_and_stats() {
    let mut sim = sim();
    let grunt = resolve_handle(sim.engine.borrow().world(), EntityHandle::Local(1))
        .expect("the profile node is live");
    let grunt_serial = sim
        .engine
        .borrow()
        .world()
        .get::<OrderSerial>(grunt)
        .expect("the profile node is keyed")
        .0;
    let before = sim.engine.borrow().entity_count();
    sim.eval_script("globalThis.v = engine.swarm.variant(grunt, { speed: 180, health: 30 });")
        .expect("variant answers an id");
    let id = sim.eval_script_f64("v").expect("the id reads back");
    assert!(id > 0.0);
    assert_eq!(sim.engine.borrow().entity_count(), before + 1);
    let variant_serial = {
        let engine = sim.engine.borrow();
        let world = engine.world();
        let variant = world
            .iter_entities()
            .find(|entity| entity.get::<SwarmVariant>().is_some())
            .expect("the variant exists");
        assert_eq!(
            variant.get::<SwarmVariant>().map(|value| value.base),
            Some(grunt_serial)
        );
        assert_eq!(
            variant.get::<SwarmProfile>().map(|profile| profile.speed),
            Some(180.0)
        );
        assert_eq!(
            variant.get::<SwarmProfile>().map(|profile| profile.health),
            Some(30.0)
        );
        assert_eq!(
            variant
                .get::<SwarmProfile>()
                .map(|profile| profile.attack_ticks),
            Some(6),
            "unset fields inherit the base profile"
        );
        let meta = variant
            .get::<SceneNodeMeta>()
            .expect("the variant carries meta");
        assert_eq!(meta.name, "SwarmVariant");
        assert!(meta.hidden && meta.locked && !meta.visible);
        assert!(variant.get::<Team>().is_none(), "a variant has no Team");
        variant
            .get::<OrderSerial>()
            .expect("the variant is keyed")
            .0
    };
    assert!(
        sim.drain_script_log().is_empty(),
        "a successful variant logs nothing"
    );

    let digest = world_hash(&sim);
    let count = sim.engine.borrow().entity_count();
    sim.eval_script("globalThis.same = engine.swarm.variant(grunt, { speed: 180, health: 30 });")
        .expect("the repeated call answers");
    assert_eq!(
        sim.eval_script_f64("same === v ? 1 : 0")
            .expect("ids compare"),
        1.0,
        "the same resolved variant answers the same entity id"
    );
    assert_eq!(
        sim.engine.borrow().entity_count(),
        count,
        "the idempotent call adds no entity"
    );
    assert_eq!(
        world_hash(&sim),
        digest,
        "the idempotent call leaves the digest alone"
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.variant(grunt) > 0 ? 1 : 0")
            .expect("an override-free variant answers"),
        1.0
    );
    assert_eq!(
        sim.engine.borrow().entity_count(),
        count + 1,
        "different resolved fields create a second variant"
    );

    let _ = sim.take_script_metrics();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.spawn(v, 0, 3, 10, 10) ? 1 : 0")
            .expect("spawn accepts the variant id"),
        1.0
    );
    assert_eq!(sim.take_script_metrics().entity_calls, 1);
    {
        let engine = sim.engine.borrow();
        let spawned: Vec<f32> = engine
            .world()
            .iter_entities()
            .filter_map(|entity| {
                let member = entity.get::<SwarmMember>()?;
                (member.profile == variant_serial).then_some(member.hp)
            })
            .collect();
        assert_eq!(
            spawned,
            vec![30.0, 30.0, 30.0],
            "members spawned from the variant carry its serial and health"
        );
    }
    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(v) ? 1 : 0")
            .expect("track accepts the variant id"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.stats(v).kills_team0")
            .expect("stats accepts the variant id"),
        0.0
    );

    sim.eval_script("globalThis.child = engine.swarm.variant(v, { damage: 9 });")
        .expect("a variant can base another variant");
    assert_eq!(
        sim.eval_script_f64("child > 0 && child !== v ? 1 : 0")
            .expect("the child is a separate node"),
        1.0
    );
    {
        let engine = sim.engine.borrow();
        let child = engine
            .world()
            .iter_entities()
            .find(|entity| {
                entity
                    .get::<SwarmProfile>()
                    .is_some_and(|profile| profile.speed == 180.0 && profile.damage == 9.0)
            })
            .expect("the child variant exists");
        assert_eq!(
            child.get::<SwarmVariant>().map(|value| value.base),
            Some(variant_serial),
            "the child records the variant's own serial as its base"
        );
    }
    assert!(sim.drain_script_log().is_empty());
}

#[test]
fn variant_is_recovered_after_a_save_load_without_growing_the_world() {
    let mut sim = AppSim::resume(
        world(),
        "globalThis.grunt = engine.find('Grunt');\n\
         globalThis.v = engine.swarm.variant(grunt, { speed: 150 });\n\
         engine.swarm.track(v);\n\
         function update(dt) {}",
    );
    let id = sim.eval_script_f64("v").expect("the variant id reads back");
    assert!(id > 0.0);
    let variant = sim
        .engine
        .borrow()
        .world()
        .iter_entities()
        .find(|entity| entity.get::<SwarmVariant>().is_some())
        .expect("the variant exists")
        .id();
    {
        let mut engine = sim.engine.borrow_mut();
        let mut tally = engine
            .world_mut()
            .get_mut::<SwarmTally>(variant)
            .expect("the variant is tracked");
        tally.kills = [4, 1];
        tally.damage = [12.5, 3.0];
    }
    let body = sim.engine.borrow().save_body().expect("the world saves");
    let count = sim.engine.borrow().entity_count();
    let digest = world_hash(&sim);
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(
        state_hash(restored.world())
            .expect("the restored world hashes")
            .to_hex(),
        digest
    );

    let mut resumed = AppSim::resume(
        restored,
        "globalThis.grunt = engine.find('Grunt');\n\
         globalThis.v2 = engine.swarm.variant(grunt, { speed: 150 });\n\
         function update(dt) {}",
    );
    let v2 = resumed
        .eval_script_f64("v2")
        .expect("the recovered variant id reads back");
    assert!(v2 > 0.0);
    assert_eq!(
        resumed.engine.borrow().entity_count(),
        count,
        "recovering the variant does not grow the world"
    );
    assert_eq!(
        world_hash(&resumed),
        digest,
        "recovering the variant leaves the digest alone"
    );
    assert!(resumed.drain_script_log().is_empty());
    assert_eq!(
        resumed
            .eval_script_f64("engine.swarm.stats(v2).kills_team0")
            .expect("stats accepts the recovered id"),
        4.0,
        "the saved tally is still reachable through the recovered variant"
    );
    assert_eq!(
        resumed
            .eval_script_f64("engine.swarm.stats(v2).kills_team1")
            .expect("stats accepts the recovered id"),
        1.0
    );
    assert_eq!(
        resumed
            .eval_script_f64("engine.swarm.stats(v2).damage_team0")
            .expect("stats accepts the recovered id"),
        12.5
    );
    {
        let engine = resumed.engine.borrow();
        let world = engine.world();
        let grunt = resolve_handle(world, EntityHandle::Local(1)).expect("Grunt is live");
        let grunt_serial = world
            .get::<OrderSerial>(grunt)
            .expect("Grunt keeps its serial")
            .0;
        let base = world
            .iter_entities()
            .find_map(|entity| {
                entity
                    .get::<SwarmVariant>()
                    .map(|variant| variant.base)
                    .filter(|_| entity.get::<SwarmProfile>().is_some())
            })
            .expect("the restored variant exists");
        assert_eq!(
            base, grunt_serial,
            "the variant's base serial survives the load"
        );
    }
}

#[test]
fn variant_argument_types_throw_english_errors() {
    let mut sim = sim();
    let count = sim.engine.borrow().entity_count();
    let digest = world_hash(&sim);
    for (snippet, needle) in [
        (
            "engine.swarm.variant('1')",
            "engine.swarm.variant: baseId must be a number",
        ),
        (
            "engine.swarm.variant(null)",
            "engine.swarm.variant: baseId must be a number",
        ),
        (
            "engine.swarm.variant(grunt + 0.5)",
            "engine.swarm.variant: baseId must be an integer",
        ),
        (
            "engine.swarm.variant(0 / 0)",
            "engine.swarm.variant: baseId must be an integer",
        ),
        (
            "engine.swarm.variant(1 / 0)",
            "engine.swarm.variant: baseId must be an integer",
        ),
        (
            "engine.swarm.variant(9007199254740992)",
            "engine.swarm.variant: baseId must be an integer",
        ),
        (
            "engine.swarm.variant(grunt, null)",
            "engine.swarm.variant: overrides must be an object",
        ),
        (
            "engine.swarm.variant(grunt, [])",
            "engine.swarm.variant: overrides must be an object",
        ),
        (
            "engine.swarm.variant(grunt, 'speed')",
            "engine.swarm.variant: overrides must be an object",
        ),
        (
            "engine.swarm.variant(grunt, 4)",
            "engine.swarm.variant: overrides must be an object",
        ),
        (
            "engine.swarm.variant(grunt, { caster: 1 })",
            "engine.swarm.variant: unknown override field 'caster'",
        ),
        (
            "engine.swarm.variant(grunt, { speed: 'x' })",
            "engine.swarm.variant: speed must be a number",
        ),
        (
            "engine.swarm.variant(grunt, { speed: null })",
            "engine.swarm.variant: speed must be a number",
        ),
        (
            "engine.swarm.variant(grunt, { health: true })",
            "engine.swarm.variant: health must be a number",
        ),
        (
            "engine.swarm.variant(grunt, { attack_ticks: 1.5 })",
            "engine.swarm.variant: attack_ticks must be an integer",
        ),
        (
            "engine.swarm.variant(grunt, { attack_ticks: '6' })",
            "engine.swarm.variant: attack_ticks must be a number",
        ),
        (
            "engine.swarm.variant(grunt, { attack_ticks: 0 / 0 })",
            "engine.swarm.variant: attack_ticks must be an integer",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "a type throw never reaches the engine call counter"
    );
    assert_eq!(sim.engine.borrow().entity_count(), count);
    assert_eq!(
        world_hash(&sim),
        digest,
        "type throws leave the world digest untouched"
    );
}

#[test]
fn refused_variant_values_answer_zero_with_one_log_line_and_leave_the_world_alone() {
    let mut sim = sim();
    sim.eval_script("globalThis.hero = engine.spawn('player', 0, 0);")
        .expect("the non-profile entity spawns");
    let _ = sim.drain_script_log();
    let before_count = sim.engine.borrow().entity_count();
    let before_hash = world_hash(&sim);
    for (snippet, needle) in [
        ("engine.swarm.variant(0)", "not live"),
        ("engine.swarm.variant(hero)", "no SwarmProfile"),
        (
            "engine.swarm.variant(grunt, { speed: -1 })",
            "SwarmProfile.speed",
        ),
        (
            "engine.swarm.variant(grunt, { speed: 2001 })",
            "SwarmProfile.speed",
        ),
        (
            "engine.swarm.variant(grunt, { attack_ticks: 0 })",
            "SwarmProfile.attack_ticks",
        ),
        (
            "engine.swarm.variant(grunt, { attack_ticks: 65536 })",
            "SwarmProfile.attack_ticks",
        ),
        (
            "engine.swarm.variant(grunt, { radius: 0 })",
            "SwarmProfile.radius",
        ),
        (
            "engine.swarm.variant(grunt, { sight: 1025 })",
            "SwarmProfile.sight",
        ),
        (
            "engine.swarm.variant(grunt, { speed: 0 / 0 })",
            "must be a number",
        ),
    ] {
        let answer = sim
            .eval_script_f64(snippet)
            .unwrap_or_else(|error| panic!("{snippet}: {error}"));
        assert_eq!(answer, 0.0, "{snippet} must answer 0");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with("engine.swarm.variant: ") && lines[0].contains(needle),
            "{snippet}: {lines:?}"
        );
        assert_eq!(
            sim.engine.borrow().entity_count(),
            before_count,
            "{snippet}: a refused call must not spawn or despawn"
        );
        assert_eq!(world_hash(&sim), before_hash, "{snippet}: digest changed");
    }
}

#[test]
fn a_variant_base_without_a_serial_is_refused_with_one_log_line() {
    let mut world = world();
    let profile =
        resolve_handle(world.world(), EntityHandle::Local(1)).expect("the profile node is live");
    world
        .world_mut()
        .entity_mut(profile)
        .remove::<OrderSerial>();
    let mut sim = AppSim::resume(
        world,
        "globalThis.grunt = engine.find('Grunt');\nfunction update(dt) {}",
    );
    let before = sim.engine.borrow().entity_count();
    assert_eq!(
        sim.eval_script_f64("engine.swarm.variant(grunt)")
            .expect("the refusal is an answer, not a throw"),
        0.0
    );
    assert_eq!(sim.engine.borrow().entity_count(), before);
    let lines = sim.drain_script_log();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with("engine.swarm.variant: ") && lines[0].contains("no OrderSerial"),
        "{lines:?}"
    );
}

#[test]
fn variant_counts_one_entity_call_and_charges_its_structural_step() {
    let mut sim = sim();
    let _ = sim.take_script_metrics();
    assert!(
        sim.eval_script_f64("engine.swarm.variant(grunt, { speed: 120 })")
            .expect("the variant answers an id")
            > 0.0
    );
    assert_eq!(sim.take_script_metrics().entity_calls, 1);
    assert!(
        sim.eval_script_f64("engine.swarm.variant(grunt, { speed: 120 })")
            .expect("the repeated call answers an id")
            > 0.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "an idempotent call is still one entity call"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.variant(0)")
            .expect("a refused variant answers 0"),
        0.0
    );
    let _ = sim.drain_script_log();
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "a refused variant still counts as one call"
    );
    assert_eq!(
        sim.eval_script_f64("engine.swarm.variant(grunt, { speed: 0 / 0 })")
            .expect("a malformed override refusal answers 0"),
        0.0
    );
    let _ = sim.drain_script_log();
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "an override JSON refusal still counts as one call"
    );
    let error = sim
        .eval_script("engine.swarm.variant(grunt + 0.5)")
        .expect_err("a fractional baseId throws");
    assert!(error.contains("baseId must be an integer"), "{error}");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "a native type throw happens before the entity call"
    );
}

#[test]
fn variant_calls_charge_the_base_structural_step() {
    const BUDGET: u64 = 160_000;
    const CEILING: f64 = 13_500.0;
    let source = "globalThis.grunt = engine.find('Grunt');\n\
         function update(dt) { for (let i = 1; ; i++) { engine.swarm.variant(grunt); globalThis.calls = i; } }";
    let calls = runaway_calls(source, BUDGET);
    assert!(calls > 0.0, "the loop must have run");
    assert!(
        calls < CEILING,
        "{calls} native calls before the cut, the base charge is missing"
    );

    const THROW_CEILING: f64 = 20_000.0;
    let throw_source = "globalThis.grunt = engine.find('Grunt');\n\
         function update(dt) { for (let i = 1; ; i++) { try { engine.swarm.variant(grunt + 0.5); } catch (e) {} globalThis.calls = i; } }";
    let calls = runaway_calls(throw_source, BUDGET);
    assert!(calls > 0.0, "the throw loop must have run");
    assert!(
        calls < THROW_CEILING,
        "{calls} native calls before the cut, a native type throw must still charge the base step"
    );
}

#[test]
fn variant_accepts_combat_overrides_and_rejects_bad_types() {
    let mut sim = sim();
    let count = sim.engine.borrow().entity_count();
    sim.eval_script(
        "globalThis.v = engine.swarm.variant(grunt, { splash: 60, damage_type: 2, armor: 1, leak_damage: 1.5, leak_x: 340 });",
    )
    .expect("the combat variant answers an id");
    let id = sim.eval_script_f64("v").expect("the id reads back");
    assert!(id > 0.0);
    assert_eq!(sim.engine.borrow().entity_count(), count + 1);
    {
        let engine = sim.engine.borrow();
        let variant = engine
            .world()
            .iter_entities()
            .find(|entity| entity.get::<SwarmVariant>().is_some())
            .expect("the variant exists");
        let profile = variant
            .get::<SwarmProfile>()
            .expect("the variant carries a profile");
        assert_eq!(profile.splash, 60.0);
        assert_eq!(profile.damage_type, 2);
        assert_eq!(profile.armor, 1);
        assert_eq!(profile.leak_damage, 1.5);
        assert_eq!(profile.leak_x, 340.0);
        assert_eq!(profile.speed, 120.0, "unset base fields inherit");
        assert_eq!(profile.attack_ticks, 6);
    }
    assert!(
        sim.drain_script_log().is_empty(),
        "a successful combat variant logs nothing"
    );
    let digest = world_hash(&sim);
    assert_eq!(
        sim.eval_script_f64(
            "engine.swarm.variant(grunt, { splash: 60, damage_type: 2, armor: 1, leak_damage: 1.5, leak_x: 340 }) === v ? 1 : 0"
        )
        .expect("ids compare"),
        1.0,
        "the same resolved combat fields answer the same entity id"
    );
    assert_eq!(world_hash(&sim), digest);

    for (snippet, needle) in [
        (
            "engine.swarm.variant(grunt, { damage_type: 1.5 })",
            "engine.swarm.variant: damage_type must be an integer",
        ),
        (
            "engine.swarm.variant(grunt, { armor: 2.5 })",
            "engine.swarm.variant: armor must be an integer",
        ),
        (
            "engine.swarm.variant(grunt, { armor: 1 / 0 })",
            "engine.swarm.variant: armor must be an integer",
        ),
        (
            "engine.swarm.variant(grunt, { damage_type: '2' })",
            "engine.swarm.variant: damage_type must be a number",
        ),
        (
            "engine.swarm.variant(grunt, { splash: 60, caster: 1 })",
            "engine.swarm.variant: unknown override field 'caster'",
        ),
        (
            "engine.swarm.variant(grunt, { leak_x: null })",
            "engine.swarm.variant: leak_x must be a number",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.engine.borrow().entity_count(),
        count + 1,
        "type throws spawn nothing"
    );
    assert_eq!(
        world_hash(&sim),
        digest,
        "type throws leave the world digest untouched"
    );

    for (snippet, needle) in [
        (
            "engine.swarm.variant(grunt, { splash: 129 })",
            "SwarmProfile.splash",
        ),
        (
            "engine.swarm.variant(grunt, { damage_type: 4 })",
            "SwarmProfile.damage_type",
        ),
        (
            "engine.swarm.variant(grunt, { armor: 4 })",
            "SwarmProfile.armor",
        ),
        (
            "engine.swarm.variant(grunt, { leak_damage: -1 })",
            "SwarmProfile.leak_damage",
        ),
        (
            "engine.swarm.variant(grunt, { leak_x: 1000001 })",
            "SwarmProfile.leak_x",
        ),
    ] {
        let answer = sim
            .eval_script_f64(snippet)
            .unwrap_or_else(|error| panic!("{snippet}: {error}"));
        assert_eq!(answer, 0.0, "{snippet} must answer 0");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with("engine.swarm.variant: ") && lines[0].contains(needle),
            "{snippet}: {lines:?}"
        );
        assert_eq!(sim.engine.borrow().entity_count(), count + 1, "{snippet}");
        assert_eq!(world_hash(&sim), digest, "{snippet}: digest changed");
    }
}

#[test]
fn profile_stats_live_readings_split_teams_profiles_and_track_next_tick() {
    let mut sim = two_profile_sim();
    assert_eq!(
        sim.eval_script_f64(
            "(() => { \
               if (!engine.swarm.track(grunt)) return 0; \
               if (!engine.swarm.spawn(grunt, 0, 3, 0, 0)) return 0; \
               if (!engine.swarm.spawn(grunt, 1, 1, 1000, 0)) return 0; \
               if (!engine.swarm.spawn(brute, 1, 2, 2000, 0)) return 0; \
               return 1; })()"
        )
        .expect("the setup calls answer true"),
        1.0
    );
    let _ = sim.drain_script_log();
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); \
               return g.live_team0 === 3 && g.hp_team0 === 15 && \
                 g.live_team1 === 1 && g.hp_team1 === 5 ? 1 : 0; })()"
        )
        .expect("grunt stats read"),
        1.0,
        "grunt splits both teams at full health"
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const b = engine.swarm.stats(brute); \
               const keys = Object.keys(b); \
               return keys.length === 12 && \
                 keys.every((key) => typeof b[key] === 'number' && b[key] === 0) ? 1 : 0; })()"
        )
        .expect("brute stats read"),
        1.0,
        "an untracked profile with live members answers all zeros"
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const s = engine.swarm.stats(0); \
               return Object.keys(s).every((key) => s[key] === 0) ? 1 : 0; })()"
        )
        .expect("unknown profile stats read"),
        1.0,
        "an unknown profile answers all zeros"
    );

    assert_eq!(
        sim.eval_script_f64("engine.swarm.track(brute) ? 1 : 0")
            .expect("brute tracks"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const b = engine.swarm.stats(brute); \
               return b.live_team0 === 0 && b.hp_team0 === 0 && \
                 b.live_team1 === 0 && b.hp_team1 === 0 ? 1 : 0; })()"
        )
        .expect("brute stats read after track"),
        1.0,
        "tracking alone waits for the next tick"
    );
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
               return g.live_team0 === 3 && g.hp_team0 === 15 && \
                 g.live_team1 === 1 && g.hp_team1 === 5 && \
                 b.live_team0 === 0 && b.hp_team0 === 0 && \
                 b.live_team1 === 2 && b.hp_team1 === 10 ? 1 : 0; })()"
        )
        .expect("both profiles read"),
        1.0,
        "the next tick after track fills brute readings and profiles stay apart"
    );
    assert!(
        sim.drain_script_log().is_empty(),
        "the stats reads log nothing"
    );
}

#[test]
fn profile_stats_live_readings_follow_hits_and_reaping() {
    let mut sim = two_profile_sim();
    assert_eq!(
        sim.eval_script_f64(
            "(() => { \
               if (!engine.swarm.track(grunt) || !engine.swarm.track(brute)) return 0; \
               if (!engine.swarm.spawn(grunt, 0, 1, 0, 0)) return 0; \
               if (!engine.swarm.spawn(brute, 1, 1, 10, 0)) return 0; \
               return 1; })()"
        )
        .expect("the setup calls answer true"),
        1.0
    );
    let _ = sim.drain_script_log();
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
               return g.live_team0 === 1 && g.hp_team0 === 5 && \
                 b.live_team1 === 1 && b.hp_team1 === 5 ? 1 : 0; })()"
        )
        .expect("full health read"),
        1.0,
        "both profiles start at full health"
    );
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
               return g.live_team0 === 1 && g.hp_team0 === 5 && \
                 b.live_team1 === 1 && b.hp_team1 === 2 ? 1 : 0; })()"
        )
        .expect("hit read"),
        1.0,
        "the first hit lowers the victim health sum without dropping live"
    );
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
               return g.live_team0 === 1 && g.hp_team0 === 1 && \
                 b.live_team1 === 1 && b.hp_team1 === 2 ? 1 : 0; })()"
        )
        .expect("counter-hit read"),
        1.0,
        "the counter-hit lowers the attacker health sum"
    );
    for _ in 0..14 {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const g = engine.swarm.stats(grunt); const b = engine.swarm.stats(brute); \
               return g.live_team0 === 1 && g.hp_team0 === 1 && g.kills_team0 === 1 && \
                 b.live_team1 === 0 && b.hp_team1 === 0 && b.deaths_team1 === 1 ? 1 : 0; })()"
        )
        .expect("reap read"),
        1.0,
        "the reaped victim drops out of live and health"
    );
}

#[test]
fn profile_stats_reads_are_stable_within_a_frame_and_never_scan_members() {
    let mut sim = two_profile_sim();
    assert_eq!(
        sim.eval_script_f64(
            "(() => { \
               if (!engine.swarm.track(grunt) || !engine.swarm.track(brute)) return 0; \
               if (!engine.swarm.spawn(grunt, 0, 3, 0, 0)) return 0; \
               if (!engine.swarm.spawn(brute, 1, 2, 60, 0)) return 0; \
               return 1; })()"
        )
        .expect("the setup calls answer true"),
        1.0
    );
    let _ = sim.drain_script_log();
    for _ in 0..6 {
        sim.tick(STEP);
    }
    let digest = world_hash(&sim);
    let _ = sim.take_script_metrics();
    let read = "(() => { \
        const before = engine.swarm.stats().candidate_tests; \
        const a = engine.swarm.stats(grunt); \
        const b = engine.swarm.stats(grunt); \
        const c = engine.swarm.stats(grunt); \
        const d = engine.swarm.stats(brute); \
        const after = engine.swarm.stats().candidate_tests; \
        const same = (x, y) => x.kills_team0 === y.kills_team0 && \
          x.deaths_team0 === y.deaths_team0 && x.leaks_team0 === y.leaks_team0 && \
          x.damage_team0 === y.damage_team0 && x.live_team0 === y.live_team0 && \
          x.hp_team0 === y.hp_team0 && x.kills_team1 === y.kills_team1 && \
          x.deaths_team1 === y.deaths_team1 && x.leaks_team1 === y.leaks_team1 && \
          x.damage_team1 === y.damage_team1 && x.live_team1 === y.live_team1 && \
          x.hp_team1 === y.hp_team1; \
        if (!(before > 0) || before !== after) return 0; \
        if (!same(a, b) || !same(a, c)) return 0; \
        if (a.live_team0 !== 3 || a.hp_team0 !== 15 || \
            a.live_team1 !== 0 || a.hp_team1 !== 0) return 0; \
        if (d.live_team0 !== 0 || d.hp_team0 !== 0 || \
            d.live_team1 !== 2 || d.hp_team1 !== 10) return 0; \
        return 1; })()";
    assert_eq!(
        sim.eval_script_f64(read)
            .expect("the stats expression reads"),
        1.0,
        "repeated same-frame reads match and leave candidate_tests alone"
    );
    assert_eq!(
        world_hash(&sim),
        digest,
        "stats(profileId) leaves the world digest unchanged"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "profile stats reads are not entity calls regardless of member count"
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { engine.swarm.track(grunt); engine.swarm.track(grunt); return 1; })()"
        )
        .expect("two track calls run"),
        1.0
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        2,
        "two track calls count two entity calls, not the three members"
    );
}

fn profile_stats_allocs(count: u32) -> u64 {
    let mut sim = sim();
    sim.eval_script(&format!("globalThis.n = {count};"))
        .expect("sets n");
    sim.eval_script("engine.swarm.track(grunt);")
        .expect("the profile tracks");
    sim.eval_script("engine.swarm.spawn(grunt, 0, globalThis.n, 0, 0);")
        .expect("the spawn call runs");
    sim.tick(STEP);
    let _ = sim.take_script_metrics();
    sim.eval_script("engine.swarm.stats(grunt);")
        .expect("the stats call runs");
    let metrics = sim.take_script_metrics();
    assert_eq!(metrics.entity_calls, 0, "one stats read for {count}");
    metrics.allocs
}

#[test]
fn profile_stats_allocs_do_not_grow_with_the_member_count() {
    assert_eq!(
        profile_stats_allocs(1),
        profile_stats_allocs(10_000),
        "the stats read copies a fixed table, so the JS heap work is the same"
    );
}
