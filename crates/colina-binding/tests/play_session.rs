//! Play session start (`AppSim::resume`): a fresh script context on an
//! existing world. Exit criteria: the world arrives as given (`init` is not
//! called a second time), `update` runs on the new context, script state
//! starts clean, a failing session script is reported, never swallowed, and a
//! session on a snapshot never reaches the world the snapshot came from.

use colina_binding::{AppSim, STEP};
use colina_engine::{state_hash, AssetGuid, EngineWorld, PrefabLibrary, DEFAULT_SEED};

const SCENE: &str = include_str!("../../colina-engine/tests/fixtures/nodes.scene");

/// `init` adds a monster; `update` counts its ticks and records whether it
/// can see a global of another context.
const SCRIPT: &str = r#"
function init() { engine.spawn("monster", 0, 0); }
function update(dt) {
    globalThis.ticks = (globalThis.ticks ?? 0) + 1;
    globalThis.sawLeftover = typeof leftover === "undefined" ? 0 : 1;
}
"#;

fn world() -> EngineWorld {
    let mut world = EngineWorld::with_seed(DEFAULT_SEED);
    world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the fixture loads");
    world
}

#[test]
fn resume_keeps_the_world_and_does_not_run_init_again() {
    let entities = world().entity_count();
    let sim = AppSim::resume(world(), SCRIPT);
    assert_eq!(
        sim.entities(),
        entities,
        "init must not compose the world a second time"
    );
    assert_eq!(sim.script_error_count(), 0, "the script evaluates cleanly");
    assert!(sim.script_available());
}

#[test]
fn update_runs_on_the_fresh_context() {
    let mut sim = AppSim::resume(world(), SCRIPT);
    assert_eq!(sim.eval_script_f64("globalThis.ticks ?? 0").unwrap(), 0.0);
    sim.tick(STEP);
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("globalThis.ticks ?? 0").unwrap(), 2.0);
}

#[test]
fn script_state_starts_clean() {
    // one context leaves a global behind; the next context never saw it
    let mut first = AppSim::resume(world(), SCRIPT);
    first
        .eval_script("globalThis.leftover = 41;")
        .expect("the REPL accepts the assignment");
    let mut session = AppSim::resume(world(), SCRIPT);
    session.tick(STEP);
    session.tick(STEP);
    assert_eq!(
        session.eval_script_f64("globalThis.sawLeftover").unwrap(),
        0.0
    );
    // the session is its own context: the first one keeps its state
    assert_eq!(first.eval_script_f64("leftover").unwrap(), 41.0);
    first.tick(STEP);
    assert_eq!(
        first.eval_script_f64("globalThis.sawLeftover").unwrap(),
        1.0
    );
}

#[test]
fn a_failing_session_script_is_reported_not_swallowed() {
    let sim = AppSim::resume(world(), "throw new Error('session boom');");
    assert_eq!(sim.script_error_count(), 1);
    assert!(sim
        .last_script_error()
        .expect("the failure is recorded")
        .contains("session boom"));
    assert!(sim.script_available(), "the runtime itself stays up");
}

#[test]
fn a_session_on_a_snapshot_never_reaches_the_source_world() {
    let source = world();
    let before = state_hash(source.world()).expect("the source hashes");
    let mut session = AppSim::resume(
        source.snapshot_world().expect("the source snapshots"),
        SCRIPT,
    );
    for _ in 0..5 {
        session.tick(STEP);
    }
    // the session's script spawns through its own context and engine
    session
        .eval_script("engine.spawn('monster', 5, 5); globalThis.moved = true;")
        .expect("the session script runs");
    assert!(session.entities() > source.entity_count());
    assert_eq!(
        state_hash(source.world()).expect("the source still hashes"),
        before,
        "the world the snapshot came from is untouched"
    );
}
