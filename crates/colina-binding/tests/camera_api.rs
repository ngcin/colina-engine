//! `engine.camera.set` through the real QuickJS binding: shapes are checked
//! in JS, values in the engine, and the last valid target of a tick is the
//! one a host would apply. The queue is display data: it never moves the
//! state digest.

use colina_binding::{AppSim, STEP};
use colina_engine::state_hash;

fn sim(script: &str) -> AppSim {
    AppSim::boot_with_seed(script, colina_engine::DET_SEED)
}

#[test]
fn the_last_valid_target_of_a_tick_is_the_one_queued() {
    let mut sim = sim(r#"
function update(dt) {
  globalThis.first = engine.camera.set(10, 20, 2) ? 1 : 0;
  globalThis.second = engine.camera.set(30, 40) ? 1 : 0;
  globalThis.badCentre = engine.camera.set(NaN, 0, 1) ? 1 : 0;
  globalThis.badZoom = engine.camera.set(0, 0, 0) ? 1 : 0;
}
"#);
    sim.tick(STEP);
    for name in ["first", "second"] {
        assert_eq!(
            sim.eval_script_f64(name).unwrap(),
            1.0,
            "{name} is accepted"
        );
    }
    for name in ["badCentre", "badZoom"] {
        assert_eq!(sim.eval_script_f64(name).unwrap(), 0.0, "{name} is refused");
    }
    let target = sim
        .latest_script_camera()
        .expect("the tick latches the last valid call");
    assert_eq!(
        (target.center.x, target.center.y, target.zoom),
        (30.0, 40.0, None),
        "the last valid call wins and an omitted zoom stays absent"
    );
    assert_eq!(
        sim.draw_script_camera().map(|target| target.center.x),
        Some(30.0),
        "the first latched target reads exactly (no previous tick)"
    );
    assert_eq!(
        sim.engine.borrow_mut().take_camera_target(),
        None,
        "the tick loop already latched the target for the frame"
    );
    let lines = sim.engine.borrow_mut().drain_script_log();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines
        .iter()
        .all(|line| line.starts_with("engine.camera.set: requires")));
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = sim("function update(dt) {}");
    for (source, expected) in [
        ("engine.camera.set('10', 0)", "x must be a number"),
        ("engine.camera.set(0, '20')", "y must be a number"),
        ("engine.camera.set(0, 0, '2')", "zoom must be a number"),
    ] {
        let error = sim.eval_script(source).expect_err(source);
        assert!(error.contains(expected), "{source}: {error}");
    }
    assert_eq!(
        sim.latest_script_camera(),
        None,
        "a thrown call queues nothing"
    );
}

#[test]
fn camera_targets_do_not_enter_the_state_digest() {
    let script_with_camera = r#"
function update(dt) {
  engine.camera.set(dt * 100, dt * 50, 2);
}
"#;
    let mut with_camera = sim(script_with_camera);
    let mut without = sim("function update(dt) {}");
    for _ in 0..30 {
        with_camera.tick(STEP);
        without.tick(STEP);
    }
    let hashed = state_hash(with_camera.engine.borrow().world()).expect("the world hashes");
    let quiet = state_hash(without.engine.borrow().world()).expect("the world hashes");
    assert_eq!(hashed, quiet);
    assert!(
        with_camera.latest_script_camera().is_some(),
        "the camera write still reached the host latch"
    );
}
