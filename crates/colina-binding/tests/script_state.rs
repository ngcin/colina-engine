//! Declarative script state through the real QuickJS binding: typed accessors,
//! hot-reload preservation, digest participation and the per-frame meters.

use std::cell::Cell;
use std::rc::Rc;

use colina_binding::{AppSim, STEP};
use colina_engine::state_hash;

const DECLARE: &str =
    "globalThis.S = engine.state.declare({ gold: 0, level: 1, title: 'run', muted: false });";

fn digest(sim: &AppSim) -> String {
    state_hash(sim.engine.borrow().world())
        .expect("the fixture hashes cleanly")
        .to_hex()
}

#[test]
fn accessors_read_and_write_each_declared_kind() {
    let mut sim = AppSim::boot(DECLARE);
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 0.0);
    sim.eval_script("S.gold = 7.5; S.level += 1; S.title = 'arena'; S.muted = true;")
        .expect("typed writes");
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 7.5);
    assert_eq!(sim.eval_script_f64("S.level").unwrap(), 2.0);
    assert_eq!(
        sim.eval_script_f64("S.title === 'arena' ? 1 : 0").unwrap(),
        1.0
    );
    assert_eq!(sim.eval_script_f64("S.muted ? 1 : 0").unwrap(), 1.0);
}

#[test]
fn a_reload_keeps_values_and_a_kind_change_leaves_the_old_script() {
    let source = "globalThis.S = engine.state.declare({ gold: 0 });\n\
                  function update(dt) { S.gold = S.gold + 1; }";
    let mut sim = AppSim::boot(source);
    for _ in 0..3 {
        sim.tick(STEP);
    }
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 3.0);

    sim.reload_script(source).expect("same schema reloads");
    assert_eq!(
        sim.eval_script_f64("S.gold").unwrap(),
        3.0,
        "a hot reload keeps a surviving field's value"
    );

    let error = sim
        .reload_script("globalThis.S = engine.state.declare({ gold: 'text' });")
        .expect_err("a kind change must refuse the reload");
    assert!(error.contains("declared as number"), "{error}");
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 3.0);

    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.gold").unwrap(),
        4.0,
        "the old script and its state keep running"
    );
}

#[test]
fn state_is_part_of_the_digest_and_a_value_change_moves_it() {
    let source = "globalThis.S = engine.state.declare({ gold: 0, title: 'run' });\n\
                  function update(dt) { S.gold = S.gold + 1; }";
    let mut first = AppSim::boot(source);
    let mut second = AppSim::boot(source);
    for _ in 0..3 {
        first.tick(STEP);
        second.tick(STEP);
    }
    assert_eq!(digest(&first), digest(&second), "same script, same hash");

    let before = digest(&first);
    first.eval_script("S.gold = S.gold + 0.5").unwrap();
    assert_ne!(before, digest(&first), "a value change moves the digest");
    first.eval_script("S.gold = S.gold - 0.5").unwrap();
    assert_eq!(
        before,
        digest(&first),
        "moving the value back restores the digest"
    );
}

#[test]
fn invalid_values_throw_without_touching_state() {
    let mut sim = AppSim::boot(DECLARE);
    sim.eval_script("S.gold = 5").unwrap();
    for (snippet, needle) in [
        ("S.gold = Infinity", "finite"),
        ("S.gold = -Infinity", "finite"),
        ("S.gold = NaN", "finite"),
        ("S.gold = 'text'", "not string"),
        ("S.title = 3", "not number"),
        ("S.muted = 1", "not number"),
        (
            "engine.state.declare({ gold: 'text' })",
            "declared as number",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 5.0);
    assert_eq!(
        sim.eval_script_f64("S.title === 'run' ? 1 : 0").unwrap(),
        1.0
    );
}

#[test]
fn meters_count_entity_calls_allocations_and_callback_time() {
    // A fake clock that advances half a millisecond per read: one callback
    // reads it twice, so a successful call is measurable without a sleep.
    let clock = Rc::new(Cell::new(0.0));
    let ticker = Rc::clone(&clock);
    let mut sim = AppSim::boot(
        "function update(dt) { engine.kill(-1); const scratch = new Array(1024).fill(dt); }",
    );
    sim.set_clock(Box::new(move || {
        ticker.set(ticker.get() + 0.5);
        ticker.get()
    }));
    let _ = sim.take_script_metrics();

    sim.tick(STEP);
    let metrics = sim.take_script_metrics();
    assert_eq!(metrics.entity_calls, 1, "kill(-1) is one entity call");
    assert!(metrics.allocs > 0, "the array allocation is counted");
    assert!(metrics.frame_ms > 0.0, "the fake clock advanced in update");

    let quiet = sim.take_script_metrics();
    assert_eq!(quiet.entity_calls, 0);
    assert_eq!(quiet.allocs, 0);
    assert_eq!(quiet.frame_ms, 0.0);
}

#[test]
fn a_state_write_restores_after_a_failed_callback() {
    // A throw in update is fail-soft and counted by the fuse; the state write
    // before it stays, and the next good callback can read it.
    let mut sim = AppSim::boot(
        "globalThis.S = engine.state.declare({ gold: 0 });\n\
         function update(dt) { S.gold = S.gold + 1; throw new Error('boom'); }",
    );
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 1);
    assert_eq!(sim.eval_script_f64("S.gold").unwrap(), 1.0);
}
