//! Project-script bridge: replace the running script on the same world,
//! fail-soft on a broken reload, and keep the column-store lending protocol
//! consistent across the swap.

use colina_binding::{AppSim, STEP};
use colina_engine::{state_hash, ScriptEvents};

fn event_names(sim: &mut AppSim) -> Vec<String> {
    sim.drain_script_events()
        .0
        .into_iter()
        .map(|event| event.name)
        .collect()
}

#[test]
fn reload_replaces_the_script_and_keeps_the_world() {
    let mut sim = AppSim::boot("function update(dt) { engine.emit('old', 1); }");
    sim.engine.borrow_mut().spawn_monster(10.0, 20.0);
    sim.tick(STEP);
    assert_eq!(sim.monsters(), 1);
    assert_eq!(event_names(&mut sim), ["old"]);

    sim.reload_script("function update(dt) { engine.emit('new', 1); }")
        .expect("a valid replacement evaluates");
    sim.tick(STEP);
    let names = event_names(&mut sim);
    assert!(!names.iter().any(|name| name == "old"));
    assert!(names.iter().any(|name| name == "new"));
    assert_eq!(sim.monsters(), 1, "the world is not rebuilt by a reload");
    assert_eq!(sim.script_error_count(), 0);
}

#[test]
fn broken_reload_keeps_the_old_script_and_does_not_count_toward_the_fuse() {
    let mut sim = AppSim::boot("function update(dt) { engine.emit('old', 1); }");
    sim.tick(STEP);
    let _ = sim.drain_script_events();

    let error = sim
        .reload_script("function update( {")
        .expect_err("a syntax error is rejected");
    assert!(
        error.contains("SyntaxError") || error.contains("unexpected"),
        "{error}"
    );
    assert_eq!(
        sim.script_error_count(),
        0,
        "a host reload is not a game throw"
    );

    sim.tick(STEP);
    let names = event_names(&mut sim);
    assert!(names.iter().any(|name| name == "old"), "{names:?}");
}

#[test]
fn reload_detaches_lent_columns_and_leaves_a_usable_store() {
    let mut sim = AppSim::new();
    sim.tick(STEP);
    sim.eval_script("engine.positions()")
        .expect("the boot world lends its columns");
    assert!(sim.engine.borrow().sprites().lent());

    sim.reload_script("function update(dt) {}")
        .expect("reload succeeds");
    assert!(
        !sim.engine.borrow().sprites().lent(),
        "the old lend is detached and the store rebuilt"
    );
    sim.tick(STEP);
    assert!(!sim.engine.borrow().sprites().is_empty());
    sim.eval_script("engine.positions()")
        .expect("the new VM can lend again");
    assert!(sim.engine.borrow().sprites().lent());
}

#[test]
fn failed_reload_after_a_top_level_lend_restores_the_store() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.engine.borrow_mut().spawn_monster(1.0, 2.0);
    sim.tick(STEP);
    assert!(!sim.engine.borrow().sprites().lent());

    let error = sim
        .reload_script("engine.positions(); throw new Error('boom');")
        .expect_err("the new script throws after lending");
    assert!(error.contains("boom"), "{error}");
    assert!(
        !sim.engine.borrow().sprites().lent(),
        "a lend owned by the dropped VM is cleaned up"
    );
    assert!(!sim.engine.borrow().sprites().is_empty());
    sim.tick(STEP);
}

#[test]
fn emit_queues_json_events_for_the_host() {
    let mut sim = AppSim::boot(
        "function update(dt) { engine.emit('smoke.event', { tick: engine.tick(), ok: true }); }",
    );
    sim.tick(STEP);
    let (events, dropped) = sim.drain_script_events();
    assert_eq!(dropped, 0);
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0].name, "smoke.event");
    let payload: serde_json::Value = serde_json::from_str(&events[0].payload).expect("JSON text");
    assert_eq!(payload["tick"], 1);
    assert_eq!(payload["ok"], true);
}

#[test]
fn emit_rejects_over_cap_fields() {
    let mut sim = AppSim::boot("");
    let empty = sim
        .eval_script("engine.emit('', 1)")
        .expect_err("empty name");
    assert!(empty.contains("must not be empty"), "{empty}");
    let name = "n".repeat(ScriptEvents::MAX_NAME_BYTES + 1);
    let name_error = sim
        .eval_script(&format!("engine.emit('{name}', 1)"))
        .expect_err("long name");
    assert!(name_error.contains("limit"), "{name_error}");
    let payload = "p".repeat(ScriptEvents::MAX_PAYLOAD_BYTES + 1);
    let payload_error = sim
        .eval_script(&format!("engine.emit('ok', '{payload}')"))
        .expect_err("long payload");
    assert!(payload_error.contains("limit"), "{payload_error}");
    assert_eq!(sim.drain_script_events().0.len(), 0, "nothing queued");
}

#[test]
fn emit_does_not_change_the_state_digest() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.engine.borrow_mut().spawn_monster(1.0, 2.0);
    let before = state_hash(sim.engine.borrow().world()).expect("the world hashes");
    sim.eval_script("engine.emit('x', { n: 1 })")
        .expect("the event queues");
    let after = state_hash(sim.engine.borrow().world()).expect("the world still hashes");
    assert_eq!(before, after, "host events are not simulation state");
    assert_eq!(sim.drain_script_events().0.len(), 1);
}

#[test]
fn emit_overflow_drops_the_newest_and_counts_it() {
    let mut sim =
        AppSim::boot("function update(dt) { for (let i = 0; i < 300; i++) engine.emit('x', i); }");
    sim.tick(STEP);
    let (events, dropped) = sim.drain_script_events();
    assert_eq!(events.len(), ScriptEvents::CAPACITY);
    assert_eq!(dropped, 300 - ScriptEvents::CAPACITY as u64);
    let (empty, after) = sim.drain_script_events();
    assert!(empty.is_empty());
    assert_eq!(after, 0, "the drop counter resets on drain");
}
