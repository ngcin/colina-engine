//! `engine.warn`: a warning line is queued for the host on its own channel,
//! never counts toward the script fuse, and leaves `engine.log` untouched.

use colina_binding::{AppSim, STEP};

#[test]
fn warn_does_not_change_script_errors() {
    let sim = AppSim::boot("function init() { engine.warn('careful'); }");
    assert_eq!(sim.script_error_count(), 0, "warn is not a script error");
    assert_eq!(sim.last_script_error(), None);
}

#[test]
fn twenty_warnings_do_not_trip_the_fuse() {
    let mut sim = AppSim::boot(
        "function update(dt) { for (let i = 0; i < 20; i += 1) engine.warn('warning ' + i); }",
    );
    sim.tick(STEP);
    assert_eq!(
        sim.script_error_count(),
        0,
        "warn never counts toward the fuse"
    );
    assert!(!sim.fuse_tripped(), "20 warnings stay below the fuse");
}

#[test]
fn the_host_drains_the_warning_lines_oldest_first() {
    let mut sim =
        AppSim::boot("engine.warn('first'); engine.warn('second'); engine.warn('third');");
    assert_eq!(
        sim.drain_script_warnings(),
        ["first", "second", "third"],
        "the host gets every warning line in order"
    );
    assert!(
        sim.drain_script_warnings().is_empty(),
        "a drained warning queue is empty"
    );
}

#[test]
fn log_behavior_is_unchanged_and_keeps_its_own_queue() {
    let mut sim = AppSim::boot("engine.log('hello'); engine.warn('note'); engine.log('bye');"); // libm-exempt: script calls in test JS source, not a math call
    assert_eq!(sim.drain_script_log(), ["hello", "bye"]);
    assert_eq!(sim.drain_script_warnings(), ["note"]);
    assert!(sim.drain_script_log().is_empty());
    assert!(sim.drain_script_warnings().is_empty());
}

#[test]
fn a_warning_flood_keeps_the_newest_lines_and_reports_the_loss() {
    let mut sim = AppSim::boot("for (let i = 0; i < 259; i += 1) engine.warn('w' + i);");
    let drained = sim.drain_script_warnings();
    assert_eq!(drained.len(), 257, "one notice plus the newest 256 lines");
    assert_eq!(
        drained[0],
        "[colina] 3 engine.warn line(s) dropped (the warnings keep 256)"
    );
    assert_eq!(drained[1], "w3");
    assert_eq!(drained[256], "w258");
    assert!(sim.drain_script_warnings().is_empty());
}
