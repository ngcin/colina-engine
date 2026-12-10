//! Fail-soft criteria test (ported from the fail-soft prototype).
//! Exit criteria: no script failure path (boot throw / callback throw / REPL syntax error) may panic or
//! kill the engine; callback throws count toward the fuse; REPL errors do not count and success recovers.
//! Mutation proof: restore `call_callback` to the swallowing `let _ = vm.call(...)` form and the
//! `update_throw_fuses_...`/`boot_throw_...` tests must go red (the error count stops growing).

use colina_binding::{AppSim, SCRIPT_FUSE_THRESHOLD};

const THROW_BOOT: &str = "throw new Error('boot boom');";
const UPDATE_THROWS: &str = "function update(dt) { throw new Error('tick boom'); }";

#[test]
fn boot_throw_never_panics_and_engine_survives() {
    let mut sim = AppSim::boot(THROW_BOOT);
    assert!(sim
        .last_script_error()
        .expect("boot throw must be recorded")
        .contains("boot boom"));
    for _ in 0..120 {
        sim.tick(1.0 / 60.0); // loop stays alive: tick does not panic
    }
    assert!(sim.elapsed() > 1.0); // the engine keeps advancing (no script drive)
    sim.engine.borrow_mut().spawn_monster(1.0, 1.0); // engine-side API works as usual
    assert_eq!(sim.monsters(), 1);
}

#[test]
fn update_throw_fuses_and_stops_script_but_not_engine() {
    let mut sim = AppSim::boot(UPDATE_THROWS);
    assert_eq!(sim.script_error_count(), 0);
    for _ in 0..SCRIPT_FUSE_THRESHOLD {
        sim.tick(1.0 / 60.0);
    }
    assert_eq!(sim.script_error_count(), SCRIPT_FUSE_THRESHOLD);
    assert!(sim.fuse_tripped());
    assert!(sim.last_script_error().unwrap().contains("tick boom"));

    // After the fuse trips: script callbacks stop (error count frozen), the engine keeps ticking.
    let frozen = sim.script_error_count();
    for _ in 0..10 {
        sim.tick(1.0 / 60.0);
    }
    assert_eq!(sim.script_error_count(), frozen);
    assert!(sim.elapsed() > 0.3);
}

#[test]
fn repl_error_surfaces_without_counting_and_success_resets_fuse() {
    let mut sim = AppSim::boot(UPDATE_THROWS);
    for _ in 0..SCRIPT_FUSE_THRESHOLD {
        sim.tick(1.0 / 60.0);
    }
    assert!(sim.fuse_tripped());

    // REPL syntax error: returned to the caller for display, but not counted toward the game fuse.
    let before = sim.script_error_count();
    assert!(sim.eval_script("this is not javascript").is_err());
    assert_eq!(sim.script_error_count(), before);
    assert!(sim.fuse_tripped());

    // Fixed script (hot swap): a successful evaluation clears the fuse; update resumes clean.
    sim.eval_script("function update(dt) {}").unwrap();
    assert!(!sim.fuse_tripped());
    for _ in 0..5 {
        sim.tick(1.0 / 60.0);
    }
    assert_eq!(sim.script_error_count(), 0);
}

/// A throwing global getter is a callback failure like any other: it is red
/// text counted toward the fuse, and it leaves no pending exception that would
/// misattribute the next real throw. The old `.ok()` stopped the callback
/// silently and left the exception set.
#[test]
fn throwing_global_getter_is_counted_and_does_not_poison_the_next_throw() {
    let mut sim = AppSim::boot(
        "Object.defineProperty(globalThis, 'update', {
            configurable: true,
            get() { throw new Error('getter boom'); },
        });
        function realBoom() { throw new Error('real boom'); }",
    );
    sim.tick(1.0 / 60.0);
    assert_eq!(
        sim.script_error_count(),
        1,
        "the getter throw must count toward the fuse"
    );
    let line = sim
        .last_script_error()
        .expect("the getter throw is red text");
    assert!(
        line.contains("script 'update'") && line.contains("getter boom"),
        "{line}"
    );

    // Same context, next entry: a real throw is described by its own message,
    // not by the getter's leftover exception.
    sim.eval_script(
        "Object.defineProperty(globalThis, 'update', {
            configurable: true,
            value: function (dt) { throw new Error('real boom'); },
        });",
    )
    .expect("the context stays usable after the getter throw");
    sim.tick(1.0 / 60.0);
    let line = sim.last_script_error().expect("the real throw is red text");
    assert!(line.contains("real boom"), "{line}");
    assert!(!line.contains("getter boom"), "{line}");
}

#[test]
fn good_boot_still_spawns_via_script() {
    // Reverse-mutation guard: fail-soft must not break the normal path (boot.js init spawns 61 entities).
    let mut sim = AppSim::new();
    for _ in 0..10 {
        sim.tick(1.0 / 60.0);
    }
    assert_eq!(sim.players(), 1);
    assert!(sim.monsters() >= 60);
    assert_eq!(sim.script_error_count(), 0);
    sim.call_script("report"); // boot.js report does not throw
    assert_eq!(sim.script_error_count(), 0);
}
