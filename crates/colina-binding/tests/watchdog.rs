//! Script watchdog: a runaway user script is cut at a step budget instead of
//! freezing the engine (native) or the page (wasm). One test file, two hosts:
//! native `cargo test` and wasm via wasm-bindgen-test (Node).
//!
//! Rules pinned here:
//! 1. a runaway `update` is cut on its first tick, fuses at once, and the
//!    engine keeps ticking;
//! 2. user code cannot swallow or delay the cut;
//! 3. a loop in a REPL or boot evaluation returns instead of hanging;
//! 4. a loop inside the budget is never cut;
//! 5. the same script is cut at the same step on every run;
//! 6. a structural engine call is charged to the budget, so a loop whose work
//!    is a native call does not get ten thousand of them per interrupt poll.
//!
//! Mutation proof: remove the interrupt-handler registration in
//! `QuickJsVm::new` and every test that runs a runaway loop must go red. Only
//! the hang guard makes that a red rather than a hang — without a watchdog the
//! failure is "the call never returns".

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_binding::{AppSim, SCRIPT_FUSE_THRESHOLD, STEP};

/// Step budget per entry in these tests: two interrupt polls, so every cut
/// costs under a millisecond. A poll is ten thousand interpreter steps, about
/// ten thousand loop iterations.
const BUDGET: u64 = 20_000;

/// Turns "the script entry never returned" into a red. Without a watchdog a
/// runaway loop hangs the test, so a helper thread aborts the process once the
/// deadline passes unless the guard has been dropped. The tested path never
/// waits on the clock: the thread is the only clock in this file, and it exits
/// as soon as a finished test drops its guard.
#[cfg(not(target_arch = "wasm32"))]
fn hang_guard(test: &'static str) -> impl Drop {
    use std::io::Write;
    use std::sync::mpsc;
    use std::time::Duration;

    struct Guard(Option<mpsc::Sender<()>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.take().map(|done| done.send(()));
        }
    }

    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        if finished.recv_timeout(Duration::from_secs(20)).is_err() {
            // Written to the handle, not through `eprintln!`: the harness
            // captures prints from a test's threads, and an abort never
            // gives it the chance to print them back.
            let _ = writeln!(
                std::io::stderr(),
                "FAIL {test}: a script entry did not return within 20s, the watchdog did not cut the loop"
            );
            std::process::abort();
        }
    });
    Guard(Some(done))
}

/// wasm has no threads to arm a deadline with: here a missing watchdog shows
/// up as a test run that never finishes.
#[cfg(target_arch = "wasm32")]
struct NoHangGuard;

#[cfg(target_arch = "wasm32")]
impl Drop for NoHangGuard {
    fn drop(&mut self) {}
}

#[cfg(target_arch = "wasm32")]
fn hang_guard(_test: &'static str) -> NoHangGuard {
    NoHangGuard
}

fn watchdog_sim(src: &str) -> AppSim {
    let mut sim = AppSim::boot(src);
    sim.set_script_step_budget(BUDGET);
    sim
}

#[test]
fn runaway_update_is_cut_fuses_at_once_and_the_engine_keeps_ticking() {
    let _guard = hang_guard("runaway update");
    let mut sim = watchdog_sim("function update(dt) { while (true) {} }");

    sim.tick(STEP); // returns: the watchdog cut the loop
    assert_eq!(
        sim.script_error_count(),
        SCRIPT_FUSE_THRESHOLD,
        "a cut fuses at once, it is not one of 16 strikes"
    );
    let line = sim.last_script_error().expect("the cut is reported in red");
    assert!(
        line.contains("script 'update'") && line.contains("step budget"),
        "{line}"
    );

    // Fused: the callback is not called again, so the loop never runs again;
    // the engine keeps ticking and the error count stays put.
    for _ in 0..30 {
        sim.tick(STEP);
    }
    assert_eq!(sim.frames, 31);
    assert_eq!(sim.script_error_count(), SCRIPT_FUSE_THRESHOLD);

    // The context is clean after a cut: a fixed script takes over on the next tick.
    sim.eval_script("function update(dt) { globalThis.fixed = (globalThis.fixed ?? 0) + 1; }")
        .expect("the VM still evaluates after a cut");
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("globalThis.fixed").unwrap(), 1.0);
}

/// Each row is a way user code could try to get past the cut: catching it,
/// running more code in `finally`, or looping inside a native engine (regexp
/// backtracking polls the same handler).
#[test]
fn user_code_cannot_swallow_or_delay_the_cut() {
    let rows: [(&str, &str); 3] = [
        (
            "try/catch",
            "function update(dt) {
                try { while (true) {} } catch (e) { globalThis.swallowed = 1; }
            }",
        ),
        (
            "try/finally",
            "function update(dt) {
                try { while (true) {} } finally { globalThis.finished = 1; while (true) {} }
            }",
        ),
        (
            "regexp backtracking",
            "function update(dt) {
                try { /^(a+)+$/.test('a'.repeat(48) + 'b'); } catch (e) { globalThis.swallowed = 1; }
            }",
        ),
    ];
    for (name, src) in rows {
        let _guard = hang_guard(name);
        let mut sim = watchdog_sim(src);
        sim.tick(STEP);
        assert!(sim.fuse_tripped(), "{name}: the cut must fuse");
        assert!(
            sim.last_script_error()
                .is_some_and(|line| line.contains("step budget")),
            "{name}: reported as a watchdog cut, got {:?}",
            sim.last_script_error()
        );
        let swallowed = sim.eval_script_f64("globalThis.swallowed ?? 0").unwrap();
        assert_eq!(swallowed, 0.0, "{name}: the catch block must not run");
        let finished = sim.eval_script_f64("globalThis.finished ?? 0").unwrap();
        assert_eq!(finished, 0.0, "{name}: the finally block must not run");
    }
}

/// Charged native calls can push the step counter past a small budget before
/// the interrupt handler ever polls; a throw that follows is then still an
/// ordinary throw. Attribution follows the handler's own flag, not the
/// counter: the old check fused the script on one throw.
#[test]
fn a_throw_after_charged_calls_is_not_a_watchdog_cut() {
    // Twelve counted calls charge 120 steps against a budget of 100, with no
    // interrupt poll in between, and the throw follows at once.
    let mut sim = watchdog_sim(
        "function update(dt) {
            for (let i = 0; i < 12; i++) engine.count('monster');
            throw new Error('boom');
        }",
    );
    sim.set_script_step_budget(100);
    sim.tick(STEP);
    let line = sim.last_script_error().expect("the throw is red text");
    assert!(line.contains("boom"), "{line}");
    assert!(
        !line.contains("step budget"),
        "an ordinary throw reported as a cut: {line}"
    );
    assert_eq!(
        sim.script_error_count(),
        1,
        "one throw is one strike, not an immediate fuse"
    );
    assert!(!sim.fuse_tripped(), "one throw must not burn the fuse");
}

#[test]
fn loops_in_repl_and_boot_evaluations_return() {
    // REPL (the editor console): the error goes back to the caller and, like
    // every REPL error, does not count toward the fuse.
    let _repl = hang_guard("repl loop");
    let mut sim = watchdog_sim("");
    let err = sim
        .eval_script("while (true) {}")
        .expect_err("a REPL loop must come back as an error");
    assert!(err.contains("step budget"), "{err}");
    assert_eq!(sim.script_error_count(), 0);
    assert_eq!(sim.eval_script_f64("6 * 7").unwrap(), 42.0);

    // Boot: a cut at boot time fuses, so the callbacks defined after the loop never run.
    let _boot = hang_guard("boot loop");
    let mut sim = watchdog_sim(
        "while (true) {} \
         function update(dt) { globalThis.ran = (globalThis.ran ?? 0) + 1; }",
    );
    assert!(sim.fuse_tripped());
    assert!(
        sim.last_script_error()
            .is_some_and(|line| line.contains("step budget")),
        "reported as a watchdog cut, got {:?}",
        sim.last_script_error()
    );
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("globalThis.ran ?? 0").unwrap(), 0.0);
}

/// Reverse guard: the watchdog must not touch a script that stays inside its
/// budget. Rows are `(loop iterations per update, cut)`.
#[test]
fn a_loop_inside_the_budget_is_never_cut() {
    let rows: [(u32, bool); 2] = [(2_000, false), (200_000, true)];
    for (iterations, cut) in rows {
        let _guard = hang_guard("loop inside the budget");
        let mut sim = watchdog_sim(&format!(
            "function update(dt) {{
                let sum = 0;
                for (let i = 0; i < {iterations}; i++) sum += i;
                globalThis.sum = sum;
            }}"
        ));
        sim.tick(STEP);
        assert_eq!(sim.fuse_tripped(), cut, "{iterations} iterations");
        if !cut {
            assert_eq!(sim.script_error_count(), 0);
            let expected = u64::from(iterations) * u64::from(iterations - 1) / 2;
            assert_eq!(
                sim.eval_script_f64("globalThis.sum").unwrap(),
                expected as f64
            );
        }
    }
}

#[test]
fn the_cut_lands_on_the_same_step_on_every_run() {
    // Long enough that a deadline would land on a different iteration every
    // time: the trace is the loop counter at the moment of the cut.
    let _guard = hang_guard("same step");
    let cut_at = || {
        let mut sim =
            watchdog_sim("function update(dt) { for (let i = 1; ; i++) globalThis.steps = i; }");
        sim.set_script_step_budget(250_000);
        sim.tick(STEP);
        assert!(sim.fuse_tripped());
        sim.eval_script_f64("globalThis.steps").unwrap()
    };
    let (first, second, third) = (cut_at(), cut_at(), cut_at());
    assert!(
        first > 10_000.0,
        "the loop must run long enough to expose a deadline: {first}"
    );
    assert_eq!(first, second);
    assert_eq!(second, third);
}

/// Native reads are charged too: a loop whose work is a native call (a string
/// copy in `log`, a counter read in `tick`) must be cut by the step budget,
/// not by whatever the interpreter happens to do between two polls. Rows are
/// `(name, update body, call ceiling)`. At this budget the cut lands after
/// about two polls of interpreter steps; each charge of ten steps cuts the
/// number of native turns roughly by half against an uncharged loop, and the
/// ceilings leave room above the charged count while staying under the
/// uncharged one.
#[test]
fn native_read_calls_are_charged_against_the_budget() {
    let budget = 20_000;
    let rows: [(&str, &str, f64); 8] = [
        ("log", "engine.log(PAD); globalThis.calls = i;", 10_000.0), // libm-exempt: string repeat in test JS source, not a math call
        (
            "count",
            "engine.count('monster'); globalThis.calls = i;",
            10_000.0,
        ),
        ("tick", "engine.tick(); globalThis.calls = i;", 10_000.0),
        (
            "rand",
            "engine.rand('x', i); globalThis.calls = i;",
            10_000.0,
        ),
        (
            "camera.set",
            "engine.camera.set(1, 2); globalThis.calls = i;",
            2_500.0,
        ),
        (
            "input.down",
            "engine.input.down('KeyA'); globalThis.calls = i;",
            3_500.0,
        ),
        (
            "anim.frame",
            "engine.anim.frame(1); globalThis.calls = i;",
            2_000.0,
        ),
        (
            "positions",
            "engine.positions(); globalThis.calls = i;",
            2_000.0,
        ),
    ];
    for (name, body, ceiling) in rows {
        let _guard = hang_guard(name);
        let mut sim = watchdog_sim(&format!(
            // One entity at boot so `engine.positions()` has columns to lend
            // from the first update on: the column store refreshes at tick
            // start, before the callback runs.
            "engine.spawn('monster', 0, 0);
             const PAD = 'x'.repeat(4096);
             function update(dt) {{ for (let i = 1; ; i++) {{ {body} }} }}"
        ));
        sim.set_script_step_budget(budget);
        sim.tick(STEP);
        assert!(
            sim.fuse_tripped(),
            "{name}: the cut must fuse, last error: {:?}",
            sim.last_script_error()
        );
        let line = sim.last_script_error().expect("the cut is reported in red");
        assert!(line.contains("step budget"), "{name}: {line}");
        let calls = sim.eval_script_f64("globalThis.calls").unwrap();
        assert!(calls > 0.0, "{name}: the loop must have run");
        assert!(
            calls < ceiling,
            "{name}: {calls} native calls before the cut, the charge is missing"
        );
    }
}

/// A structural engine call is charged to the budget, so a loop whose work is
/// a native call is cut long before its interpreter steps run out. Rows are
/// `(name, update body)`; the loop counter is what the cut leaves behind.
#[test]
fn structural_calls_are_charged_against_the_budget() {
    // Sixteen polls. Each loop turn costs two of them (back edge and call
    // entry), so without the charge both loops would run about 80,000 calls;
    // with it they are cut near 15,000, plus at most one poll's worth of
    // turns before the handler acts on the overshoot.
    let budget = 160_000;
    let rows: [(&str, &str); 2] = [
        (
            "spawn",
            "for (let i = 1; ; i++) { engine.spawn('monster', 1, 1); globalThis.calls = i; }",
        ),
        (
            "kill",
            "for (let i = 1; ; i++) { engine.kill(1); globalThis.calls = i; }",
        ),
    ];
    for (name, body) in rows {
        let _guard = hang_guard(name);
        let mut sim = watchdog_sim(&format!("function update(dt) {{ {body} }}"));
        sim.set_script_step_budget(budget);
        sim.tick(STEP);
        assert!(sim.fuse_tripped(), "{name}: the cut must fuse");
        let calls = sim.eval_script_f64("globalThis.calls").unwrap();
        assert!(
            calls < 40_000.0,
            "{name}: {calls} structural calls before the cut, the charge is missing"
        );
    }
}

/// A throw whose description never ends must not hang the entry: the
/// description eval gets one fixed poll window, is cut inside it, and the
/// failure is reported with the placeholder text. The description's cut is
/// not attributed to the throw (no watchdog fuse from one ordinary throw).
#[test]
fn a_thrown_exception_with_a_looping_message_is_cut_and_reported_as_a_placeholder() {
    let _guard = hang_guard("looping exception message");
    let mut sim = watchdog_sim(
        "function update(dt) {
            throw { get message() { while (true) {} } };
        }",
    );
    sim.tick(STEP); // returns: the description window cut the getter
    let line = sim.last_script_error().expect("the throw is red text");
    assert!(
        line.contains("<exception not printable>"),
        "a cut description leaves the placeholder: {line}"
    );
    assert!(
        !line.contains("step budget"),
        "the description's cut must not be attributed to this throw: {line}"
    );
    assert_eq!(
        sim.script_error_count(),
        1,
        "one ordinary throw, one strike"
    );
    assert!(!sim.fuse_tripped(), "one ordinary throw must not fuse");

    // The description's cut did not poison the context or the next entry.
    sim.eval_script("globalThis.after = 1")
        .expect("the VM still evaluates after a cut description");
    assert_eq!(sim.eval_script_f64("globalThis.after").unwrap(), 1.0);
}

/// `engine.rand` coercion runs user code (`toString`); a cut inside it must
/// stay the uncatchable interrupt and not become the ordinary key error.
/// Otherwise a surrounding `try/catch` swallows the cut, counts it, and loops
/// the callback forever.
#[test]
fn a_rand_key_whose_to_string_loops_is_cut_and_cannot_be_caught() {
    let _guard = hang_guard("looping rand key");
    let mut sim = watchdog_sim(
        "const key = { toString() { while (true) {} } };
         function update(dt) {
             try {
                 for (;;) engine.rand('x', key);
             } catch (e) {
                 globalThis.caught = (globalThis.caught ?? 0) + 1;
             }
         }",
    );
    sim.tick(STEP); // returns: the cut is not catchable
    assert!(
        sim.fuse_tripped(),
        "the cut must fuse at once, last error: {:?}",
        sim.last_script_error()
    );
    let line = sim.last_script_error().expect("the cut is red text");
    assert!(line.contains("step budget"), "{line}");
    assert_eq!(
        sim.eval_script_f64("globalThis.caught ?? 0").unwrap(),
        0.0,
        "the try/catch must not see the cut"
    );
}
