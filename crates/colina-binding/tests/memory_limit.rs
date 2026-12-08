//! Script memory ceiling: the QuickJS heap has a fixed 64 MiB cap, so an
//! allocation bomb fails soft (readable error, counted by the existing fuse)
//! instead of aborting the process or the wasm page.
//!
//! Rules pinned here:
//! 1. the cap does not touch a normal script, including a 20,000-entity scene
//!    built call by call through `engine.spawn`;
//! 2. a single oversized typed array returns a readable error, and the same VM
//!    still evaluates a normal expression afterwards;
//! 3. a loop that allocates until the cap also returns, with the same readable
//!    error and a usable VM;
//! 4. a memory failure in `update` is an ordinary throw for the fuse: it counts
//!    a strike, fuses at the threshold, and the engine keeps ticking.
//!
//! Mutation proof: drop the cap check in `TrackingAllocator` (quickjs.rs) and
//! tests 2–4 go red (the allocations succeed, or the host is left holding
//! gigabytes).

use colina_binding::{AppSim, SCRIPT_FUSE_THRESHOLD, STEP};

/// 128 MiB, twice the cap and under QuickJS's own 2 GiB per-buffer ceiling:
/// `new Float64Array(1e9)` asks for 8 GiB and is rejected by that length check
/// before the memory limit is ever consulted, so it cannot pin the cap.
const OVER_LIMIT: &str = "new Float64Array(16 * 1024 * 1024)";

/// Both the single allocation and the loop must report QuickJS's out-of-memory
/// exception, not a bare Debug tag or a watchdog cut.
fn assert_out_of_memory(err: &str) {
    let lowered = err.to_lowercase();
    assert!(
        lowered.contains("memory"),
        "the error must say the heap ran out, got {err:?}"
    );
    assert!(
        !err.contains("step budget"),
        "the cap must fire before the watchdog, got {err:?}"
    );
}

#[test]
fn normal_scripts_and_twenty_thousand_entities_fit_under_the_limit() {
    // 20,000 script-driven spawns: the scene lives in the ECS columns, but the
    // JS side still allocates every argument and result, so this pins that the
    // cap leaves headroom for a large real game (exit criterion: the limit must
    // not cut a working script).
    let mut sim = AppSim::boot(
        "function init() {
            for (let i = 0; i < 20000; i++) engine.spawn('monster', i % 1280, i % 720);
        }",
    );
    assert_eq!(sim.script_error_count(), 0);
    assert_eq!(sim.monsters(), 20_000);
    assert_eq!(
        sim.eval_script_f64("engine.count('monster')").unwrap(),
        20_000.0
    );
    assert_eq!(sim.eval_script_f64("6 * 7").unwrap(), 42.0);
}

#[test]
fn oversized_allocation_fails_soft_and_the_vm_keeps_running() {
    let mut sim = AppSim::boot("");
    let err = sim
        .eval_script(OVER_LIMIT)
        .expect_err("a 128 MiB typed array must be refused by the 64 MiB cap");
    assert_out_of_memory(&err);

    // The same VM, same context: a normal evaluation still works, and escaping
    // the failed allocation left no pending exception behind.
    assert_eq!(sim.eval_script_f64("6 * 7").unwrap(), 42.0);
    assert_eq!(sim.script_error_count(), 0, "a REPL error does not fuse");
}

#[test]
fn allocation_loop_stops_at_the_cap_and_the_vm_keeps_running() {
    let mut sim = AppSim::boot("");
    // Finite on purpose: if the cap ever stops being enforced, this frees the
    // blocks after at most 128 MiB instead of exhausting the host.
    let err = sim
        .eval_script(
            "(() => {
                const blocks = [];
                for (let i = 0; i < 16; i++) blocks.push(new Uint8Array(8 * 1024 * 1024));
            })()",
        )
        .expect_err("allocating past 64 MiB must be refused");
    assert_out_of_memory(&err);

    assert_eq!(sim.eval_script_f64("6 * 7").unwrap(), 42.0);
    // The function scope unwound: the blocks are back in the GC, so a small
    // allocation succeeds again and the cap still applies to a big one.
    assert_eq!(
        sim.eval_script_f64("new Uint8Array(16 * 1024 * 1024).byteLength")
            .unwrap(),
        16.0 * 1024.0 * 1024.0
    );
    let again = sim
        .eval_script(OVER_LIMIT)
        .expect_err("the cap still applies after the loop");
    assert_out_of_memory(&again);
}

#[test]
fn a_memory_failure_counts_against_the_fuse_and_the_engine_keeps_running() {
    let mut sim = AppSim::boot(&format!(
        "function update(dt) {{ globalThis.tries = (globalThis.tries ?? 0) + 1; {OVER_LIMIT}; }}"
    ));
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 1, "one strike, not a fused run");
    assert!(!sim.fuse_tripped());
    let line = sim.last_script_error().expect("reported in red");
    assert!(line.contains("script 'update'"), "{line}");
    assert_out_of_memory(line);

    for _ in 0..SCRIPT_FUSE_THRESHOLD - 1 {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), SCRIPT_FUSE_THRESHOLD);
    assert!(sim.fuse_tripped());

    // Fused: script callbacks stop, the engine keeps ticking, and a fixed
    // script takes over through the REPL.
    let frames = sim.frames;
    sim.eval_script("function update(dt) { globalThis.fixed = (globalThis.fixed ?? 0) + 1; }")
        .expect("the VM still evaluates after repeated out-of-memory errors");
    sim.tick(STEP);
    assert_eq!(sim.frames, frames + 1);
    assert_eq!(sim.eval_script_f64("globalThis.fixed").unwrap(), 1.0);
}
