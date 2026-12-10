//! Lending-channel criteria test (prototype port: ownership transfer + generation stamp + Proxy
//! check). Three states: valid read (JS/ECS share one block) / stale red text (a stale view throws after
//! a structural change, never silently undefined) / engine survival (rebuild after detach, re-lending recovers).
//! Mutation proof: drop the generation check in `__colina_check` -> stale reads silently return undefined
//! -> the message assertion in `stale_view_read_throws_red` goes red.

use std::time::Instant;

use colina_binding::AppSim;

fn spawn_lattice(sim: &mut AppSim, n: usize) {
    let mut engine = sim.engine.borrow_mut();
    for i in 0..n {
        let x = ((i.wrapping_mul(71)) % 1280) as f32;
        let y = ((i.wrapping_mul(113)) % 720) as f32;
        engine.spawn_monster(x, y);
    }
    // The column store refreshes on tick; positions() in a script update is naturally fresh. For
    // this reconcile (no tick, so monster Velocity cannot move the lattice) refresh manually once.
    engine.refresh_sprites();
}

fn lattice_sum(n: usize, axis_is_x: bool) -> f64 {
    (0..n)
        .map(|i: usize| {
            if axis_is_x {
                ((i.wrapping_mul(71)) % 1280) as f64
            } else {
                ((i.wrapping_mul(113)) % 720) as f64
            }
        })
        .sum()
}

#[test]
fn lend_read_matches_ecs_and_budget_10k() {
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 10_000);
    sim.eval_script(
        r#"
        let held = null;
        function ensure() { if (!held) held = engine.positions(); }
        // Element-wise read (Proxy check carrier): spot-check path
        function elem(i) { ensure(); return held[0][i]; }
        // Bulk read (one check): hot path
        function sumAxis(isX) { ensure(); return (isX ? held[0] : held[1]).sum(); }
        "#,
    )
    .unwrap();

    // Valid read: lent values == ECS lattice (monsters carry Velocity, but before a tick values are the lattice).
    let sx = sim.eval_script_f64("sumAxis(true)").unwrap();
    let sy = sim.eval_script_f64("sumAxis(false)").unwrap();
    assert!(
        (sx - lattice_sum(10_000, true)).abs() < 1e-6,
        "x sum mismatch: {sx}"
    );
    assert!(
        (sy - lattice_sum(10_000, false)).abs() < 1e-6,
        "y sum mismatch: {sy}"
    );

    // After a tick the engine overwrites the same memory: JS reads stay contiguous (length unchanged).
    sim.tick(1.0 / 60.0);
    let len = sim.eval_script_f64("held[0].length").unwrap();
    assert_eq!(len, 10_000.0);

    // Budget: 10k dual-column sums through the checked Proxy read, median < 8ms (report the actual).
    let mut samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = Instant::now();
        sim.eval_script_f64("sumAxis(true) + sumAxis(false)")
            .unwrap();
        samples.push(t.elapsed());
    }
    samples.sort();
    let med_ms = samples[10].as_micros() as f64 / 1000.0;
    assert!(med_ms < 8.0, "10k lend-read median {med_ms:.3}ms > 8ms");
    println!("10k lend-read median: {med_ms:.3}ms");
}

#[test]
fn lent_view_is_readonly_red() {
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 10);
    sim.eval_script("let held = engine.positions()[0];")
        .unwrap();
    let err = sim.eval_script_f64("held[0] = 1.0").unwrap_err();
    assert!(err.contains("read-only"), "expected read-only: {err}");
}

#[test]
fn stale_view_read_throws_red_and_engine_survives() {
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 10);
    sim.eval_script("let held = engine.positions()[0];")
        .unwrap();

    // Structural change (spawn) -> next tick: detach + tombstone + engine rebuild.
    sim.engine.borrow_mut().spawn_monster(1.0, 1.0);
    sim.tick(1.0 / 60.0);

    // Stale read: red-text throw (column name + staleness note) — never silently undefined.
    sim.eval_script("function staleRead() { return held[0]; }")
        .unwrap();
    let err = sim.eval_script_f64("staleRead()").unwrap_err();
    assert!(err.contains("stale") && err.contains("x"), "stale: {err}");

    // Engine survives: re-lending recovers (fresh generation, fresh view), values are readable.
    let v = sim.eval_script_f64("engine.positions()[0][0]").unwrap();
    assert!(v.is_finite(), "value must be readable after re-lending");
    assert_eq!(sim.engine.borrow().sprites().len(), 11);
}

/// A throwing registry getter in the steady write window is reported and the
/// shared context stays clean: `lent_ab` clears the pending exception, so the
/// next evaluation is not poisoned by it.
#[test]
fn throwing_registry_getter_leaves_no_pending_exception() {
    let mut sim =
        AppSim::boot("function update(dt) { globalThis.updates = (globalThis.updates ?? 0) + 1; }");
    spawn_lattice(&mut sim, 10);
    sim.eval_script("engine.positions()").unwrap();
    sim.eval_script(
        "Object.defineProperty(__colina_soa, 'x', {
            configurable: true,
            get() { throw new Error('soa boom'); },
        });",
    )
    .unwrap();
    sim.tick(1.0 / 60.0); // steady write window reads the throwing column

    // The failed window is reported but leaves nothing behind: the callback of
    // the same tick still runs and the next eval is clean.
    assert_eq!(
        sim.eval_script_f64("globalThis.updates ?? 0").unwrap(),
        1.0,
        "the update callback must still run after the failed write window"
    );
    assert_eq!(
        sim.script_error_count(),
        0,
        "a window error is not a script throw"
    );
    sim.eval_script("globalThis.clean = 1;")
        .expect("a clean eval after the registry throw");
    assert_eq!(sim.eval_script_f64("globalThis.clean").unwrap(), 1.0);
    let err = sim
        .eval_script_f64("(function () { throw new Error('after soa'); })()")
        .unwrap_err();
    assert!(err.contains("after soa"), "{err}");
    assert!(!err.contains("soa boom"), "{err}");
}

#[test]
fn empty_scene_positions_rejected() {
    let mut sim = AppSim::boot("function update(dt) {}");
    let err = sim.eval_script_f64("engine.positions()").unwrap_err();
    assert!(err.contains("empty scene"), "empty scene: {err}");
}

#[test]
fn lent_render_columns_survive() {
    // Discovery-is-check (regression): the render channel must get all four columns while lent — the
    // old code returned cols() directly (empty x/y), panicking render out of bounds. Red on old code.
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 100);
    sim.eval_script("engine.positions()").unwrap(); // lend
    sim.tick(1.0 / 60.0); // lent tick (write window) + update callback
    let ok = sim.with_sprite_columns(|cols| {
        cols.x.len() == 100
            && cols.y.len() == 100
            && cols.width.len() == 100
            && cols.height.len() == 100
            && cols.team.len() == 100
            && cols.x.iter().all(|v| v.is_finite())
    });
    assert!(ok, "render channel must return all four columns while lent");
    // After another structural change (detach/rebuild) the channel is still complete
    sim.engine.borrow_mut().spawn_monster(3.0, 3.0);
    sim.tick(1.0 / 60.0);
    let n = sim.with_sprite_columns(|cols| cols.x.len());
    assert_eq!(n, 101, "full owned columns after rebuild");
}
