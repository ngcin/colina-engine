//! Column-store criteria test: refresh budget (10k entities) + generation/lend semantics.
//! Budget basis = the column-store subset of the "10k full sim @60fps, cpu p99 <= 6ms" budget: steady
//! refresh (unchanged structure, zero-alloc path) median; one-off structural frames excluded.

use std::time::Instant;

use colina_engine::{EngineWorld, Refresh};

fn spawn_lattice(world: &mut EngineWorld, n: usize) {
    for i in 0..n {
        let x = ((i.wrapping_mul(71)) % 1280) as f32;
        let y = ((i.wrapping_mul(113)) % 720) as f32;
        world.spawn_monster(x, y);
    }
}

/// Median (milliseconds).
fn median_ms(samples: &mut [std::time::Duration]) -> f64 {
    samples.sort();
    let us = samples[samples.len() / 2].as_micros() as f64;
    us / 1000.0
}

#[test]
fn soa_columns_match_ecs_and_generation_semantics() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 100);
    // Refresh the column store without systems (monsters carry Velocity; reconcile before any tick).
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));
    assert_eq!(w.sprites().len(), 100);

    // Content reconcile: column value set == generated lattice (archetype order, so compare sums).
    let cols = w.sprites().cols();
    let sx: f64 = cols.x.iter().sum();
    let sy: f64 = cols.y.iter().sum();
    let (ex, ey): (f64, f64) = (0..100)
        .map(|i: usize| {
            (
                (((i.wrapping_mul(71)) % 1280) as f64),
                (((i.wrapping_mul(113)) % 720) as f64),
            )
        })
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    assert!((sx - ex).abs() < 1e-6, "x sum mismatch: {sx} != {ex}");
    assert!((sy - ey).abs() < 1e-6, "y sum mismatch: {sy} != {ey}");
    let g1 = w.sprites().generation();

    // Steady state: generation unchanged.
    for _ in 0..10 {
        assert!(matches!(w.tick(1.0 / 60.0), Refresh::Steady(g) if g == g1));
    }
    assert_eq!(w.sprites().generation(), g1);

    // Structural change: spawn / clear bumps the generation by one each.
    w.spawn_monster(5.0, 5.0);
    assert!(matches!(w.tick(1.0 / 60.0), Refresh::Structural(g) if g == g1 + 1));
    assert_eq!(w.sprites().len(), 101);
    w.clear_monsters();
    assert!(matches!(w.tick(1.0 / 60.0), Refresh::Structural(g) if g == g1 + 2));
    assert_eq!(w.sprites().len(), 0);
}

#[test]
fn soa_take_write_restore_rebuild() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 50);
    w.tick(1.0 / 60.0);

    // Lend: x/y ownership moves out, cols() x/y are empty (consumers use the borrower window).
    let (mut x, mut y) = w.sprites_mut().take_xy();
    assert!(w.sprites().lent());
    assert!(w.sprites().cols().x.is_empty());

    // Lent-state write window: ECS -> slices (mirrors the binding's no-JS window path).
    w.sprites_write_xy(&mut x, &mut y).unwrap();
    assert_eq!(x.len(), 50);

    // Return: lengths align, data preserved.
    w.sprites_mut().restore_xy(x, y);
    assert!(!w.sprites().lent());
    assert_eq!(w.sprites().cols().x.len(), 50);

    // Lend + structural change -> rebuild: fresh columns, generation +1, lent state reset.
    let g = w.sprites().generation();
    w.sprites_mut().take_xy();
    spawn_lattice(&mut w, 10);
    let _ = w.tick(1.0 / 60.0); // structural frame (lent scale/team wait for rebuild)
    let g2 = w.sprites_rebuild();
    assert_eq!(g2, g + 1);
    assert!(!w.sprites().lent());
    assert_eq!(w.sprites().len(), 60);
    assert_eq!(w.sprites().cols().x.len(), 60);
}

#[test]
fn soa_refresh_budget_10k() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 10_000);
    let _ = w.tick(1.0 / 60.0); // first structural refresh (one-off, outside the steady budget)
    for _ in 0..10 {
        let _ = w.tick(1.0 / 60.0); // warmup
    }
    assert_eq!(w.sprites().len(), 10_000);

    // Steady-state column refresh (zero-alloc path) median: assert < 2.0ms (column-store subset
    // of the 6ms frame budget; 5-10x headroom against jitter; full-sim basis = cpu p99 <= 6ms).
    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        w.refresh_sprites();
        samples.push(t.elapsed());
    }
    let refresh_med = median_ms(&mut samples);
    assert!(
        refresh_med < 2.0,
        "10k steady refresh median {refresh_med:.3}ms exceeds the 2.0ms budget"
    );

    // Full tick (systems + refresh) median: frame-budget reference (reporting, loose assert < 6ms).
    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        let _ = w.tick(1.0 / 60.0);
        samples.push(t.elapsed());
    }
    let tick_med = median_ms(&mut samples);
    assert!(
        tick_med < 6.0,
        "10k full-tick median {tick_med:.3}ms exceeds the 6.0ms frame budget"
    );
    println!("10k budget: refresh={refresh_med:.3}ms tick={tick_med:.3}ms (median)");
}

#[test]
fn columns_stale_reports_an_edit_no_tick_has_published() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 10);
    assert!(w.columns_stale(), "never refreshed");
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));
    assert!(!w.columns_stale());
    w.tick(1.0 / 60.0);
    assert!(!w.columns_stale());

    w.spawn_monster(5.0, 5.0); // an edit outside tick
    assert!(w.columns_stale());
    assert_eq!(
        w.sprites().len(),
        10,
        "the columns did not follow by themselves"
    );
    w.tick(1.0 / 60.0);
    assert!(!w.columns_stale());
    assert_eq!(w.sprites().len(), 11);

    w.clear_monsters();
    assert!(w.columns_stale());
}
