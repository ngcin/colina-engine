//! The column store outside `tick`: a host edit (spawn / clear while the
//! simulation stands still) reaches the columns without a tick having run.

use colina_binding::{AppSim, STEP};

fn spawn_lattice(sim: &mut AppSim, n: usize) {
    let mut engine = sim.engine.borrow_mut();
    for i in 0..n {
        let x = ((i.wrapping_mul(71)) % 1280) as f32;
        let y = ((i.wrapping_mul(113)) % 720) as f32;
        engine.spawn_monster(x, y);
    }
    engine.refresh_sprites();
}

const LEND: &str =
    "globalThis.held = engine.positions(); function sumX() { return held[0].sum(); }";

#[test]
fn a_cleared_scene_reaches_the_columns_without_a_tick() {
    let mut sim = AppSim::new();
    for _ in 0..5 {
        sim.tick(STEP);
    }
    let (elapsed, frames) = (sim.elapsed(), sim.frames);
    assert_eq!(
        sim.sprite_count(),
        (sim.monsters() + sim.players()) as usize
    );

    sim.engine.borrow_mut().clear_monsters();
    sim.refresh_columns();

    assert_eq!(sim.monsters(), 0);
    assert_eq!(sim.sprite_count(), 1, "the player is the only sprite left");
    assert_eq!(sim.elapsed(), elapsed, "no tick ran");
    assert_eq!(sim.frames, frames, "no tick ran");
}

#[test]
fn a_spawned_lattice_reaches_the_columns_without_a_tick() {
    let mut sim = AppSim::boot("function update(dt) {}");
    let base = sim.sprite_count();
    spawn_lattice(&mut sim, 300);
    sim.engine.borrow_mut().spawn_monster(1.0, 1.0); // past the helper's own refresh
    sim.refresh_columns();
    assert_eq!(sim.sprite_count(), base + 301);
}

#[test]
fn lent_columns_rebuild_after_an_edit_outside_tick() {
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 50);
    sim.eval_script(LEND).unwrap();
    assert!(sim.engine.borrow().sprites().lent());
    sim.eval_script_f64("sumX()").unwrap(); // a valid read

    sim.engine.borrow_mut().clear_monsters();
    sim.refresh_columns();

    assert!(
        !sim.engine.borrow().sprites().lent(),
        "the borrower rebuilt the rows"
    );
    assert_eq!(sim.sprite_count(), 0);
    // the old view is tombstoned: red text, never a silent wrong number
    let err = sim.eval_script_f64("sumX()").unwrap_err();
    assert!(err.contains("stale"), "{err}");
    // the next tick and the render window are healthy
    sim.tick(STEP);
    let drawn = sim.with_sprite_columns(|cols| cols.size.len());
    assert_eq!(drawn, sim.sprite_count());
}

#[test]
fn refresh_columns_changes_nothing_when_the_columns_are_current() {
    let mut sim = AppSim::boot("function update(dt) {}");
    spawn_lattice(&mut sim, 50);
    sim.tick(STEP);
    let generation = sim.engine.borrow().sprites().generation();
    sim.eval_script(LEND).unwrap();
    let before = sim.eval_script_f64("sumX()").unwrap();

    sim.refresh_columns();

    // a current store is left alone: still lent, the script's view still valid
    assert!(sim.engine.borrow().sprites().lent());
    assert_eq!(sim.engine.borrow().sprites().generation(), generation);
    assert_eq!(sim.eval_script_f64("sumX()").unwrap(), before);
}

#[test]
fn script_logs_and_availability_drain_through_the_sim() {
    let mut sim = AppSim::new();
    assert!(sim.script_available());
    assert_eq!(sim.drain_script_log(), ["boot.js: init"]);
    assert!(sim.drain_script_log().is_empty());
    sim.call_script("report");
    assert_eq!(sim.drain_script_log(), ["final monsters=60"]);
}
