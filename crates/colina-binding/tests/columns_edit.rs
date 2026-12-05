//! The column store outside `tick`: a host edit (spawn / clear while the
//! simulation stands still) reaches the columns without a tick having run.

use colina_binding::{AppSim, STEP};
use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::{AssetGuid, EntityHandle, PrefabLibrary};

/// Two root nodes: `Arena` is a sprite at x = 100, `Marker` carries only a
/// transform. Handles are the file-local ids (1 and 2).
const SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 3,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Arena", "components": {"Transform": {"translation": [100, 200]}, "SpriteSize": 16, "Team": 1}},
    {"id": 2, "parent": null, "order": 1, "name": "Marker", "components": {"Transform": {"translation": [5, 6]}}}
  ]
}"#;

fn scene_sim() -> AppSim {
    let sim = AppSim::boot("function update(dt) {}");
    sim.engine
        .borrow_mut()
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the two-node scene loads");
    sim
}

fn builtin_registry() -> ComponentRegistry {
    ComponentRegistry::with_builtins()
}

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
fn a_field_write_outside_tick_reaches_the_owned_columns() {
    let mut sim = scene_sim();
    for _ in 0..3 {
        sim.tick(STEP);
    }
    let (elapsed, frames) = (sim.elapsed(), sim.frames);
    let registry = builtin_registry();

    sim.engine
        .borrow_mut()
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(640.0),
        )
        .expect("the translation writes");
    sim.engine
        .borrow_mut()
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteSize",
            "size",
            FieldValue::F32(32.0),
        )
        .expect("the size writes");
    // A field write leaves the structure revision alone, so a staleness-guarded
    // refresh would skip it; the edit sync must re-read unconditionally.
    sim.sync_after_edit();

    let (x, size) = sim.with_sprite_columns(|cols| (cols.x[0], cols.size[0]));
    assert_eq!(x, 640.0, "the written translation is in the x column");
    assert_eq!(size, 32.0, "the written size is in the size column");
    assert!(!sim.engine.borrow().sprites().lent());
    assert_eq!(sim.elapsed(), elapsed, "the edit sync does not tick");
    assert_eq!(sim.frames, frames, "the edit sync does not tick");
}

#[test]
fn a_field_write_outside_tick_reaches_the_lent_buffers() {
    let mut sim = scene_sim();
    sim.tick(STEP);
    sim.eval_script(LEND).expect("the columns lend");
    let generation = sim.engine.borrow().sprites().generation();
    let (elapsed, frames) = (sim.elapsed(), sim.frames);
    assert_eq!(sim.eval_script_f64("sumX()").unwrap(), 100.0);

    let registry = builtin_registry();
    sim.engine
        .borrow_mut()
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(700.0),
        )
        .expect("the translation writes");
    sim.sync_after_edit();

    assert!(
        sim.engine.borrow().sprites().lent(),
        "a steady edit keeps the lent buffers"
    );
    assert_eq!(sim.engine.borrow().sprites().generation(), generation);
    assert_eq!(sim.eval_script_f64("sumX()").unwrap(), 700.0);
    assert_eq!(sim.elapsed(), elapsed, "the edit sync does not tick");
    assert_eq!(sim.frames, frames, "the edit sync does not tick");
}

#[test]
fn component_edits_move_the_sprite_set_without_a_tick() {
    let mut sim = scene_sim();
    sim.sync_after_edit();
    assert_eq!(sim.sprite_count(), 1, "only the Arena node is a sprite");

    let registry = builtin_registry();
    let before = sim.engine.borrow().structure_rev();
    sim.engine
        .borrow_mut()
        .add_component(&registry, EntityHandle::Local(2), "SpriteSize")
        .expect("SpriteSize adds");
    sim.sync_after_edit();
    assert_eq!(sim.sprite_count(), 2, "the added sprite joins the columns");
    assert!(sim.engine.borrow().structure_rev() > before);

    let before = sim.engine.borrow().structure_rev();
    sim.engine
        .borrow_mut()
        .remove_component(&registry, EntityHandle::Local(2), "SpriteSize")
        .expect("SpriteSize removes");
    sim.sync_after_edit();
    assert_eq!(
        sim.sprite_count(),
        1,
        "the removed sprite leaves the columns"
    );
    assert!(sim.engine.borrow().structure_rev() > before);
    assert_eq!(sim.frames, 0, "no tick ran");
}

#[test]
fn a_component_edit_rebuilds_lent_columns_and_tombstones_the_old_view() {
    let mut sim = scene_sim();
    sim.tick(STEP);
    sim.eval_script(LEND).expect("the columns lend");
    assert!(sim.engine.borrow().sprites().lent());
    let generation = sim.engine.borrow().sprites().generation();

    let registry = builtin_registry();
    sim.engine
        .borrow_mut()
        .add_component(&registry, EntityHandle::Local(2), "SpriteSize")
        .expect("SpriteSize adds");
    sim.sync_after_edit();

    assert!(
        !sim.engine.borrow().sprites().lent(),
        "the borrower rebuilt the rows"
    );
    assert!(
        sim.engine.borrow().sprites().generation() > generation,
        "the structural edit bumps the generation"
    );
    assert_eq!(sim.sprite_count(), 2);
    let err = sim.eval_script_f64("sumX()").unwrap_err();
    assert!(err.contains("stale"), "the old view is tombstoned: {err}");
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
