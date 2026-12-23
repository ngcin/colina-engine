//! Script input and the velocity write-back: keys and the pointer reach the
//! script, `engine.find` names an authored node, and `engine.velocity` moves
//! it through the existing `movement` system.

use colina_binding::{AppSim, STEP};
use colina_engine::{state_hash, AssetGuid, PrefabLibrary};

const SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Hero",
     "components": {"Transform": {"translation": [100, 100]}, "Team": 0}}
  ]
}"#;

const SCRIPT: &str = r#"
let hero = 0;
let last = null;
let lastScreen = null;
function update(dt) {
  if (hero === 0) hero = engine.find("Hero");
  const right = engine.input.down("KeyD") ? 1 : 0;
  const left = engine.input.down("KeyA") ? 1 : 0;
  engine.velocity([hero], [(right - left) * 60], [0]);
  last = engine.input.pointer();
  lastScreen = engine.input.screenPointer();
}
"#;

fn sim() -> AppSim {
    let sim = AppSim::boot_with_seed(SCRIPT, colina_engine::DET_SEED);
    sim.engine
        .borrow_mut()
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the input scene loads");
    sim
}

fn hero_x(sim: &AppSim) -> f32 {
    let engine = sim.engine.borrow();
    let x = engine
        .world()
        .iter_entities()
        .find_map(|entity| {
            let meta = entity.get::<colina_engine::SceneNodeMeta>()?;
            if meta.name != "Hero" {
                return None;
            }
            entity
                .get::<colina_engine::GlobalTransform>()
                .map(|global| global.translation().x)
        })
        .expect("Hero is alive");
    x
}

#[test]
fn keys_move_the_authored_hero_and_releasing_stops_it() {
    let mut sim = sim();
    sim.tick(STEP);
    assert_ne!(sim.eval_script_f64("hero").unwrap(), 0.0);
    assert_eq!(
        sim.eval_script_f64("engine.input.down('KeyD') ? 1 : 0")
            .unwrap(),
        0.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.input.pointer() === null ? 1 : 0")
            .unwrap(),
        1.0
    );

    let start = hero_x(&sim);
    sim.engine.borrow_mut().set_key("KeyD", true);
    for _ in 0..30 {
        sim.tick(STEP);
    }
    let moving = hero_x(&sim);
    assert!(
        moving > start + 10.0,
        "KeyD moves the hero right ({start} -> {moving})"
    );

    sim.engine.borrow_mut().set_key("KeyD", false);
    sim.tick(STEP);
    sim.tick(STEP);
    let stopped = hero_x(&sim);
    sim.tick(STEP);
    assert_eq!(
        hero_x(&sim),
        stopped,
        "a released key leaves velocity at zero"
    );
}

#[test]
fn pointer_reaches_the_script_with_both_points_and_clears() {
    let mut sim = sim();
    sim.engine
        .borrow_mut()
        .set_pointer(12.5, -3.0, 640.0, 360.0);
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("last[0]").unwrap(), 12.5);
    assert_eq!(sim.eval_script_f64("last[1]").unwrap(), -3.0);
    assert_eq!(sim.eval_script_f64("lastScreen[0]").unwrap(), 640.0);
    assert_eq!(sim.eval_script_f64("lastScreen[1]").unwrap(), 360.0);
    assert_eq!(
        sim.eval_script_f64("engine.input.screenPointer() === null ? 1 : 0")
            .unwrap(),
        0.0
    );
    sim.engine.borrow_mut().clear_pointer();
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("last === null ? 1 : 0").unwrap(), 1.0);
    assert_eq!(
        sim.eval_script_f64("lastScreen === null ? 1 : 0").unwrap(),
        1.0
    );
}

#[test]
fn pointer_refuses_non_finite_without_writing_half() {
    let mut sim = sim();
    assert!(sim
        .engine
        .borrow_mut()
        .set_pointer(12.5, -3.0, 640.0, 360.0));
    sim.tick(STEP);
    assert!(!sim.engine.borrow_mut().set_pointer(f32::NAN, 0.0, 1.0, 2.0));
    assert!(!sim
        .engine
        .borrow_mut()
        .set_pointer(0.0, 0.0, f32::INFINITY, 2.0));
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("last[0]").unwrap(), 12.5);
    assert_eq!(sim.eval_script_f64("last[1]").unwrap(), -3.0);
    assert_eq!(sim.eval_script_f64("lastScreen[0]").unwrap(), 640.0);
    assert_eq!(sim.eval_script_f64("lastScreen[1]").unwrap(), 360.0);
}

#[test]
fn velocity_refuses_a_bad_batch_without_a_partial_write() {
    let mut sim = sim();
    let hero = sim.eval_script_f64("hero").unwrap() as i64;
    let before = sim.eval_script_f64(&format!("engine.velocity([{hero}], [1], []); 0"));
    assert!(before.is_err(), "a length mismatch throws");
    let untouched = sim.eval_script_f64(&format!(
        "(() => {{ try {{ engine.velocity([{hero}], [1], []); return 0; }} catch (e) {{ return 1; }} }})()"
    )).unwrap();
    assert_eq!(untouched, 1.0);
    let dead = sim.eval_script_f64(
        "(() => { try { engine.velocity([0], [1], [0]); return 0; } catch (e) { return 1; } })()",
    ).unwrap();
    assert_eq!(dead, 1.0);
}

#[test]
fn the_same_key_schedule_hashes_the_same() {
    let schedule = |sim: &mut AppSim| {
        for i in 0..120 {
            if i == 10 {
                sim.engine.borrow_mut().set_key("KeyD", true);
            }
            if i == 70 {
                sim.engine.borrow_mut().set_key("KeyD", false);
            }
            sim.tick(STEP);
        }
    };
    let mut first = sim();
    let mut second = sim();
    schedule(&mut first);
    schedule(&mut second);
    let a = state_hash(first.engine.borrow().world()).unwrap();
    let b = state_hash(second.engine.borrow().world()).unwrap();
    assert_eq!(a, b, "same seed and key schedule must hash the same");

    let mut idle = sim();
    for _ in 0..120 {
        idle.tick(STEP);
    }
    let c = state_hash(idle.engine.borrow().world()).unwrap();
    assert_ne!(a, c, "input that moved the hero changes the world hash");
}
