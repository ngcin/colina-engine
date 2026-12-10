//! `engine.spawn_sprite` through the real QuickJS binding: a script names a
//! texture by project-relative path and a region by name, a refused call is a
//! `0` answer with one log line, and the sample's lending → spawn → velocity →
//! kill sequence stays stable and reproducible.

use colina_binding::{AppSim, STEP};
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, PrefabLibrary, SpriteKeyTable, TextureBinding, TextureSlots,
};

const SHEET: u128 = 0x0005_1A7E;
const SLOT: u32 = 4;

const SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Hero",
     "components": {"Transform": {"translation": [100, 120]}, "Team": 0}}
  ]
}"#;

/// The sample's call sequence: borrow the columns, spawn three pickups on the
/// first update, write velocities, and collect by distance (row 0 is the
/// authored hero, rows 1.. are the pickups in spawn order).
const SCRIPT: &str = r#"
let player = 0;
let picks = [];
let spawned = false;
let coins = 0;
function update(dt) {
  const [xs, ys] = engine.positions();
  if (player === 0) player = engine.find("Hero");
  if (!spawned) {
    spawned = true;
    for (const item of [["gem", 200], ["coin", 260], ["gem", 320]]) {
      const id = engine.spawn_sprite("assets/items.png", item[0], item[1], 120);
      if (id !== 0) picks.push({ id: id, name: item[0] });
    }
    return;
  }
  if (xs.length === 1 + picks.length) {
    const doomed = [];
    for (let i = 0; i < picks.length; i++) {
      const dx = xs[0] - xs[i + 1];
      const dy = ys[0] - ys[i + 1];
      if (dx * dx + dy * dy < 1600) doomed.push(i);
    }
    for (const i of doomed) {
      engine.kill(picks[i].id);
      engine.log("collected " + picks[i].name); // libm-exempt: a script call, not a math call
      coins += 1;
    }
    for (const i of doomed.reverse()) picks.splice(i, 1);
  }
  if (picks.length > 0) {
    engine.velocity(picks.map((p) => p.id), picks.map(() => 0), picks.map(() => 0));
  }
  engine.velocity([player], [120], [0]);
}
"#;

fn guid(value: u128) -> AssetGuid {
    AssetGuid::from_u128(value)
}

/// The world a host hands a play session: an authored `Hero` (sprite row 0)
/// and the item sheet installed in both runtime tables.
fn world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sprite scene loads");
    let mut keys = SpriteKeyTable::new();
    keys.insert(
        guid(SHEET),
        "assets/items.png",
        2,
        vec!["gem".to_owned(), "coin".to_owned()],
    );
    world.world_mut().insert_resource(keys);
    let mut slots = TextureSlots::new();
    slots.set_binding(
        guid(SHEET),
        TextureBinding::with_regions_and_sizes(
            SLOT,
            vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]],
            vec![[16.0, 16.0], [16.0, 16.0]],
        ),
    );
    world.world_mut().insert_resource(slots);
    world.refresh_sprites();
    world
}

fn run(ticks: u32) -> (AppSim, String) {
    let mut sim = AppSim::resume(world(), SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    let hash = state_hash(sim.engine.borrow().world())
        .expect("the sprite world hashes cleanly")
        .to_hex();
    (sim, hash)
}

#[test]
fn argument_types_throw_english_errors() {
    let mut sim = AppSim::resume(world(), "function update(dt) {}");
    for (call, expected) in [
        (
            "engine.spawn_sprite(1, 'gem', 0, 0)",
            "path must be a string",
        ),
        (
            "engine.spawn_sprite('assets/items.png', null, 0, 0)",
            "region must be a string",
        ),
        (
            "engine.spawn_sprite('assets/items.png', 'gem', '0', 0)",
            "x must be a number",
        ),
        (
            "engine.spawn_sprite('assets/items.png', 'gem', 0, true)",
            "y must be a number",
        ),
    ] {
        let error = sim
            .eval_script(call)
            .expect_err("a wrong argument type must throw");
        assert!(
            error.contains("engine.spawn_sprite: ") && error.contains(expected),
            "{call}: {error}"
        );
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL errors do not count toward the fuse"
    );
}

#[test]
fn a_refused_value_answers_zero_and_logs_one_line() {
    let mut sim = AppSim::resume(world(), "function update(dt) {}");
    let before = sim.engine.borrow().entity_count();
    for call in [
        "engine.spawn_sprite('assets/none.png', '', 0, 0)",
        "engine.spawn_sprite('assets/items.png', '', 0, 0)",
        "engine.spawn_sprite('assets/items.png', 'jump', 0, 0)",
        "engine.spawn_sprite('assets/items.png', 'gem', 0 / 0, 0)",
        "engine.spawn_sprite('assets/items.png', 'gem', 1e300, 0)",
    ] {
        assert_eq!(
            sim.eval_script_f64(call)
                .unwrap_or_else(|error| panic!("{call}: {error}")),
            0.0,
            "{call} must answer 0"
        );
    }
    assert_eq!(
        sim.engine.borrow().entity_count(),
        before,
        "no half-built entity is left behind"
    );
    let log = sim.engine.borrow_mut().drain_script_log();
    assert_eq!(log.len(), 5, "{log:?}");
    for line in &log {
        assert!(line.starts_with("engine.spawn_sprite: "), "{line}");
    }
    assert!(log[0].contains("assets/none.png"), "{}", log[0]);
    assert!(log[1].contains("sliced"), "{}", log[1]);
    assert!(log[2].contains("jump"), "{}", log[2]);
    assert!(log[3].contains("finite"), "{}", log[3]);
    assert!(
        log[4].contains("finite"),
        "a f64 over the f32 range is refused: {}",
        log[4]
    );

    // The native shell has no host that installs the asset index: the world's
    // table is empty, so every path is refused.
    let mut bare = AppSim::boot_with_seed("", colina_engine::DET_SEED);
    assert_eq!(
        bare.eval_script_f64("engine.spawn_sprite('assets/items.png', 'gem', 0, 0)")
            .expect("the refusal is an answer, not a throw"),
        0.0
    );
    let log = bare.engine.borrow_mut().drain_script_log();
    assert_eq!(log.len(), 1);
    assert!(
        log[0].contains("is not a texture in this project"),
        "{log:?}"
    );
}

#[test]
fn a_lending_spawn_velocity_kill_loop_stays_stable_and_reproducible() {
    let (mut sim, first) = run(240);
    assert_eq!(
        sim.script_error_count(),
        0,
        "a structural change must not surface a stale view: {:?}",
        sim.last_script_error()
    );
    assert!(!sim.fuse_tripped(), "a sound script never trips the fuse");
    assert_eq!(
        sim.eval_script_f64("coins")
            .expect("coins is a script global"),
        3.0,
        "all three pickups are collected"
    );
    assert_eq!(
        sim.eval_script_f64("picks.length")
            .expect("picks is a script global"),
        0.0
    );
    let log = sim.engine.borrow_mut().drain_script_log();
    let collected: Vec<&str> = log
        .iter()
        .filter(|line| line.starts_with("collected "))
        .map(String::as_str)
        .collect();
    assert_eq!(
        collected,
        ["collected gem", "collected coin", "collected gem"]
    );
    assert_eq!(
        sim.engine.borrow().sprites().len(),
        1,
        "only the authored hero is left in the columns"
    );

    let (_, again) = run(240);
    assert_eq!(first, again, "the same call sequence must hash the same");
}
