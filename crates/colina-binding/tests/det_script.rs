//! Deterministic script channel: `script_boot` runs the
//! shipped `boot.js` over the real QuickJS binding. Native compares against
//! the checked-in digest; wasm checks that two runs on the same host agree.
//! The fixture is regenerated natively only.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node). `tools/det-check.sh` checks native against the fixture and wasm for
// same-host reproducibility.
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use colina_binding::{script_boot, AppSim, BOOT_JS, SCRIPT_FUSE_THRESHOLD, STEP};
#[cfg(not(target_arch = "wasm32"))]
use colina_engine::STATE_HASH_FORMAT;
use colina_engine::{
    mix, state_hash, to_unit_f64, AssetGuid, EngineWorld, PrefabLibrary, RngDomain, ScriptState,
    SpriteKeyTable, StateValue, DET_SEED,
};

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &str = include_str!("fixtures/det_script_golden.txt");
const GOLDEN_TICKS: u32 = 1200;
const MATH_RANDOM_DISABLED: &str =
    "Math.random() is disabled in the deterministic simulation VM; use engine.rand(domain, key)";
const DATE_DISABLED: &str =
    "Date is disabled in the deterministic simulation VM; use engine.tick()";

struct Golden {
    seed: u64,
    ticks: u32,
    digest: String,
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/det_script_golden.txt")
}

fn parse_field<'a>(field: &'a str, prefix: &str) -> &'a str {
    field
        .strip_prefix(prefix)
        .unwrap_or_else(|| panic!("expected a {prefix} field, got {field}"))
}

fn parse_hex(word: &str) -> u64 {
    let digits = word.strip_prefix("0x").unwrap_or(word);
    u64::from_str_radix(digits, 16).unwrap_or_else(|err| panic!("bad hex word {word}: {err}"))
}

/// The one record of `tag` in the fixture: its seed, tick count and digest.
fn parse_record(text: &str, tag: &str) -> Golden {
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first().copied() != Some(tag) {
            continue;
        }
        assert_eq!(
            fields.len(),
            4,
            "line {}: expected 4 fields, got {}",
            line_number + 1,
            fields.len()
        );
        let seed = parse_hex(parse_field(fields[1], "seed="));
        let ticks = parse_field(fields[2], "ticks=")
            .parse()
            .unwrap_or_else(|err| panic!("line {}: bad tick value: {err}", line_number + 1));
        return Golden {
            seed,
            ticks,
            digest: fields[3].to_string(),
        };
    }
    panic!("the fixture has no {tag} record");
}

/// The input scenario: a script-owned player whose velocity follows the keys
/// a host sets on a fixed tick schedule. The digest must match on native and
/// wasm, like `script_boot`.
const INPUT_TICKS: u32 = 240;
const INPUT_SCRIPT: &str = r#"
const hero = engine.spawn("player", 100, 100);
function update(dt) {
  const x = engine.input.down("KeyD") ? 1 : engine.input.down("KeyA") ? -1 : 0;
  const y = engine.input.down("KeyS") ? 1 : engine.input.down("KeyW") ? -1 : 0;
  engine.velocity([hero], [x * 60], [y * 60]);
}
"#;

fn input_probe(seed: u64, ticks: u32) -> String {
    let mut sim = AppSim::boot_with_seed(INPUT_SCRIPT, seed);
    for i in 0..ticks {
        match i {
            20 => {
                sim.engine.borrow_mut().set_key("KeyD", true);
            }
            80 => {
                sim.engine.borrow_mut().set_key("KeyD", false);
                sim.engine.borrow_mut().set_key("KeyW", true);
            }
            140 => {
                sim.engine.borrow_mut().set_key("KeyW", false);
                sim.engine.borrow_mut().set_key("KeyA", true);
            }
            200 => {
                sim.engine.borrow_mut().set_key("KeyA", false);
            }
            _ => {}
        }
        sim.tick(STEP);
    }
    let digest = state_hash(sim.engine.borrow().world())
        .expect("the input world must hash cleanly")
        .to_hex();
    digest
}

#[test]
fn input_keys_match_golden() {
    let first = input_probe(DET_SEED, INPUT_TICKS);
    let again = input_probe(DET_SEED, INPUT_TICKS);
    assert_eq!(again, first, "the same key schedule must be reproducible");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "input_keys");
        assert_eq!(golden.seed, DET_SEED, "the input fixture uses DET_SEED");
        assert_eq!(
            golden.ticks, INPUT_TICKS,
            "the input fixture pins {INPUT_TICKS} ticks"
        );
        assert_eq!(
            first, golden.digest,
            "the input probe diverges from tests/fixtures/det_script_golden.txt"
        );
    }
}

/// The sprite spawn scenario: a fixed cadence of `engine.spawn_sprite` calls,
/// a few refused calls that must leave no trace, and a velocity batch on the
/// generated entities. The world carries the key table before the script runs,
/// the way the wasm host installs it ahead of a play session.
const SPRITE_SPAWN_TICKS: u32 = 240;
const SPRITE_SPAWN_SCRIPT: &str = r#"
let spawned = [];
function update(dt) {
  const tick = engine.tick();
  if (tick % 20 === 0) {
    const name = tick % 40 === 0 ? "walk" : "idle";
    const id = engine.spawn_sprite("assets/hero.png", name, 60 + tick, 100 + (tick % 7) * 10);
    if (id !== 0) spawned.push(id);
    if (tick === 120) {
      engine.spawn_sprite("assets/hero.png", "jump", 0, 0);
      engine.spawn_sprite("assets/missing.png", "walk", 0, 0);
      engine.spawn_sprite("assets/hero.png", "", 0, 0);
      engine.spawn_sprite("assets/hero.png", "walk", 0 / 0, 0);
    }
  }
  if (spawned.length > 0) {
    const vx = spawned.map((_, i) => 20 + i);
    const vy = spawned.map((_, i) => -10 - i);
    engine.velocity(spawned, vx, vy);
  }
}
"#;

fn sprite_spawn_world(seed: u64) -> EngineWorld {
    let mut world = EngineWorld::with_seed(seed);
    let mut keys = SpriteKeyTable::new();
    keys.insert(
        AssetGuid::from_u128(0x51A3),
        "assets/hero.png",
        2,
        vec!["walk".to_owned(), "idle".to_owned()],
    );
    world.world_mut().insert_resource(keys);
    world
}

fn sprite_probe(seed: u64, ticks: u32) -> String {
    let mut sim = AppSim::resume(sprite_spawn_world(seed), SPRITE_SPAWN_SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the sprite probe must not throw: {:?}",
        sim.last_script_error()
    );
    let engine = sim.engine.borrow();
    state_hash(engine.world())
        .expect("the sprite world must hash cleanly")
        .to_hex()
}

#[test]
fn sprite_spawn_matches_golden() {
    let actual = sprite_probe(DET_SEED, SPRITE_SPAWN_TICKS);
    let again = sprite_probe(DET_SEED, SPRITE_SPAWN_TICKS);
    assert_eq!(again, actual, "two sprite probes must be reproducible");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "sprite_spawn");
        assert_eq!(golden.seed, DET_SEED, "the sprite fixture uses DET_SEED");
        assert_eq!(
            golden.ticks, SPRITE_SPAWN_TICKS,
            "the sprite fixture pins {SPRITE_SPAWN_TICKS} ticks"
        );
        assert_eq!(
            actual, golden.digest,
            "the sprite probe diverges from tests/fixtures/det_script_golden.txt"
        );
    }
}

/// The collision query scenario: a fixed grid of box colliders generated in
/// one row-major order, one `overlaps` and one `overlaps_with` per cell each
/// tick, the pair count and the flattened list rewritten into `ScriptState`
/// (so they enter the digest), and velocities driven by the partner counts.
///
/// The list holds generation ordinals, never raw entity ids: `overlaps`
/// answers entity bits, and those differ between native and wasm (the engine
/// test in `collision.rs` is where the canonical ordering itself is pinned).
const COLLISION_TICKS: u32 = 240;
const COLLISION_SCRIPT: &str = r#"
const cells = [];
const ordinals = new Map();
const S = engine.state.declare({ pairs: "" });

function init() {
  // 8 x 5 grid, row-major: the ordinal is the generation rank.
  for (let row = 0; row < 5; row++) {
    for (let col = 0; col < 8; col++) {
      const id = engine.spawn("monster", 120 + col * 15, 120 + row * 15);
      engine.collider(id, "box", 16, 16);
      ordinals.set(id, cells.length);
      cells.push(id);
    }
  }
}

function update(dt) {
  const flat = engine.overlaps();
  let list = "";
  for (let i = 0; i < flat.length; i++) {
    if (i > 0) list += ",";
    list += ordinals.get(flat[i]);
  }
  S.pairs = (flat.length / 2) + "|" + list;
  const vx = [], vy = [];
  for (let i = 0; i < cells.length; i++) {
    const partners = engine.overlaps_with(cells[i]).length;
    vx.push(partners === 0 ? 0 : ((i % 3) - 1) * 60);
    vy.push(partners === 0 ? 0 : ((i % 5) - 2) * 30);
  }
  engine.velocity(cells, vx, vy);
}
"#;

fn collision_probe(seed: u64, ticks: u32) -> String {
    let mut sim = AppSim::boot_with_seed(COLLISION_SCRIPT, seed);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the collision probe must not throw: {:?}",
        sim.last_script_error()
    );
    let engine = sim.engine.borrow();
    state_hash(engine.world())
        .expect("the collision world must hash cleanly")
        .to_hex()
}

#[test]
fn collision_pairs_match_golden() {
    // The 8 x 5 grid starts in contact: one tick must record 123 pairs, and
    // the list must hold generation ordinals ("0,1", ...), not raw ids.
    let mut one_tick = AppSim::boot_with_seed(COLLISION_SCRIPT, DET_SEED);
    one_tick.tick(STEP);
    let text = {
        let engine = one_tick.engine.borrow();
        let state = engine.world().resource::<ScriptState>();
        match state.read("pairs").expect("the field is declared") {
            StateValue::String(text) => text.clone(),
            other => panic!("pairs must be a string field, got {other:?}"),
        }
    };
    assert!(
        text.starts_with("123|0,1,"),
        "the first tick must flatten the 123 pairs by generation ordinal, got: {text}"
    );

    let actual = collision_probe(DET_SEED, COLLISION_TICKS);
    let again = collision_probe(DET_SEED, COLLISION_TICKS);
    assert_eq!(again, actual, "two collision probes must be reproducible");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "collision_pairs");
        assert_eq!(golden.seed, DET_SEED, "the collision fixture uses DET_SEED");
        assert_eq!(
            golden.ticks, COLLISION_TICKS,
            "the collision fixture pins {COLLISION_TICKS} ticks"
        );
        assert_eq!(
            actual, golden.digest,
            "the collision probe diverges from tests/fixtures/det_script_golden.txt"
        );
    }
}

/// The script-driven swarm scenario: two profile nodes, both teams spawned
/// from the script, a first wave reaped by `engine.swarm.recycle` and a second
/// wave spawned to keep running; the final digest pins the whole sequence.
const SWARM_SCRIPT_TICKS: u32 = 300;
const SWARM_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 3,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 120, "health": 24, "damage": 3, "reach": 20,
         "attack_ticks": 4, "radius": 8, "separation": 16, "sight": 512
       }}},
    {"id": 2, "parent": null, "order": 1, "name": "Brute",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 90, "health": 36, "damage": 5, "reach": 22,
         "attack_ticks": 6, "radius": 10, "separation": 20, "sight": 512
       }}}
  ]
}"#;
const SWARM_SCRIPT: &str = r#"
const S = engine.state.declare({ waves: 0 });
globalThis.grunt = engine.find("Grunt");
globalThis.brute = engine.find("Brute");
function spawn_wave() {
  engine.swarm.spawn(grunt, 0, 40, 400, 360);
  engine.swarm.spawn(brute, 1, 40, 800, 360);
  S.waves = S.waves + 1;
}
function update(dt) {
  const tick = engine.tick();
  if (tick === 1) spawn_wave();
  if (tick === 150) {
    engine.swarm.recycle();
    spawn_wave();
  }
}
"#;

fn swarm_script_world(seed: u64) -> EngineWorld {
    let mut world = EngineWorld::with_seed(seed);
    world
        .spawn_scene_file(SWARM_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the swarm scene loads");
    world
}

fn swarm_script_probe(seed: u64, ticks: u32) -> String {
    let mut sim = AppSim::resume(swarm_script_world(seed), SWARM_SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the swarm script must not throw: {:?}",
        sim.last_script_error()
    );
    let engine = sim.engine.borrow();
    state_hash(engine.world())
        .expect("the swarm script world must hash cleanly")
        .to_hex()
}

#[test]
fn swarm_cycle_matches_golden() {
    let actual = swarm_script_probe(DET_SEED, SWARM_SCRIPT_TICKS);
    let again = swarm_script_probe(DET_SEED, SWARM_SCRIPT_TICKS);
    assert_eq!(
        again, actual,
        "two swarm script probes must be reproducible"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "swarm_cycle");
        assert_eq!(golden.seed, DET_SEED, "the swarm fixture uses DET_SEED");
        assert_eq!(
            golden.ticks, SWARM_SCRIPT_TICKS,
            "the swarm fixture pins {SWARM_SCRIPT_TICKS} ticks"
        );
        assert_eq!(
            actual, golden.digest,
            "the swarm script probe diverges from tests/fixtures/det_script_golden.txt"
        );
    }
}

const SWARM_STATUS_TICKS: u32 = 180;
const SWARM_STATUS_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Grunt",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 60, "health": 10, "damage": 1, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
       }}}
  ]
}"#;
const SWARM_STATUS_SCRIPT: &str = r#"
engine.swarm.state(1, { speed: 1.5 });
engine.swarm.state(2, { armor: 2 });
engine.swarm.state(3, { attackRate: 2 });
globalThis.grunt = engine.find("Grunt");
function update(dt) {
  const tick = engine.tick();
  if (tick === 1) {
    engine.swarm.spawn(grunt, 0, 40, 400, 360);
    engine.swarm.spawn(grunt, 1, 40, 800, 360);
  }
  if (tick === 2) {
    engine.swarm.apply({ team: 0 }, 1, 60);
    engine.swarm.apply({ team: 1 }, 2, 60);
  }
  if (tick === 40) {
    engine.swarm.apply({ team: 0 }, 3, 60);
  }
}
"#;

fn swarm_status_world(seed: u64) -> EngineWorld {
    let mut world = EngineWorld::with_seed(seed);
    world
        .spawn_scene_file(SWARM_STATUS_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the swarm status scene loads");
    world
}

fn swarm_status_probe(seed: u64, ticks: u32) -> String {
    let mut sim = AppSim::resume(swarm_status_world(seed), SWARM_STATUS_SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the swarm status script must not throw: {:?}",
        sim.last_script_error()
    );
    let engine = sim.engine.borrow();
    state_hash(engine.world())
        .expect("the swarm status script world must hash cleanly")
        .to_hex()
}

#[test]
fn swarm_status_matches_golden() {
    let actual = swarm_status_probe(DET_SEED, SWARM_STATUS_TICKS);
    let again = swarm_status_probe(DET_SEED, SWARM_STATUS_TICKS);
    assert_eq!(
        again, actual,
        "two swarm status script probes must be reproducible"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "swarm_status");
        assert_eq!(
            golden.seed, DET_SEED,
            "the swarm status fixture uses DET_SEED"
        );
        assert_eq!(
            golden.ticks, SWARM_STATUS_TICKS,
            "the swarm status fixture pins {SWARM_STATUS_TICKS} ticks"
        );
        assert_eq!(
            actual, golden.digest,
            "the swarm status script probe diverges from tests/fixtures/det_script_golden.txt"
        );
    }
}

#[test]
fn script_boot_matches_golden() {
    let actual = script_boot(DET_SEED, GOLDEN_TICKS)
        .expect("script_boot must hash cleanly")
        .to_hex();
    let again = script_boot(DET_SEED, GOLDEN_TICKS)
        .expect("script_boot must hash cleanly")
        .to_hex();
    assert_eq!(again, actual, "two script_boot runs must be reproducible");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_record(GOLDEN, "script_boot");
        assert_eq!(
            golden.seed, DET_SEED,
            "the fixture must be recorded for DET_SEED"
        );
        assert_eq!(
            golden.ticks, GOLDEN_TICKS,
            "the fixture must pin {GOLDEN_TICKS} ticks"
        );
        assert_eq!(
            actual, golden.digest,
            "script_boot diverges from tests/fixtures/det_script_golden.txt\n\
             --- expected (fixture) ---\n{}\n--- actual ---\n{}",
            golden.digest, actual
        );
    }
}

#[test]
fn script_boot_is_reproducible_and_spawns() {
    let first = script_boot(DET_SEED, GOLDEN_TICKS).expect("script_boot must hash cleanly");
    let second = script_boot(DET_SEED, GOLDEN_TICKS).expect("script_boot must hash cleanly");
    assert_eq!(
        first, second,
        "two script_boot runs must produce identical digests"
    );

    let mut sim = AppSim::boot_with_seed(BOOT_JS, DET_SEED);
    for _ in 0..GOLDEN_TICKS {
        sim.tick(STEP);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "boot.js must not throw: {:?}",
        sim.last_script_error()
    );
    assert_eq!(
        sim.monsters(),
        65,
        "60 init monsters + one spawn every 240 script ticks"
    );
    assert_eq!(sim.players(), 1, "init spawns exactly one player");
    let manual = state_hash(sim.engine.borrow().world()).expect("the manual run must hash cleanly");
    assert_eq!(
        manual, first,
        "the manual AppSim run must match script_boot"
    );

    let other_seed =
        script_boot(DET_SEED ^ 1, GOLDEN_TICKS).expect("script_boot must hash cleanly");
    assert_ne!(other_seed, first, "script draws must depend on the seed");
}

#[test]
fn engine_rand_is_pure_and_matches_the_rust_rng() {
    let mut sim = AppSim::boot_with_seed("function update(dt) {}", DET_SEED);
    for _ in 0..3 {
        sim.tick(STEP);
    }
    let tick = sim
        .eval_script_f64("engine.tick()")
        .expect("engine.tick() must evaluate");
    assert_eq!(tick, 3.0, "three ticks must advance the counter to 3");

    let domain = RngDomain::from_name("probe");
    let first = sim
        .eval_script_f64("engine.rand('probe', 7)")
        .expect("engine.rand must evaluate");
    let second = sim
        .eval_script_f64("engine.rand('probe', 7)")
        .expect("engine.rand must evaluate");
    assert_eq!(
        first,
        to_unit_f64(mix(DET_SEED, domain, 7, 3)),
        "engine.rand must match to_unit_f64(mix(seed, domain, key, tick))"
    );
    assert_eq!(
        second, first,
        "repeat draws at one address must not consume hidden state"
    );

    let negative_key = sim
        .eval_script_f64("engine.rand('probe', -1)")
        .expect("engine.rand must evaluate");
    assert_eq!(
        negative_key,
        to_unit_f64(mix(DET_SEED, domain, u64::MAX, 3)),
        "a negative key must map to its two's-complement u64 bits"
    );

    let max_safe_key = sim
        .eval_script_f64("engine.rand('probe', 2 ** 53 - 1)")
        .expect("engine.rand must evaluate");
    assert_eq!(
        max_safe_key,
        to_unit_f64(mix(DET_SEED, domain, (1u64 << 53) - 1, 3)),
        "2^53 - 1 is a safe integer and must be addressed as-is"
    );

    let min_safe_key = sim
        .eval_script_f64("engine.rand('probe', -(2 ** 53 - 1))")
        .expect("engine.rand must evaluate");
    assert_eq!(
        min_safe_key,
        to_unit_f64(mix(DET_SEED, domain, (-(2i64.pow(53) - 1)) as u64, 3)),
        "-(2^53 - 1) is a safe integer and must keep its bit pattern"
    );

    let illegal = [
        ("2.5", "2.5"),
        ("2 ** 53", "9007199254740992"),
        ("-(2 ** 53)", "-9007199254740992"),
        ("0 / 0", "NaN"),
        ("Infinity", "Infinity"),
        ("\"7\"", "7 (string)"),
        ("null", "null (null)"),
        ("true", "true (boolean)"),
        ("10n", "10 (bigint)"),
        ("Symbol()", "<unprintable> (symbol)"),
        (
            "({ toString() { throw new Error('boom'); } })",
            "<unprintable> (object)",
        ),
    ];
    let prefix = "engine.rand: key must be a safe integer (|key| <= 2^53 - 1), got ";
    for (expr, expected) in illegal {
        let source = format!("engine.rand('probe', {expr})");
        let error = sim
            .eval_script(&source)
            .expect_err("an illegal key must throw instead of aliasing");
        assert!(
            error.contains(&format!("{prefix}{expected}")),
            "{expr}: expected '{prefix}{expected}', got: {error}"
        );
    }

    let before = state_hash(sim.engine.borrow().world()).expect("the world must hash cleanly");
    sim.eval_script("for (let k = 0; k < 200; k++) engine.rand('drain', k)")
        .expect("drain draws must evaluate");
    let after = state_hash(sim.engine.borrow().world()).expect("the world must hash cleanly");
    assert_eq!(before, after, "draws must not leave state behind");

    let mut fusing =
        AppSim::boot_with_seed("function update(dt) { engine.rand(\"x\", 0.5); }", DET_SEED);
    fusing.tick(STEP);
    assert_eq!(
        fusing.script_error_count(),
        1,
        "an illegal key in a callback must count toward the fuse"
    );
    let callback_error = fusing
        .last_script_error()
        .expect("the callback throw must be recorded");
    assert!(
        callback_error.contains("key must be a safe integer"),
        "the callback error must name the safe-integer rule, got: {callback_error}"
    );
    assert!(
        callback_error.contains("got 0.5"),
        "the callback error must show the offending key, got: {callback_error}"
    );
}

#[test]
fn math_random_is_disabled_and_fuses_without_killing_engine() {
    const RANDOM_BOOT: &str = "function init() { engine.spawn(\"player\", 5, 5); } \
                               function update(dt) { Math.random(); }";
    let mut sim = AppSim::boot_with_seed(RANDOM_BOOT, 1);
    sim.tick(STEP);
    assert_eq!(
        sim.script_error_count(),
        1,
        "the first Math.random throw must be counted"
    );
    let error = sim
        .last_script_error()
        .expect("the Math.random throw must be recorded");
    assert!(
        error.contains(MATH_RANDOM_DISABLED),
        "the error must carry the guidance, got: {error}"
    );

    for _ in 1..SCRIPT_FUSE_THRESHOLD {
        sim.tick(STEP);
    }
    assert!(
        sim.fuse_tripped(),
        "reaching the threshold must trip the fuse"
    );
    assert_eq!(sim.script_error_count(), SCRIPT_FUSE_THRESHOLD);
    assert_eq!(
        sim.players(),
        1,
        "the engine must keep running after the fuse trips"
    );
    let expected_elapsed = SCRIPT_FUSE_THRESHOLD as f32 * STEP;
    assert!(
        (sim.elapsed() - expected_elapsed).abs() < 1e-3,
        "elapsed {} must equal {expected_elapsed} after the fused ticks",
        sim.elapsed()
    );

    let frozen = sim.script_error_count();
    sim.tick(STEP);
    assert_eq!(
        sim.script_error_count(),
        frozen,
        "the fuse must stop counting after it trips"
    );

    let repl_error = sim
        .eval_script("Math.random()")
        .expect_err("the REPL must surface the disabled Math.random");
    assert!(
        repl_error.contains(MATH_RANDOM_DISABLED),
        "the REPL error must carry the guidance, got: {repl_error}"
    );
    assert_eq!(
        sim.script_error_count(),
        frozen,
        "REPL errors must not count toward the fuse"
    );

    assert!(
        sim.eval_script("Object.defineProperty(Math, 'random', { value: () => 0.5 })")
            .is_err(),
        "the guard property must be non-configurable, so scripts cannot restore Math.random"
    );
    assert_eq!(
        sim.script_error_count(),
        frozen,
        "the failed restore attempt must not count toward the fuse"
    );
}

#[test]
fn date_is_disabled_and_its_guard_cannot_be_restored() {
    let mut sim = AppSim::boot_with_seed("function update(dt) { Date.now(); }", 1);
    sim.tick(STEP);
    assert_eq!(
        sim.script_error_count(),
        1,
        "the first Date throw must be counted"
    );
    let error = sim
        .last_script_error()
        .expect("the Date throw must be recorded");
    assert!(
        error.contains(DATE_DISABLED),
        "the error must carry the guidance, got: {error}"
    );

    let now_error = sim
        .eval_script("Date.now()")
        .expect_err("the REPL must surface the disabled Date.now");
    assert!(
        now_error.contains(DATE_DISABLED),
        "the now error must carry the guidance, got: {now_error}"
    );
    let construct_error = sim
        .eval_script("new Date()")
        .expect_err("the REPL must surface the disabled Date constructor");
    assert!(
        now_error.contains(" at eval_script:"),
        "the now error must carry a location, got: {now_error}"
    );
    assert!(
        construct_error.contains(" at eval_script:"),
        "the construct error must carry a location, got: {construct_error}"
    );
    let now_message = now_error
        .split(" at eval_script:")
        .next()
        .expect("the now error has a message");
    let construct_message = construct_error
        .split(" at eval_script:")
        .next()
        .expect("the construct error has a message");
    assert_eq!(
        now_message, construct_message,
        "Date.now() and new Date() must throw the same message"
    );

    assert!(
        sim.eval_script("Object.defineProperty(globalThis, 'Date', { value: function () {} })")
            .is_err(),
        "the Date guard must be non-configurable and non-writable, so scripts cannot restore Date"
    );
    let restored = sim
        .eval_script("Date = function () {};")
        .expect_err("assignment must not restore a working Date");
    assert!(
        restored.contains("read-only"),
        "the assignment must be rejected as read-only, got: {restored}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/det_script_golden.txt (native only)"]
fn regenerate_golden() {
    let digest = script_boot(DET_SEED, GOLDEN_TICKS).expect("script_boot must hash cleanly");
    let mut text = String::new();
    text.push_str(&format!(
        "# colina determinism golden, script path (boot.js over the QuickJS binding). State-hash format {STATE_HASH_FORMAT}.\n",
    ));
    text.push_str(
        "# Regenerate (native only) after an intentional change to boot.js, the RNG, the state hash or the script API:\n",
    );
    text.push_str(
        "#   cargo test -p colina-binding --test det_script -- --ignored regenerate_golden\n",
    );
    text.push_str(&format!(
        "script_boot seed=0x{DET_SEED:x} ticks={GOLDEN_TICKS} {}\n",
        digest.to_hex()
    ));
    text.push_str(&format!(
        "input_keys seed=0x{DET_SEED:x} ticks={INPUT_TICKS} {}\n",
        input_probe(DET_SEED, INPUT_TICKS)
    ));
    text.push_str(&format!(
        "sprite_spawn seed=0x{DET_SEED:x} ticks={SPRITE_SPAWN_TICKS} {}\n",
        sprite_probe(DET_SEED, SPRITE_SPAWN_TICKS)
    ));
    text.push_str(&format!(
        "collision_pairs seed=0x{DET_SEED:x} ticks={COLLISION_TICKS} {}\n",
        collision_probe(DET_SEED, COLLISION_TICKS)
    ));
    text.push_str(&format!(
        "swarm_cycle seed=0x{DET_SEED:x} ticks={SWARM_SCRIPT_TICKS} {}\n",
        swarm_script_probe(DET_SEED, SWARM_SCRIPT_TICKS)
    ));
    text.push_str(&format!(
        "swarm_status seed=0x{DET_SEED:x} ticks={SWARM_STATUS_TICKS} {}\n",
        swarm_status_probe(DET_SEED, SWARM_STATUS_TICKS)
    ));
    let path = fixture_path();
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
