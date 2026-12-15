//! Deterministic operation-sequence fuzz: one seeded op stream drives the
//! engine world through the real QuickJS binding, so the same seed reproduces
//! the same digest on a host. A save body is restored mid-run and at the end;
//! corrupt or truncated bodies must fail soft, never panic.
//!
//! One test file, two hosts: native `cargo test` and wasm via
//! wasm-bindgen-test (Node). Native compares against the fixture, which is
//! regenerated natively only; wasm checks that two runs on the same host agree
//! (native and wasm are not required to match).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_binding::{AppSim, STEP};
use colina_engine::{
    mix, state_hash, to_unit_f64, EngineWorld, EntityId, OrderSerial, RngDomain, SaveError,
    ScriptApi, StateDigest, UserValue, DET_SEED, MAX_SAVE_BODY_BYTES, WORLD_SAVE_VERSION,
};

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &str = include_str!("fixtures/det_fuzz_golden.txt");
const GOLDEN_STEPS: u32 = 192;
const GOLDEN_SEEDS: usize = 8;
/// Fixed mutation budget for the corrupt-input fuzz.
const CORRUPT_ITERATIONS: usize = 10_000;
/// Steps of a short run that supplies the corrupt-input base body.
const CORRUPT_BASE_STEPS: u32 = 48;

const OP_DOMAIN: &str = "fuzz.op";
const SEED_DOMAIN: &str = "fuzz.seed";
const CORRUPT_DOMAIN: &str = "fuzz.corrupt";

/// Spawn probe range, the old 1280 x 720 arena as local test data: a probe
/// placement range, not a world boundary.
const PROBE_W: f32 = 1280.0;
const PROBE_H: f32 = 720.0;

/// The fixture script: all game state lives in the engine's declared state
/// table or in declared user components, so it enters the digest and travels
/// through a save body.
const SCRIPT: &str = r#"
const S = engine.state.declare({ gold: 0, level: 0 });
engine.user.declare("fuzz", { n: 0, flag: false, label: "" });
function update(dt) { S.gold = S.gold + 0.5; }
function bump(n) { S.gold = S.gold + n; S.level = S.level + 1; }
"#;

/// The one user schema the op stream attaches.
const USER_SCHEMA: &str = "fuzz";

/// The op alphabet: spawn monster, spawn player, despawn one, clear monsters,
/// tick 1..=4, script bump, user attach + set, user detach, velocity batch,
/// collider attach or remove.
const OPS: u64 = 10;

struct Golden {
    seed: u64,
    steps: u32,
    digest: String,
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/det_fuzz_golden.txt")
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

fn parse_golden(text: &str) -> Vec<Golden> {
    let mut rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            fields.first().copied(),
            Some("fuzz"),
            "line {}: expected a fuzz record",
            line_number + 1
        );
        assert_eq!(
            fields.len(),
            4,
            "line {}: expected 4 fields, got {}",
            line_number + 1,
            fields.len()
        );
        let seed = parse_hex(parse_field(fields[1], "seed="));
        let steps = parse_field(fields[2], "steps=")
            .parse()
            .unwrap_or_else(|err| panic!("line {}: bad step value: {err}", line_number + 1));
        rows.push(Golden {
            seed,
            steps,
            digest: fields[3].to_string(),
        });
    }
    rows
}

/// Seeds the fixture records: addressed draws of `fuzz.seed`, never the raw
/// loop index.
fn golden_seed(index: usize) -> u64 {
    mix(DET_SEED, RngDomain::from_name(SEED_DOMAIN), index as u64, 0)
}

/// One step's operation address: the whole op and its parameters come from
/// this word, `(seed, fuzz.op, index, 0)`.
fn op_word(seed: u64, index: u32) -> u64 {
    mix(seed, RngDomain::from_name(OP_DOMAIN), u64::from(index), 0)
}

fn unit_position(word: u64) -> (f32, f32) {
    let x = (to_unit_f64(word) * f64::from(PROBE_W)) as f32;
    let y = (to_unit_f64(word.rotate_left(32)) * f64::from(PROBE_H)) as f32;
    (x, y)
}

/// Entity bits in ascending `OrderSerial` order. New operations address an
/// entity by its position in this order, never by raw entity bits: native and
/// wasm number entities differently, and the op stream must not see that.
fn ordered_entity_bits(sim: &AppSim) -> Vec<i64> {
    let mut rows: Vec<(u64, u64)> = {
        let engine = sim.engine.borrow();
        engine
            .world()
            .iter_entities()
            .filter_map(|entity| {
                entity
                    .get::<OrderSerial>()
                    .map(|serial| (serial.0, entity.id().to_bits()))
            })
            .collect()
    };
    rows.sort_unstable_by_key(|row| row.0);
    rows.into_iter().map(|row| row.1 as i64).collect()
}

/// Despawn the entity at `word % count` in ascending `OrderSerial` order.
/// Raw entity bits never choose the target, and an empty world is a no-op.
fn despawn_by_serial(sim: &mut AppSim, word: u64) {
    let rows = ordered_entity_bits(sim);
    if rows.is_empty() {
        return;
    }
    let bits = rows[(word % rows.len() as u64) as usize] as u64;
    let Some(entity) = EntityId::from_bits(bits).and_then(EntityId::to_entity) else {
        return;
    };
    sim.engine
        .borrow_mut()
        .world_mut()
        .entity_mut(entity)
        .despawn();
}

/// One entity selected by `word`, in ascending `OrderSerial` order.
fn pick_entity(bits: &[i64], word: u64) -> Option<i64> {
    if bits.is_empty() {
        return None;
    }
    Some(bits[(word % bits.len() as u64) as usize])
}

/// The field a user-component op writes, chosen by `word`: `n` (number),
/// `flag` (boolean) or `label` (string).
fn user_field(word: u64) -> (&'static str, UserValue) {
    match (word >> 24) % 3 {
        0 => ("n", UserValue::Number(((word >> 32) % 4096) as f64 / 64.0)),
        1 => ("flag", UserValue::Bool(word & 1 == 1)),
        _ => ("label", UserValue::String(format!("v{}", word % 97).into())),
    }
}

/// Apply one operation. Every choice is a pure function of `(seed, index)`.
fn apply_step(sim: &mut AppSim, seed: u64, index: u32) {
    let word = op_word(seed, index);
    match word % OPS {
        0 => {
            let (x, y) = unit_position(word);
            sim.engine.borrow_mut().spawn_monster(x, y);
        }
        1 => {
            let (x, y) = unit_position(word);
            sim.engine.borrow_mut().spawn_player(x, y);
        }
        2 => despawn_by_serial(sim, word),
        3 => sim.engine.borrow_mut().clear_monsters(),
        4 => {
            let ticks = 1 + (word >> 8) % 4;
            for _ in 0..ticks {
                sim.tick(STEP);
            }
        }
        5 => {
            let amount = (word >> 16) % 8;
            let source = format!("bump({amount})");
            sim.eval_script(&source)
                .unwrap_or_else(|err| panic!("{source} must not throw: {err}"));
        }
        6 => {
            let rows = ordered_entity_bits(sim);
            let Some(id) = pick_entity(&rows, word >> 8) else {
                return;
            };
            let (field, value) = user_field(word);
            let mut engine = sim.engine.borrow_mut();
            engine.api_user_attach(id, USER_SCHEMA, None);
            engine.api_user_set(id, USER_SCHEMA, field, value);
        }
        7 => {
            let rows = ordered_entity_bits(sim);
            let Some(id) = pick_entity(&rows, word >> 16) else {
                return;
            };
            sim.engine.borrow_mut().api_user_detach(id, USER_SCHEMA);
        }
        8 => {
            let rows = ordered_entity_bits(sim);
            if rows.is_empty() {
                return;
            }
            let count = (1 + (word >> 8) % 4) as usize;
            let ids: Vec<i64> = rows.into_iter().take(count).collect();
            let mut vxs = Vec::with_capacity(ids.len());
            let mut vys = Vec::with_capacity(ids.len());
            for step in 0..ids.len() as u32 {
                vxs.push((to_unit_f64(word.rotate_left(16 + 8 * step)) * 480.0 - 240.0) as f32);
                vys.push((to_unit_f64(word.rotate_left(40 + 8 * step)) * 480.0 - 240.0) as f32);
            }
            sim.engine
                .borrow_mut()
                .api_velocity(&ids, &vxs, &vys)
                .unwrap_or_else(|err| panic!("the fuzz velocity batch must be accepted: {err}"));
        }
        _ => {
            let rows = ordered_entity_bits(sim);
            let Some(id) = pick_entity(&rows, word >> 32) else {
                return;
            };
            let mut engine = sim.engine.borrow_mut();
            if word & 1 == 0 {
                engine.api_collider(id, "box", Some(16.0), Some(16.0));
            } else {
                engine.api_collider(id, "none", None, None);
            }
        }
    }
}

/// Save the world, restore it into a fresh world and compare digests. The
/// restored world is never swapped into the running session.
fn save_load_digest(sim: &AppSim) -> StateDigest {
    let (body, original) = {
        let engine = sim.engine.borrow();
        let original = state_hash(engine.world())
            .unwrap_or_else(|err| panic!("the fuzz world must hash cleanly: {err}"));
        let body = engine
            .save_body()
            .unwrap_or_else(|err| panic!("the fuzz world must save: {err}"));
        (body, original)
    };
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body)
        .unwrap_or_else(|err| panic!("a saved fuzz world must restore: {err}"));
    let restored_digest =
        state_hash(restored.world()).expect("the restored fuzz world must hash cleanly");
    assert_eq!(
        restored_digest, original,
        "load_body must reproduce the saved world's state hash"
    );
    original
}

/// Run one seed: mid-run and final save/load round trips, then the final
/// digest. Returns `(mid, end)`.
fn run_seed(seed: u64, steps: u32) -> (StateDigest, StateDigest) {
    let mut sim = AppSim::boot_with_seed(SCRIPT, seed);
    let mut mid = None;
    for index in 0..steps {
        apply_step(&mut sim, seed, index);
        if index + 1 == steps / 2 {
            mid = Some(save_load_digest(&sim));
        }
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the fixture script must never throw: {:?}",
        sim.last_script_error()
    );
    let end = save_load_digest(&sim);
    (mid.expect("a run of at least two steps saves at mid"), end)
}

#[test]
fn fuzz_matches_golden() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_golden(GOLDEN);
        assert_eq!(
            golden.len(),
            GOLDEN_SEEDS,
            "the fixture must pin {GOLDEN_SEEDS} seeds"
        );
        for (index, row) in golden.iter().enumerate() {
            assert_eq!(
                row.seed,
                golden_seed(index),
                "fixture line {} must record the derived seed",
                index + 1
            );
            assert_eq!(
                row.steps, GOLDEN_STEPS,
                "the fixture must pin {GOLDEN_STEPS} steps"
            );
            let (_, end) = run_seed(row.seed, row.steps);
            assert_eq!(
                end.to_hex(),
                row.digest,
                "seed 0x{:016x} diverges from tests/fixtures/det_fuzz_golden.txt\n\
                 --- expected (fixture) ---\n{}\n--- actual ---\n{}",
                row.seed,
                row.digest,
                end.to_hex()
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for index in 0..GOLDEN_SEEDS {
            let seed = golden_seed(index);
            let first = run_seed(seed, GOLDEN_STEPS);
            let second = run_seed(seed, GOLDEN_STEPS);
            assert_eq!(
                first, second,
                "seed 0x{seed:016x} must be reproducible on the same host"
            );
        }
    }
}

#[test]
fn fuzz_is_reproducible_for_a_seed() {
    let seed = golden_seed(0);
    let first = run_seed(seed, GOLDEN_STEPS);
    let second = run_seed(seed, GOLDEN_STEPS);
    assert_eq!(
        first, second,
        "two runs of one seed must produce identical (mid, end) digests"
    );
    let other = run_seed(golden_seed(1), GOLDEN_STEPS);
    assert_ne!(
        other.1, first.1,
        "different seeds must drive different histories"
    );
}

/// Every decode attempt must report an error or a self-consistent world.
fn check_load(body: &[u8]) {
    if let Ok(world) = EngineWorld::load_body(WORLD_SAVE_VERSION, body) {
        state_hash(world.world()).expect("a decoded body must hash cleanly");
    }
}

fn fuzz_body() -> Vec<u8> {
    let seed = golden_seed(0);
    let mut sim = AppSim::boot_with_seed(SCRIPT, seed);
    for index in 0..CORRUPT_BASE_STEPS {
        apply_step(&mut sim, seed, index);
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "the fixture script must never throw: {:?}",
        sim.last_script_error()
    );
    let body = sim
        .engine
        .borrow()
        .save_body()
        .expect("the fuzz base world must save");
    body
}

#[test]
fn corrupt_save_bodies_never_panic() {
    let body = fuzz_body();

    // A wrong version is refused before the body is touched.
    assert_eq!(
        EngineWorld::load_body(0, &body).err(),
        Some(SaveError::UnsupportedVersion { version: 0 })
    );
    let newer = WORLD_SAVE_VERSION + 1;
    assert_eq!(
        EngineWorld::load_body(newer, &body).err(),
        Some(SaveError::UnsupportedVersion { version: newer })
    );

    // An oversized body is refused on its length, before any parse.
    let oversized = vec![0u8; MAX_SAVE_BODY_BYTES + 1];
    assert_eq!(
        EngineWorld::load_body(WORLD_SAVE_VERSION, &oversized).err(),
        Some(SaveError::TooLarge {
            bytes: MAX_SAVE_BODY_BYTES + 1,
            limit: MAX_SAVE_BODY_BYTES,
        })
    );

    // Every single byte flipped, and every truncation length.
    for position in 0..body.len() {
        let mut mutated = body.clone();
        mutated[position] ^= 1u8 << (position % 8);
        check_load(&mutated);
    }
    for length in 0..body.len() {
        check_load(&body[..length]);
    }

    // Fixed mutation budget; postcard is not self-describing, so a mutation
    // may still decode: the assertion is "no panic, and Ok hashes cleanly".
    let domain = RngDomain::from_name(CORRUPT_DOMAIN);
    for index in 0..CORRUPT_ITERATIONS {
        let key = index as u64;
        let word = mix(DET_SEED, domain, key, 0);
        match word % 4 {
            0 => {
                let mut mutated = body.clone();
                let position = ((word >> 8) as usize) % mutated.len();
                mutated[position] ^= (1u8 << ((word >> 16) % 8)) | ((word >> 24) as u8);
                check_load(&mutated);
            }
            1 => {
                let length = ((word >> 8) as usize) % (body.len() + 1);
                check_load(&body[..length]);
            }
            2 => {
                let length = 1 + ((word >> 8) as usize) % 96;
                let mut bytes = vec![0u8; length];
                for (offset, byte) in bytes.iter_mut().enumerate() {
                    *byte = (mix(DET_SEED, domain, key, 1 + offset as u32) >> 32) as u8;
                }
                check_load(&bytes);
            }
            _ => {
                let mut mutated = body.clone();
                let extra = 1 + ((word >> 8) % 8) as usize;
                let tail = mix(DET_SEED, domain, key, 1000);
                for offset in 0..extra {
                    mutated.push((tail >> (offset * 8)) as u8);
                }
                check_load(&mutated);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/det_fuzz_golden.txt (native only)"]
fn regenerate_golden() {
    let mut text = String::new();
    text.push_str("# colina determinism golden, operation fuzz (real QuickJS over EngineWorld).\n");
    text.push_str(
        "# Regenerate (native only) after an intentional change to the fuzz driver, the RNG,\n",
    );
    text.push_str("# the state hash or the engine; record the reason in the commit message:\n");
    text.push_str(
        "#   cargo test -p colina-binding --test det_fuzz -- --ignored regenerate_golden\n",
    );
    text.push_str("# Then confirm the wasm side: bash tools/det-check.sh\n");
    for index in 0..GOLDEN_SEEDS {
        let seed = golden_seed(index);
        let (_, end) = run_seed(seed, GOLDEN_STEPS);
        text.push_str(&format!(
            "fuzz seed=0x{seed:016x} steps={GOLDEN_STEPS} {}\n",
            end.to_hex()
        ));
    }
    let path = fixture_path();
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
