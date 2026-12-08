//! The same determinism tests run on two hosts — native `cargo test` and wasm
//! via wasm-bindgen-test (Node) — against the shared fixture, which is
//! regenerated natively only.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bevy_ecs::prelude::ChildOf;
use colina_engine::{
    engine_10k, engine_anim, global_of, mix, spawn_hierarchy, EngineWorld, GlobalTransform,
    RngDomain, DET_SEED, ENGINE_ANIM_CHECKPOINTS, STATE_HASH_FORMAT,
};
use glam::Vec2;

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &str = include_str!("fixtures/det_golden.txt");
const STEP: f32 = 1.0 / 60.0;
const TOLERANCE: f32 = 1e-2;

struct Golden {
    format: u64,
    rng: Vec<u64>,
    engine_10k: Vec<(u64, u32, String)>,
    anim: Vec<(u64, u32, String)>,
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/det_golden.txt")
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

fn parse_golden(text: &str) -> Golden {
    let mut golden = Golden {
        format: 0,
        rng: Vec::new(),
        engine_10k: Vec::new(),
        anim: Vec::new(),
    };
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields[0] {
            "format" => {
                golden.format = fields[1].parse().unwrap_or_else(|err| {
                    panic!("line {}: bad format value: {err}", line_number + 1)
                });
            }
            "rng" => golden.rng.push(parse_hex(fields[1])),
            "engine_10k" => {
                let seed = parse_hex(parse_field(fields[1], "seed="));
                let tick = parse_field(fields[2], "tick=")
                    .parse()
                    .unwrap_or_else(|err| {
                        panic!("line {}: bad tick value: {err}", line_number + 1)
                    });
                golden.engine_10k.push((seed, tick, fields[3].to_string()));
            }
            "anim" => {
                let seed = parse_hex(parse_field(fields[1], "seed="));
                let tick = parse_field(fields[2], "tick=")
                    .parse()
                    .unwrap_or_else(|err| {
                        panic!("line {}: bad tick value: {err}", line_number + 1)
                    });
                golden.anim.push((seed, tick, fields[3].to_string()));
            }
            other => panic!("line {}: unknown record {other}", line_number + 1),
        }
    }
    golden
}

fn format_table(rows: &[(u32, String)]) -> String {
    if rows.is_empty() {
        return "(no rows)".to_string();
    }
    rows.iter()
        .map(|(tick, hex)| format!("  tick={tick} {hex}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn expected_checkpoints(golden: &Golden) -> Vec<(u32, String)> {
    golden
        .engine_10k
        .iter()
        .filter(|(seed, _, _)| *seed == DET_SEED)
        .map(|(_, tick, hex)| (*tick, hex.clone()))
        .collect()
}

fn actual_checkpoints(ticks: u32) -> Vec<(u32, String)> {
    engine_10k(DET_SEED, ticks)
        .expect("engine_10k must hash cleanly")
        .into_iter()
        .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
        .collect()
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "{what}: {actual} differs from {expected} by more than {TOLERANCE}"
    );
}

#[test]
fn rng_vectors_match_golden() {
    let golden = parse_golden(GOLDEN);
    assert_eq!(
        golden.rng.len(),
        8,
        "the fixture must pin the 8 addressed draws"
    );
    let domain = RngDomain(7);
    for (counter, expected) in golden.rng.iter().copied().enumerate() {
        let actual = mix(0x5EED_CAFE, domain, 1, counter as u32);
        assert_eq!(
            actual, expected,
            "RNG word mismatch at counter {counter} (expected 0x{expected:016x}, got 0x{actual:016x})"
        );
    }
}

/// ≈2 s by design: 10k entities × 600 ticks is the exit criterion itself.
#[test]
fn engine_10k_matches_golden() {
    let golden = parse_golden(GOLDEN);
    assert_eq!(
        golden.format, STATE_HASH_FORMAT,
        "the fixture was recorded for another state-hash format; re-record it"
    );
    let expected = expected_checkpoints(&golden);
    let actual = actual_checkpoints(600);
    assert_eq!(
        actual,
        expected,
        "engine_10k digests diverge from tests/fixtures/det_golden.txt\n\
         --- expected (fixture) ---\n{}\n--- actual ---\n{}",
        format_table(&expected),
        format_table(&actual)
    );
}

/// The animation probe: integer phase and frame arithmetic on every host.
#[test]
fn engine_anim_matches_golden() {
    let golden = parse_golden(GOLDEN);
    let expected: Vec<(u32, String)> = golden
        .anim
        .iter()
        .filter(|(seed, _, _)| *seed == DET_SEED)
        .map(|(_, tick, hex)| (*tick, hex.clone()))
        .collect();
    assert_eq!(
        expected.iter().map(|(tick, _)| *tick).collect::<Vec<_>>(),
        ENGINE_ANIM_CHECKPOINTS,
        "the fixture pins every animation checkpoint"
    );
    let actual: Vec<(u32, String)> = engine_anim(DET_SEED, ENGINE_ANIM_CHECKPOINTS[3])
        .expect("engine_anim must hash cleanly")
        .into_iter()
        .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
        .collect();
    assert_eq!(
        actual,
        expected,
        "engine_anim digests diverge from tests/fixtures/det_golden.txt\n\
         --- expected (fixture) ---\n{}\n--- actual ---\n{}",
        format_table(&expected),
        format_table(&actual)
    );
}

/// ≈4 s by design: two full runs of the 600-tick scenario.
#[test]
fn engine_10k_is_reproducible() {
    let first = engine_10k(DET_SEED, 600).expect("the probe must hash cleanly");
    let second = engine_10k(DET_SEED, 600).expect("the probe must hash cleanly");
    assert_eq!(
        first, second,
        "two runs of engine_10k must produce identical checkpoints"
    );
}

#[test]
fn hierarchy_probe_applies_parent_transform() {
    let mut world = EngineWorld::with_seed(3);
    let hierarchy = spawn_hierarchy(&mut world, Vec2::new(300.0, 200.0), 1);
    world.tick(STEP);

    assert_eq!(
        world
            .world()
            .get::<ChildOf>(hierarchy.mid)
            .expect("mid hangs under the root")
            .parent(),
        hierarchy.root,
        "mid must be a child of the root"
    );
    assert_eq!(
        world
            .world()
            .get::<ChildOf>(hierarchy.leaf)
            .expect("leaf hangs under the mid")
            .parent(),
        hierarchy.mid,
        "leaf must be a child of the mid"
    );

    // Independent composition of the chain; `libm` keeps the trig pure-Rust (redline 4).
    let theta = 0.6 + 0.1 * 1.0f32;
    let (sin_t, cos_t) = (libm::sinf(theta), libm::cosf(theta));
    let rot = |p: Vec2, s: f32, c: f32| Vec2::new(c * p.x - s * p.y, s * p.x + c * p.y);
    // mid local translation = (1 / 1.5) * R(-theta) * (40, 10)   (what the reparent derived)
    let mid_local = rot(Vec2::new(40.0, 10.0), -sin_t, cos_t) / 1.5;
    // mid linear = R(0.4) * diag(1.25, 0.8): scale first, then rotate
    let (s4, c4) = (libm::sinf(0.4), libm::cosf(0.4));
    let in_mid = rot(Vec2::new(15.0 * 1.25, 15.0 * 0.8), s4, c4) + mid_local;
    // root: rotation theta, uniform scale 1.5, at (300, 200)
    let expected = Vec2::new(300.0, 200.0) + 1.5 * rot(in_mid, sin_t, cos_t);
    let leaf_global = world
        .world()
        .get::<GlobalTransform>(hierarchy.leaf)
        .expect("leaf has a global transform")
        .translation();
    assert!(
        (leaf_global - expected).length() < 1e-2,
        "engine propagation {leaf_global} vs independent composition {expected}"
    );

    let mid_global = global_of(world.world(), hierarchy.mid)
        .expect("mid has a global transform")
        .translation();
    assert_close(mid_global.x, 340.0, "mid global x");
    assert_close(mid_global.y, 210.0, "mid global y");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/det_golden.txt (native only)"]
fn regenerate_golden() {
    let mut text = String::new();
    text.push_str(&format!(
        "# colina determinism golden vectors. State-hash format {STATE_HASH_FORMAT}.\n"
    ));
    text.push_str(
        "# Regenerate (native only) after an intentional change to the RNG, the schedule,\n",
    );
    text.push_str(
        "# the state hash or the scenarios, and record the reason in the commit message:\n",
    );
    text.push_str(
        "#   cargo test -p colina-engine --test det_golden -- --ignored regenerate_golden\n",
    );
    text.push_str("# Then confirm the wasm side: bash tools/det-check.sh\n");
    text.push_str(&format!("format {STATE_HASH_FORMAT}\n"));
    for counter in 0..8u32 {
        let word = mix(0x5EED_CAFE, RngDomain(7), 1, counter);
        text.push_str(&format!("rng 0x{word:016x}\n"));
    }
    for checkpoint in engine_10k(DET_SEED, 600).expect("engine_10k must hash cleanly") {
        text.push_str(&format!(
            "engine_10k seed=0x{DET_SEED:x} tick={} {}\n",
            checkpoint.tick,
            checkpoint.digest.to_hex()
        ));
    }
    for checkpoint in
        engine_anim(DET_SEED, ENGINE_ANIM_CHECKPOINTS[3]).expect("engine_anim must hash cleanly")
    {
        text.push_str(&format!(
            "anim seed=0x{DET_SEED:x} tick={} {}\n",
            checkpoint.tick,
            checkpoint.digest.to_hex()
        ));
    }
    let path = fixture_path();
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
