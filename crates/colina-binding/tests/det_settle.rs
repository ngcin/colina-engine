//! Deterministic suspend settle: one host-measured gap goes to the script's
//! `settle(seconds)` callback in a single call, with no tick and no fixed-step
//! debt. Native compares against the checked-in digest; wasm checks that two
//! runs on the same host agree. The fixture is regenerated natively only.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node). `tools/det-check.sh` checks native against the fixture and wasm for
// same-host reproducibility.
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use colina_binding::{AppSim, MAX_SETTLE_SECONDS, SCRIPT_FUSE_THRESHOLD, STEP};
#[cfg(not(target_arch = "wasm32"))]
use colina_engine::STATE_HASH_FORMAT;
use colina_engine::{state_hash, DET_SEED};

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &str = include_str!("fixtures/det_settle_golden.txt");
const GOLDEN_SECONDS: f64 = 7.25;

/// The settle script: the callback writes typed script state, which is part of
/// the state hash, so the settled values are the digest's own witness.
const SETTLE_JS: &str = "\
globalThis.S = engine.state.declare({ settled: 0, calls: 0 });
function settle(seconds) { S.settled = S.settled + seconds; S.calls = S.calls + 1; }
";

struct Golden {
    seed: u64,
    seconds: f64,
    digest: String,
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/det_settle_golden.txt")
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
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            fields.first().copied(),
            Some("settle"),
            "line {}: expected a settle record",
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
        let seconds = parse_field(fields[2], "seconds=")
            .parse()
            .unwrap_or_else(|err| panic!("line {}: bad seconds value: {err}", line_number + 1));
        return Golden {
            seed,
            seconds,
            digest: fields[3].to_string(),
        };
    }
    panic!("the fixture has no settle record");
}

fn digest(sim: &AppSim) -> String {
    state_hash(sim.engine.borrow().world())
        .expect("the settle world hashes cleanly")
        .to_hex()
}

fn settled_sim(seconds: f64) -> AppSim {
    let mut sim = AppSim::boot_with_seed(SETTLE_JS, DET_SEED);
    assert!(sim.settle_suspended(seconds), "a valid gap is accepted");
    sim
}

#[test]
fn settle_matches_golden() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let golden = parse_golden(GOLDEN);
        assert_eq!(
            golden.seed, DET_SEED,
            "the fixture must be recorded for DET_SEED"
        );
        assert_eq!(
            golden.seconds, GOLDEN_SECONDS,
            "the fixture must pin the recorded gap"
        );
        let mut sim = AppSim::boot_with_seed(SETTLE_JS, golden.seed);
        assert!(sim.settle_suspended(golden.seconds));
        let actual = digest(&sim);
        assert_eq!(
            actual, golden.digest,
            "settle diverges from tests/fixtures/det_settle_golden.txt\n\
             --- expected (fixture) ---\n{}\n--- actual ---\n{}",
            golden.digest, actual
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let first = digest(&settled_sim(GOLDEN_SECONDS));
        let second = digest(&settled_sim(GOLDEN_SECONDS));
        assert_eq!(first, second, "two wasm settle runs must agree");
    }
}

#[test]
fn the_same_gap_twice_is_reproducible_and_a_different_gap_moves_the_digest() {
    let mut first = settled_sim(GOLDEN_SECONDS);
    let second = settled_sim(GOLDEN_SECONDS);
    assert_eq!(digest(&first), digest(&second), "same gap, same hash");
    assert_eq!(
        first.eval_script_f64("S.calls").unwrap(),
        1.0,
        "one settle call runs the callback once"
    );

    let longer = settled_sim(GOLDEN_SECONDS + 0.5);
    assert_ne!(
        digest(&first),
        digest(&longer),
        "a different gap must move the hash"
    );
    assert_eq!(first.frames, 0, "settle must not count a fixed-step frame");
    assert_eq!(first.elapsed(), 0.0, "settle must not advance SimTime");
}

#[test]
fn invalid_gaps_are_refused_without_moving_the_hash() {
    let mut sim = AppSim::boot_with_seed(SETTLE_JS, DET_SEED);
    let before = digest(&sim);
    for seconds in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!sim.settle_suspended(seconds), "{seconds} must be refused");
    }
    assert_eq!(digest(&sim), before, "a refused gap leaves the state alone");
    assert_eq!(sim.frames, 0);
    assert_eq!(sim.elapsed(), 0.0);
}

#[test]
fn the_gap_is_capped_at_the_ceiling() {
    let mut at_limit = settled_sim(MAX_SETTLE_SECONDS);
    let mut past_limit = settled_sim(MAX_SETTLE_SECONDS + 1.0);
    assert_eq!(
        digest(&at_limit),
        digest(&past_limit),
        "MAX and MAX + 1 must settle the same gap"
    );
    assert_eq!(
        at_limit.eval_script_f64("S.settled").unwrap(),
        MAX_SETTLE_SECONDS
    );
    assert_eq!(
        past_limit.eval_script_f64("S.settled").unwrap(),
        MAX_SETTLE_SECONDS
    );
}

#[test]
fn a_throwing_settle_trips_the_fuse_and_the_engine_continues() {
    const THROWING: &str = "globalThis.S = engine.state.declare({ calls: 0 });\n\
                            function settle(seconds) { S.calls = S.calls + 1; throw new Error('settle boom'); }";
    let mut sim = AppSim::boot_with_seed(THROWING, DET_SEED);
    for _ in 0..SCRIPT_FUSE_THRESHOLD {
        assert!(
            sim.settle_suspended(1.5),
            "an accepted gap returns true even when its callback throws"
        );
    }
    assert_eq!(sim.script_error_count(), SCRIPT_FUSE_THRESHOLD);
    assert!(sim.fuse_tripped(), "the throws must trip the fuse");
    let error = sim.last_script_error().expect("the throw is recorded");
    assert!(
        error.contains("script 'settle' throw") && error.contains("settle boom"),
        "the red text must name the settle throw, got: {error}"
    );

    let frozen = sim.script_error_count();
    sim.tick(STEP);
    assert_eq!(
        sim.frames, 1,
        "the engine keeps tickling after the fuse trips"
    );
    assert!(
        (sim.elapsed() - STEP).abs() < 1e-6,
        "elapsed {} must advance by one step after the fused settle",
        sim.elapsed()
    );
    assert_eq!(
        sim.script_error_count(),
        frozen,
        "the fuse must stop counting once tripped"
    );
}

#[test]
fn a_script_without_settle_is_a_noop() {
    let mut sim = AppSim::boot_with_seed("globalThis.S = engine.state.declare({ gold: 0 });", 1);
    let before = digest(&sim);
    assert!(sim.settle_suspended(30.0), "a valid gap is still accepted");
    assert_eq!(
        digest(&sim),
        before,
        "a missing settle callback must not move the hash"
    );
    assert_eq!(sim.frames, 0);
}

#[test]
fn update_receives_the_widened_f32_step() {
    let mut sim = AppSim::boot_with_seed(
        "globalThis.seen = 0; function update(dt) { globalThis.seen = dt; }",
        DET_SEED,
    );
    sim.tick(STEP);
    let seen = sim
        .eval_script_f64("seen")
        .expect("update must receive the step");
    assert_eq!(
        seen.to_bits(),
        f64::from(STEP).to_bits(),
        "update(dt) must receive the f32 step widened, bit for bit"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/det_settle_golden.txt (native only)"]
fn regenerate_golden() {
    let sim = settled_sim(GOLDEN_SECONDS);
    let mut text = String::new();
    text.push_str(&format!(
        "# colina determinism golden, settle path (one host-measured suspend gap through settle(seconds)). State-hash format {STATE_HASH_FORMAT}.\n",
    ));
    text.push_str(
        "# Regenerate (native only) after an intentional change to the settle path, the script API or the state hash:\n",
    );
    text.push_str(
        "#   cargo test -p colina-binding --test det_settle -- --ignored regenerate_golden\n",
    );
    text.push_str(&format!(
        "settle seed=0x{DET_SEED:x} seconds={GOLDEN_SECONDS} {}\n",
        digest(&sim)
    ));
    let path = fixture_path();
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
