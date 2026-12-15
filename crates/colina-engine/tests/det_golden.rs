//! The determinism tests run on two hosts — native `cargo test` and wasm via
//! wasm-bindgen-test (Node). Native compares against the shared fixture, which
//! is regenerated natively only; wasm checks that two runs on the same host
//! agree. Native and wasm are no longer required to match bit for bit.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bevy_ecs::prelude::ChildOf;
use colina_engine::pick::resolve_handle;
#[cfg(target_arch = "wasm32")]
use colina_engine::ENGINE_10K_CHECKPOINTS;
#[cfg(not(target_arch = "wasm32"))]
use colina_engine::STATE_HASH_FORMAT;
use colina_engine::{
    engine_10k, engine_anim, global_of, mix, spawn_hierarchy, state_hash, AssetGuid, EngineWorld,
    EntityHandle, GlobalTransform, PrefabLibrary, RngDomain, SwarmMeters, DET_SEED,
    ENGINE_ANIM_CHECKPOINTS,
};
use glam::Vec2;

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &str = include_str!("fixtures/det_golden.txt");
const STEP: f32 = 1.0 / 60.0;
const TOLERANCE: f32 = 1e-2;

/// Ticks at which the swarm probe records a digest and beat meters.
const SWARM_CHECKPOINTS: [u32; 4] = [1, 60, 120, 180];
/// Members spawned per team by the swarm probe.
const SWARM_PER_TEAM: u32 = 200;

/// Two profile nodes; the armies march from opposite sides into contact.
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

struct Golden {
    format: u64,
    rng: Vec<u64>,
    engine_10k: Vec<(u64, u32, String)>,
    anim: Vec<(u64, u32, String)>,
    swarm: Vec<(u64, u32, String, SwarmMeters)>,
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
        swarm: Vec::new(),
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
            "swarm" => {
                assert_eq!(
                    fields.len(),
                    9,
                    "line {}: expected 9 fields, got {}",
                    line_number + 1,
                    fields.len()
                );
                let seed = parse_hex(parse_field(fields[1], "seed="));
                let tick = parse_field(fields[2], "tick=")
                    .parse()
                    .unwrap_or_else(|err| {
                        panic!("line {}: bad tick value: {err}", line_number + 1)
                    });
                let number = |index: usize, prefix: &str| -> u64 {
                    parse_field(fields[index], prefix)
                        .parse()
                        .unwrap_or_else(|err| {
                            panic!("line {}: bad {prefix} value: {err}", line_number + 1)
                        })
                };
                let meters = SwarmMeters {
                    beats: number(4, "beats="),
                    live: u32::try_from(number(5, "live=")).expect("live fits u32"),
                    unresolved: u32::try_from(number(6, "unresolved="))
                        .expect("unresolved fits u32"),
                    candidate_tests: number(7, "candidate_tests="),
                    dropped: number(8, "dropped="),
                };
                golden
                    .swarm
                    .push((seed, tick, fields[3].to_string(), meters));
            }
            other => panic!("line {}: unknown record {other}", line_number + 1),
        }
    }
    golden
}

#[cfg(not(target_arch = "wasm32"))]
fn format_table(rows: &[(u32, String)]) -> String {
    if rows.is_empty() {
        return "(no rows)".to_string();
    }
    rows.iter()
        .map(|(tick, hex)| format!("  tick={tick} {hex}"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(not(target_arch = "wasm32"))]
    {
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
    #[cfg(target_arch = "wasm32")]
    {
        let first = actual_checkpoints(600);
        let second = actual_checkpoints(600);
        assert_eq!(first, second, "two wasm runs of engine_10k must agree");
        assert_eq!(
            first.iter().map(|(tick, _)| *tick).collect::<Vec<_>>(),
            ENGINE_10K_CHECKPOINTS,
            "the probe records every checkpoint"
        );
    }
}

/// The animation probe: integer phase and frame arithmetic on every host.
#[test]
fn engine_anim_matches_golden() {
    let actual: Vec<(u32, String)> = engine_anim(DET_SEED, ENGINE_ANIM_CHECKPOINTS[3])
        .expect("engine_anim must hash cleanly")
        .into_iter()
        .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
        .collect();
    assert_eq!(
        actual.iter().map(|(tick, _)| *tick).collect::<Vec<_>>(),
        ENGINE_ANIM_CHECKPOINTS,
        "the probe records every animation checkpoint"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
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
        assert_eq!(
            actual,
            expected,
            "engine_anim digests diverge from tests/fixtures/det_golden.txt\n\
             --- expected (fixture) ---\n{}\n--- actual ---\n{}",
            format_table(&expected),
            format_table(&actual)
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let second: Vec<(u32, String)> = engine_anim(DET_SEED, ENGINE_ANIM_CHECKPOINTS[3])
            .expect("engine_anim must hash cleanly")
            .into_iter()
            .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
            .collect();
        assert_eq!(actual, second, "two wasm runs of engine_anim must agree");
    }
}

fn swarm_probe(seed: u64, ticks: u32) -> Vec<(u32, String, SwarmMeters)> {
    let mut world = EngineWorld::with_seed(seed);
    world
        .spawn_scene_file(SWARM_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the swarm scene loads");
    let grunt = resolve_handle(world.world(), EntityHandle::Local(1))
        .expect("the Grunt profile node is live");
    let brute = resolve_handle(world.world(), EntityHandle::Local(2))
        .expect("the Brute profile node is live");
    world
        .spawn_swarm(grunt, 0, SWARM_PER_TEAM, 400.0, 360.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(brute, 1, SWARM_PER_TEAM, 760.0, 360.0, None, None)
        .expect("team 1 spawns");
    let mut checkpoints = Vec::with_capacity(SWARM_CHECKPOINTS.len());
    for tick in 1..=ticks {
        world.tick(STEP);
        if SWARM_CHECKPOINTS.contains(&tick) {
            let digest = state_hash(world.world())
                .expect("the swarm probe must hash cleanly")
                .to_hex();
            let meters = world
                .world()
                .get_resource::<SwarmMeters>()
                .copied()
                .unwrap_or_default();
            checkpoints.push((tick, digest, meters));
        }
    }
    checkpoints
}

/// The swarm probe: two profile nodes, 200 members per team marching into
/// contact; the digest and beat meters are pinned at every checkpoint.
#[test]
fn engine_swarm_matches_golden() {
    #[cfg(not(target_arch = "wasm32"))]
    let actual = {
        let golden = parse_golden(GOLDEN);
        assert_eq!(
            golden.format, STATE_HASH_FORMAT,
            "the fixture was recorded for another state-hash format; re-record it"
        );
        let expected: Vec<(u32, String, SwarmMeters)> = golden
            .swarm
            .iter()
            .filter(|(seed, _, _, _)| *seed == DET_SEED)
            .map(|(_, tick, digest, meters)| (*tick, digest.clone(), *meters))
            .collect();
        assert_eq!(
            expected
                .iter()
                .map(|(tick, _, _)| *tick)
                .collect::<Vec<_>>(),
            SWARM_CHECKPOINTS,
            "the fixture pins every swarm checkpoint"
        );
        let actual = swarm_probe(DET_SEED, SWARM_CHECKPOINTS[SWARM_CHECKPOINTS.len() - 1]);
        assert_eq!(
            actual, expected,
            "engine_swarm digests or meters diverge from tests/fixtures/det_golden.txt\n\
             --- expected (fixture) ---\n{expected:#?}\n--- actual ---\n{actual:#?}"
        );
        actual
    };
    #[cfg(target_arch = "wasm32")]
    let actual = {
        let first = swarm_probe(DET_SEED, SWARM_CHECKPOINTS[SWARM_CHECKPOINTS.len() - 1]);
        let second = swarm_probe(DET_SEED, SWARM_CHECKPOINTS[SWARM_CHECKPOINTS.len() - 1]);
        assert_eq!(first, second, "two wasm runs of the swarm probe must agree");
        first
    };
    assert_eq!(
        actual.iter().map(|(tick, _, _)| *tick).collect::<Vec<_>>(),
        SWARM_CHECKPOINTS,
        "the probe records every swarm checkpoint"
    );
    let last = actual
        .last()
        .expect("the probe records its final checkpoint");
    assert_eq!(last.2.unresolved, 0, "both profiles resolve on every beat");
    assert!(
        last.2.live < 2 * SWARM_PER_TEAM,
        "the armies must have made contact and reaped members: {} live",
        last.2.live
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
    for (tick, digest, meters) in
        swarm_probe(DET_SEED, SWARM_CHECKPOINTS[SWARM_CHECKPOINTS.len() - 1])
    {
        text.push_str(&format!(
            "swarm seed=0x{DET_SEED:x} tick={tick} {digest} beats={} live={} unresolved={} candidate_tests={} dropped={}\n",
            meters.beats, meters.live, meters.unresolved, meters.candidate_tests, meters.dropped
        ));
    }
    let path = fixture_path();
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
