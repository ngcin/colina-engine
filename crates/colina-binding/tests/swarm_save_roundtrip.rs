//! Swarm-world save round trip through the real script VM and the save
//! container. One test file, two hosts: native `cargo test` and wasm via
//! wasm-bindgen-test (Node); native compares the container fixture (recorded
//! natively only), wasm checks that two runs on the same host agree. The
//! current body version is written and checked.
//!
//! The script spawns both teams on the first tick and then derives nothing
//! from JS globals, so a fresh context on a restored mid-fight world continues
//! exactly where the original stopped.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node). `tools/save-check.sh` checks native against the fixture and wasm for
// same-host reproducibility.
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use colina_binding::{AppSim, STEP};
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, PrefabLibrary, StateDigest, DET_SEED, MAX_SAVE_BODY_BYTES,
    WORLD_SAVE_BLOCK_TYPE, WORLD_SAVE_VERSION,
};
use colina_save::{decode_with_limit, encode, Block, DecodedBlock};

/// Two profile nodes; the script spawns both teams around them.
const SCENE: &str = r#"{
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
/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &[u8] = include_bytes!("fixtures/swarm_save_v2.bin");
const GOLDEN_LEVEL: i32 = 3;
const SAVE_TICK: u32 = 60;
const TOTAL_TICKS: u32 = 180;
/// Body cap plus the fixed container framing; the decompressor stops before
/// allocating past it.
const CONTAINER_LIMIT: usize = MAX_SAVE_BODY_BYTES + 4096;

/// No JS globals carry simulation state: both teams spawn on tick 1 and the
/// world itself carries every member, so a restored mid-fight world (whose
/// next tick is past 1) never spawns a second army.
const SCRIPT: &str = r#"
globalThis.grunt = engine.find("Grunt");
globalThis.brute = engine.find("Brute");
function update(dt) {
    if (engine.tick() === 1) {
        engine.swarm.spawn(grunt, 0, 40, 500, 360);
        engine.swarm.spawn(brute, 1, 40, 700, 360);
    }
}
"#;

fn world() -> EngineWorld {
    let mut world = EngineWorld::with_seed(DET_SEED);
    world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the fixture loads");
    world
}

fn decode_world(bytes: &[u8]) -> Vec<DecodedBlock> {
    decode_with_limit(bytes, CONTAINER_LIMIT, |kind| {
        (kind == WORLD_SAVE_BLOCK_TYPE).then_some(WORLD_SAVE_VERSION)
    })
    .expect("the world container decodes")
}

fn container(body: &[u8]) -> Vec<u8> {
    encode(
        &[Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: WORLD_SAVE_VERSION,
            body: body.to_vec(),
        }],
        GOLDEN_LEVEL,
    )
    .expect("the container encodes")
}

fn save_at(ticks: u32) -> (Vec<u8>, StateDigest) {
    let mut sim = AppSim::resume(world(), SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let body = sim
        .engine
        .borrow()
        .save_body()
        .expect("the session world saves");
    let digest = state_hash(sim.engine.borrow().world()).expect("the session hashes");
    (body, digest)
}

fn hash_after(world: EngineWorld, ticks: u32) -> StateDigest {
    let mut sim = AppSim::resume(world, SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let digest = state_hash(sim.engine.borrow().world()).expect("the continued world hashes");
    digest
}

#[test]
fn a_swarm_session_continues_from_its_save() {
    let (body, saved_digest) = save_at(SAVE_TICK);
    let saved_container = container(&body);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        saved_container, GOLDEN,
        "the saved container diverges from tests/fixtures/swarm_save_v2.bin"
    );
    #[cfg(target_arch = "wasm32")]
    {
        let (again, again_digest) = save_at(SAVE_TICK);
        assert_eq!(
            again, body,
            "two swarm saves at the same tick must agree on wasm"
        );
        assert_eq!(again_digest, saved_digest, "two saved digests must agree");
    }

    let blocks = decode_world(&saved_container);
    assert_eq!(blocks.len(), 1, "one world block");
    assert_eq!(blocks[0].version, WORLD_SAVE_VERSION);
    assert_eq!(
        blocks[0].body, body,
        "the saved container decodes to the same body bytes"
    );

    let restored = EngineWorld::load_body(blocks[0].version, &blocks[0].body)
        .expect("the saved body restores");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        saved_digest,
        "restore alone preserves the digest"
    );
    assert!(
        restored.entity_count() > 2,
        "the fixture saved live swarm members beside the two profile nodes"
    );

    let resumed = hash_after(restored, TOTAL_TICKS - SAVE_TICK);
    let uninterrupted = hash_after(world(), TOTAL_TICKS);
    assert_eq!(
        resumed, uninterrupted,
        "a restored continuation must match an uninterrupted run"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swarm_save_v2.bin")
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore]
fn regenerate_golden() {
    let (body, _) = save_at(SAVE_TICK);
    std::fs::write(fixture_path(), container(&body)).expect("the fixture writes");
}
