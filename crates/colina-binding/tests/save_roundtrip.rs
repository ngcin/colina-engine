//! Whole-world save round trip through the real script VM and the save
//! container. One test file, two hosts: native `cargo test` and wasm via
//! wasm-bindgen-test (Node); the container fixtures are recorded natively
//! only. The current body version is written and compared byte for byte; the
//! version 1 fixture is read back and its stored digest must still verify.
//!
//! The script keeps every piece of game state in `engine.state`, so a fresh
//! context on a restored world continues exactly where the original stopped.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node). `tools/save-check.sh` runs both against the same fixture.
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use colina_binding::{AppSim, STEP};
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, PrefabLibrary, SaveError, ScriptState, StateDigest,
    DET_SEED, MAX_SAVE_BODY_BYTES, WORLD_SAVE_BLOCK_TYPE, WORLD_SAVE_VERSION,
    WORLD_SAVE_VERSION_V1,
};
use colina_save::{decode_with_limit, encode, Block, DecodedBlock};

const SCENE: &str = include_str!("../../colina-engine/tests/fixtures/nodes.scene");
/// Compile-time copies: the tests do no file IO, only regeneration writes.
const GOLDEN: &[u8] = include_bytes!("fixtures/world_save_v2.bin");
/// The body as the previous version wrote it, before extension records.
const GOLDEN_V1: &[u8] = include_bytes!("fixtures/world_save_v1.bin");
const GOLDEN_LEVEL: i32 = 3;
const SAVE_TICK: u32 = 90;
const TOTAL_TICKS: u32 = 180;
/// Body cap plus the fixed container framing; the decompressor stops before
/// allocating past it.
const CONTAINER_LIMIT: usize = MAX_SAVE_BODY_BYTES + 4096;

/// No JS globals carry simulation state: every value is declared in
/// `engine.state`, and spawn decisions read `engine.tick()`. Restoring the
/// world therefore restores the whole continuation.
const SCRIPT: &str = r#"
const state = engine.state.declare({ gold: 0, spawned: 0, label: "run" });
function update(dt) {
    state.gold = state.gold + 1;
    const tick = engine.tick();
    if (tick % 4 === 1) {
        state.spawned = state.spawned + 1;
        engine.spawn("monster", (tick * 41) % 1280, (tick * 67) % 720);
    }
    if (tick === 45) {
        state.label = "mid";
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
fn a_script_session_continues_from_its_save() {
    let (body, saved_digest) = save_at(SAVE_TICK);
    assert_eq!(
        container(&body),
        GOLDEN,
        "the saved container diverges from tests/fixtures/world_save_v2.bin"
    );

    let blocks = decode_world(GOLDEN);
    assert_eq!(blocks.len(), 1, "one world block");
    assert_eq!(blocks[0].version, WORLD_SAVE_VERSION);
    assert_eq!(
        blocks[0].body, body,
        "the golden body decodes to the same bytes"
    );

    let restored = EngineWorld::load_body(blocks[0].version, &blocks[0].body)
        .expect("the golden body restores");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        saved_digest,
        "restore alone preserves the digest"
    );

    let state = restored
        .world()
        .get_resource::<ScriptState>()
        .expect("script state is restored");
    assert_eq!(
        state.read("gold"),
        Ok(&colina_engine::StateValue::Number(90.0))
    );
    assert_eq!(
        state.read("label"),
        Ok(&colina_engine::StateValue::String("mid".to_owned()))
    );

    let resumed = hash_after(restored, TOTAL_TICKS - SAVE_TICK);
    let uninterrupted = hash_after(world(), TOTAL_TICKS);
    assert_eq!(
        resumed, uninterrupted,
        "a restored continuation must match an uninterrupted run"
    );
}

#[test]
fn a_missing_or_newer_version_never_reaches_the_world() {
    let (body, _) = save_at(SAVE_TICK);

    let old = encode(
        &[Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: 0,
            body: body.clone(),
        }],
        GOLDEN_LEVEL,
    )
    .expect("the old container encodes");
    let blocks = decode_world(&old);
    assert_eq!(blocks.len(), 1, "an older block is returned for migration");
    assert_eq!(
        EngineWorld::load_body(0, &blocks[0].body).err(),
        Some(SaveError::UnsupportedVersion { version: 0 })
    );

    let newer = encode(
        &[Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: WORLD_SAVE_VERSION + 1,
            body,
        }],
        GOLDEN_LEVEL,
    )
    .expect("the newer container encodes");
    let blocks = decode_world(&newer);
    assert!(blocks.is_empty(), "a newer block is skipped as unknown");
}

/// A body the previous version wrote carries no extension records and a
/// digest taken under the same state-hash format: it still loads, verifies
/// and continues like a body of the current version.
#[test]
fn a_v1_fixture_loads_verifies_and_continues() {
    let blocks = decode_world(GOLDEN_V1);
    assert_eq!(blocks.len(), 1, "one world block");
    assert_eq!(blocks[0].version, WORLD_SAVE_VERSION_V1);
    let restored =
        EngineWorld::load_body(blocks[0].version, &blocks[0].body).expect("the v1 body restores");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        hash_after(world(), SAVE_TICK),
        "the digest stored in the v1 body still verifies"
    );
    let resumed = hash_after(restored, TOTAL_TICKS - SAVE_TICK);
    let uninterrupted = hash_after(world(), TOTAL_TICKS);
    assert_eq!(
        resumed, uninterrupted,
        "a restored v1 continuation must match an uninterrupted run"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/world_save_v2.bin")
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore]
fn regenerate_golden() {
    let (body, _) = save_at(SAVE_TICK);
    std::fs::write(fixture_path(), container(&body)).expect("the fixture writes");
}
