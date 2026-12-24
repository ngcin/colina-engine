//! Whole-world save round trip through the real script VM and the save
//! container. One test file, two hosts: native `cargo test` and wasm via
//! wasm-bindgen-test (Node); native compares the container fixture (recorded
//! natively only), wasm checks that two runs on the same host agree. The
//! current body version is written and checked.
//!
//! The scripts keep their game state in `engine.state` or in per-entity
//! `engine.user` components, so a fresh context on a restored world continues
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
use colina_engine::user::UserSchemas;
use colina_engine::{
    pack_save, script_digest, state_hash, unpack_save, AssetGuid, EngineWorld, PrefabLibrary,
    SaveError, ScriptState, StateDigest, UserValue, DET_SEED, MAX_SAVE_BODY_BYTES,
    WORLD_SAVE_BLOCK_TYPE, WORLD_SAVE_VERSION,
};
use colina_save::{decode_with_limit, encode, Block, DecodedBlock};

const SCENE: &str = include_str!("../../colina-engine/tests/fixtures/nodes.scene");
/// Compile-time copies: the tests do no file IO, only regeneration writes.
const GOLDEN: &[u8] = include_bytes!("fixtures/world_save_v2.bin");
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
    let saved_container = container(&body);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        saved_container, GOLDEN,
        "the saved container diverges from tests/fixtures/world_save_v2.bin"
    );
    #[cfg(target_arch = "wasm32")]
    {
        let (again, again_digest) = save_at(SAVE_TICK);
        assert_eq!(again, body, "two saves at the same tick must agree on wasm");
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

/// Per-entity state: the schema is declared at the top level (rebuilt by every
/// resume, never saved) and the values are rewritten from the component alone,
/// so the saved world is the whole continuation. `engine.find` reaches the
/// scene node in both the original and the restored world.
const USER_SCRIPT: &str = r#"
engine.user.declare("hero", { score: 0, label: "x" });
function update(dt) {
    const hero = engine.find("Arena");
    const tick = engine.tick();
    engine.user.attach(hero, "hero");
    const score = engine.user.get(hero, "hero", "score");
    engine.user.set(hero, "hero", "score", score + 1);
    if (tick % 6 === 0) {
        engine.user.set(hero, "hero", "label", "tick " + tick);
    }
    if (tick % 11 === 0) {
        engine.user.attach(hero, "hero", { score: score + 100 });
    }
}
"#;

/// The session's user values: the scene node carries the attached schema.
fn user_values(engine: &mut EngineWorld) -> (UserValue, UserValue) {
    let arena = engine.find_by_name("Arena");
    let score = engine
        .user_get(arena, "hero", "score")
        .expect("the session attached the hero schema");
    let label = engine
        .user_get(arena, "hero", "label")
        .expect("the session wrote the label");
    (score, label)
}

fn user_save_at(ticks: u32) -> (Vec<u8>, StateDigest, UserValue, UserValue) {
    let mut sim = AppSim::resume(world(), USER_SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let (score, label) = {
        let mut engine = sim.engine.borrow_mut();
        user_values(&mut engine)
    };
    let body = sim
        .engine
        .borrow()
        .save_body()
        .expect("the session world saves");
    let digest = state_hash(sim.engine.borrow().world()).expect("the session hashes");
    (body, digest, score, label)
}

fn user_hash_after(world: EngineWorld, ticks: u32) -> StateDigest {
    let mut sim = AppSim::resume(world, USER_SCRIPT);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let digest = state_hash(sim.engine.borrow().world()).expect("the continued world hashes");
    digest
}

#[test]
fn script_user_components_continue_from_their_save() {
    let (body, saved_digest, saved_score, saved_label) = user_save_at(SAVE_TICK);
    assert_ne!(
        saved_score,
        UserValue::Number(0.0),
        "the session changed the declared default"
    );

    let packed = pack_save(&body, script_digest(USER_SCRIPT), None).expect("the save packs");
    let container = unpack_save(&packed).expect("the save unpacks");
    assert_eq!(container.version, WORLD_SAVE_VERSION);
    assert_eq!(
        container.script,
        script_digest(USER_SCRIPT),
        "the container carries the source the world was saved under"
    );

    let restored = EngineWorld::load_body(container.version, &container.body)
        .expect("the saved body restores");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        saved_digest,
        "restore alone preserves the digest"
    );
    assert!(
        restored
            .world()
            .resource::<UserSchemas>()
            .schemas
            .is_empty(),
        "schemas are script state and never travel in a save"
    );

    let mut resumed = AppSim::resume(restored, USER_SCRIPT);
    assert_eq!(
        resumed.script_error_count(),
        0,
        "{:?}",
        resumed.last_script_error()
    );
    {
        let mut engine = resumed.engine.borrow_mut();
        assert_eq!(
            user_values(&mut engine),
            (saved_score.clone(), saved_label.clone()),
            "the top-level declaration rebuilds the schema over the saved values"
        );
    }

    // The first attach after a load lands on an already attached schema: it
    // must keep the restored values (the continuation rewrites them from
    // `get`), not reset them to the declared defaults.
    assert_eq!(
        resumed
            .eval_script_f64("engine.user.attach(engine.find('Arena'), 'hero') ? 1 : 0")
            .expect("attach answers a boolean"),
        1.0
    );
    {
        let mut engine = resumed.engine.borrow_mut();
        assert_eq!(
            user_values(&mut engine),
            (saved_score, saved_label),
            "attach on a loaded component keeps the saved values"
        );
    }

    for _ in 0..(TOTAL_TICKS - SAVE_TICK) {
        resumed.tick(STEP);
    }
    assert_eq!(
        resumed.script_error_count(),
        0,
        "{:?}",
        resumed.last_script_error()
    );
    let resumed_digest =
        state_hash(resumed.engine.borrow().world()).expect("the resumed world hashes");
    let uninterrupted = user_hash_after(world(), TOTAL_TICKS);
    assert_eq!(
        resumed_digest, uninterrupted,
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
