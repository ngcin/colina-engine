//! Game save API through the real script VM: `engine.save.store` / `load` /
//! `list`, host delivery, the tick-boundary world swap and the positions id
//! column. One test file, two hosts: native `cargo test` and wasm via
//! wasm-bindgen-test (Node); the fixture is a script-driven session over the
//! shared scene, so both hosts run the same bytes and the same continuation.
//!
//! The script keeps every session value in engine state (`engine.state` for
//! counters, `engine.user` for the collectibles), so a fresh context on the
//! loaded world resumes exactly where the saved one stopped. Collectibles are
//! rebound from the positions id column every tick instead of a JS id list:
//! a load regenerates entities, and only the engine-visible id survives.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_binding::app::{SaveRequest, SaveSlotInfo};
use colina_binding::{AppSim, STEP};
use colina_engine::{
    pack_save, script_digest, state_hash, unpack_save, AssetGuid, EngineWorld, PrefabLibrary,
    StateDigest, DET_SEED,
};

const SCENE: &str = include_str!("../../colina-engine/tests/fixtures/nodes.scene");

/// Ticks before the script stores (the script's `tick === 8` must match),
/// and how long both paths keep running afterwards.
const SAVE_TICK: u32 = 8;
const EXTRA_TICKS: u32 = 16;

/// The session: three pickups spawned once, one collected every fifth tick,
/// a user-component score that advances every tick, and a store on tick 8.
/// The store is the last statement of that update: the saved world is the
/// world the game sees after tick 8.
const SCRIPT: &str = r#"
const S = engine.state.declare({ spawned: 0, coins: 0 });
engine.user.declare("pickup", { alive: true });
engine.user.declare("hero", { score: 0 });
function update(dt) {
    const tick = engine.tick();
    if (S.spawned === 0) {
        S.spawned = 1;
        for (let i = 0; i < 3; i++) {
            const id = engine.spawn("monster", 100 + i * 32, 100);
            engine.user.attach(id, "pickup");
        }
    }
    const hero = engine.find("Arena");
    engine.user.attach(hero, "hero");
    const score = engine.user.get(hero, "hero", "score");
    engine.user.set(hero, "hero", "score", score + 1);
    if (tick % 5 === 0) {
        // Rebind the session entities from the engine's id column: the JS
        // side holds no id list, so a loaded world works the same way.
        const ids = engine.positions()[2];
        for (let row = 0; row < ids.length; row++) {
            const id = ids[row];
            if (!engine.user.has(id, "pickup")) continue;
            if (!engine.user.get(id, "pickup", "alive")) continue;
            engine.user.set(id, "pickup", "alive", false);
            engine.kill(id);
            S.coins = S.coins + 1;
            break;
        }
    }
    if (tick === 8) {
        engine.save.store(1, "run " + tick);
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

fn digest(sim: &AppSim) -> StateDigest {
    state_hash(sim.engine.borrow().world()).expect("the world hashes")
}

/// A valid packed save of `src` after `ticks`, built off the same chain the
/// store native uses (body + script digest).
fn packed_save(src: &str, ticks: u32) -> Vec<u8> {
    let mut sim = AppSim::resume(world(), src);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let body = sim.engine.borrow().save_body().expect("the world saves");
    pack_save(&body, script_digest(src)).expect("the save packs")
}

/// Live entities carrying the `pickup` schema, read through the positions id
/// column (the same path the script uses to rebind after a load).
fn alive_pickups(sim: &mut AppSim) -> f64 {
    sim.eval_script_f64(
        r#"(() => {
            const ids = engine.positions()[2];
            let alive = 0;
            for (let row = 0; row < ids.length; row++) {
                if (engine.user.has(ids[row], "pickup")) alive++;
            }
            return alive;
        })()"#,
    )
    .expect("the pickup probe runs")
}

fn hero_score(sim: &mut AppSim) -> f64 {
    sim.eval_script_f64("engine.user.get(engine.find('Arena'), 'hero', 'score')")
        .expect("the hero score reads")
}

#[test]
fn a_loaded_session_continues_like_an_uninterrupted_run() {
    // Producer: run to the store tick, keep going, then hand the bytes over.
    let mut producer = AppSim::resume(world(), SCRIPT);
    for _ in 0..SAVE_TICK {
        producer.tick(STEP);
    }
    assert_eq!(
        producer.script_error_count(),
        0,
        "{:?}",
        producer.last_script_error()
    );
    let saved_pickups = alive_pickups(&mut producer);
    assert_eq!(saved_pickups, 2.0, "one pickup is collected by tick 8");
    for _ in 0..EXTRA_TICKS {
        producer.tick(STEP);
    }
    assert_eq!(
        producer.script_error_count(),
        0,
        "{:?}",
        producer.last_script_error()
    );
    let uninterrupted = digest(&producer);
    let requests = producer.take_save_requests();
    let (slot, label, bytes) = match requests.as_slice() {
        [SaveRequest::Store { slot, label, bytes }] => (*slot, label.clone(), bytes.clone()),
        other => panic!("expected one store request, got {other:?}"),
    };
    assert_eq!((slot, label.as_str()), (1, "run 8"));
    let container = unpack_save(&bytes).expect("the stored bytes are a save container");
    assert_eq!(
        container.script,
        script_digest(SCRIPT),
        "the container carries the running script digest"
    );

    // Consumer: a fresh session accepts the bytes, applies them at the next
    // tick boundary and runs the same continuation.
    let mut consumer = AppSim::resume(world(), SCRIPT);
    assert!(
        consumer.deliver_save_bytes(slot, &bytes),
        "a matching digest is accepted"
    );
    assert_eq!(
        consumer.engine.borrow().sim_tick().tick,
        0,
        "delivery alone does not swap the world"
    );
    assert!(
        !consumer.deliver_save_bytes(slot, &bytes),
        "a second delivery is refused while one is pending"
    );
    assert!(
        consumer
            .drain_script_log()
            .iter()
            .any(|line| line.contains("already pending")),
        "the duplicate delivery is red text"
    );
    consumer.tick(STEP);
    assert_eq!(
        consumer.script_error_count(),
        0,
        "{:?}",
        consumer.last_script_error()
    );
    assert_eq!(
        alive_pickups(&mut consumer),
        saved_pickups,
        "the pickups are the saved entities, not a fresh spawn"
    );
    for _ in 1..EXTRA_TICKS {
        consumer.tick(STEP);
    }
    assert_eq!(
        consumer.script_error_count(),
        0,
        "{:?}",
        consumer.last_script_error()
    );
    assert_eq!(
        digest(&consumer),
        uninterrupted,
        "a loaded continuation must match an uninterrupted run"
    );
    assert_eq!(alive_pickups(&mut consumer), 0.0, "all pickups are gone");
    assert_eq!(hero_score(&mut consumer), hero_score(&mut producer));
    assert!(
        consumer
            .drain_script_log()
            .iter()
            .any(|line| line == "save loaded"),
        "the apply logs one save loaded line"
    );
}

#[test]
fn a_script_digest_mismatch_is_red_and_leaves_the_world_alone() {
    let bytes = packed_save(SCRIPT, SAVE_TICK);
    let other = format!("{SCRIPT}\n// a different source");
    let mut sim = AppSim::resume(world(), &other);
    let before = digest(&sim);
    assert!(
        !sim.deliver_save_bytes(1, &bytes),
        "a save written under another script is refused"
    );
    assert_eq!(
        digest(&sim),
        before,
        "delivery itself never touches the world"
    );
    let lines = sim.drain_script_log();
    assert!(
        lines
            .iter()
            .any(|line| line.contains("script digest mismatch")),
        "{lines:?}"
    );

    // The refused world keeps ticking exactly like the control session.
    let mut control = AppSim::resume(world(), &other);
    sim.tick(STEP);
    control.tick(STEP);
    assert_eq!(
        digest(&sim),
        digest(&control),
        "a refused load must not swap the world"
    );
}

#[test]
fn load_count_counts_only_applied_world_swaps() {
    let bytes = packed_save(SCRIPT, SAVE_TICK);
    let other = format!("{SCRIPT}\n// a different source");
    let mut refused = AppSim::resume(world(), &other);
    assert_eq!(
        refused.load_count(),
        0,
        "a fresh session has applied no load"
    );
    assert!(
        !refused.deliver_save_bytes(1, &bytes),
        "a save written under another script is refused"
    );
    refused.tick(STEP);
    assert_eq!(refused.load_count(), 0, "a refused delivery must not count");

    let mut sim = AppSim::resume(world(), SCRIPT);
    assert_eq!(sim.load_count(), 0, "a fresh session has applied no load");
    assert!(
        sim.deliver_save_bytes(1, &bytes),
        "the matching digest is accepted"
    );
    assert_eq!(
        sim.load_count(),
        0,
        "delivery alone does not swap the world"
    );
    sim.tick(STEP);
    assert_eq!(sim.load_count(), 1, "the applied swap counts exactly once");
    sim.tick(STEP);
    assert_eq!(sim.load_count(), 1, "later ticks do not count again");
}

#[test]
fn a_damaged_container_is_red_and_leaves_the_world_alone() {
    let good = packed_save(SCRIPT, SAVE_TICK);
    let mut sim = AppSim::resume(world(), SCRIPT);
    let before = digest(&sim);
    let damaged = [
        ("garbage", vec![0u8; 16]),
        ("truncated", good[..good.len() / 2].to_vec()),
    ];
    for (name, bytes) in damaged {
        assert!(!sim.deliver_save_bytes(1, &bytes), "{name} must be refused");
        assert_eq!(digest(&sim), before, "{name} must not touch the world");
    }
    let lines = sim.drain_script_log();
    assert!(
        lines.iter().any(|line| line.contains("save load failed")),
        "{lines:?}"
    );

    let mut control = AppSim::resume(world(), SCRIPT);
    sim.tick(STEP);
    control.tick(STEP);
    assert_eq!(digest(&sim), digest(&control));
}

/// A world delivered for the running script is dropped by a successful
/// reload: the replacement script must never apply a save that was validated
/// against the old one. The old pending bytes are not carried over to the next
/// tick where they would surface as a digest-mismatch red line.
#[test]
fn a_successful_reload_drops_a_save_delivered_for_the_old_script() {
    let bytes = packed_save(SCRIPT, SAVE_TICK);
    let mut sim = AppSim::resume(world(), SCRIPT);
    assert!(
        sim.deliver_save_bytes(1, &bytes),
        "the delivery matches the running script"
    );

    let next = "function update(dt) {}";
    sim.reload_script(next).expect("the replacement evaluates");
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());

    let mut control = AppSim::resume(world(), SCRIPT);
    control
        .reload_script(next)
        .expect("the control replacement evaluates");
    control.tick(STEP);
    assert_eq!(
        digest(&sim),
        digest(&control),
        "the old script's pending world must not land on the new one"
    );
    let lines = sim.drain_script_log();
    assert!(
        !lines.iter().any(|line| line.contains("save loaded")),
        "nothing was applied: {lines:?}"
    );
    assert!(
        !lines.iter().any(|line| line.contains("save load failed")),
        "the stale delivery is dropped at the reload, not reported a tick later: {lines:?}"
    );
}

#[test]
fn slot_argument_shape_errors_are_english_throws() {
    let mut sim = AppSim::boot("function update(dt) {}");
    let cases = [
        "engine.save.store(0, 'x')",
        "engine.save.store(9, 'x')",
        "engine.save.store(1.5, 'x')",
        "engine.save.store('1', 'x')",
        "engine.save.load(0)",
        "engine.save.load(9)",
        "engine.save.store(1, 5)",
    ];
    for expr in cases {
        let err = sim.eval_script_f64(expr).unwrap_err();
        assert!(
            err.contains("slot must be an integer in 1..8")
                || err.contains("label must be a string"),
            "{expr}: {err}"
        );
    }
}

#[test]
fn store_refuses_long_labels_a_second_store_and_a_full_queue() {
    let mut sim = AppSim::boot("function update(dt) {}");
    assert_eq!(
        sim.eval_script_f64("engine.save.store(1, 'x'.repeat(65)) ? 1 : 0")
            .expect("a long label is refused, not thrown"),
        0.0
    );
    assert!(
        sim.drain_script_log()
            .iter()
            .any(|line| line.contains("label is 65 bytes (limit 64)")),
        "the long label is red text"
    );

    assert_eq!(
        sim.eval_script_f64("engine.save.store(1, 'first') ? 1 : 0")
            .expect("the first store is accepted"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.save.store(2, 'second') ? 1 : 0")
            .expect("the second store in one tick is refused"),
        0.0
    );
    assert!(
        sim.drain_script_log()
            .iter()
            .any(|line| line.contains("one save per tick")),
        "the second store is red text"
    );

    for slot in [2, 3, 4] {
        sim.tick(STEP);
        let expr = format!("engine.save.store({slot}, 'slot {slot}') ? 1 : 0");
        assert_eq!(
            sim.eval_script_f64(&expr).expect("a fresh tick accepts"),
            1.0
        );
    }
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("engine.save.store(5, 'full') ? 1 : 0")
            .expect("the full queue is refused"),
        0.0
    );
    assert!(
        sim.drain_script_log()
            .iter()
            .any(|line| line.contains("the request queue is full")),
        "the full queue is red text"
    );

    let requests = sim.take_save_requests();
    assert_eq!(requests.len(), 4, "the queue holds four store requests");
    for (index, request) in requests.iter().enumerate() {
        match request {
            SaveRequest::Store { slot, label, bytes } => {
                assert_eq!(*slot, index as u32 + 1);
                let expected = if index == 0 {
                    "first".to_owned()
                } else {
                    format!("slot {}", index + 1)
                };
                assert_eq!(*label, expected);
                assert_eq!(
                    unpack_save(bytes)
                        .expect("each stored request packs")
                        .script,
                    script_digest("function update(dt) {}")
                );
            }
            other => panic!("expected a store request, got {other:?}"),
        }
    }
}

#[test]
fn list_reflects_the_host_pushed_slot_table() {
    let mut sim = AppSim::boot("function update(dt) {}");
    assert_eq!(
        sim.eval_script_f64("engine.save.list().length")
            .expect("the empty table lists"),
        0.0
    );
    sim.set_save_slots(&[
        SaveSlotInfo {
            slot: 2,
            label: "two".to_owned(),
        },
        SaveSlotInfo {
            slot: 1,
            label: "one".to_owned(),
        },
    ]);
    assert_eq!(
        sim.eval_script_f64("engine.save.list().length")
            .expect("the table lists"),
        2.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.save.list()[0].slot")
            .expect("ascending order"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.save.list()[1].slot")
            .expect("ascending order"),
        2.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.save.list()[0].label === 'one' ? 1 : 0")
            .expect("the label reads back"),
        1.0
    );

    sim.set_save_slots(&[SaveSlotInfo {
        slot: 1,
        label: "a\"b\\c".into(),
    }]);
    assert_eq!(
        sim.eval_script_f64(r#"engine.save.list()[0].label === "a\"b\\c" ? 1 : 0"#)
            .expect("the label escapes back"),
        1.0
    );
}

#[test]
fn an_accepted_load_waits_for_delivery_and_the_world_keeps_ticking() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.set_save_slots(&[
        SaveSlotInfo {
            slot: 1,
            label: "one".to_owned(),
        },
        SaveSlotInfo {
            slot: 2,
            label: "two".to_owned(),
        },
    ]);
    assert_eq!(
        sim.eval_script_f64("engine.save.load(3) ? 1 : 0")
            .expect("an empty slot is refused, not thrown"),
        0.0
    );
    assert!(
        sim.drain_script_log()
            .iter()
            .any(|line| line.contains("slot 3 is empty")),
        "the empty slot is red text"
    );
    assert_eq!(
        sim.eval_script_f64("engine.save.load(1) ? 1 : 0")
            .expect("a listed slot accepts the request"),
        1.0
    );
    assert_eq!(
        sim.take_save_requests(),
        vec![SaveRequest::Load { slot: 1 }],
        "the host sees one load request"
    );

    // Acceptance is not a load: without delivery the world advances exactly
    // like the control session.
    let mut control = AppSim::boot("function update(dt) {}");
    sim.tick(STEP);
    control.tick(STEP);
    assert_eq!(digest(&sim), digest(&control));
}

#[test]
fn positions_id_column_matches_spawn_ids() {
    let mut sim = AppSim::boot("");
    let id = sim
        .eval_script_f64("engine.spawn('monster', 10, 10)")
        .expect("the spawn answers an id");
    sim.tick(STEP);

    assert_eq!(
        sim.eval_script_f64("engine.positions()[2].length")
            .expect("the id column is the third view"),
        1.0
    );
    let first = sim
        .eval_script_f64("engine.positions()[2][0]")
        .expect("the id column reads");
    assert_eq!(
        first.to_bits(),
        id.to_bits(),
        "the id column uses the engine.spawn encoding"
    );
    assert_eq!(
        sim.eval_script_f64("engine.positions()[0].length")
            .expect("x stays the first view"),
        1.0,
        "the existing x/y columns are unchanged"
    );

    // The id buffer is detached and tombstoned with the other columns on a
    // structural rebuild.
    sim.eval_script("let held_ids = engine.positions()[2];")
        .expect("the id view is held");
    sim.engine.borrow_mut().spawn_monster(1.0, 1.0);
    sim.tick(STEP);
    let err = sim
        .eval_script_f64("held_ids[0]")
        .expect_err("a stale id view must throw");
    assert!(err.contains("stale"), "{err}");
}
