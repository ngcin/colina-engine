//! Script preferences through the real VM: `engine.prefs.get` / `set` /
//! `keys`, the pending-then-confirmed read order, the host table push, and
//! the save roundtrip that rebuilds the script context. One test file, two
//! hosts: native `cargo test` and wasm via wasm-bindgen-test (Node); both run
//! the same scripts over the same worlds.

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test
// (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_binding::app::{PrefValue, PrefWrite, SaveRequest};
use colina_binding::{AppSim, STEP};
use colina_engine::{state_hash, EngineWorld, DET_SEED};

const PLAIN: &str = "function update(dt) {}";
/// A session that stores once at its top level, so a consumer has bytes to
/// deliver and a load to apply.
const STORE: &str = "engine.save.store(1, 'prefs');\nfunction update(dt) {}";

fn world() -> EngineWorld {
    EngineWorld::with_seed(DET_SEED)
}

fn session() -> AppSim {
    AppSim::resume(world(), PLAIN)
}

/// One packed store of [`STORE`], taken from a fresh producer.
fn stored_bytes() -> Vec<u8> {
    let mut producer = AppSim::resume(world(), STORE);
    match producer.take_save_requests().as_slice() {
        [SaveRequest::Store { bytes, .. }] => bytes.clone(),
        other => panic!("expected one store request, got {other:?}"),
    }
}

/// One row as the script surface would write it.
fn row(key: &str, value: PrefValue) -> PrefWrite {
    PrefWrite {
        key: key.to_owned(),
        value,
    }
}

#[test]
fn queued_writes_read_back_and_keys_list_the_union() {
    let mut sim = session();
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('missing') === undefined ? 1 : 0")
            .expect("a missing key answers undefined"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('missing') === null ? 1 : 0")
            .expect("a missing key is not null"),
        0.0
    );
    for expr in [
        "engine.prefs.set('volume', 0.5) ? 1 : 0",
        "engine.prefs.set('muted', true) ? 1 : 0",
        "engine.prefs.set('name', 'Ada') ? 1 : 0",
    ] {
        assert_eq!(
            sim.eval_script_f64(expr)
                .expect("an accepted write answers true"),
            1.0,
            "{expr}"
        );
    }
    // A queued write is readable before the host confirms anything.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('volume')")
            .expect("the number reads back"),
        0.5
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('muted') === true ? 1 : 0")
            .expect("the boolean reads back"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('name') === 'Ada' ? 1 : 0")
            .expect("the text reads back"),
        1.0
    );
    // Quotes and control characters survive the JSON text the native hands
    // over.
    assert_eq!(
        sim.eval_script_f64(r#"engine.prefs.set('note', 'a"b\nc') ? 1 : 0"#)
            .expect("a text with escapes is accepted"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(r#"engine.prefs.get('note') === 'a"b\nc' ? 1 : 0"#)
            .expect("the escaped text round-trips"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().join(',') === 'muted,name,note,volume' ? 1 : 0")
            .expect("keys answers the ascending union"),
        1.0
    );
    // The five natives are gone from the public table.
    assert_eq!(
        sim.eval_script_f64(
            "['_get', '_setBool', '_setNumber', '_setText', '_keys']\
             .every((name) => engine.prefs[name] === undefined) ? 1 : 0"
        )
        .expect("the shim hides the natives"),
        1.0
    );

    // A later write replaces the value and keeps the position.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('volume', 0.75) ? 1 : 0")
            .expect("a rewrite is accepted"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('volume')")
            .expect("the rewrite reads back"),
        0.75
    );
    assert_eq!(
        sim.take_prefs_requests(),
        vec![
            row("volume", PrefValue::Number(0.75)),
            row("muted", PrefValue::Bool(true)),
            row("name", PrefValue::Text("Ada".to_owned())),
            row("note", PrefValue::Text("a\"b\nc".to_owned())),
        ],
        "one row per key, oldest first, the rewrite in its original slot"
    );
    assert!(
        sim.take_prefs_requests().is_empty(),
        "taking drains the outbox"
    );
}

#[test]
fn write_refusals_are_false_with_one_red_line_each() {
    let mut sim = session();
    let cases = [
        (
            "engine.prefs.set('', true)",
            "key must be 1..64 bytes of [A-Za-z0-9_.-]",
        ),
        (
            "engine.prefs.set('a b', true)",
            "key must be 1..64 bytes of [A-Za-z0-9_.-]",
        ),
        (
            "engine.prefs.set('a/b', true)",
            "key must be 1..64 bytes of [A-Za-z0-9_.-]",
        ),
        (
            "engine.prefs.set('a'.repeat(65), true)",
            "key must be 1..64 bytes of [A-Za-z0-9_.-]",
        ),
        (
            "engine.prefs.set('note', 'x'.repeat(257))",
            "value is 257 bytes (limit 256)",
        ),
        // 129 characters, 258 UTF-8 bytes: the limit counts bytes.
        (
            "engine.prefs.set('note', 'é'.repeat(129))",
            "value is 258 bytes (limit 256)",
        ),
        (
            "engine.prefs.set('bad', 0/0)",
            "value must be a finite number",
        ),
        (
            "engine.prefs.set('bad', Infinity)",
            "value must be a finite number",
        ),
    ];
    for (expr, marker) in cases {
        let expr = format!("{expr} ? 1 : 0");
        assert_eq!(
            sim.eval_script_f64(&expr)
                .expect("a refusal answers, not throws"),
            0.0,
            "{expr}"
        );
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{expr}: {lines:?}");
        assert!(lines[0].starts_with("engine.prefs.set: "), "{lines:?}");
        assert!(lines[0].contains(marker), "{expr}: {lines:?}");
    }
    assert!(
        sim.take_prefs_requests().is_empty(),
        "a refused write queues nothing"
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().length")
            .expect("a refused write enters no table"),
        0.0
    );
}

#[test]
fn a_full_table_refuses_a_new_key_but_not_a_rewrite() {
    let mut sim = session();
    assert_eq!(
        sim.eval_script_f64(
            "(() => { for (let i = 0; i < 64; i++) engine.prefs.set('k' + i, i); return 1; })()"
        )
        .expect("64 keys fill the table"),
        1.0
    );
    assert!(sim.drain_script_log().is_empty(), "filling is accepted");

    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('k64', 64) ? 1 : 0")
            .expect("the 65th key is refused, not thrown"),
        0.0
    );
    assert_eq!(
        sim.drain_script_log(),
        ["engine.prefs.set: the table is full (limit 64 keys)"]
    );
    // A key the table already holds still rewrites at capacity.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('k0', 100) ? 1 : 0")
            .expect("a rewrite at capacity is accepted"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('k0')")
            .expect("the rewrite reads back"),
        100.0
    );
    assert!(sim.drain_script_log().is_empty());

    let requests = sim.take_prefs_requests();
    assert_eq!(requests.len(), 64, "one row per key");
    assert_eq!(requests[0], row("k0", PrefValue::Number(100.0)));
    // The host confirms the drained table; capacity is the confirmed count.
    sim.set_prefs_table(&requests);
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().length")
            .expect("the pushed table lists"),
        64.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('k64', 1) ? 1 : 0")
            .expect("a new key in the confirmed table is refused"),
        0.0
    );
    assert!(
        sim.drain_script_log()
            .iter()
            .any(|line| line.contains("the table is full")),
        "the confirmed table fills the limit too"
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('k0', 1) ? 1 : 0")
            .expect("a confirmed key rewrites"),
        1.0
    );
    assert_eq!(
        sim.take_prefs_requests(),
        vec![row("k0", PrefValue::Number(1.0))],
        "only the post-confirm rewrite is pending"
    );
}

#[test]
fn a_pending_rewrite_of_a_confirmed_key_does_not_fill_the_table() {
    let mut sim = session();
    let table: Vec<PrefWrite> = (0..60)
        .map(|index| row(&format!("k{index}"), PrefValue::Number(f64::from(index))))
        .collect();
    sim.set_prefs_table(&table);
    // Four rewrites of confirmed keys: the table still holds 60 keys.
    for index in 0..4 {
        let expr = format!("engine.prefs.set('k{index}', 100) ? 1 : 0");
        assert_eq!(
            sim.eval_script_f64(&expr)
                .expect("a confirmed key rewrites"),
            1.0,
            "{expr}"
        );
    }
    assert!(
        sim.drain_script_log().is_empty(),
        "the rewrites are accepted"
    );
    assert_eq!(
        sim.take_prefs_requests().len(),
        4,
        "the rewrites are pending"
    );
    // A new key is the 61st distinct key, not the 65th.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('extra', 1) ? 1 : 0")
            .expect("a new key is accepted"),
        1.0
    );
    assert!(
        sim.drain_script_log().is_empty(),
        "a rewritten confirmed key must not count twice"
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().length")
            .expect("the union lists"),
        61.0
    );
}

#[test]
fn a_preview_session_counts_one_refusal_and_logs_one_line() {
    let mut sim = AppSim::resume_preview(world(), PLAIN);
    // Reads and the key list work in a preview session.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('missing') === undefined ? 1 : 0")
            .expect("a missing key answers undefined"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().length")
            .expect("the empty table lists"),
        0.0
    );
    sim.set_prefs_table(&[row("volume", PrefValue::Number(0.25))]);
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('volume')")
            .expect("the host table reads in a preview"),
        0.25
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().join(',') === 'volume' ? 1 : 0")
            .expect("the host table lists in a preview"),
        1.0
    );

    // The value-range check runs before the preview refusal and does not
    // count.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('bad', 0/0) ? 1 : 0")
            .expect("a non-finite number is refused, not thrown"),
        0.0
    );
    assert_eq!(sim.prefs_refusals(), 0, "a script error is not a refusal");
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('volume', 0.5) ? 1 : 0")
            .expect("a preview write is refused, not thrown"),
        0.0
    );
    assert_eq!(sim.prefs_refusals(), 1, "every refused call counts");
    let lines = sim.drain_script_log();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines
            .iter()
            .any(|line| line == "engine.prefs.set: value must be a finite number"),
        "{lines:?}"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.contains("refused, a UI preview session does not write prefs"))
            .count(),
        1,
        "{lines:?}"
    );
    assert!(
        sim.take_prefs_requests().is_empty(),
        "a preview write never reaches the host"
    );

    // A second refused call counts again but does not repeat the line.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('muted', true) ? 1 : 0")
            .expect("a second preview write is refused"),
        0.0
    );
    assert_eq!(sim.prefs_refusals(), 2);
    assert!(sim.drain_script_log().is_empty(), "one line per session");
    assert!(sim.take_prefs_requests().is_empty());

    // Argument shape errors keep their English throws and are not counted.
    for (expr, marker) in [
        ("engine.prefs.set(5, true)", "key must be a string"),
        (
            "engine.prefs.set('ok', {})",
            "value must be a boolean, a number or a string",
        ),
    ] {
        let err = sim.eval_script_f64(expr).unwrap_err();
        assert!(err.contains(marker), "{expr}: {err}");
    }
    assert_eq!(sim.prefs_refusals(), 2, "a throw is not a refusal");
}

#[test]
fn a_set_leaves_the_state_hash_and_save_body_alone() {
    let mut sim = session();
    let hash = state_hash(sim.engine.borrow().world()).expect("the world hashes");
    let body = sim.engine.borrow().save_body().expect("the world saves");
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('volume', 0.5) ? 1 : 0")
            .expect("the write is accepted"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('muted', true) ? 1 : 0")
            .expect("the write is accepted"),
        1.0
    );
    assert_eq!(
        state_hash(sim.engine.borrow().world()).expect("the world still hashes"),
        hash,
        "prefs are host state, never world state"
    );
    assert_eq!(
        sim.engine
            .borrow()
            .save_body()
            .expect("the world still saves"),
        body,
        "prefs never enter a save body"
    );
}

#[test]
fn a_loaded_context_keeps_the_host_table() {
    let bytes = stored_bytes();
    let mut sim = AppSim::resume_with_prefs(
        world(),
        STORE,
        &[row("volume", PrefValue::Number(0.25))],
        false,
    );
    assert!(
        sim.deliver_save_bytes(1, &bytes),
        "the stored bytes carry the running script digest"
    );
    sim.tick(STEP);
    assert_eq!(sim.load_count(), 1, "the world swap applied");
    // The host does not re-push: the prefs channel crosses the swap with the
    // world, so the loaded script's next read already answers.
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('volume')")
            .expect("the kept table reads"),
        0.25,
        "a load must not empty the host table"
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().join(',') === 'volume' ? 1 : 0")
            .expect("the kept table lists"),
        1.0
    );

    // A host push after the load is still the authority.
    sim.set_prefs_table(&[
        row("volume", PrefValue::Number(0.5)),
        row("name", PrefValue::Text("loaded".to_owned())),
    ]);
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('volume')")
            .expect("the pushed number reads"),
        0.5
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('name') === 'loaded' ? 1 : 0")
            .expect("the pushed text reads"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.keys().join(',') === 'name,volume' ? 1 : 0")
            .expect("the pushed table lists ascending"),
        1.0
    );
}

#[test]
fn a_session_built_with_the_host_table_reads_it_at_the_top_level() {
    const TOP: &str = "const volume = engine.prefs.get('volume');\n\
                       const muted = engine.prefs.get('muted');";
    let mut sim = AppSim::resume_with_prefs(
        world(),
        TOP,
        &[
            row("volume", PrefValue::Number(0.5)),
            row("muted", PrefValue::Bool(true)),
        ],
        false,
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(
        sim.eval_script_f64("volume")
            .expect("the top-level number read ran"),
        0.5
    );
    assert_eq!(
        sim.eval_script_f64("muted === true ? 1 : 0")
            .expect("the top-level boolean read ran"),
        1.0
    );
    assert!(
        sim.take_prefs_requests().is_empty(),
        "reading the host table queues nothing"
    );
}

#[test]
fn a_write_nobody_took_survives_a_load() {
    let bytes = stored_bytes();
    let mut sim = AppSim::resume(world(), STORE);
    assert_eq!(
        sim.eval_script_f64("engine.prefs.set('music', true) ? 1 : 0")
            .expect("the write is accepted"),
        1.0
    );
    assert!(
        sim.deliver_save_bytes(1, &bytes),
        "the stored bytes are accepted"
    );
    sim.tick(STEP);
    assert_eq!(sim.load_count(), 1, "the world swap applied");
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('music') === true ? 1 : 0")
            .expect("the pending write still reads in the loaded context"),
        1.0
    );
    assert_eq!(
        sim.take_prefs_requests(),
        vec![row("music", PrefValue::Bool(true))],
        "the host keeps the write the old context queued"
    );
}

#[test]
fn a_failed_reload_rolls_back_writes_from_the_new_top_level() {
    let mut sim = session();
    let err = sim
        .reload_script("engine.prefs.set('k', 1);\nthrow new Error('boom');")
        .expect_err("the new script throws");
    assert!(err.contains("boom"), "{err}");
    assert!(
        sim.take_prefs_requests().is_empty(),
        "a refused reload must not hand the host writes"
    );
    assert_eq!(
        sim.eval_script_f64("engine.prefs.get('k') === undefined ? 1 : 0")
            .expect("the old context still reads"),
        1.0,
        "the refused write must not stay in the pending table"
    );
    // The old script still runs.
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}
