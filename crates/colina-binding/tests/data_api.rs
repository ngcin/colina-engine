//! Data table script surface and save-block integration through the real
//! QuickJS binding: deep-frozen lookups, null misses with one red line per
//! path, English path-type throws, byte-charged watchdog steps, the table
//! digest block a save carries, and the table snapshot a loaded world keeps.

use std::collections::BTreeMap;
use std::sync::Arc;

use colina_binding::app::SaveRequest;
use colina_binding::{AppSim, STEP};
use colina_engine::{
    pack_save, script_digest, table_entries_digest, unpack_save, EngineWorld, TableStore,
    DEFAULT_SEED,
};

const DEMO_ENTRY: &str = r#"{"path":"data/demo.asset","columns":[{"name":"cost","type":"number"},{"name":"name","type":"string"}],"rows":[{"id":"arrow","cost":50.0,"name":"Arrow"},{"id":"cannon","cost":120.0,"name":"Cannon"}]}"#;

fn table_store(raw: &str) -> (TableStore, colina_engine::StateDigest) {
    let mut entries = BTreeMap::new();
    entries.insert("data/demo.asset".to_owned(), Arc::from(DEMO_ENTRY));
    let digest = table_entries_digest(std::iter::once(("data/demo.asset", raw)));
    (TableStore::new(entries, digest), digest)
}

fn world_with_table(raw: &str) -> EngineWorld {
    let mut world = EngineWorld::with_seed(DEFAULT_SEED);
    let (store, _) = table_store(raw);
    world.world_mut().insert_resource(store);
    world
}

fn world_with_entry(path: &str, entry_json: &str) -> EngineWorld {
    let mut world = EngineWorld::with_seed(DEFAULT_SEED);
    let mut entries = BTreeMap::new();
    entries.insert(path.to_owned(), Arc::from(entry_json));
    let digest = table_entries_digest(std::iter::once((path, "raw")));
    world
        .world_mut()
        .insert_resource(TableStore::new(entries, digest));
    world
}

#[test]
fn table_lookup_is_deep_frozen_and_misses_answer_null_once_per_path() {
    let script = r#"
        globalThis.tableRows = -1;
        globalThis.tableFrozen = 0;
        globalThis.tableMissing = [];
        const demo = engine.data.table("data/demo.asset");
        if (demo !== null) {
            globalThis.tableRows = demo.rows.length;
            globalThis.tableFrozen =
                Object.isFrozen(demo) &&
                Object.isFrozen(demo.columns) && Object.isFrozen(demo.columns[0]) &&
                Object.isFrozen(demo.rows) && Object.isFrozen(demo.rows[0]) ? 1 : 0;
        }
        globalThis.tableMissing.push(engine.data.table("data/missing.asset") === null ? 1 : 0);
        globalThis.tableMissing.push(engine.data.table("data/missing.asset") === null ? 1 : 0);
        function update(dt) {}
    "#;
    let mut sim = AppSim::resume(world_with_table("raw"), script);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(sim.eval_script_f64("globalThis.tableRows").unwrap(), 2.0);
    assert_eq!(
        sim.eval_script_f64("globalThis.tableFrozen").unwrap(),
        1.0,
        "the returned table, columns, rows and cells are all frozen"
    );
    assert_eq!(
        sim.eval_script_f64("globalThis.tableMissing[0] + globalThis.tableMissing[1]")
            .unwrap(),
        2.0
    );
    assert_eq!(
        sim.drain_script_log(),
        vec!["engine.data.table: table data/missing.asset is not loaded".to_owned()],
        "one red line per missing path per session, hits log nothing"
    );
}

#[test]
fn a_non_string_path_throws_an_english_error() {
    let mut sim = AppSim::resume(world_with_table("raw"), "function update(dt) {}");
    for expr in [
        "engine.data.table(7)",
        "engine.data.table(null)",
        "engine.data.table(undefined)",
    ] {
        let probe = format!(
            r#"(() => {{ try {{ {expr}; return 0; }} catch (error) {{ return error.message === "engine.data.table: path must be a string" ? 1 : 2; }} }})()"#
        );
        assert_eq!(
            sim.eval_script_f64(&probe)
                .expect("the throw is catchable English text"),
            1.0,
            "{expr}"
        );
    }
}

fn loop_calls(path: &str, entry_json: &str) -> f64 {
    let script = format!(
        "globalThis.calls = 0;\n\
         function update(dt) {{ for (let i = 1; ; i++) {{ engine.data.table('{path}'); globalThis.calls = i; }} }}"
    );
    let mut sim = AppSim::resume(world_with_entry(path, entry_json), &script);
    sim.set_script_step_budget(1_048_576);
    sim.tick(STEP);
    assert!(
        sim.fuse_tripped(),
        "the loop must be cut, last error: {:?}",
        sim.last_script_error()
    );
    let line = sim.last_script_error().expect("the cut is reported in red");
    assert!(line.contains("step budget"), "{line}");
    let calls = sim.eval_script_f64("globalThis.calls").unwrap();
    assert!(calls > 0.0, "the loop ran before the cut");
    calls
}

#[test]
fn the_data_table_native_charges_the_step_budget_by_returned_bytes() {
    let small = r#"{"path":"data/small.asset","columns":[],"rows":[]}"#;
    let big = format!(
        r#"{{"path":"data/big.asset","columns":[{{"name":"blob","type":"string"}}],"rows":[{{"id":"r","blob":"{}"}}]}}"#,
        "a".repeat(32_768)
    );
    let small_calls = loop_calls("data/small.asset", small);
    let big_calls = loop_calls("data/big.asset", &big);
    // The big entry costs about 2048 steps per call against about 13 for the
    // small one: 1 MiB of budget must stop the big loop far earlier.
    assert!(
        big_calls < 4_000.0,
        "the returned text is charged: {big_calls} calls"
    );
    assert!(
        small_calls > big_calls * 10.0,
        "small {small_calls} vs big {big_calls} calls"
    );
}

#[test]
fn a_store_writes_a_table_digest_block_only_when_the_world_has_tables() {
    let script = "engine.save.store(1, 'with table');\nfunction update(dt) {}";
    let (_, digest) = table_store("raw");
    let mut with_table = AppSim::resume(world_with_table("raw"), script);
    let requests = with_table.take_save_requests();
    match requests.as_slice() {
        [SaveRequest::Store { bytes, .. }] => {
            let container = unpack_save(bytes).expect("the stored bytes unpack");
            assert_eq!(container.tables, Some(digest));
        }
        other => panic!("expected one store request, got {other:?}"),
    }

    let mut plain = AppSim::resume(EngineWorld::with_seed(DEFAULT_SEED), script);
    let requests = plain.take_save_requests();
    match requests.as_slice() {
        [SaveRequest::Store { bytes, .. }] => {
            let container = unpack_save(bytes).expect("the stored bytes unpack");
            assert_eq!(container.tables, None, "no tables writes no table block");
        }
        other => panic!("expected one store request, got {other:?}"),
    }
}

const LOAD_SCRIPT: &str = r#"
globalThis.topRows = -1;
globalThis.missingNull = 0;
const demo = engine.data.table("data/demo.asset");
globalThis.topRows = demo === null ? -1 : demo.rows.length;
globalThis.missingNull = engine.data.table("data/missing.asset") === null ? 1 : 0;
globalThis.S = engine.state.declare({ rows: 0 });
S.rows = demo === null ? -1 : demo.rows.length;
function update(dt) {
    const again = engine.data.table("data/demo.asset");
    S.rows = again === null ? -1 : again.rows.length;
}
"#;

#[test]
fn a_loaded_world_keeps_the_table_snapshot_and_the_miss_log() {
    let (_, digest) = table_store("raw");
    let mut producer = AppSim::resume(world_with_table("raw"), LOAD_SCRIPT);
    assert_eq!(
        producer.script_error_count(),
        0,
        "{:?}",
        producer.last_script_error()
    );
    producer.tick(STEP);
    let body = producer
        .engine
        .borrow()
        .save_body()
        .expect("the world saves");
    let bytes = pack_save(&body, script_digest(LOAD_SCRIPT), Some(digest)).expect("packs");

    let mut consumer = AppSim::resume(world_with_table("raw"), LOAD_SCRIPT);
    assert_eq!(
        consumer.script_error_count(),
        0,
        "{:?}",
        consumer.last_script_error()
    );
    assert_eq!(consumer.drain_script_log().len(), 1, "the first miss line");
    assert!(
        consumer.deliver_save_bytes(1, &bytes),
        "matching script and table digests are accepted"
    );
    consumer.tick(STEP);
    assert_eq!(
        consumer.script_error_count(),
        0,
        "{:?}",
        consumer.last_script_error()
    );
    assert_eq!(consumer.load_count(), 1);
    assert_eq!(
        consumer.eval_script_f64("globalThis.topRows").unwrap(),
        2.0,
        "the loaded top level reads the carried table snapshot"
    );
    assert_eq!(
        consumer.eval_script_f64("globalThis.S.rows").unwrap(),
        2.0,
        "the loaded callback reads the carried table snapshot"
    );
    let lines = consumer.drain_script_log();
    assert!(lines.iter().any(|line| line == "save loaded"), "{lines:?}");
    assert!(
        !lines.iter().any(|line| line.contains("engine.data.table")),
        "the copied miss log suppresses the loaded top level's repeat miss: {lines:?}"
    );
}
