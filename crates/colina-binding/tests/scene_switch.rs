//! Runtime scene switching through the real QuickJS binding:
//! `engine.scene.load(path)` queues a switch that applies at the next tick
//! head, matching a session started directly from the target scene, refusing
//! unknown paths and pending duplicates, and carrying the session state while
//! dropping the old scene's entities.

use std::collections::BTreeMap;
use std::sync::Arc;

use colina_binding::app::SaveSlotInfo;
use colina_binding::{AppSim, STEP};
use colina_engine::{
    entity_hashes, state_hash, table_entries_digest, AssetGuid, EngineWorld, PrefabLibrary,
    PrefabStore, SceneFile, SceneKind, SceneNode, SceneNodeMeta, SceneStore, ScriptState,
    SpriteKeyTable, StateValue, TableStore,
};
use serde_json::json;

const ALL_VISIBLE: u32 = u32::MAX;

fn scene_with_roots(names: &[&str]) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Scene);
    for (index, name) in names.iter().enumerate() {
        let id = file.add_root(*name);
        file.set_component(
            id,
            "Transform",
            json!({ "translation": [index as f32 * 32.0, 8.0] }),
        )
        .expect("root transform");
    }
    file
}

fn scene_store(entries: &[(&str, SceneFile)]) -> SceneStore {
    let mut map: BTreeMap<String, Arc<SceneFile>> = BTreeMap::new();
    for (path, file) in entries {
        map.insert((*path).to_owned(), Arc::new(file.clone()));
    }
    SceneStore::new(map)
}

fn table_store() -> TableStore {
    let mut entries = BTreeMap::new();
    entries.insert(
        "data/demo.asset".to_owned(),
        Arc::from(
            r#"{"path":"data/demo.asset","columns":[{"name":"cost","type":"number"}],"rows":[]}"#,
        ),
    );
    let digest = table_entries_digest(std::iter::once(("data/demo.asset", "raw")));
    TableStore::new(entries, digest)
}

fn prefab_guid() -> AssetGuid {
    AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_0101)
}

fn prefab_world() -> (PrefabStore, Arc<PrefabLibrary>) {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("turret transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid(), prefab)
        .expect("prefab registers");
    let library = Arc::new(library);
    let store = PrefabStore {
        library: Arc::clone(&library),
        paths: [("prefabs/turret.prefab".to_owned(), prefab_guid())]
            .into_iter()
            .collect(),
    };
    (store, library)
}

fn script_state(gold: f64, phase: f64, message: &str) -> ScriptState {
    let mut state = ScriptState::default();
    state
        .declare(vec![
            ("gold".to_owned(), StateValue::Number(0.0)),
            ("phase".to_owned(), StateValue::Number(0.0)),
            ("message".to_owned(), StateValue::String(String::new())),
        ])
        .expect("state declares");
    state
        .write("gold", StateValue::Number(gold))
        .expect("gold writes");
    state
        .write("phase", StateValue::Number(phase))
        .expect("phase writes");
    state
        .write("message", StateValue::String(message.to_owned()))
        .expect("message writes");
    state
}

fn entity_names(engine: &EngineWorld) -> Vec<String> {
    let world = engine.world();
    let mut names: Vec<String> = world
        .iter_entities()
        .filter_map(|entity| {
            world
                .get::<SceneNodeMeta>(entity.id())
                .map(|meta| meta.name.clone())
        })
        .collect();
    names.sort();
    names
}

const SWITCH_SCRIPT: &str = r#"
const S = engine.state.declare({ gold: 0, phase: 0, message: "" });
globalThis.S = S;
globalThis.ticks = 0;
function update(dt) {
    globalThis.ticks += 1;
    if (globalThis.ticks === 3) {
        S.gold = 42;
        S.phase = 2;
        S.message = "switched";
        engine.scene.load("b.scene");
    }
}
"#;

fn start_world(
    document: SceneFile,
    scenes: &SceneStore,
    prefabs: &PrefabStore,
    state: Option<ScriptState>,
) -> EngineWorld {
    let seed = 9;
    let (mut world, _report) =
        EngineWorld::from_scene_document(document, seed, ALL_VISIBLE, &prefabs.library)
            .expect("the scene loads");
    world.world_mut().insert_resource(table_store());
    world.world_mut().insert_resource(prefabs.clone());
    world.world_mut().insert_resource(scenes.clone());
    world.world_mut().insert_resource(SpriteKeyTable::new());
    if let Some(state) = state {
        world.world_mut().insert_resource(state);
    }
    world
}

#[test]
fn a_mid_session_switch_hashes_like_starting_directly_from_the_target_scene() {
    let scene_a = scene_with_roots(&["AlphaOnly", "AlphaChild"]);
    let scene_b = scene_with_roots(&["BetaRoot", "BetaChild"]);
    let scenes = scene_store(&[("a.scene", scene_a.clone()), ("b.scene", scene_b.clone())]);
    let (prefabs, _library) = prefab_world();

    // A: start from scene a, run 3 ticks (the third queues the switch), then
    // run 2 ticks on b.
    let world_a = start_world(scene_a, &scenes, &prefabs, None);
    let mut a = AppSim::resume(world_a, SWITCH_SCRIPT);
    assert_eq!(a.script_error_count(), 0, "{:?}", a.last_script_error());
    for _ in 0..3 {
        a.tick(STEP);
    }
    assert_eq!(
        a.load_count(),
        0,
        "the switch is queued, not applied, on the tick that requested it"
    );
    assert_eq!(
        entity_names(&a.engine.borrow()),
        vec!["AlphaChild", "AlphaOnly"]
    );
    for _ in 0..2 {
        a.tick(STEP);
    }
    assert_eq!(a.load_count(), 1, "the queued switch applied once");
    assert_eq!(a.script_error_count(), 0, "{:?}", a.last_script_error());
    let hash_a = state_hash(a.engine.borrow().world()).expect("a hashes");
    assert_eq!(
        entity_names(&a.engine.borrow()),
        vec!["BetaChild", "BetaRoot"],
        "scene a's entities left with the old world"
    );

    // B: start from scene b with the same ScriptState values and session
    // snapshot resources, run the same 2 ticks.
    let world_b = start_world(
        scene_b,
        &scenes,
        &prefabs,
        Some(script_state(42.0, 2.0, "switched")),
    );
    let mut b = AppSim::resume(world_b, SWITCH_SCRIPT);
    assert_eq!(b.script_error_count(), 0, "{:?}", b.last_script_error());
    for _ in 0..2 {
        b.tick(STEP);
    }
    let hash_b = state_hash(b.engine.borrow().world()).expect("b hashes");
    assert_eq!(
        hash_a, hash_b,
        "switching mid-session equals starting from b"
    );
    assert_eq!(
        entity_hashes(a.engine.borrow().world()).expect("a entities hash"),
        entity_hashes(b.engine.borrow().world()).expect("b entities hash"),
        "every entity hash matches the directly started world"
    );
    assert_eq!(a.load_count(), 1);
    assert_eq!(b.load_count(), 0);
}

fn failure_world(issue: bool) -> AppSim {
    let scene_a = scene_with_roots(&["Keep"]);
    let mut bad = SceneFile::new(SceneKind::Scene);
    for index in 0..=colina_engine::scene::MAX_RESOLVED_NODES {
        bad.nodes.push(SceneNode {
            id: index as u32 + 1,
            parent: None,
            order: 0,
            name: format!("n{index}"),
            visible: true,
            locked: false,
            components: serde_json::Map::new(),
            cells: None,
            prefab: None,
            extra: serde_json::Map::new(),
        });
    }
    bad.next_local_id = bad.nodes.len() as u32 + 1;
    let scenes = scene_store(&[("a.scene", scene_a.clone()), ("bad.scene", bad)]);
    let (prefabs, _library) = prefab_world();
    let world = start_world(scene_a, &scenes, &prefabs, None);
    let issue_line = if issue {
        r#"if (S.ticks === 0) engine.scene.load("bad.scene");"#
    } else {
        ""
    };
    let script = format!(
        r#"
const S = engine.state.declare({{ ticks: 0 }});
globalThis.S = S;
function update(dt) {{
    {issue_line}
    S.ticks += 1;
}}
"#
    );
    AppSim::resume(world, &script)
}

#[test]
fn refusals_and_failed_expansions_log_once_and_leave_the_old_scene_running() {
    let scene_a = scene_with_roots(&["Keep"]);
    let scene_b = scene_with_roots(&["Other"]);
    let scenes = scene_store(&[("a.scene", scene_a.clone()), ("b.scene", scene_b.clone())]);
    let (prefabs, _library) = prefab_world();

    // An unknown path answers false with one line; a repeated call logs again.
    let missing_script = r#"
globalThis.first = engine.scene.load("missing.scene") ? 1 : 0;
function update(dt) {}
"#;
    let mut missing = AppSim::resume(
        start_world(scene_a.clone(), &scenes, &prefabs, None),
        missing_script,
    );
    assert_eq!(missing.eval_script_f64("globalThis.first").unwrap(), 0.0);
    assert_eq!(
        missing.drain_script_log(),
        vec!["engine.scene.load: scene missing.scene is not loaded".to_owned()]
    );
    missing
        .eval_script("engine.scene.load('missing.scene')")
        .expect("the call evaluates");
    assert_eq!(
        missing.drain_script_log(),
        vec!["engine.scene.load: scene missing.scene is not loaded".to_owned()],
        "every refusal writes its own line"
    );
    missing.tick(STEP);
    assert_eq!(missing.load_count(), 0);

    // A second request while one waits answers false with one line.
    let pending_script = r#"
globalThis.first = engine.scene.load("b.scene") ? 1 : 0;
globalThis.second = engine.scene.load("b.scene") ? 1 : 0;
function update(dt) {}
"#;
    let mut pending = AppSim::resume(
        start_world(scene_a.clone(), &scenes, &prefabs, None),
        pending_script,
    );
    assert_eq!(pending.eval_script_f64("globalThis.first").unwrap(), 1.0);
    assert_eq!(pending.eval_script_f64("globalThis.second").unwrap(), 0.0);
    assert_eq!(
        pending.drain_script_log(),
        vec!["engine.scene.load: a scene switch is already pending".to_owned()],
        "the second request is refused with one line"
    );

    // A target whose expansion fails (over the node limit) logs one line and
    // leaves the old scene stepping: its digest matches a control world that
    // never issued the request and ran the same failing tick.
    let mut failing = failure_world(true);
    let mut control = failure_world(false);
    for _ in 0..2 {
        failing.tick(STEP);
        control.tick(STEP);
    }
    assert_eq!(failing.load_count(), 0, "a failed switch does not count");
    let logs = failing.drain_script_log();
    assert_eq!(logs.len(), 1, "{logs:?}");
    assert!(
        logs[0].starts_with("scene load failed: bad.scene:"),
        "{logs:?}"
    );
    assert!(
        logs[0].contains("65536"),
        "the reason names the node limit: {logs:?}"
    );
    assert_eq!(
        failing.eval_script_f64("globalThis.S.ticks").unwrap(),
        2.0,
        "the failing tick still stepped the old scene and ran update"
    );
    assert_eq!(
        state_hash(failing.engine.borrow().world()).expect("failing world hashes"),
        state_hash(control.engine.borrow().world()).expect("control world hashes"),
        "a failed switch leaves the old scene exactly as the control world"
    );

    // A world without a PrefabStore expands the target with an empty library
    // instead of panicking.
    let bare_world = {
        let (mut world, _report) =
            EngineWorld::from_scene_document(scene_a, 9, ALL_VISIBLE, &prefabs.library)
                .expect("scene a loads");
        world.world_mut().insert_resource(scenes.clone());
        world.world_mut().insert_resource(SpriteKeyTable::new());
        world
    };
    let bare_script = r#"
const S = engine.state.declare({ step: 0 });
globalThis.S = S;
function update(dt) {
    if (S.step === 0) engine.scene.load("b.scene");
    S.step += 1;
}
"#;
    let mut bare = AppSim::resume(bare_world, bare_script);
    bare.tick(STEP);
    bare.tick(STEP);
    assert_eq!(
        bare.load_count(),
        1,
        "the bare world switched without a prefab store"
    );
    assert_eq!(
        bare.script_error_count(),
        0,
        "{:?}",
        bare.last_script_error()
    );
    assert_eq!(
        bare.drain_script_log(),
        vec!["scene loaded b.scene".to_owned()]
    );
    assert_eq!(entity_names(&bare.engine.borrow()), vec!["Other"]);
}

const CARRY_SCRIPT: &str = r#"
const S = engine.state.declare({ gold: 7, slot: "", oldId: 0, rows: 0, spawned: 0, switched: 0 });
globalThis.S = S;
S.slot = engine.save.list().map((row) => row.slot + ":" + row.label).join(",");
const table = engine.data.table("data/demo.asset");
S.rows = table === null ? -1 : table.rows.length;
const turret = engine.prefab.spawn("prefabs/turret.prefab", 0, 0);
S.spawned = turret === 0 ? 0 : 1;
function update(dt) {
    if (S.switched !== 0) return;
    S.switched = 1;
    const hero = engine.spawn("player", 10, 20);
    engine.user.declare("hero", { hp: 7 });
    engine.user.attach(hero, "hero", { hp: 7 });
    S.oldId = hero;
    S.gold = 99;
    engine.scene.load("b.scene");
    engine.log("kept line"); // libm-exempt: a script call, not a math call
    engine.save.store(1, "switch");
}
"#;

#[test]
fn a_scene_switch_carries_state_tables_prefabs_logs_and_save_requests_and_drops_entities() {
    let scene_a = scene_with_roots(&["AlphaOnly"]);
    let scene_b = scene_with_roots(&["BetaRoot"]);
    let scenes = scene_store(&[("a.scene", scene_a.clone()), ("b.scene", scene_b.clone())]);
    let (prefabs, _library) = prefab_world();
    let world = start_world(scene_a, &scenes, &prefabs, None);
    let mut sim = AppSim::resume(world, CARRY_SCRIPT);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    sim.set_save_slots(&[SaveSlotInfo {
        slot: 1,
        label: "slot one".to_owned(),
    }]);
    sim.drain_script_log();
    let base_count = sim.engine.borrow().entity_count();

    sim.tick(STEP);
    assert_eq!(
        sim.engine.borrow().entity_count(),
        base_count + 2,
        "the script spawns a player and its hitbox"
    );
    assert_eq!(sim.load_count(), 0);
    sim.tick(STEP);
    assert_eq!(
        sim.load_count(),
        1,
        "the switch applied at the next tick head"
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let engine = sim.engine.borrow();
    assert_eq!(
        entity_names(&engine),
        vec!["BetaRoot"],
        "only the target scene's nodes remain"
    );
    assert_eq!(
        engine.entity_count(),
        base_count,
        "the old scene's node, turret and player are gone; the new top level rebuilt its turret"
    );
    drop(engine);
    // The old log line travelled ahead of the new context's lines and the
    // swap's own line sits last.
    assert_eq!(
        sim.drain_script_log(),
        vec!["kept line".to_owned(), "scene loaded b.scene".to_owned()]
    );
    assert_eq!(
        sim.eval_script_f64("globalThis.S.gold").unwrap(),
        99.0,
        "engine.state values survive the switch"
    );
    assert_eq!(
        sim.eval_script_f64("globalThis.S.rows").unwrap(),
        0.0,
        "engine.data.table still answers the carried table"
    );
    assert_eq!(
        sim.eval_script_f64("globalThis.S.spawned").unwrap(),
        1.0,
        "engine.prefab.spawn still resolves the carried prefab library"
    );
    assert_eq!(
        sim.eval_script_f64("globalThis.S.slot === '1:slot one' ? 1 : 0")
            .unwrap(),
        1.0,
        "the new top level reads the carried save slot table"
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.has(globalThis.S.oldId, 'hero') ? 1 : 0")
            .unwrap(),
        0.0,
        "the old entity's user block went with the old scene"
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(globalThis.S.oldId, 'hero') === null ? 1 : 0")
            .unwrap(),
        1.0
    );
    match sim.take_save_requests().as_slice() {
        [colina_binding::app::SaveRequest::Store { slot, label, .. }] => {
            assert_eq!(*slot, 1);
            assert_eq!(label, "switch");
        }
        other => panic!("expected the queued store request to survive the switch, got {other:?}"),
    }
}
