//! Headless simulation runner: library API behavior pinned over synthetic
//! scene and script fixtures (determinism, input errors, fuse stops, row
//! segmentation, queue drains, report serialization and argument parsing).

use std::fmt::Write as _;

use colina_binding::sim::{
    parse_args, parse_stop_on, run_sim, SimConfig, SimError, SimFormat, SimOutcome, SimReport,
    SimSession, DEFAULT_MAX_TICKS, SIM_SCHEMA_VERSION,
};
use colina_binding::{AppSim, SCRIPT_FUSE_THRESHOLD};
use colina_engine::{OrderSerial, StateKind, StateValue, SwarmTally, DEFAULT_SEED};

const EMPTY_SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 1,
  "nodes": []
}"#;

const WARN_SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Marker",
     "components": {"UnknownThing": {"value": 1}}}
  ]
}"#;

const TICK_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ step: 0, ramp: 0, spike: 0, noise: 0 });
function update(dt) {
  const t = engine.tick();
  S.step = t >= 7 ? 2 : t >= 3 ? 1 : 0;
  S.ramp = t;
  S.spike = t === 4 ? 50 : t === 5 ? -5 : 0;
  S.noise = engine.rand("probe", t);
}
"#;

const TEXT_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ label: "init", flag: false, count: 0 });
function update(dt) {
  const t = engine.tick();
  S.label = t === 1 ? "a,\"b\"" : t === 2 ? "line\nbreak" : "init";
  S.flag = t >= 2;
  S.count = t;
}
"#;

const FUSE_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ n: 0 });
function update(dt) {
  throw new Error("tick boom");
}
"#;

const BOT_HOOK_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ n: 0 });
function update(dt) {
  const bot = globalThis.colinaBot;
  if (typeof bot === "function") bot();
}
"#;

const BOT_THROW_EACH_TICK: &str = r#"
globalThis.colinaBot = function () {
  throw new Error("bot tick boom");
};
"#;

const QUEUE_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ n: 0, ok: 0 });
function update(dt) {
  const t = engine.tick();
  S.n = t;
  engine.warn("warn " + t);
  engine.log("line " + t); // libm-exempt: a script call, not a math call
  const ok =
    engine.save.store(1, "slot") &&
    engine.audio.play("sfx/a.wav") > 0 &&
    engine.fx.burst(10, 20) &&
    engine.ui.panel(0, { width: 100 }) > 0 &&
    engine.prefs.set("key", t) &&
    engine.emit("ping", { tick: t });
  S.ok = ok ? 1 : 0;
}
"#;

const SWARM_SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Blob",
     "components": {
       "Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 0, "health": 10, "damage": 0, "reach": 16,
         "attack_ticks": 10, "radius": 8, "separation": 0, "sight": 100
       }
     }}
  ]
}"#;

const SWARM_SCRIPT: &str = r#"
globalThis.S = engine.state.declare({ stage: 0 });
globalThis.blob = engine.find("Blob");
engine.swarm.track(blob);
engine.swarm.spawn(blob, 0, 2, 0, 0);
function update(dt) {
  const t = engine.tick();
  S.stage = t >= 5 ? 1 : 0;
  if (t === 1) {
    engine.swarm.hit({ team: 0 }, { damage: 20 });
  }
  if (t === 2) {
    engine.swarm.spawn(blob, 1, 1, 50, 0);
  }
  if (t === 3) {
    engine.swarm.hit({ team: 1 }, { damage: 20, by: blob, byTeam: 0 });
    engine.swarm.spawn(blob, 0, 1, 0, 0);
  }
}
"#;

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn config(watch: &str, max_ticks: u32) -> SimConfig {
    let mut config = SimConfig::new(watch);
    config.max_ticks = max_ticks;
    config
}

fn config_stop(watch: &str, max_ticks: u32, stop_on: &[&str]) -> SimConfig {
    let mut config = config(watch, max_ticks);
    config.stop_on = stop_on.iter().map(|item| (*item).to_owned()).collect();
    config
}

fn assert_usage_error(items: &[&str], needle: &str) {
    let error = parse_args(&args(items)).expect_err(needle);
    assert_eq!(error.exit_code(), 2, "{error}");
    assert!(
        error.message().contains(needle),
        "expected '{needle}' in '{}'",
        error.message()
    );
}

fn oversized_scene_json() -> String {
    const COUNT: u32 = 65_537;
    let mut text = String::with_capacity(2_500_000);
    text.push_str(
        "{\"format\":\"colina\",\"version\":1,\"kind\":\"scene\",\"next_local_id\":65538,\"nodes\":[",
    );
    for id in 1..=COUNT {
        if id > 1 {
            text.push(',');
        }
        write!(
            text,
            "{{\"id\":{id},\"parent\":null,\"order\":0,\"name\":\"N\",\"components\":{{}}}}"
        )
        .expect("writing to a string cannot fail");
    }
    text.push_str("]}");
    text
}

fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut cell = String::new();
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    let mut started = false;
    while let Some(ch) = chars.next() {
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cell.push('"');
                } else {
                    quoted = false;
                }
            } else {
                cell.push(ch);
            }
        } else {
            match ch {
                '"' => {
                    quoted = true;
                    started = true;
                }
                ',' => {
                    row.push(std::mem::take(&mut cell));
                    started = false;
                }
                '\r' => {}
                '\n' => {
                    if started || !cell.is_empty() || !row.is_empty() {
                        row.push(std::mem::take(&mut cell));
                        rows.push(std::mem::take(&mut row));
                    }
                    started = false;
                }
                other => {
                    cell.push(other);
                    started = true;
                }
            }
        }
    }
    if started || !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows
}

fn json_cell<'a>(json_row: &'a serde_json::Value, column: &str) -> &'a serde_json::Value {
    if let Some(rest) = column.strip_prefix("fields.") {
        let (name, part) = rest.rsplit_once('.').expect("field column shape");
        return &json_row["fields"][name][part];
    }
    if let Some(rest) = column.strip_prefix("swarm.") {
        let (slot, part) = rest.split_once('.').expect("swarm column shape");
        return &json_row["swarm"][slot][part];
    }
    if let Some(rest) = column.strip_prefix("team.") {
        let (tally, team) = rest.split_once('.').expect("team column shape");
        let index: usize = team.parse().expect("team index");
        return &json_row["team"][tally][index];
    }
    &json_row[column]
}

fn json_column(json_row: &serde_json::Value, column: &str) -> String {
    json_cell(json_row, column).to_string()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tallies {
    kills: [u64; 2],
    deaths: [u64; 2],
    leaks: [u64; 2],
    damage: [f64; 2],
}

fn world_tallies(sim: &AppSim) -> Tallies {
    let engine = sim.engine.borrow();
    let world = engine.world();
    let mut rows: Vec<(u64, SwarmTally)> = world
        .iter_entities()
        .filter_map(|entity| {
            let serial = entity.get::<OrderSerial>()?;
            let tally = entity.get::<SwarmTally>()?;
            Some((serial.0, *tally))
        })
        .collect();
    rows.sort_by_key(|(serial, _)| *serial);
    let mut totals = Tallies::default();
    for (_, tally) in rows {
        for slot in 0..2 {
            totals.kills[slot] += tally.kills[slot];
            totals.deaths[slot] += tally.deaths[slot];
            totals.leaks[slot] += tally.leaks[slot];
            totals.damage[slot] += tally.damage[slot];
        }
    }
    totals
}

#[test]
fn same_seed_is_byte_identical_and_another_seed_changes_rows() {
    let mut first_config = config("step", 8);
    first_config.seed = 1;
    let mut second_config = config("step", 8);
    second_config.seed = 2;
    let first = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &first_config).expect("first run");
    let repeat = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &first_config).expect("repeat run");
    assert_eq!(first, repeat, "same seed and input repeat the report");
    assert_eq!(first.to_json_string(), repeat.to_json_string());
    assert_eq!(first.to_csv_string(), repeat.to_csv_string());
    assert_eq!(first.summary.ticks, 8);
    assert_eq!(first.summary.outcome, SimOutcome::Truncated);

    let other = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &second_config).expect("other seed");
    assert_ne!(first.rows, other.rows, "the fixture draws engine.rand");
    assert_ne!(first.summary.state_digest, other.summary.state_digest);
}

#[test]
fn missing_watch_field_is_an_input_error() {
    let error = run_sim(
        EMPTY_SCENE,
        "globalThis.S = engine.state.declare({ other: 0 });\nfunction update(dt) {}",
        None,
        &config("missing", 3),
    )
    .expect_err("an undeclared watch field must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("watch field 'missing'"), "{error}");

    let error = run_sim(
        EMPTY_SCENE,
        "function update(dt) {}",
        None,
        &config("gold", 3),
    )
    .expect_err("no declared state must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("not declared"), "{error}");
}

#[test]
fn bad_scene_json_and_assembly_failure_are_input_errors() {
    let script = "globalThis.S = engine.state.declare({ n: 0 });\nfunction update(dt) {}";
    let error = run_sim("{ not json", script, None, &config("n", 1))
        .expect_err("malformed scene JSON must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("scene parse failed"), "{error}");

    let wrong_format =
        r#"{"format":"other","version":1,"kind":"scene","next_local_id":1,"nodes":[]}"#;
    let error = run_sim(wrong_format, script, None, &config("n", 1))
        .expect_err("wrong scene format must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("scene parse failed"), "{error}");

    let big_scene = oversized_scene_json();
    let error = run_sim(&big_scene, script, None, &config("n", 1))
        .expect_err("an over-limit scene must fail assembly");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("scene assembly failed"), "{error}");
}

#[test]
fn script_and_bot_evaluation_failures_are_input_errors() {
    let valid_script = "globalThis.S = engine.state.declare({ n: 0 });\nfunction update(dt) {}";

    let error = run_sim(EMPTY_SCENE, "function update(dt) {", None, &config("n", 1))
        .expect_err("a script syntax error must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(
        error.message().contains("script evaluation failed"),
        "{error}"
    );

    let error = run_sim(
        EMPTY_SCENE,
        "throw new Error('top level boom');",
        None,
        &config("n", 1),
    )
    .expect_err("a script top-level throw must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(
        error.message().contains("script evaluation failed"),
        "{error}"
    );
    assert!(error.message().contains("top level boom"), "{error}");

    let error = run_sim(
        EMPTY_SCENE,
        valid_script,
        Some("throw new Error('bot top level boom');"),
        &config("n", 1),
    )
    .expect_err("a bot top-level throw must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("bot evaluation failed"), "{error}");
    assert!(error.message().contains("bot top level boom"), "{error}");

    let error = run_sim(
        EMPTY_SCENE,
        valid_script,
        Some("function colinaBot("),
        &config("n", 1),
    )
    .expect_err("a bot syntax error must fail");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("bot evaluation failed"), "{error}");
}

#[test]
fn update_throw_trips_the_fuse_at_the_threshold_and_stops() {
    let mut session =
        SimSession::start(EMPTY_SCENE, FUSE_SCRIPT, None, &config("n", 100)).expect("session");
    let report = session.run().expect("report");
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.script_errors, SCRIPT_FUSE_THRESHOLD);
    assert!(report.summary.fuse_tripped);
    assert_eq!(report.summary.ticks, SCRIPT_FUSE_THRESHOLD);
    assert_eq!(report.rows.len(), 1);
    assert_eq!(report.rows[0].start_tick, 0);
    assert_eq!(report.rows[0].ticks, SCRIPT_FUSE_THRESHOLD);
    let last_error = session.sim().last_script_error().expect("last error");
    assert!(last_error.contains("tick boom"), "{last_error}");

    let line = report
        .warning_line(Some(last_error))
        .expect("errors yield a hint line");
    assert!(
        line.contains("last_error:") && line.contains("tick boom"),
        "{line}"
    );
    let summary = report.summary_line("n");
    assert!(
        summary.starts_with("PASS colina-sim (truncated, watch n, final 0, ticks 16, digest "),
        "{summary}"
    );
    assert_eq!(report.summary.state_digest.len(), 32);

    let elapsed = session.sim().elapsed();
    assert!(session.step().expect("stopped step is ok"));
    assert_eq!(
        session.sim().elapsed(),
        elapsed,
        "a stopped session must not tick again"
    );
}

#[test]
fn bot_hook_throw_trips_the_fuse_at_the_threshold_and_stops() {
    let mut session = SimSession::start(
        EMPTY_SCENE,
        BOT_HOOK_SCRIPT,
        Some(BOT_THROW_EACH_TICK),
        &config("n", 100),
    )
    .expect("session");
    let report = session.run().expect("report");
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.script_errors, SCRIPT_FUSE_THRESHOLD);
    assert!(report.summary.fuse_tripped);
    assert_eq!(report.summary.ticks, SCRIPT_FUSE_THRESHOLD);
    let last_error = session.sim().last_script_error().expect("last error");
    assert!(last_error.contains("bot tick boom"), "{last_error}");
}

#[test]
fn stop_on_finishes_and_max_ticks_truncates() {
    let report = run_sim(
        EMPTY_SCENE,
        TICK_SCRIPT,
        None,
        &config_stop("step", 100, &["2"]),
    )
    .expect("stop run");
    assert_eq!(report.summary.outcome, SimOutcome::Finished);
    assert_eq!(report.summary.final_value, StateValue::Number(2.0));
    assert_eq!(report.summary.ticks, 7);
    assert_eq!(report.rows.len(), 3);
    assert_eq!(report.rows[0].start_tick, 0);
    assert_eq!(report.rows[0].ticks, 3);
    assert_eq!(report.rows[1].start_tick, 3);
    assert_eq!(report.rows[1].ticks, 4);
    assert_eq!(report.rows[2].start_tick, 7);
    assert_eq!(
        report.rows[2].ticks, 0,
        "the change tick opens a zero-len tail"
    );
    assert_eq!(report.rows[2].value, StateValue::Number(2.0));
    assert_eq!(
        report.rows.iter().map(|row| row.ticks).sum::<u32>(),
        report.summary.ticks
    );

    let report = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &config("step", 5)).expect("cap run");
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.final_value, StateValue::Number(1.0));
    assert_eq!(report.summary.ticks, 5);
    assert_eq!(report.rows.len(), 2);
    assert_eq!(report.rows[0].ticks, 3);
    assert_eq!(report.rows[1].ticks, 2);
    assert_eq!(report.rows.iter().map(|row| row.ticks).sum::<u32>(), 5);
}

#[test]
fn rows_segment_on_watch_changes_with_exact_extrema() {
    let report = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &config("step", 8)).expect("report");
    assert_eq!(report.rows.len(), 3);
    let row0 = &report.rows[0];
    let row1 = &report.rows[1];
    let row2 = &report.rows[2];
    assert_eq!(row0.value, StateValue::Number(0.0));
    assert_eq!(row1.value, StateValue::Number(1.0));
    assert_eq!(row2.value, StateValue::Number(2.0));
    assert_eq!((row0.start_tick, row0.ticks), (0, 3));
    assert_eq!((row1.start_tick, row1.ticks), (3, 4));
    assert_eq!((row2.start_tick, row2.ticks), (7, 1));
    assert_eq!(
        report.rows.iter().map(|row| row.ticks).sum::<u32>(),
        report.summary.ticks
    );

    let names: Vec<&str> = row0.fields.keys().map(String::as_str).collect();
    assert_eq!(names, ["noise", "ramp", "spike", "step"]);
    assert!(row1.fields.keys().eq(names.iter().copied()));
    assert!(row2.fields.keys().eq(names.iter().copied()));

    let ramp0 = row0.fields["ramp"];
    assert_eq!(
        (ramp0.start, ramp0.min, ramp0.max, ramp0.end),
        (0.0, 0.0, 2.0, 2.0),
        "the old segment ends on the tick before the change"
    );
    let ramp1 = row1.fields["ramp"];
    assert_eq!(
        (ramp1.start, ramp1.min, ramp1.max, ramp1.end),
        (3.0, 3.0, 6.0, 6.0),
        "the change tick's reading opens the new segment"
    );
    let ramp2 = row2.fields["ramp"];
    assert_eq!(
        (ramp2.start, ramp2.min, ramp2.max, ramp2.end),
        (7.0, 7.0, 8.0, 8.0)
    );

    let spike1 = row1.fields["spike"];
    assert_eq!(
        (spike1.start, spike1.min, spike1.max, spike1.end),
        (0.0, -5.0, 50.0, 0.0),
        "the one-tick spike and dip are caught exactly"
    );
    assert_eq!(
        (
            row0.fields["spike"].start,
            row0.fields["spike"].min,
            row0.fields["spike"].max,
            row0.fields["spike"].end
        ),
        (0.0, 0.0, 0.0, 0.0)
    );
    for (row, step) in [(row0, 0.0), (row1, 1.0), (row2, 2.0)] {
        let stat = row.fields["step"];
        assert_eq!(
            (stat.start, stat.min, stat.max, stat.end),
            (step, step, step, step),
            "the watched number is also a field"
        );
    }
}

#[test]
fn swarm_and_team_readings_match_world_tallies() {
    let mut session = SimSession::start(
        SWARM_SCENE,
        SWARM_SCRIPT,
        None,
        &config_stop("stage", 20, &["1"]),
    )
    .expect("session");
    let before = world_tallies(session.sim());
    let report = session.run().expect("report");
    let after = world_tallies(session.sim());
    assert_eq!(report.summary.outcome, SimOutcome::Finished);
    assert_eq!(report.summary.ticks, 5);
    assert_eq!(report.summary.final_value, StateValue::Number(1.0));
    assert_eq!(report.rows.len(), 2);

    let row0 = &report.rows[0];
    assert_eq!(
        row0.team.kills,
        [
            after.kills[0] - before.kills[0],
            after.kills[1] - before.kills[1]
        ]
    );
    assert_eq!(
        row0.team.deaths,
        [
            after.deaths[0] - before.deaths[0],
            after.deaths[1] - before.deaths[1]
        ]
    );
    assert_eq!(
        row0.team.leaks,
        [
            after.leaks[0] - before.leaks[0],
            after.leaks[1] - before.leaks[1]
        ]
    );
    assert_eq!(
        row0.team.damage,
        [
            after.damage[0] - before.damage[0],
            after.damage[1] - before.damage[1]
        ]
    );
    assert_eq!(row0.team.kills, [1, 0]);
    assert_eq!(row0.team.deaths, [2, 1]);
    assert_eq!(row0.team.leaks, [0, 0]);
    assert_eq!(row0.team.damage, [20.0, 0.0]);

    assert_eq!(row0.swarm.live0.max, 2);
    assert_eq!(row0.swarm.live1.max, 1);
    assert_eq!(
        row0.swarm.live.max, 2,
        "live max is read per tick, not summed from maxima"
    );
    assert_ne!(
        row0.swarm.live.max,
        row0.swarm.live0.max + row0.swarm.live1.max
    );
    assert_eq!(
        row0.swarm.live.start,
        row0.swarm.live0.start + row0.swarm.live1.start
    );
    assert_eq!(
        row0.swarm.live.min,
        row0.swarm.live0.min + row0.swarm.live1.min
    );
    assert_eq!(
        row0.swarm.live.end,
        row0.swarm.live0.end + row0.swarm.live1.end
    );
    assert_eq!((row0.swarm.live.start, row0.swarm.live.end), (0, 1));

    let row1 = &report.rows[1];
    assert_eq!((row1.start_tick, row1.ticks), (5, 0));
    assert_eq!(row1.team.kills, [0, 0]);
    assert_eq!(row1.team.deaths, [0, 0]);
    assert_eq!(row1.team.leaks, [0, 0]);
    assert_eq!(row1.team.damage, [0.0, 0.0]);
    assert_eq!(row1.swarm.live.end, 1);
}

#[test]
fn host_queues_are_drained_every_tick_and_warnings_are_counted() {
    let mut session =
        SimSession::start(EMPTY_SCENE, QUEUE_SCRIPT, None, &config("n", 4)).expect("session");
    let report = session.run().expect("report");
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.ticks, 4);
    assert_eq!(report.summary.script_errors, 0);
    assert_eq!(report.summary.warnings, 4, "one warning line per tick");
    let last_row = report.rows.last().expect("a final row");
    assert_eq!(
        last_row.fields["ok"].end, 1.0,
        "every host command was accepted each tick"
    );

    let sim = session.sim_mut();
    let (ui, ui_dropped) = sim.drain_ui_commands();
    assert!(ui.is_empty());
    assert_eq!(ui_dropped, 0);
    assert!(sim.take_save_requests().is_empty());
    assert!(sim.take_prefs_requests().is_empty());
    let (events, event_drops) = sim.drain_script_events();
    assert!(events.is_empty());
    assert_eq!(event_drops, 0);
    assert!(sim.drain_script_warnings().is_empty());
    assert!(sim.drain_script_log().is_empty());
    let mut engine = sim.engine.borrow_mut();
    let (swarm_events, swarm_drops) = engine.take_swarm_events();
    assert!(swarm_events.is_empty());
    assert_eq!(swarm_drops, 0);
    let (audio, audio_drops) = engine.take_audio_commands();
    assert!(audio.is_empty());
    assert_eq!(audio_drops, 0);
    let (fx, fx_drops) = engine.take_fx_bursts();
    assert!(fx.is_empty());
    assert_eq!(fx_drops, 0);
}

#[test]
fn json_schema_and_csv_projection_match_row_by_row() {
    let report = run_sim(EMPTY_SCENE, TICK_SCRIPT, None, &config("step", 8)).expect("report");
    let json_text = report.to_json_string();
    let root: serde_json::Value = serde_json::from_str(&json_text).expect("valid JSON");
    let root_map = root.as_object().expect("root object");
    let root_keys: Vec<&str> = root_map.keys().map(String::as_str).collect();
    assert_eq!(root_keys, ["rows", "schema", "summary"]);
    assert_eq!(root["schema"], SIM_SCHEMA_VERSION);
    let summary = root["summary"].as_object().expect("summary object");
    let summary_keys: Vec<&str> = summary.keys().map(String::as_str).collect();
    assert_eq!(
        summary_keys,
        [
            "final",
            "fuse_tripped",
            "outcome",
            "scene_warnings",
            "script_errors",
            "state_digest",
            "ticks",
            "warnings"
        ]
    );
    assert_eq!(root["summary"]["outcome"], "truncated");
    assert_eq!(root["summary"]["ticks"], 8);
    assert_eq!(root["summary"]["final"], 2.0);
    assert_eq!(root["summary"]["script_errors"], 0);
    assert_eq!(root["summary"]["fuse_tripped"], false);
    assert_eq!(root["summary"]["warnings"], 0);
    assert_eq!(root["summary"]["scene_warnings"], 0);
    let digest = root["summary"]["state_digest"].as_str().expect("digest");
    assert_eq!(digest.len(), 32);
    assert!(digest
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)));

    let rows = root["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), 3);
    for row in rows {
        let keys: Vec<&str> = row
            .as_object()
            .expect("row object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "fields",
                "index",
                "start_tick",
                "swarm",
                "team",
                "ticks",
                "value"
            ]
        );
        let field_names: Vec<&str> = row["fields"]
            .as_object()
            .expect("fields object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(field_names, ["noise", "ramp", "spike", "step"]);
        let stat_keys: Vec<&str> = row["fields"]["step"]
            .as_object()
            .expect("stat object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(stat_keys, ["end", "max", "min", "start"]);
        let swarm_keys: Vec<&str> = row["swarm"]
            .as_object()
            .expect("swarm object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(swarm_keys, ["live", "live0", "live1"]);
        let team_keys: Vec<&str> = row["team"]
            .as_object()
            .expect("team object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(team_keys, ["damage", "deaths", "kills", "leaks"]);
    }

    let csv = report.to_csv_string();
    let table = parse_csv(&csv);
    assert_eq!(
        table[0].join(","),
        "index,value,start_tick,ticks,\
         fields.noise.start,fields.noise.min,fields.noise.max,fields.noise.end,\
         fields.ramp.start,fields.ramp.min,fields.ramp.max,fields.ramp.end,\
         fields.spike.start,fields.spike.min,fields.spike.max,fields.spike.end,\
         fields.step.start,fields.step.min,fields.step.max,fields.step.end,\
         swarm.live.start,swarm.live.min,swarm.live.max,swarm.live.end,\
         swarm.live0.start,swarm.live0.min,swarm.live0.max,swarm.live0.end,\
         swarm.live1.start,swarm.live1.min,swarm.live1.max,swarm.live1.end,\
         team.kills.0,team.kills.1,team.deaths.0,team.deaths.1,\
         team.leaks.0,team.leaks.1,team.damage.0,team.damage.1"
    );
    assert_eq!(table.len(), rows.len() + 1);
    for (row_index, json_row) in rows.iter().enumerate() {
        let cells = &table[row_index + 1];
        assert_eq!(cells.len(), table[0].len());
        for (column, cell) in table[0].iter().zip(cells.iter()) {
            let expected = json_column(json_row, column);
            if cell == &expected {
                continue;
            }
            let json_number = json_cell(json_row, column).as_f64();
            let csv_number = cell.parse::<f64>().ok();
            match (csv_number, json_number) {
                (Some(csv), Some(json)) => {
                    let scale = json.abs().max(1.0);
                    assert!(
                        (csv - json).abs() <= 1e-12 * scale,
                        "row {row_index} column {column}: csv {cell} vs json {expected}"
                    );
                }
                _ => panic!("row {row_index} column {column}: csv {cell} vs json {expected}"),
            }
        }
    }
}

#[test]
fn typed_watch_values_and_csv_escaping_round_trip() {
    let report = run_sim(EMPTY_SCENE, TEXT_SCRIPT, None, &config("label", 2)).expect("report");
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.ticks, 2);
    assert_eq!(
        report.summary.final_value,
        StateValue::String("line\nbreak".to_owned())
    );
    assert_eq!(report.rows.len(), 3);
    assert_eq!(report.rows[0].value, StateValue::String("init".to_owned()));
    assert_eq!(
        report.rows[1].value,
        StateValue::String("a,\"b\"".to_owned())
    );
    assert_eq!(
        report.rows[2].value,
        StateValue::String("line\nbreak".to_owned())
    );
    for row in &report.rows {
        let names: Vec<&str> = row.fields.keys().map(String::as_str).collect();
        assert_eq!(
            names,
            ["count"],
            "bool and string fields stay out of fields"
        );
    }

    let csv = report.to_csv_string();
    let table = parse_csv(&csv);
    assert_eq!(table.len(), 4);
    let header = &table[0];
    assert!(header
        .iter()
        .all(|column| !column.contains(".label") && !column.contains(".flag")));
    assert_eq!(table[1][1], "init");
    assert_eq!(table[2][1], "a,\"b\"");
    assert_eq!(table[3][1], "line\nbreak");
    assert!(csv.contains("\"a,\"\"b\"\"\""), "{csv}");
    assert!(csv.contains("\"line\nbreak\""), "{csv}");

    let stopped = run_sim(
        EMPTY_SCENE,
        TEXT_SCRIPT,
        None,
        &config_stop("flag", 10, &["true"]),
    )
    .expect("bool stop run");
    assert_eq!(stopped.summary.outcome, SimOutcome::Finished);
    assert_eq!(stopped.summary.final_value, StateValue::Bool(true));
    assert_eq!(stopped.summary.ticks, 2);
    assert_eq!(stopped.rows.len(), 2);
    assert_eq!(stopped.rows[0].value, StateValue::Bool(false));
    assert_eq!((stopped.rows[0].start_tick, stopped.rows[0].ticks), (0, 2));
    assert_eq!((stopped.rows[1].start_tick, stopped.rows[1].ticks), (2, 0));
    assert_eq!(stopped.rows[1].value, StateValue::Bool(true));
    assert_eq!(stopped.rows[0].fields.len(), 1);
    let bool_csv = parse_csv(&stopped.to_csv_string());
    assert_eq!(bool_csv[1][1], "false");
    assert_eq!(bool_csv[2][1], "true");

    let stopped_text = run_sim(
        EMPTY_SCENE,
        TEXT_SCRIPT,
        None,
        &config_stop("label", 10, &["a,\"b\""]),
    )
    .expect("string stop run");
    assert_eq!(stopped_text.summary.outcome, SimOutcome::Finished);
    assert_eq!(stopped_text.summary.ticks, 1);
    assert_eq!(
        stopped_text.summary.final_value,
        StateValue::String("a,\"b\"".to_owned())
    );
    assert_eq!(
        stopped_text.rows.last().expect("tail row").value,
        StateValue::String("a,\"b\"".to_owned())
    );
}

#[test]
fn scene_warnings_are_counted_in_the_summary() {
    let report = run_sim(WARN_SCENE, TICK_SCRIPT, None, &config("step", 2)).expect("report");
    assert_eq!(report.summary.scene_warnings, 1);
    let json: serde_json::Value =
        serde_json::from_str(&report.to_json_string()).expect("valid JSON");
    assert_eq!(json["summary"]["scene_warnings"], 1);
}

#[test]
fn argument_parsing_has_defaults_and_rejects_bad_options() {
    let parsed = parse_args(&args(&[
        "--scene", "a.scene", "--script", "a.js", "--watch", "gold",
    ]))
    .expect("minimal args");
    assert_eq!(parsed.scene, "a.scene");
    assert_eq!(parsed.script, "a.js");
    assert_eq!(parsed.bot, None);
    assert_eq!(parsed.format, SimFormat::Json);
    assert_eq!(parsed.out, None);
    assert_eq!(parsed.config.seed, DEFAULT_SEED);
    assert_eq!(parsed.config.max_ticks, DEFAULT_MAX_TICKS);
    assert_eq!(parsed.config.watch, "gold");
    assert!(parsed.config.stop_on.is_empty());

    let parsed = parse_args(&args(&[
        "--scene",
        "a.scene",
        "--script",
        "a.js",
        "--bot",
        "bot.js",
        "--seed",
        "7",
        "--max-ticks",
        "12",
        "--watch",
        "gold",
        "--stop-on",
        "1,2",
        "--format",
        "csv",
        "--out",
        "report.csv",
    ]))
    .expect("full args");
    assert_eq!(parsed.bot.as_deref(), Some("bot.js"));
    assert_eq!(parsed.config.seed, 7);
    assert_eq!(parsed.config.max_ticks, 12);
    assert_eq!(parsed.format, SimFormat::Csv);
    assert_eq!(parsed.out.as_deref(), Some("report.csv"));
    assert_eq!(parsed.config.stop_on, ["1", "2"]);

    assert_usage_error(&[], "--scene");
    assert_usage_error(&["--scene", "a", "--watch", "w"], "--script");
    assert_usage_error(&["--scene", "a", "--script", "b"], "--watch");
    assert_usage_error(&["--scene"], "requires a value");
    assert_usage_error(
        &[
            "--scene", "a", "--script", "b", "--watch", "c", "--bogus", "1",
        ],
        "unknown option '--bogus'",
    );
    assert_usage_error(
        &["--scene", "a", "--script", "b", "--watch", "c", "extra"],
        "unexpected argument 'extra'",
    );
    assert_usage_error(
        &[
            "--scene", "a", "--scene", "b", "--script", "c", "--watch", "w",
        ],
        "duplicate option '--scene'",
    );
    assert_usage_error(
        &[
            "--scene",
            "a",
            "--script",
            "b",
            "--watch",
            "w",
            "--stop-on",
            "1",
            "--stop-on",
            "2",
        ],
        "duplicate option '--stop-on'",
    );
    assert_usage_error(
        &[
            "--scene", "a", "--script", "b", "--watch", "w", "--seed", "abc",
        ],
        "--seed",
    );
    assert_usage_error(
        &[
            "--scene", "a", "--script", "b", "--watch", "w", "--seed", "-1",
        ],
        "--seed",
    );
    assert_usage_error(
        &[
            "--scene",
            "a",
            "--script",
            "b",
            "--watch",
            "w",
            "--max-ticks",
            "abc",
        ],
        "--max-ticks",
    );
    assert_usage_error(
        &[
            "--scene",
            "a",
            "--script",
            "b",
            "--watch",
            "w",
            "--max-ticks",
            "0",
        ],
        "at least 1",
    );
    assert_usage_error(
        &[
            "--scene", "a", "--script", "b", "--watch", "w", "--format", "xml",
        ],
        "--format",
    );
}

#[test]
fn stop_on_values_are_parsed_by_the_watched_field_kind() {
    let numbers = parse_stop_on(
        StateKind::Number,
        "gold",
        &["1".to_owned(), "2.5".to_owned(), "-3".to_owned()],
    )
    .expect("number values");
    assert_eq!(
        numbers,
        [
            StateValue::Number(1.0),
            StateValue::Number(2.5),
            StateValue::Number(-3.0)
        ]
    );
    for bad in ["abc", "NaN", "inf", ""] {
        let error = parse_stop_on(StateKind::Number, "gold", &[bad.to_owned()])
            .expect_err("bad number stop value");
        assert_eq!(error.exit_code(), 2);
        assert!(error.message().contains("--stop-on"), "{error}");
    }
    let flags = parse_stop_on(
        StateKind::Bool,
        "flag",
        &["true".to_owned(), "false".to_owned()],
    )
    .expect("bool values");
    assert_eq!(flags, [StateValue::Bool(true), StateValue::Bool(false)]);
    let error = parse_stop_on(StateKind::Bool, "flag", &["yes".to_owned()])
        .expect_err("bad bool stop value");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("--stop-on"), "{error}");
    let texts = parse_stop_on(
        StateKind::String,
        "label",
        &["a b".to_owned(), String::new()],
    )
    .expect("string values");
    assert_eq!(
        texts,
        [
            StateValue::String("a b".to_owned()),
            StateValue::String(String::new())
        ]
    );

    let error = run_sim(
        EMPTY_SCENE,
        TICK_SCRIPT,
        None,
        &config_stop("step", 10, &["not-a-number"]),
    )
    .expect_err("bad stop value must fail before running");
    assert_eq!(error.exit_code(), 2);
    assert!(error.message().contains("--stop-on"), "{error}");
}

#[test]
fn exit_codes_map_usage_and_input_to_two_and_internal_to_one() {
    assert_eq!(SimError::Usage("bad".to_owned()).exit_code(), 2);
    assert_eq!(SimError::Input("bad".to_owned()).exit_code(), 2);
    assert_eq!(SimError::Internal("bad".to_owned()).exit_code(), 1);
    assert_eq!(SimError::Usage("bad".to_owned()).to_string(), "bad");
    let parse_error = parse_args(&args(&[])).expect_err("missing required options");
    assert_eq!(parse_error.exit_code(), 2);
    let report = SimReport {
        rows: Vec::new(),
        summary: colina_binding::SimSummary {
            outcome: SimOutcome::Finished,
            final_value: StateValue::Number(2.0),
            ticks: 3,
            state_digest: "0123456789abcdef0123456789abcdef".to_owned(),
            script_errors: 0,
            fuse_tripped: false,
            warnings: 0,
            scene_warnings: 0,
        },
    };
    assert_eq!(
        report.summary_line("gold"),
        "PASS colina-sim (finished, watch gold, final 2, ticks 3, digest 0123456789abcdef0123456789abcdef)"
    );
    assert_eq!(report.warning_line(None), None);
    let mut with_error = report;
    with_error.summary.script_errors = 1;
    let hint = with_error
        .warning_line(Some("last"))
        .expect("hint line shape");
    assert!(
        hint.contains("last") && hint.contains("script_errors"),
        "{hint}"
    );
}

#[test]
fn script_errors_below_the_fuse_are_counted_and_reported() {
    let mut session = SimSession::start(
        EMPTY_SCENE,
        "globalThis.S = engine.state.declare({ n: 0 });\nfunction update(dt) { if (engine.tick() < 4) throw new Error('spark'); }",
        None,
        &config("n", 5),
    )
    .expect("session");
    let report = session.run().expect("report");
    assert_eq!(
        session
            .sim()
            .last_script_error()
            .map(|line| line.contains("spark")),
        Some(true)
    );
    assert_eq!(report.summary.outcome, SimOutcome::Truncated);
    assert_eq!(report.summary.script_errors, 3);
    assert!(!report.summary.fuse_tripped);
    let json: serde_json::Value =
        serde_json::from_str(&report.to_json_string()).expect("valid JSON");
    assert_eq!(json["summary"]["script_errors"], 3);
    assert_eq!(json["summary"]["fuse_tripped"], false);
    let hint = report
        .warning_line(Some("last error text"))
        .expect("warning line");
    assert!(hint.contains("last error text"), "{hint}");
}
