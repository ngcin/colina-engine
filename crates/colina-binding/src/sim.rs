//! Headless simulation runner: load a scene document and a compiled script,
//! step the fixed 60 Hz simulation, and report one row per watched-field
//! segment.
//!
//! This module performs no file IO and reads no clock: every input is text
//! already read by the caller, and every failure is a structured English
//! [`SimError`]. The `colina-sim` binary owns file IO, output and exit codes.
//!
//! Headless policy: nothing is rendered, no audio is emitted, and no save or
//! prefs data is persisted. Host-only queues (UI commands, save and prefs
//! requests, script events, swarm events, audio commands and effect bursts)
//! are drained and discarded every tick; script warnings are counted and
//! script log lines are discarded.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use colina_engine::{
    state_hash, EngineWorld, OrderSerial, PrefabLibrary, SceneFile, ScriptState, StateKind,
    StateValue, SwarmTally, SwarmTeamLive, DEFAULT_SEED,
};

use crate::app::{AppSim, STEP};
use crate::quickjs::DEFAULT_STEP_BUDGET;

/// Version of the JSON report schema written by [`SimReport::to_json_value`].
pub const SIM_SCHEMA_VERSION: u32 = 1;
/// Default tick cap: one game hour at the 60 Hz fixed step.
pub const DEFAULT_MAX_TICKS: u32 = 216_000;

/// A structured failure with an English message and the process exit code the
/// command-line front end uses for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimError {
    /// Command-line option syntax or value error (exit code 2).
    Usage(String),
    /// Input document, script, bot or watch-field error (exit code 2).
    Input(String),
    /// Internal failure while finishing or writing the report (exit code 1).
    Internal(String),
}

impl SimError {
    pub fn message(&self) -> &str {
        match self {
            Self::Usage(message) | Self::Input(message) | Self::Internal(message) => message,
        }
    }

    /// Process exit code: 2 for usage and input errors, 1 for internal errors.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) | Self::Input(_) => 2,
            Self::Internal(_) => 1,
        }
    }
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SimError {}

/// Report output format selected on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimFormat {
    Json,
    Csv,
}

impl SimFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Csv => "csv",
        }
    }
}

/// Run configuration shared by the library call and the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimConfig {
    pub seed: u64,
    pub max_ticks: u32,
    pub watch: String,
    /// Raw `--stop-on` tokens, resolved against the watched field's declared
    /// kind when the session starts.
    pub stop_on: Vec<String>,
}

impl SimConfig {
    pub fn new(watch: impl Into<String>) -> Self {
        Self {
            seed: DEFAULT_SEED,
            max_ticks: DEFAULT_MAX_TICKS,
            watch: watch.into(),
            stop_on: Vec::new(),
        }
    }
}

/// Parsed command line. All paths are kept as text; the binary reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimArgs {
    pub scene: String,
    pub script: String,
    pub bot: Option<String>,
    pub format: SimFormat,
    pub out: Option<String>,
    pub config: SimConfig,
}

fn take_value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str, SimError> {
    match args.get(index + 1) {
        Some(value) if !value.starts_with("--") => Ok(value.as_str()),
        _ => Err(SimError::Usage(format!("option '{flag}' requires a value"))),
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), SimError> {
    if slot.is_some() {
        return Err(SimError::Usage(format!("duplicate option '{flag}'")));
    }
    *slot = Some(value);
    Ok(())
}

/// Parse the command line (arguments only, without the program name). Pure:
/// no file access, no clock, no environment.
pub fn parse_args(args: &[String]) -> Result<SimArgs, SimError> {
    let mut scene = None;
    let mut script = None;
    let mut bot = None;
    let mut seed = None;
    let mut max_ticks = None;
    let mut watch = None;
    let mut stop_on = None;
    let mut format = None;
    let mut out = None;

    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--scene" => {
                let value = take_value(args, index, flag)?;
                set_once(&mut scene, value.to_owned(), flag)?;
                index += 2;
            }
            "--script" => {
                let value = take_value(args, index, flag)?;
                set_once(&mut script, value.to_owned(), flag)?;
                index += 2;
            }
            "--bot" => {
                let value = take_value(args, index, flag)?;
                set_once(&mut bot, value.to_owned(), flag)?;
                index += 2;
            }
            "--seed" => {
                let value = take_value(args, index, flag)?;
                let parsed = value.parse::<u64>().map_err(|_| {
                    SimError::Usage(format!(
                        "option '--seed' expects an unsigned integer, got '{value}'"
                    ))
                })?;
                set_once(&mut seed, parsed, flag)?;
                index += 2;
            }
            "--max-ticks" => {
                let value = take_value(args, index, flag)?;
                let parsed = value.parse::<u32>().map_err(|_| {
                    SimError::Usage(format!(
                        "option '--max-ticks' expects an unsigned integer, got '{value}'"
                    ))
                })?;
                if parsed == 0 {
                    return Err(SimError::Usage(
                        "option '--max-ticks' must be at least 1".to_owned(),
                    ));
                }
                set_once(&mut max_ticks, parsed, flag)?;
                index += 2;
            }
            "--watch" => {
                let value = take_value(args, index, flag)?;
                set_once(&mut watch, value.to_owned(), flag)?;
                index += 2;
            }
            "--stop-on" => {
                let value = take_value(args, index, flag)?;
                let values: Vec<String> = value.split(',').map(str::to_owned).collect();
                set_once(&mut stop_on, values, flag)?;
                index += 2;
            }
            "--format" => {
                let value = take_value(args, index, flag)?;
                let parsed = match value {
                    "json" => SimFormat::Json,
                    "csv" => SimFormat::Csv,
                    _ => {
                        return Err(SimError::Usage(format!(
                            "option '--format' must be json or csv, got '{value}'"
                        )))
                    }
                };
                set_once(&mut format, parsed, flag)?;
                index += 2;
            }
            "--out" => {
                let value = take_value(args, index, flag)?;
                set_once(&mut out, value.to_owned(), flag)?;
                index += 2;
            }
            _ if flag.starts_with('-') => {
                return Err(SimError::Usage(format!("unknown option '{flag}'")));
            }
            _ => {
                return Err(SimError::Usage(format!("unexpected argument '{flag}'")));
            }
        }
    }

    let scene = scene.ok_or_else(|| SimError::Usage("missing required option '--scene'".into()))?;
    let script =
        script.ok_or_else(|| SimError::Usage("missing required option '--script'".into()))?;
    let watch = watch.ok_or_else(|| SimError::Usage("missing required option '--watch'".into()))?;
    Ok(SimArgs {
        scene,
        script,
        bot,
        format: format.unwrap_or(SimFormat::Json),
        out,
        config: SimConfig {
            seed: seed.unwrap_or(DEFAULT_SEED),
            max_ticks: max_ticks.unwrap_or(DEFAULT_MAX_TICKS),
            watch,
            stop_on: stop_on.unwrap_or_default(),
        },
    })
}

/// Resolve raw `--stop-on` tokens against the kind the watched state field
/// was declared with. Pure and fallible before the first tick runs.
pub fn parse_stop_on(
    kind: StateKind,
    field: &str,
    raw: &[String],
) -> Result<Vec<StateValue>, SimError> {
    let mut values = Vec::with_capacity(raw.len());
    for token in raw {
        let value = match kind {
            StateKind::Number => {
                let number = token
                    .parse::<f64>()
                    .ok()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        SimError::Usage(format!(
                            "invalid --stop-on value '{token}' for number field '{field}'"
                        ))
                    })?;
                StateValue::Number(number)
            }
            StateKind::Bool => match token.as_str() {
                "true" => StateValue::Bool(true),
                "false" => StateValue::Bool(false),
                _ => {
                    return Err(SimError::Usage(format!(
                        "invalid --stop-on value '{token}' for boolean field '{field}'"
                    )))
                }
            },
            StateKind::String => StateValue::String(token.clone()),
        };
        values.push(value);
    }
    Ok(values)
}

/// Whether the run ended on a stop value or was cut short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimOutcome {
    Finished,
    Truncated,
}

impl SimOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Finished => "finished",
            Self::Truncated => "truncated",
        }
    }
}

/// Exact per-segment statistics of one numeric value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldStat {
    pub start: f64,
    pub min: f64,
    pub max: f64,
    pub end: f64,
}

impl FieldStat {
    fn constant(value: f64) -> Self {
        Self {
            start: value,
            min: value,
            max: value,
            end: value,
        }
    }

    fn record(&mut self, value: f64) {
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.end = value;
    }
}

/// Exact per-segment statistics of one integer count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CountStat {
    pub start: u32,
    pub min: u32,
    pub max: u32,
    pub end: u32,
}

impl CountStat {
    fn constant(value: u32) -> Self {
        Self {
            start: value,
            min: value,
            max: value,
            end: value,
        }
    }

    fn record(&mut self, value: u32) {
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.end = value;
    }
}

/// Swarm live-member readings for one segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimSwarmStats {
    pub live: CountStat,
    pub live0: CountStat,
    pub live1: CountStat,
}

/// Segment delta of the totals over every entity carrying a `SwarmTally`
/// (the tracked profiles), per team: `kills` and `damage` sit in the attacker
/// team's slot, `deaths` and `leaks` in the victim team's slot.
#[derive(Clone, Debug, PartialEq)]
pub struct TeamDelta {
    pub kills: [u64; 2],
    pub deaths: [u64; 2],
    pub leaks: [u64; 2],
    pub damage: [f64; 2],
}

/// One segment of the watched field.
#[derive(Clone, Debug, PartialEq)]
pub struct SimRow {
    pub index: u32,
    pub value: StateValue,
    pub start_tick: u32,
    pub ticks: u32,
    pub fields: BTreeMap<String, FieldStat>,
    pub swarm: SimSwarmStats,
    pub team: TeamDelta,
}

/// Run totals and final state.
#[derive(Clone, Debug, PartialEq)]
pub struct SimSummary {
    pub outcome: SimOutcome,
    pub final_value: StateValue,
    pub ticks: u32,
    pub state_digest: String,
    pub script_errors: u32,
    pub fuse_tripped: bool,
    pub warnings: u64,
    pub scene_warnings: u64,
}

/// The complete report: rows plus summary.
#[derive(Clone, Debug, PartialEq)]
pub struct SimReport {
    pub rows: Vec<SimRow>,
    pub summary: SimSummary,
}

fn number_json(value: f64) -> serde_json::Value {
    if value.is_finite() {
        serde_json::Number::from_f64(value)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null)
    } else {
        serde_json::Value::Null
    }
}

fn state_value_json(value: &StateValue) -> serde_json::Value {
    match value {
        StateValue::Number(number) => number_json(*number),
        StateValue::Bool(flag) => serde_json::Value::Bool(*flag),
        StateValue::String(text) => serde_json::Value::String(text.clone()),
    }
}

fn field_stat_json(stat: &FieldStat) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("start".to_owned(), number_json(stat.start));
    map.insert("min".to_owned(), number_json(stat.min));
    map.insert("max".to_owned(), number_json(stat.max));
    map.insert("end".to_owned(), number_json(stat.end));
    serde_json::Value::Object(map)
}

fn count_stat_json(stat: &CountStat) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("start".to_owned(), serde_json::Value::from(stat.start));
    map.insert("min".to_owned(), serde_json::Value::from(stat.min));
    map.insert("max".to_owned(), serde_json::Value::from(stat.max));
    map.insert("end".to_owned(), serde_json::Value::from(stat.end));
    serde_json::Value::Object(map)
}

fn team_json(team: &TeamDelta) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert(
        "kills".to_owned(),
        serde_json::json!([team.kills[0], team.kills[1]]),
    );
    map.insert(
        "deaths".to_owned(),
        serde_json::json!([team.deaths[0], team.deaths[1]]),
    );
    map.insert(
        "leaks".to_owned(),
        serde_json::json!([team.leaks[0], team.leaks[1]]),
    );
    map.insert(
        "damage".to_owned(),
        serde_json::Value::Array(vec![
            number_json(team.damage[0]),
            number_json(team.damage[1]),
        ]),
    );
    serde_json::Value::Object(map)
}

fn row_json(row: &SimRow) -> serde_json::Value {
    let mut fields = serde_json::Map::new();
    for (name, stat) in &row.fields {
        fields.insert(name.clone(), field_stat_json(stat));
    }
    let mut swarm = serde_json::Map::new();
    swarm.insert("live".to_owned(), count_stat_json(&row.swarm.live));
    swarm.insert("live0".to_owned(), count_stat_json(&row.swarm.live0));
    swarm.insert("live1".to_owned(), count_stat_json(&row.swarm.live1));
    let mut map = serde_json::Map::new();
    map.insert("index".to_owned(), serde_json::Value::from(row.index));
    map.insert("value".to_owned(), state_value_json(&row.value));
    map.insert(
        "start_tick".to_owned(),
        serde_json::Value::from(row.start_tick),
    );
    map.insert("ticks".to_owned(), serde_json::Value::from(row.ticks));
    map.insert("fields".to_owned(), serde_json::Value::Object(fields));
    map.insert("swarm".to_owned(), serde_json::Value::Object(swarm));
    map.insert("team".to_owned(), team_json(&row.team));
    serde_json::Value::Object(map)
}

fn csv_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        if ch == '"' {
            out.push('"');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

fn csv_number(value: f64) -> String {
    number_json(value).to_string()
}

fn csv_state_value(value: &StateValue) -> String {
    match value {
        StateValue::Number(number) => csv_number(*number),
        StateValue::Bool(flag) => flag.to_string(),
        StateValue::String(text) => csv_quote(text),
    }
}

fn summary_value_text(value: &StateValue) -> String {
    match value {
        StateValue::Number(number) => format!("{number}"),
        StateValue::Bool(flag) => flag.to_string(),
        StateValue::String(text) => serde_json::Value::String(text.clone()).to_string(),
    }
}

impl SimReport {
    /// Build the schema-v1 JSON value. Keys live in name order because the
    /// map is ordered; repeated runs produce the same value.
    pub fn to_json_value(&self) -> serde_json::Value {
        let mut summary = serde_json::Map::new();
        summary.insert(
            "outcome".to_owned(),
            serde_json::Value::String(self.summary.outcome.as_str().to_owned()),
        );
        summary.insert(
            "final".to_owned(),
            state_value_json(&self.summary.final_value),
        );
        summary.insert(
            "ticks".to_owned(),
            serde_json::Value::from(self.summary.ticks),
        );
        summary.insert(
            "state_digest".to_owned(),
            serde_json::Value::String(self.summary.state_digest.clone()),
        );
        summary.insert(
            "script_errors".to_owned(),
            serde_json::Value::from(self.summary.script_errors),
        );
        summary.insert(
            "fuse_tripped".to_owned(),
            serde_json::Value::Bool(self.summary.fuse_tripped),
        );
        summary.insert(
            "warnings".to_owned(),
            serde_json::Value::from(self.summary.warnings),
        );
        summary.insert(
            "scene_warnings".to_owned(),
            serde_json::Value::from(self.summary.scene_warnings),
        );
        let mut root = serde_json::Map::new();
        root.insert(
            "schema".to_owned(),
            serde_json::Value::from(SIM_SCHEMA_VERSION),
        );
        root.insert(
            "rows".to_owned(),
            serde_json::Value::Array(self.rows.iter().map(row_json).collect()),
        );
        root.insert("summary".to_owned(), serde_json::Value::Object(summary));
        serde_json::Value::Object(root)
    }

    /// Compact JSON with a trailing LF.
    pub fn to_json_string(&self) -> String {
        let mut text = self.to_json_value().to_string();
        text.push('\n');
        text
    }

    /// Flat CSV projection of the rows (header plus one line per row). The
    /// summary stays out of CSV.
    pub fn to_csv_string(&self) -> String {
        let mut field_names: BTreeSet<&str> = BTreeSet::new();
        for row in &self.rows {
            for name in row.fields.keys() {
                field_names.insert(name.as_str());
            }
        }
        let mut header = vec![
            "index".to_owned(),
            "value".to_owned(),
            "start_tick".to_owned(),
            "ticks".to_owned(),
        ];
        for name in &field_names {
            for part in ["start", "min", "max", "end"] {
                header.push(format!("fields.{name}.{part}"));
            }
        }
        for slot in ["live", "live0", "live1"] {
            for part in ["start", "min", "max", "end"] {
                header.push(format!("swarm.{slot}.{part}"));
            }
        }
        for tally in ["kills", "deaths", "leaks", "damage"] {
            for team in [0, 1] {
                header.push(format!("team.{tally}.{team}"));
            }
        }
        let mut out = header.join(",");
        out.push('\n');
        for row in &self.rows {
            let mut cells = vec![
                row.index.to_string(),
                csv_state_value(&row.value),
                row.start_tick.to_string(),
                row.ticks.to_string(),
            ];
            for name in &field_names {
                if let Some(stat) = row.fields.get(*name) {
                    cells.push(csv_number(stat.start));
                    cells.push(csv_number(stat.min));
                    cells.push(csv_number(stat.max));
                    cells.push(csv_number(stat.end));
                } else {
                    for _ in 0..4 {
                        cells.push(String::new());
                    }
                }
            }
            for stat in [&row.swarm.live, &row.swarm.live0, &row.swarm.live1] {
                cells.push(stat.start.to_string());
                cells.push(stat.min.to_string());
                cells.push(stat.max.to_string());
                cells.push(stat.end.to_string());
            }
            for tally in [&row.team.kills, &row.team.deaths, &row.team.leaks] {
                cells.push(tally[0].to_string());
                cells.push(tally[1].to_string());
            }
            cells.push(csv_number(row.team.damage[0]));
            cells.push(csv_number(row.team.damage[1]));
            out.push_str(&cells.join(","));
            out.push('\n');
        }
        out
    }

    /// The fixed stderr verdict line.
    pub fn summary_line(&self, watch: &str) -> String {
        format!(
            "PASS colina-sim ({}, watch {}, final {}, ticks {}, digest {})",
            self.summary.outcome.as_str(),
            watch,
            summary_value_text(&self.summary.final_value),
            self.summary.ticks,
            self.summary.state_digest
        )
    }

    /// The English hint line printed before the verdict when the report
    /// carries script errors or warnings; `None` when both are zero.
    pub fn warning_line(&self, last_error: Option<&str>) -> Option<String> {
        if self.summary.script_errors == 0 && self.summary.warnings == 0 {
            return None;
        }
        Some(format!(
            "colina-sim: script_errors {}, warnings {}, last_error: {}",
            self.summary.script_errors,
            self.summary.warnings,
            last_error.unwrap_or("none")
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TeamTotals {
    kills: [u64; 2],
    deaths: [u64; 2],
    leaks: [u64; 2],
    damage: [f64; 2],
}

#[derive(Clone, Debug)]
struct Snapshot {
    numbers: BTreeMap<String, f64>,
    watch: StateValue,
    live0: u32,
    live1: u32,
    team: TeamTotals,
}

fn read_snapshot(sim: &AppSim, watch: &str) -> Result<Snapshot, String> {
    let engine = sim.engine.borrow();
    let world = engine.world();
    let state = world
        .get_resource::<ScriptState>()
        .ok_or_else(|| "the world has no script state".to_owned())?;
    let watch_value = state
        .get(watch)
        .ok_or_else(|| format!("watch field '{watch}' is not declared in the script state"))?
        .value
        .clone();
    let mut numbers = BTreeMap::new();
    for (name, field) in state.fields() {
        if let StateValue::Number(number) = &field.value {
            numbers.insert(name.to_owned(), *number);
        }
    }
    let live = world
        .get_resource::<SwarmTeamLive>()
        .copied()
        .unwrap_or_default();
    let mut tallies: Vec<(u64, SwarmTally)> = Vec::new();
    if let Some(query) = world.try_query::<(&OrderSerial, &SwarmTally)>() {
        for (serial, tally) in query.iter_manual(world) {
            tallies.push((serial.0, *tally));
        }
    }
    tallies.sort_by_key(|(serial, _)| *serial);
    let mut team = TeamTotals::default();
    for (_, tally) in tallies {
        for slot in 0..2 {
            team.kills[slot] = team.kills[slot].saturating_add(tally.kills[slot]);
            team.deaths[slot] = team.deaths[slot].saturating_add(tally.deaths[slot]);
            team.leaks[slot] = team.leaks[slot].saturating_add(tally.leaks[slot]);
            team.damage[slot] += tally.damage[slot];
        }
    }
    Ok(Snapshot {
        numbers,
        watch: watch_value,
        live0: live.team0,
        live1: live.team1,
        team,
    })
}

#[derive(Clone, Debug)]
struct OpenRow {
    value: StateValue,
    start_tick: u32,
    fields: BTreeMap<String, FieldStat>,
    live: CountStat,
    live0: CountStat,
    live1: CountStat,
    team_start: TeamTotals,
    team_end: TeamTotals,
}

impl OpenRow {
    fn new(snapshot: &Snapshot, start_tick: u32) -> Self {
        let fields = snapshot
            .numbers
            .iter()
            .map(|(name, value)| (name.clone(), FieldStat::constant(*value)))
            .collect();
        let live = snapshot.live0.saturating_add(snapshot.live1);
        Self {
            value: snapshot.watch.clone(),
            start_tick,
            fields,
            live: CountStat::constant(live),
            live0: CountStat::constant(snapshot.live0),
            live1: CountStat::constant(snapshot.live1),
            team_start: snapshot.team,
            team_end: snapshot.team,
        }
    }

    fn record(&mut self, snapshot: &Snapshot) {
        for (name, value) in &snapshot.numbers {
            match self.fields.get_mut(name) {
                Some(stat) => stat.record(*value),
                None => {
                    self.fields
                        .insert(name.clone(), FieldStat::constant(*value));
                }
            }
        }
        self.live
            .record(snapshot.live0.saturating_add(snapshot.live1));
        self.live0.record(snapshot.live0);
        self.live1.record(snapshot.live1);
        self.team_end = snapshot.team;
    }

    fn finish(self, index: u32, end_tick: u32) -> SimRow {
        let ticks = end_tick.saturating_sub(self.start_tick);
        let team = TeamDelta {
            kills: [
                self.team_end.kills[0].saturating_sub(self.team_start.kills[0]),
                self.team_end.kills[1].saturating_sub(self.team_start.kills[1]),
            ],
            deaths: [
                self.team_end.deaths[0].saturating_sub(self.team_start.deaths[0]),
                self.team_end.deaths[1].saturating_sub(self.team_start.deaths[1]),
            ],
            leaks: [
                self.team_end.leaks[0].saturating_sub(self.team_start.leaks[0]),
                self.team_end.leaks[1].saturating_sub(self.team_start.leaks[1]),
            ],
            damage: [
                self.team_end.damage[0] - self.team_start.damage[0],
                self.team_end.damage[1] - self.team_start.damage[1],
            ],
        };
        SimRow {
            index,
            value: self.value,
            start_tick: self.start_tick,
            ticks,
            fields: self.fields,
            swarm: SimSwarmStats {
                live: self.live,
                live0: self.live0,
                live1: self.live1,
            },
            team,
        }
    }
}

/// A live headless simulation session. [`SimSession::start`] loads the scene
/// and script, resolves `--watch` and `--stop-on`, and opens segment 0 at tick
/// 0; [`SimSession::step`] advances one tick; [`SimSession::run`] finishes and
/// returns the report.
pub struct SimSession {
    sim: AppSim,
    config: SimConfig,
    stop_values: Vec<StateValue>,
    scene_warnings: u64,
    warnings: u64,
    ticks: u32,
    stopped: bool,
    outcome: Option<SimOutcome>,
    script_errors: u32,
    fuse_tripped: bool,
    final_value: StateValue,
    rows: Vec<SimRow>,
    open: Option<OpenRow>,
}

impl SimSession {
    /// Build the world, mount the script (and optional bot), resolve the
    /// watched field and its stop values, and open the first segment.
    pub fn start(
        scene_json: &str,
        script_src: &str,
        bot_src: Option<&str>,
        config: &SimConfig,
    ) -> Result<Self, SimError> {
        if config.max_ticks == 0 {
            return Err(SimError::Usage(
                "option '--max-ticks' must be at least 1".to_owned(),
            ));
        }
        let file = SceneFile::from_json_str(scene_json)
            .map_err(|err| SimError::Input(format!("scene parse failed: {err}")))?;
        let (world, report) =
            EngineWorld::from_scene_document(file, config.seed, u32::MAX, &PrefabLibrary::new())
                .map_err(|err| SimError::Input(format!("scene assembly failed: {err}")))?;
        let scene_warnings = report.warnings.len() as u64;
        let mut sim = AppSim::resume(world, script_src);
        if !sim.script_available() {
            let detail = sim
                .last_script_error()
                .unwrap_or("the script VM is unavailable");
            return Err(SimError::Input(format!(
                "script runtime unavailable: {detail}"
            )));
        }
        if sim.script_error_count() > 0 {
            let detail = sim
                .last_script_error()
                .unwrap_or("script evaluation failed without a message");
            return Err(SimError::Input(format!(
                "script evaluation failed: {detail}"
            )));
        }
        if let Some(bot_src) = bot_src {
            sim.eval_script(bot_src)
                .map_err(|message| SimError::Input(format!("bot evaluation failed: {message}")))?;
        }
        let watch_kind = {
            let engine = sim.engine.borrow();
            let field = engine
                .script_state()
                .and_then(|state| state.get(&config.watch))
                .ok_or_else(|| {
                    SimError::Input(format!(
                        "watch field '{}' is not declared in the script state",
                        config.watch
                    ))
                })?;
            field.kind
        };
        let stop_values = parse_stop_on(watch_kind, &config.watch, &config.stop_on)?;
        sim.set_script_step_budget(DEFAULT_STEP_BUDGET);
        let snapshot = read_snapshot(&sim, &config.watch).map_err(SimError::Input)?;
        let final_value = snapshot.watch.clone();
        let open = OpenRow::new(&snapshot, 0);
        Ok(Self {
            sim,
            config: config.clone(),
            stop_values,
            scene_warnings,
            warnings: 0,
            ticks: 0,
            stopped: false,
            outcome: None,
            script_errors: 0,
            fuse_tripped: false,
            final_value,
            rows: Vec::new(),
            open: Some(open),
        })
    }

    /// Advance one tick. Returns `true` once the session has stopped; calling
    /// it again after a stop does not tick the simulation.
    pub fn step(&mut self) -> Result<bool, SimError> {
        if self.stopped {
            return Ok(true);
        }
        self.sim.tick(STEP);
        self.ticks = self.ticks.saturating_add(1);
        let tick = self.ticks;
        let snapshot = read_snapshot(&self.sim, &self.config.watch).map_err(|reason| {
            SimError::Internal(format!("reading state after tick {tick}: {reason}"))
        })?;
        self.final_value = snapshot.watch.clone();
        let changed = self
            .open
            .as_ref()
            .is_some_and(|open| snapshot.watch != open.value);
        if changed {
            if let Some(old) = self.open.take() {
                let index = self.rows.len() as u32;
                self.rows.push(old.finish(index, tick));
            }
            self.open = Some(OpenRow::new(&snapshot, tick));
        } else if let Some(open) = self.open.as_mut() {
            open.record(&snapshot);
        }
        let fused = self.sim.fuse_tripped();
        let stop_hit = self.stop_values.contains(&snapshot.watch);
        let reached_max = tick >= self.config.max_ticks;
        let stop = stop_hit || fused || reached_max;
        let outcome = if fused {
            SimOutcome::Truncated
        } else if stop_hit {
            SimOutcome::Finished
        } else {
            SimOutcome::Truncated
        };
        self.drain_host_queues();
        if stop {
            if let Some(old) = self.open.take() {
                let index = self.rows.len() as u32;
                self.rows.push(old.finish(index, tick));
            }
            self.stopped = true;
            self.outcome = Some(outcome);
            self.script_errors = self.sim.script_error_count();
            self.fuse_tripped = self.sim.fuse_tripped();
        }
        Ok(stop)
    }

    /// Drain and discard the host-only queues: no rendering, audio, save or
    /// prefs output leaves the runner, and nothing is persisted.
    fn drain_host_queues(&mut self) {
        let _ = self.sim.drain_ui_commands();
        let _ = self.sim.take_save_requests();
        let _ = self.sim.take_prefs_requests();
        {
            let mut engine = self.sim.engine.borrow_mut();
            let _ = engine.drain_script_events();
            let _ = engine.take_swarm_events();
            let _ = engine.take_audio_commands();
            let _ = engine.take_fx_bursts();
        }
        self.warnings = self
            .warnings
            .saturating_add(self.sim.drain_script_warnings().len() as u64);
        let _ = self.sim.drain_script_log();
    }

    /// Run until the stop value, the tick cap, or the fuse stops the session,
    /// then build the report.
    pub fn run(&mut self) -> Result<SimReport, SimError> {
        while !self.step()? {}
        self.report()
    }

    /// Build the report for a stopped session. Fails with [`SimError::Internal`]
    /// when the simulation has not stopped or the state digest fails.
    pub fn report(&self) -> Result<SimReport, SimError> {
        let Some(outcome) = self.outcome else {
            return Err(SimError::Internal(
                "the simulation has not stopped; run it before reading a report".to_owned(),
            ));
        };
        let digest = {
            let engine = self.sim.engine.borrow();
            state_hash(engine.world())
                .map_err(|err| SimError::Internal(format!("state hash failed: {err}")))?
                .to_hex()
        };
        Ok(SimReport {
            rows: self.rows.clone(),
            summary: SimSummary {
                outcome,
                final_value: self.final_value.clone(),
                ticks: self.ticks,
                state_digest: digest,
                script_errors: self.script_errors,
                fuse_tripped: self.fuse_tripped,
                warnings: self.warnings,
                scene_warnings: self.scene_warnings,
            },
        })
    }

    pub fn sim(&self) -> &AppSim {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut AppSim {
        &mut self.sim
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
}

/// Start and run a session in one call.
pub fn run_sim(
    scene_json: &str,
    script_src: &str,
    bot_src: Option<&str>,
    config: &SimConfig,
) -> Result<SimReport, SimError> {
    let mut session = SimSession::start(scene_json, script_src, bot_src, config)?;
    session.run()
}
