//! Host-side clip state: the asset index a host rebuilt, the clips it loaded
//! and the reports both calls answer. It has no target dependency, so native
//! tests pin it.
//!
//! Both are host-owned like the texture slots. A world body never carries
//! them; after a world swap the host installs the clip table again. The index
//! is kept because a clip's frames are named regions of its sheet: they are
//! resolved when the clip loads, against the index as it stood then.

use colina_asset::{loop_as_str, AssetIndex, ClipEntry, ClipLibrary};
use colina_engine::ClipTable;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Clips one `load` call may hand over.
const MAX_CLIP_ENTRIES: usize = 4096;
/// Largest `load` payload, in bytes. A project of thousands of clips is far
/// below it; the bound keeps a runaway payload from being parsed.
const MAX_CLIPS_INPUT_BYTES: usize = 32 * 1024 * 1024;
/// What a report answers when serialization itself fails.
const REPORT_FALLBACK: &str = r#"{"clips":[],"errors":["clip report failed to serialize"]}"#;
const INDEX_FALLBACK: &str = r#"{"assets":[],"errors":["asset index report failed to serialize"]}"#;

fn asset_index_text(report: &AssetIndexReport<'_>) -> String {
    serde_json::to_string(report).unwrap_or_else(|_| INDEX_FALLBACK.to_owned())
}

/// One clip of a [`ClipsReport`]: what the table holds for it, or why nothing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ClipReportRow {
    /// Project-relative path the clip is keyed by.
    pub path: String,
    pub guid: String,
    pub ok: bool,
    /// Frames of the clip the table holds; 0 for a refused clip.
    pub frames: u32,
    /// Frame rate of the clip the table holds; 0 for a refused clip.
    pub fps: u16,
    /// Loop mode of the clip the table holds; `None` for a refused clip.
    pub r#loop: Option<&'static str>,
    /// The clip's sprite sheet, for a clip the table holds.
    pub sheet: Option<String>,
    pub error: Option<String>,
}

impl ClipReportRow {
    fn refused(path: impl Into<String>, error: String) -> Self {
        Self {
            path: path.into(),
            guid: String::new(),
            ok: false,
            frames: 0,
            fps: 0,
            r#loop: None,
            sheet: None,
            error: Some(error),
        }
    }
}

/// What `load` and `report` answer: one row per clip in path order, and the
/// problems that belong to the call and not to one clip.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ClipsReport {
    pub clips: Vec<ClipReportRow>,
    pub errors: Vec<String>,
}

fn report_text(report: &ClipsReport) -> String {
    serde_json::to_string(report).unwrap_or_else(|_| REPORT_FALLBACK.to_owned())
}

/// Every loaded clip as a report row, in path order.
fn clip_rows(clips: &ClipLibrary) -> Vec<ClipReportRow> {
    clips
        .status()
        .iter()
        .map(|status| ClipReportRow {
            path: status.path.clone(),
            guid: status.guid.to_string(),
            ok: status.ok,
            frames: status.frames,
            fps: status.fps,
            r#loop: status.r#loop.map(loop_as_str),
            sheet: clips
                .table()
                .get(status.guid)
                .map(|def| def.sheet.to_string()),
            error: status.error.clone(),
        })
        .collect()
}

/// One `load` row: `path`, `guid` and `text` as strings. A row of another
/// shape is a refused report row, never a failed call.
fn clip_entry(row: &Value, ordinal: usize) -> Result<ClipEntry, ClipReportRow> {
    let placeholder = format!("<row {ordinal}>");
    let Some(object) = row.as_object() else {
        return Err(ClipReportRow::refused(
            placeholder,
            format!("row {ordinal} is not an object, got {}", kind_of(Some(row))),
        ));
    };
    let field = |name: &str| -> Result<String, String> {
        let value = object.get(name);
        value
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("{name} must be a string, got {}", kind_of(value)))
    };
    let path = field("path")
        .map_err(|error| ClipReportRow::refused(placeholder, format!("row {ordinal}: {error}")))?;
    let guid = field("guid")
        .and_then(|text| {
            colina_engine::AssetGuid::parse(&text)
                .map_err(|error| format!("guid {text:?} is not a UUID: {error}"))
        })
        .map_err(|error| ClipReportRow::refused(path.clone(), error))?;
    let text = field("text").map_err(|error| ClipReportRow::refused(path.clone(), error))?;
    Ok(ClipEntry { path, guid, text })
}

/// The JSON kind of a value, for an error that names what arrived.
fn kind_of(value: Option<&Value>) -> &'static str {
    match value {
        None => "nothing",
        Some(Value::Null) => "null",
        Some(Value::Bool(_)) => "a boolean",
        Some(Value::Number(_)) => "a number",
        Some(Value::String(_)) => "a string",
        Some(Value::Array(_)) => "an array",
        Some(Value::Object(_)) => "an object",
    }
}

/// One `rebuild_index` input row: a project-relative path and the `.meta`
/// text found beside it.
#[derive(Deserialize)]
pub struct IndexEntryInput {
    pub path: String,
    pub meta: String,
}

#[derive(Serialize)]
struct AtlasGridReport {
    columns: u32,
    rows: u32,
    /// Names of the grid's cells, in cell order; empty for an unnamed grid.
    names: Vec<String>,
}

/// One indexed asset as the asset browser consumes it.
#[derive(Serialize)]
struct AssetIndexRow<'a> {
    path: &'a str,
    guid: String,
    kind: &'a str,
    filter: Option<&'static str>,
    atlas: Option<AtlasGridReport>,
    pack: Option<&'a str>,
}

#[derive(Serialize)]
struct AssetIndexReport<'a> {
    assets: Vec<AssetIndexRow<'a>>,
    errors: Vec<String>,
}

/// The asset index a host rebuilt and the clips it loaded.
#[derive(Clone, Debug, Default)]
pub struct ClipState {
    index: AssetIndex,
    clips: ClipLibrary,
}

impl ClipState {
    /// Rebuild the asset index from `[{path, meta}]` rows and keep it. Returns
    /// `{assets:[{path,guid,kind,filter,atlas:{columns,rows,names},pack}],errors:[…]}`;
    /// malformed input is an error list, the kept index stays as it was, and
    /// nothing throws.
    pub fn rebuild_index(&mut self, entries_json: &str) -> String {
        let entries: Vec<IndexEntryInput> = match serde_json::from_str(entries_json) {
            Ok(entries) => entries,
            Err(error) => {
                let report = AssetIndexReport {
                    assets: Vec::new(),
                    errors: vec![format!("asset index input is not valid JSON: {error}")],
                };
                return asset_index_text(&report);
            }
        };
        let rebuild =
            AssetIndex::rebuild(entries.into_iter().map(|entry| (entry.path, entry.meta)));
        let report = AssetIndexReport {
            assets: rebuild
                .index
                .iter()
                .map(|asset| {
                    let import = asset.import.as_ref();
                    AssetIndexRow {
                        path: &asset.path,
                        guid: asset.guid.to_string(),
                        kind: &asset.kind,
                        filter: import.map(|import| import.filter.as_str()),
                        atlas: import
                            .and_then(|import| import.atlas.as_ref())
                            .map(|atlas| AtlasGridReport {
                                columns: atlas.grid.columns,
                                rows: atlas.grid.rows,
                                names: atlas.names.clone(),
                            }),
                        pack: import.and_then(|import| import.pack.as_deref()),
                    }
                })
                .collect(),
            errors: rebuild.errors,
        };
        let text = asset_index_text(&report);
        self.index = rebuild.index;
        text
    }

    /// Load every clip of the project at once: a JSON array of
    /// `{path, guid, text}` — the project-relative path, the GUID of the
    /// clip's sidecar and the file text. Each clip is parsed and its frames
    /// resolved against `index`; the table is rebuilt from exactly this list,
    /// so a clip missing from it is no longer on disk and is dropped.
    ///
    /// Returns `{clips:[{path,guid,ok,frames,fps,loop,sheet,error}],errors}`.
    /// A clip that does not parse or resolve is a refused row (`ok:false`)
    /// and leaves the table: whatever played it stops on its current frame
    /// until the file is fixed. A payload that cannot be read at all — not a
    /// JSON array, over a cap — is one error line, and the loaded clips stay.
    pub fn load(&mut self, payload: &str) -> String {
        let kept = || ClipsReport {
            clips: clip_rows(&self.clips),
            errors: Vec::new(),
        };
        if payload.len() > MAX_CLIPS_INPUT_BYTES {
            let mut report = kept();
            report.errors.push(format!(
                "clips input is {} bytes (limit {MAX_CLIPS_INPUT_BYTES}); the loaded clips stay",
                payload.len()
            ));
            return report_text(&report);
        }
        let rows: Vec<Value> = match serde_json::from_str(payload) {
            Ok(rows) => rows,
            Err(error) => {
                let mut report = kept();
                report.errors.push(format!(
                    "clips input is not a JSON array: {error}; the loaded clips stay"
                ));
                return report_text(&report);
            }
        };
        if rows.len() > MAX_CLIP_ENTRIES {
            let mut report = kept();
            report.errors.push(format!(
                "clips input has {} rows (limit {MAX_CLIP_ENTRIES}); the loaded clips stay",
                rows.len()
            ));
            return report_text(&report);
        }
        let mut refused = Vec::new();
        let entries: Vec<ClipEntry> = rows
            .iter()
            .enumerate()
            .filter_map(|(ordinal, row)| match clip_entry(row, ordinal) {
                Ok(entry) => Some(entry),
                Err(row) => {
                    refused.push(row);
                    None
                }
            })
            .collect();
        self.clips.load(entries, &self.index);
        let mut clips = clip_rows(&self.clips);
        clips.extend(refused);
        clips.sort_by(|a, b| a.path.cmp(&b.path));
        report_text(&ClipsReport {
            clips,
            errors: Vec::new(),
        })
    }

    /// How every loaded clip stands, in the shape of a `load` answer.
    pub fn report(&self) -> String {
        report_text(&ClipsReport {
            clips: clip_rows(&self.clips),
            errors: Vec::new(),
        })
    }

    /// The table a world's animators read: a copy, to install into a world.
    pub fn table(&self) -> ClipTable {
        self.clips.table().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_asset::{write_meta, AssetMeta, AtlasGrid, AtlasSettings, TextureFilterSetting};
    use colina_engine::{AssetGuid, LoopMode};
    use serde_json::json;

    const SHEET: u128 = 1;

    /// The sidecar of a 2x1 sheet whose cells carry `names`.
    fn sheet_meta(names: &[&str]) -> String {
        let mut meta =
            AssetMeta::texture(AssetGuid::from_u128(SHEET), TextureFilterSetting::Nearest);
        meta.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 2,
                rows: 1,
            },
            names: names.iter().map(|name| (*name).to_owned()).collect(),
        });
        write_meta(&meta)
    }

    /// The `rebuild_index` payload for one sidecar beside `assets/hero.png`.
    fn index_payload(meta: &str) -> String {
        json!([{ "path": "assets/hero.png", "meta": meta }]).to_string()
    }

    /// A state whose sheet has its cells named `walk` and `idle`.
    fn named_sheet() -> ClipState {
        let mut state = ClipState::default();
        state.rebuild_index(&index_payload(&sheet_meta(&["walk", "idle"])));
        state
    }

    /// One report of a call, as JSON.
    fn json_of(report: &str) -> Value {
        serde_json::from_str(report).expect("the report is JSON")
    }

    /// One input row; `text` defaults to a sound two-frame clip.
    fn row(path: &str, guid: u128, text: Value) -> Value {
        json!({
            "path": path,
            "guid": AssetGuid::from_u128(guid).to_string(),
            "text": text,
        })
    }

    fn walk() -> Value {
        json!(format!(
            r#"{{"format":"colina","version":1,"sheet":"{}","fps":8,"frames":["walk","idle"]}}"#,
            AssetGuid::from_u128(1)
        ))
    }

    fn rows(report: &str) -> Vec<(String, bool)> {
        let report: Value = serde_json::from_str(report).expect("the report is JSON");
        assert_eq!(
            report["errors"],
            json!([]),
            "a readable call answers no call-level error: {report}"
        );
        report["clips"]
            .as_array()
            .expect("clips is an array")
            .iter()
            .map(|row| {
                (
                    row["path"].as_str().expect("a path").to_owned(),
                    row["ok"].as_bool().expect("a flag"),
                )
            })
            .collect()
    }

    #[test]
    fn the_index_of_the_last_rebuild_resolves_the_next_load() {
        let payload = json!([row("anims/walk.clip", 2, walk())]).to_string();
        // Without an index the sheet of every clip is unknown.
        let mut state = ClipState::default();
        assert_eq!(state.report(), r#"{"clips":[],"errors":[]}"#);
        let refused = json_of(&state.load(&payload));
        assert_eq!(refused["clips"][0]["ok"], json!(false));
        assert!(
            refused["clips"][0]["error"]
                .as_str()
                .unwrap()
                .contains("is not in the asset index"),
            "{refused}"
        );

        // A rebuild is kept and stands for the next load.
        let report = json_of(&state.rebuild_index(&index_payload(&sheet_meta(&["walk", "idle"]))));
        assert_eq!(report["errors"], json!([]));
        assert_eq!(
            report["assets"][0]["atlas"],
            json!({ "columns": 2, "rows": 1, "names": ["walk", "idle"] })
        );
        let loaded = json_of(&state.load(&payload));
        assert_eq!(loaded["clips"][0]["ok"], json!(true), "{loaded}");

        // A rebuild that cannot be read leaves the kept index as it was.
        let broken = json_of(&state.rebuild_index("not json"));
        assert_eq!(broken["assets"], json!([]));
        assert_eq!(broken["errors"].as_array().map(Vec::len), Some(1));
        let again = json_of(&state.load(&payload));
        assert_eq!(again["clips"][0]["ok"], json!(true), "{again}");

        // Taking the names away takes the clip with them.
        state.rebuild_index(&index_payload(&sheet_meta(&[])));
        let unnamed = json_of(&state.load(&payload));
        assert_eq!(unnamed["clips"][0]["ok"], json!(false));
        assert!(
            unnamed["clips"][0]["error"]
                .as_str()
                .unwrap()
                .contains("has no region named"),
            "{unnamed}"
        );
    }

    #[test]
    fn a_load_reports_every_clip_and_the_table_holds_the_sound_ones() {
        let mut state = named_sheet();
        let idle = json!(format!(
            r#"{{"format":"colina","version":1,"sheet":"{}","fps":60,"loop":"once","frames":[1]}}"#,
            AssetGuid::from_u128(1)
        ));
        let payload = json!([
            row("anims/hero-walk.clip", 2, walk()),
            row("anims/hero-idle.clip", 3, idle),
            // A clip whose sheet has no region named `jump`.
            row(
                "anims/hero-broken.clip",
                4,
                json!(r#"{"format":"colina","version":1,"sheet":"00000000-0000-0000-0000-000000000001","fps":8,"frames":["jump"]}"#),
            ),
        ])
        .to_string();
        let report: Value =
            serde_json::from_str(&state.load(&payload)).expect("the report is JSON");
        let clips = report["clips"].as_array().expect("clips is an array");
        let paths: Vec<&str> = clips.iter().map(|c| c["path"].as_str().unwrap()).collect();
        assert_eq!(
            paths,
            [
                "anims/hero-broken.clip",
                "anims/hero-idle.clip",
                "anims/hero-walk.clip"
            ],
            "rows run in path order"
        );
        let broken = &clips[0];
        assert_eq!(broken["ok"], json!(false));
        assert_eq!(broken["frames"], json!(0));
        assert_eq!(broken["loop"], json!(null));
        assert!(
            broken["error"].as_str().unwrap().contains("frame 0"),
            "{broken}"
        );
        let idle_row = &clips[1];
        assert_eq!(
            (
                idle_row["ok"].as_bool(),
                idle_row["frames"].as_u64(),
                idle_row["fps"].as_u64(),
                idle_row["loop"].as_str(),
            ),
            (Some(true), Some(1), Some(60), Some("once"))
        );
        assert_eq!(
            idle_row["sheet"],
            json!(AssetGuid::from_u128(1).to_string())
        );
        assert_eq!(state.table().len(), 2, "the broken clip left the table");
        assert_eq!(
            state.table().guid_of("anims/hero-walk.clip"),
            Some(AssetGuid::from_u128(2))
        );
        assert!(state.table().get(AssetGuid::from_u128(4)).is_none());
        assert_eq!(
            rows(&state.report()),
            [
                ("anims/hero-broken.clip".to_owned(), false),
                ("anims/hero-idle.clip".to_owned(), true),
                ("anims/hero-walk.clip".to_owned(), true)
            ],
            "the report keeps the refused clip, so a panel can count it"
        );
    }

    #[test]
    fn a_payload_that_cannot_be_read_keeps_the_loaded_clips() {
        let mut state = named_sheet();
        state.load(&json!([row("anims/walk.clip", 2, walk())]).to_string());
        let before = state.table();
        for payload in [
            "not json".to_owned(),
            json!({"path": "anims/walk.clip"}).to_string(),
            " ".repeat(MAX_CLIPS_INPUT_BYTES + 1),
            json!(vec![json!({}); MAX_CLIP_ENTRIES + 1]).to_string(),
        ] {
            let report: Value =
                serde_json::from_str(&state.load(&payload)).expect("the report is JSON");
            assert_eq!(
                report["clips"][0]["path"],
                json!("anims/walk.clip"),
                "the loaded clips stay in the report: {payload:.40}"
            );
            assert_eq!(report["errors"].as_array().map(Vec::len), Some(1));
            assert!(report["errors"][0]
                .as_str()
                .unwrap()
                .ends_with("the loaded clips stay"));
            assert_eq!(state.table(), before, "the loaded clips stay");
        }
    }

    #[test]
    fn a_row_of_the_wrong_shape_is_one_refused_row() {
        let mut state = named_sheet();
        let payload = json!([
            "a string",
            {"path": 7, "guid": "x", "text": "y"},
            {"path": "anims/a.clip", "guid": "nope", "text": walk()},
            {"path": "anims/b.clip", "guid": AssetGuid::from_u128(0).to_string(), "text": walk()},
            {"path": "anims/c.clip", "guid": AssetGuid::from_u128(3).to_string()},
            {"path": "anims/d.clip", "guid": AssetGuid::from_u128(4).to_string(), "text": walk()},
        ])
        .to_string();
        let report: Value =
            serde_json::from_str(&state.load(&payload)).expect("the report is JSON");
        assert_eq!(report["errors"], json!([]));
        let clips = report["clips"].as_array().expect("clips is an array");
        let outlined: Vec<(&str, bool)> = clips
            .iter()
            .map(|row| (row["path"].as_str().unwrap(), row["ok"].as_bool().unwrap()))
            .collect();
        assert_eq!(
            outlined,
            [
                ("<row 0>", false),
                ("<row 1>", false),
                ("anims/a.clip", false),
                ("anims/b.clip", false),
                ("anims/c.clip", false),
                ("anims/d.clip", true),
            ]
        );
        let reasons: Vec<&str> = clips
            .iter()
            .take(5)
            .map(|row| row["error"].as_str().unwrap())
            .collect();
        assert_eq!(reasons[0], "row 0 is not an object, got a string");
        assert!(
            reasons[1].contains("path must be a string, got a number"),
            "{}",
            reasons[1]
        );
        assert!(reasons[2].contains("is not a UUID"), "{}", reasons[2]);
        assert!(reasons[3].contains("nil UUID"), "{}", reasons[3]);
        assert!(
            reasons[4].contains("text must be a string, got nothing"),
            "{}",
            reasons[4]
        );
        assert_eq!(state.table().len(), 1, "the sound row still loads");
    }

    #[test]
    fn a_clip_missing_from_the_list_is_dropped_and_the_loop_mode_is_named() {
        let mut state = named_sheet();
        let sway = json!(format!(
            r#"{{"format":"colina","version":1,"sheet":"{}","fps":8,"loop":"ping_pong","frames":["walk","idle"]}}"#,
            AssetGuid::from_u128(1)
        ));
        state.load(
            &json!([
                row("anims/walk.clip", 2, walk()),
                row("anims/sway.clip", 3, sway.clone())
            ])
            .to_string(),
        );
        assert_eq!(state.table().len(), 2);
        state.load(&json!([row("anims/sway.clip", 3, sway)]).to_string());
        assert_eq!(state.table().len(), 1, "a deleted clip leaves the table");
        let report: Value = serde_json::from_str(&state.report()).expect("the report is JSON");
        assert_eq!(report["clips"][0]["loop"], json!("ping_pong"));
        let table = state.table();
        let sway_def = table.get(AssetGuid::from_u128(3)).expect("kept");
        assert_eq!(sway_def.r#loop, LoopMode::PingPong);
    }
}
