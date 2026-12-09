//! `.ani`: an animation set as a file, and the sets a host loaded.
//!
//! A set is external data. It names the segments of one role (`idle`,
//! `walk`) and the clip each plays; an entity binds one set and a script names
//! its segments. Parsing checks the file on its own and never looks at the
//! clip table: a segment whose clip is not loaded leaves the set loaded with
//! that one segment unplayable — a role missing a segment is a legal state
//! (a tree beside a hero), unlike a file that is itself malformed. Every
//! failure is an error value naming the field or the segment, never a panic
//! and never a partial accept.
//!
//! The crate is IO-free: a host reads the files and hands the texts to
//! [`SetLibrary`], which keeps the table a world reads and how each set
//! stands.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Map, Value};

use colina_engine::{AnimSetDef, AnimSetTable, AssetGuid};

use crate::meta::{check_name, MAX_REGION_NAME};

/// Root `format` field of a set file.
pub const SET_FORMAT: &str = "colina";
/// Set file schema version.
pub const SET_VERSION: u32 = 1;
/// Segments one set may hold.
pub const MAX_SET_SEGMENTS: usize = 256;
/// Longest project-relative path a set is keyed by, in bytes. Scripts name a
/// set by this key, so the bound is the script surface's.
pub const MAX_SET_PATH: usize = 240;
/// Largest set text a host may hand over, in bytes. A set of the segment cap
/// with 64-byte names is far below it; the bound keeps a hostile file from
/// turning into a large JSON tree.
pub const MAX_SET_TEXT_BYTES: usize = 256 * 1024;

/// One segment as the file names it: a name a script plays and the clip it
/// selects. The first segment is the entry the editor assigns; the engine
/// does not read the order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SetSegment {
    pub name: String,
    pub clip: AssetGuid,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

/// One parsed set: the file's fields, with segment names checked and unknown
/// fields kept. The segments stay in the order the file lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimSet {
    pub segments: Vec<SetSegment>,
    extra: Map<String, Value>,
}

/// Why a set could not be read. Every variant is user-facing text; file
/// content never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetError {
    Json(String),
    WrongFormat(String),
    UnsupportedVersion(u32),
    /// A field is missing, of the wrong type or out of range; the text names it.
    Field(String),
    /// A segment is malformed; the text names its field.
    Segment {
        segment: usize,
        message: String,
    },
}

impl std::fmt::Display for SetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed .ani JSON: {err}"),
            Self::WrongFormat(format) => {
                write!(f, ".ani format is {format:?}, expected {SET_FORMAT:?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                ".ani version {version} is not supported (expected {SET_VERSION})"
            ),
            Self::Field(message) => write!(f, ".ani field is invalid: {message}"),
            Self::Segment { segment, message } => write!(f, "segment {segment}: {message}"),
        }
    }
}

impl std::error::Error for SetError {}

/// The fixed field order of a written set; unknown fields follow, sorted.
#[derive(Serialize)]
struct SetFile<'a> {
    format: &'static str,
    version: u32,
    segments: &'a [SetSegment],
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

fn field(message: impl Into<String>) -> SetError {
    SetError::Field(message.into())
}

fn segment_error(segment: usize, message: impl Into<String>) -> SetError {
    SetError::Segment {
        segment,
        message: message.into(),
    }
}

/// Parse one set file. The format and version gates run on the raw JSON
/// first, so a foreign file is named as such whatever else is wrong with it.
/// A file that is itself bad is refused whole; what its segments point at is
/// not this parser's question.
pub fn parse_set(text: &str) -> Result<AnimSet, SetError> {
    let value: Value = serde_json::from_str(text).map_err(|err| SetError::Json(err.to_string()))?;
    match value.get("format").and_then(Value::as_str) {
        Some(SET_FORMAT) => {}
        Some(other) => return Err(SetError::WrongFormat(other.to_owned())),
        None => {
            return Err(SetError::Json("missing required field `format`".to_owned()));
        }
    }
    match value.get("version").and_then(Value::as_u64) {
        Some(version) if version == u64::from(SET_VERSION) => {}
        Some(version) => {
            return Err(SetError::UnsupportedVersion(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        None => {
            return Err(SetError::Json(
                "missing required field `version`".to_owned(),
            ));
        }
    }
    let Value::Object(root) = &value else {
        return Err(SetError::Json(
            "missing required field `segments`".to_owned(),
        ));
    };

    let segment_values = root
        .get("segments")
        .and_then(Value::as_array)
        .ok_or_else(|| field("segments must be an array"))?;
    if segment_values.is_empty() || segment_values.len() > MAX_SET_SEGMENTS {
        return Err(field(format!(
            "segments must hold 1..={MAX_SET_SEGMENTS} entries, got {}",
            segment_values.len()
        )));
    }

    let mut first_of: BTreeMap<&str, usize> = BTreeMap::new();
    let mut segments = Vec::with_capacity(segment_values.len());
    for (index, value) in segment_values.iter().enumerate() {
        let Value::Object(segment) = value else {
            return Err(segment_error(index, "must be an object"));
        };
        let name = segment
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| segment_error(index, "name must be a string"))?;
        if name.is_empty() {
            return Err(segment_error(
                index,
                format!("name must be 1..={MAX_REGION_NAME} bytes, got 0"),
            ));
        }
        check_name("segment name", name).map_err(|message| segment_error(index, message))?;
        if let Some(first) = first_of.insert(name, index) {
            return Err(segment_error(
                index,
                format!("segment name {name:?} is used by segments {first} and {index}"),
            ));
        }
        let clip_text = segment
            .get("clip")
            .and_then(Value::as_str)
            .ok_or_else(|| segment_error(index, "clip must be a UUID string"))?;
        let clip = AssetGuid::parse(clip_text)
            .map_err(|_| segment_error(index, format!("clip {clip_text:?} is not a UUID")))?;
        if clip == AssetGuid::nil() {
            return Err(segment_error(index, "clip is the nil UUID"));
        }

        const SEGMENT_KNOWN: [&str; 2] = ["name", "clip"];
        let extra: Map<String, Value> = segment
            .iter()
            .filter(|(key, _)| !SEGMENT_KNOWN.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        segments.push(SetSegment {
            name: name.to_owned(),
            clip,
            extra,
        });
    }

    const KNOWN: [&str; 3] = ["format", "version", "segments"];
    let extra: Map<String, Value> = root
        .iter()
        .filter(|(key, _)| !KNOWN.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Ok(AnimSet { segments, extra })
}

/// Serialize one set in its canonical form: the fixed field order, two-space
/// indentation, segments in the order the file listed them, unknown fields
/// after. The set is first-party data with string keys, so serialization
/// cannot fail; a silently empty file would be worse than a loud failure.
pub fn write_set(set: &AnimSet) -> String {
    let file = SetFile {
        format: SET_FORMAT,
        version: SET_VERSION,
        segments: &set.segments,
        extra: &set.extra,
    };
    serde_json::to_string_pretty(&file).expect("serializing a set struct cannot fail")
}

/// One set a host hands to the library: its project-relative path, the GUID
/// of its sidecar and the file text.
pub struct SetEntry {
    pub path: String,
    pub guid: AssetGuid,
    pub text: String,
}

/// How one set stands after a load: what the table holds, or why nothing does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetStatus {
    /// Project-relative path the set is keyed by.
    pub path: String,
    pub guid: AssetGuid,
    pub ok: bool,
    /// Why the set was refused.
    pub error: Option<String>,
}

impl SetStatus {
    fn refused(path: String, guid: AssetGuid, error: String) -> Self {
        Self {
            path,
            guid,
            ok: false,
            error: Some(error),
        }
    }
}

/// The sets a host loaded: the table a world reads, plus how each set stands.
/// Host-owned like the clip library; a world never keeps it.
#[derive(Clone, Debug, Default)]
pub struct SetLibrary {
    table: AnimSetTable,
    status: Vec<SetStatus>,
}

impl SetLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the library with exactly `entries`. Paths sort first, so the
    /// status order and the winner of a clash are deterministic: of two
    /// entries naming one path the first is loaded and the other is not
    /// answered for, and of two sets claiming one GUID the path-first is
    /// kept, as the asset index keeps it. A set that does not parse is
    /// refused whole: it leaves the table, so an animator bound to it has no
    /// set, and its reason is reported. A set absent from `entries` is
    /// dropped silently — it is no longer on disk.
    pub fn load(&mut self, entries: impl IntoIterator<Item = SetEntry>) -> &[SetStatus] {
        let mut entries: Vec<SetEntry> = entries.into_iter().collect();
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        self.table.clear();
        self.status.clear();
        for entry in entries {
            if self
                .status
                .last()
                .is_some_and(|known| known.path == entry.path)
            {
                continue;
            }
            let status = self.load_one(entry);
            self.status.push(status);
        }
        &self.status
    }

    fn load_one(&mut self, entry: SetEntry) -> SetStatus {
        let SetEntry { path, guid, text } = entry;
        let refused = |error: String| SetStatus::refused(path.clone(), guid, error);
        if path.is_empty() || path.len() > MAX_SET_PATH {
            return refused(format!(
                "path must be 1..={MAX_SET_PATH} bytes, got {}",
                path.len()
            ));
        }
        if guid == AssetGuid::nil() {
            return refused("the sidecar GUID is the nil UUID".to_owned());
        }
        if let Some(kept) = self.table.path_of(guid) {
            return refused(format!(
                "GUID {guid} is already keyed by {kept}; keeping {kept}"
            ));
        }
        if text.len() > MAX_SET_TEXT_BYTES {
            return refused(format!(
                "the file is {} bytes (limit {MAX_SET_TEXT_BYTES})",
                text.len()
            ));
        }
        match parse_set(&text) {
            Ok(set) => {
                let def = AnimSetDef {
                    segments: set
                        .segments
                        .iter()
                        .map(|segment| (segment.name.clone(), segment.clip))
                        .collect(),
                };
                let status = SetStatus {
                    path: path.clone(),
                    guid,
                    ok: true,
                    error: None,
                };
                self.table.insert(guid, path, def);
                status
            }
            Err(error) => refused(error.to_string()),
        }
    }

    /// The table a world's animators read.
    pub fn table(&self) -> &AnimSetTable {
        &self.table
    }

    /// How every set of the last load stands, in path order.
    pub fn status(&self) -> &[SetStatus] {
        &self.status
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn guid(value: u128) -> String {
        AssetGuid::from_u128(value).to_string()
    }

    fn entry(path: &str, guid_value: u128, text: &str) -> SetEntry {
        SetEntry {
            path: path.to_owned(),
            guid: AssetGuid::from_u128(guid_value),
            text: text.to_owned(),
        }
    }

    fn set_text(segments: Value) -> String {
        json!({
            "format": "colina",
            "version": 1,
            "segments": segments,
        })
        .to_string()
    }

    fn refusal(text: &str) -> String {
        parse_set(text)
            .expect_err("a bad set must be refused")
            .to_string()
    }

    #[test]
    fn a_set_round_trips_with_its_unknown_fields() {
        let walk = format!(
            "{{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"segments\": [\n    {{\n      \"name\": \"idle\",\n      \"clip\": \"{}\",\n      \"speed\": 2\n    }},\n    {{\n      \"name\": \"walk\",\n      \"clip\": \"{}\"\n    }}\n  ],\n  \"author\": \"someone\"\n}}",
            guid(0x7003),
            guid(0x7002)
        );
        let set = parse_set(&walk).expect("the sample set parses");
        let rows: Vec<(&str, AssetGuid)> = set
            .segments
            .iter()
            .map(|segment| (segment.name.as_str(), segment.clip))
            .collect();
        assert_eq!(
            rows,
            [
                ("idle", AssetGuid::from_u128(0x7003)),
                ("walk", AssetGuid::from_u128(0x7002))
            ],
            "segments keep the written order"
        );
        assert_eq!(
            set.segments[0].extra.get("speed"),
            Some(&json!(2)),
            "unknown fields inside a segment survive"
        );
        assert_eq!(write_set(&set), walk, "the written form is canonical");
        assert_eq!(
            parse_set(&write_set(&set)).expect("the written set parses"),
            set
        );

        // The fixed field order and two-space indent of a set written without
        // unknown fields: nothing is invented and nothing drops.
        let bare = parse_set(&set_text(json!([{"name": "idle", "clip": guid(0x7003)}])))
            .expect("a bare set parses");
        assert_eq!(
            write_set(&bare),
            format!(
                "{{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"segments\": [\n    {{\n      \"name\": \"idle\",\n      \"clip\": \"{}\"\n    }}\n  ]\n}}",
                guid(0x7003)
            )
        );
    }

    #[test]
    fn bad_sets_are_refused_whole() {
        let good = json!({
            "format": "colina",
            "version": 1,
            "segments": [{"name": "idle", "clip": guid(0x7003)}],
        });
        let with = |key: &str, value: Value| {
            let mut bad = good.clone();
            bad[key] = value;
            bad.to_string()
        };
        let segment = |value: Value| json!([value]);
        let cases = [
            ("not json".to_owned(), "malformed .ani JSON"),
            (
                json!({"format": "other", "version": 1}).to_string(),
                "format is \"other\"",
            ),
            (
                json!({"version": 1, "segments": []}).to_string(),
                "missing required field `format`",
            ),
            (with("version", json!(2)), "version 2 is not supported"),
            (with("segments", json!({})), "segments must be an array"),
            (
                with("segments", json!([])),
                "segments must hold 1..=256 entries, got 0",
            ),
            (
                with("segments", segment(json!("idle"))),
                "segment 0: must be an object",
            ),
            (
                with("segments", segment(json!({"clip": guid(0x7003)}))),
                "segment 0: name must be a string",
            ),
            (
                with(
                    "segments",
                    segment(json!({"name": "", "clip": guid(0x7003)})),
                ),
                "segment 0: name must be 1..=64 bytes, got 0",
            ),
            (
                with(
                    "segments",
                    segment(json!({"name": "a".repeat(MAX_REGION_NAME + 1), "clip": guid(0x7003)})),
                ),
                "65 bytes (limit 64)",
            ),
            (
                with(
                    "segments",
                    segment(json!({"name": "a\tb", "clip": guid(0x7003)})),
                ),
                "control characters",
            ),
            (
                with(
                    "segments",
                    segment(json!({"name": " idle", "clip": guid(0x7003)})),
                ),
                "whitespace",
            ),
            (
                with(
                    "segments",
                    json!([
                        {"name": "idle", "clip": guid(0x7003)},
                        {"name": "idle", "clip": guid(0x7004)}
                    ]),
                ),
                "used by segments 0 and 1",
            ),
            (
                with("segments", segment(json!({"name": "idle"}))),
                "clip must be a UUID string",
            ),
            (
                with("segments", segment(json!({"name": "idle", "clip": "nope"}))),
                "is not a UUID",
            ),
            (
                with(
                    "segments",
                    segment(json!({"name": "idle", "clip": guid(0)})),
                ),
                "nil UUID",
            ),
        ];
        for (text, expected) in cases {
            let text = refusal(&text);
            assert!(text.contains(expected), "{expected:?} not in {text:?}");
        }
        let many = with(
            "segments",
            json!(vec![
                json!({"name": "idle", "clip": guid(0x7003)});
                MAX_SET_SEGMENTS + 1
            ]),
        );
        assert!(
            refusal(&many).contains(&format!("got {}", MAX_SET_SEGMENTS + 1)),
            "the segment cap is named"
        );

        // Names are exact and case-sensitive: `walk` and `Walk` coexist, and a
        // name of exactly the limit is accepted.
        let longest = "a".repeat(MAX_REGION_NAME);
        for segments in [
            json!([
                {"name": "walk", "clip": guid(0x7003)},
                {"name": "Walk", "clip": guid(0x7004)}
            ]),
            json!([{"name": longest, "clip": guid(0x7003)}]),
        ] {
            parse_set(&with("segments", segments)).expect("a legal name parses");
        }
    }

    #[test]
    fn the_library_loads_sets_in_path_order_and_drops_what_is_gone() {
        let idle = set_text(json!([{"name": "idle", "clip": guid(0x7003)}]));
        let walk = set_text(json!([
            {"name": "idle", "clip": guid(0x7003)},
            {"name": "walk", "clip": guid(0x7002)}
        ]));
        let mut library = SetLibrary::new();

        let sets = [
            entry("anims/z-hero.ani", 0x8001, &walk),
            entry("anims/a-ghost.ani", 0x8002, &idle),
        ];
        let status = library.load(sets);
        let rows: Vec<(&str, bool)> = status
            .iter()
            .map(|row| (row.path.as_str(), row.ok))
            .collect();
        assert_eq!(
            rows,
            [("anims/a-ghost.ani", true), ("anims/z-hero.ani", true)],
            "status runs in path order"
        );
        assert_eq!(library.table().len(), 2);
        assert_eq!(
            library.table().guid_of("anims/z-hero.ani"),
            Some(AssetGuid::from_u128(0x8001))
        );
        let hero = library
            .table()
            .get(AssetGuid::from_u128(0x8001))
            .expect("the hero set is in the table");
        assert_eq!(hero.clip_of("walk"), Some(AssetGuid::from_u128(0x7002)));
        assert_eq!(
            hero.clip_of("jump"),
            None,
            "a missing segment names nothing"
        );

        // A set that no longer parses leaves the table and says why. Sets the
        // host did not hand over left the folder. One path handed twice is
        // answered once, by its first entry.
        let sets = [
            entry("anims/z-hero.ani", 0x8001, "{ not json"),
            entry("anims/a-ghost.ani", 0x8002, &idle),
            entry("", 0x8003, &walk),
            entry("anims/nil.ani", 0, &walk),
            entry(
                "anims/huge.ani",
                0x8004,
                &" ".repeat(MAX_SET_TEXT_BYTES + 1),
            ),
            entry("anims/twin.ani", 0x8005, &walk),
            entry("anims/twin.ani", 0x8006, &walk),
        ];
        library.load(sets);
        let status = library.status();
        let rows: Vec<(&str, bool)> = status
            .iter()
            .map(|row| (row.path.as_str(), row.ok))
            .collect();
        assert_eq!(
            rows,
            [
                ("", false),
                ("anims/a-ghost.ani", true),
                ("anims/huge.ani", false),
                ("anims/nil.ani", false),
                ("anims/twin.ani", true),
                ("anims/z-hero.ani", false),
            ]
        );
        let reason = |path: &str| {
            status
                .iter()
                .find(|row| row.path == path)
                .and_then(|row| row.error.as_deref())
                .unwrap_or("")
                .to_owned()
        };
        assert!(reason("").starts_with("path must be 1..=240 bytes, got 0"));
        assert!(reason("anims/huge.ani").contains(&format!("limit {MAX_SET_TEXT_BYTES}")));
        assert!(reason("anims/nil.ani").contains("nil UUID"));
        assert!(
            reason("anims/z-hero.ani").contains("malformed .ani JSON"),
            "a bad file is named"
        );
        let table = library.table();
        assert_eq!(table.len(), 2, "the ghost set and the first of the twins");
        assert!(table.get(AssetGuid::from_u128(0x8001)).is_none());
        assert!(table.get(AssetGuid::from_u128(0x8002)).is_some());
        assert_eq!(
            table.guid_of("anims/twin.ani"),
            Some(AssetGuid::from_u128(0x8005))
        );

        // Two paths claiming one GUID keep the path-first, as the index does.
        let sets = [
            entry("anims/b-twin.ani", 0x8007, &walk),
            entry("anims/a-twin.ani", 0x8007, &idle),
        ];
        let status = library.load(sets);
        assert_eq!(status.len(), 2);
        assert_eq!(
            (status[0].path.as_str(), status[0].ok),
            ("anims/a-twin.ani", true)
        );
        assert!(!status[1].ok);
        assert!(
            status[1]
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("anims/a-twin.ani"),
            "{:?}",
            status[1].error
        );
        assert_eq!(library.table().len(), 1);
        assert_eq!(
            library.table().path_of(AssetGuid::from_u128(0x8007)),
            Some("anims/a-twin.ani")
        );

        // Fixed, it is back; the set no longer handed over is gone.
        let sets = [entry("anims/z-hero.ani", 0x8001, &walk)];
        let status = library.load(sets);
        assert_eq!(status.len(), 1);
        assert!(status[0].ok);
        assert_eq!(library.table().len(), 1);
        assert!(library.table().get(AssetGuid::from_u128(0x8002)).is_none());
    }
}
