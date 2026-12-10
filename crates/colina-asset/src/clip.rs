//! `.clip`: one frame-animation clip as a file, and the clips a host loaded.
//!
//! A clip is external data. It names one sprite sheet and lists its frames in
//! play order, each a region of the sheet by name or by row-major cell number;
//! it never stores pixel coordinates. Parsing checks the file on its own;
//! resolving a parsed clip against the asset index turns every frame into a
//! cell number, and refuses the whole clip when any frame does not resolve —
//! half a clip is more easily mistaken for a right one than for a wrong one.
//! Every failure is an error value naming the field or the frame, never a
//! panic and never a partial accept.
//!
//! The crate is IO-free: a host reads the files and hands the texts to
//! [`ClipLibrary`], which keeps the table a world reads and how each clip
//! stands.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use colina_engine::{AssetGuid, ClipDef, ClipTable, LoopMode};

use crate::index::{AssetIndex, IndexedAsset};
use crate::meta::{check_name, AtlasSettings, KIND_TEXTURE};

/// Root `format` field of a clip file.
pub const CLIP_FORMAT: &str = "colina";
/// Clip file schema version.
pub const CLIP_VERSION: u32 = 1;
/// Frames one clip may hold.
pub const MAX_CLIP_FRAMES: usize = 1024;
/// Frames per second a clip may ask for. The ceiling is the tick rate: at
/// real time a frame lasts at least one tick.
pub const MAX_CLIP_FPS: u16 = 60;
/// Longest project-relative path a clip is keyed by, in bytes. Scripts name a
/// clip by this key, so the bound is the script surface's.
pub const MAX_CLIP_PATH: usize = 240;
/// Largest clip text a host may hand over, in bytes. A clip of the frame cap
/// with 64-byte names is far below it; the bound keeps a hostile file from
/// turning into a large JSON tree.
pub const MAX_CLIP_TEXT_BYTES: usize = 256 * 1024;

/// One frame as the file names it: a region of the sheet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ClipFrame {
    /// A cell the sheet's `.meta` named.
    Name(String),
    /// A row-major cell number (`row * columns + col`); 0 is the whole image
    /// of an unsliced sheet.
    Region(u32),
}

/// How a clip repeats, as the file spells it.
pub fn loop_as_str(mode: LoopMode) -> &'static str {
    match mode {
        LoopMode::Loop => "loop",
        LoopMode::Once => "once",
        LoopMode::PingPong => "ping_pong",
    }
}

fn parse_loop(text: &str) -> Result<LoopMode, String> {
    match text {
        "loop" => Ok(LoopMode::Loop),
        "once" => Ok(LoopMode::Once),
        "ping_pong" => Ok(LoopMode::PingPong),
        other => Err(format!(
            "unknown loop {other:?}: expected loop, once or ping_pong"
        )),
    }
}

/// One parsed clip: the file's fields, before its frames are resolved. The
/// frames stay as the file named them and unknown fields survive a round trip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clip {
    pub sheet: AssetGuid,
    pub fps: u16,
    pub r#loop: LoopMode,
    pub frames: Vec<ClipFrame>,
    extra: Map<String, Value>,
}

/// Why a clip could not be read or resolved. Every variant is user-facing
/// text; file content never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipError {
    Json(String),
    WrongFormat(String),
    UnsupportedVersion(u32),
    /// A field is missing, of the wrong type or out of range; the text names it.
    Field(String),
    /// The sheet is not an indexed texture.
    Sheet(String),
    /// A frame does not name a region of the sheet.
    Frame {
        frame: usize,
        message: String,
    },
}

impl std::fmt::Display for ClipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed .clip JSON: {err}"),
            Self::WrongFormat(format) => {
                write!(f, ".clip format is {format:?}, expected {CLIP_FORMAT:?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                ".clip version {version} is not supported (expected {CLIP_VERSION})"
            ),
            Self::Field(message) => write!(f, ".clip field is invalid: {message}"),
            Self::Sheet(message) => write!(f, ".clip sheet is unusable: {message}"),
            Self::Frame { frame, message } => write!(f, "frame {frame}: {message}"),
        }
    }
}

impl std::error::Error for ClipError {}

/// The fixed field order of a written clip; unknown fields follow, sorted.
#[derive(Serialize)]
struct ClipFile<'a> {
    format: &'static str,
    version: u32,
    sheet: &'a AssetGuid,
    fps: u16,
    r#loop: &'a str,
    frames: &'a [ClipFrame],
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

fn field(message: impl Into<String>) -> ClipError {
    ClipError::Field(message.into())
}

/// Parse one clip file. The format and version gates run on the raw JSON
/// first, so a foreign file is named as such whatever else is wrong with it.
pub fn parse_clip(text: &str) -> Result<Clip, ClipError> {
    let value: Value =
        serde_json::from_str(text).map_err(|err| ClipError::Json(err.to_string()))?;
    match value.get("format").and_then(Value::as_str) {
        Some(CLIP_FORMAT) => {}
        Some(other) => return Err(ClipError::WrongFormat(other.to_owned())),
        None => {
            return Err(ClipError::Json(
                "missing required field `format`".to_owned(),
            ));
        }
    }
    match value.get("version").and_then(Value::as_u64) {
        Some(version) if version == u64::from(CLIP_VERSION) => {}
        Some(version) => {
            return Err(ClipError::UnsupportedVersion(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        None => {
            return Err(ClipError::Json(
                "missing required field `version`".to_owned(),
            ));
        }
    }
    let Value::Object(root) = &value else {
        return Err(ClipError::Json(
            "missing required fields `sheet` and `frames`".to_owned(),
        ));
    };

    let sheet_text = root
        .get("sheet")
        .and_then(Value::as_str)
        .ok_or_else(|| field("sheet must be a UUID string"))?;
    let sheet = AssetGuid::parse(sheet_text)
        .map_err(|_| field(format!("sheet {sheet_text:?} is not a UUID")))?;
    if sheet == AssetGuid::nil() {
        return Err(field("sheet is the nil UUID"));
    }

    let fps = root
        .get("fps")
        .and_then(Value::as_u64)
        .ok_or_else(|| field("fps must be an integer"))?;
    if !(1..=u64::from(MAX_CLIP_FPS)).contains(&fps) {
        return Err(field(format!(
            "fps must be in 1..={MAX_CLIP_FPS}, got {fps}"
        )));
    }

    let r#loop = match root.get("loop") {
        None | Some(Value::Null) => LoopMode::Loop,
        Some(Value::String(text)) => parse_loop(text).map_err(field)?,
        Some(other) => return Err(field(format!("loop must be a string, got {other}"))),
    };

    let frame_values = root
        .get("frames")
        .and_then(Value::as_array)
        .ok_or_else(|| field("frames must be an array"))?;
    if frame_values.is_empty() || frame_values.len() > MAX_CLIP_FRAMES {
        return Err(field(format!(
            "frames must hold 1..={MAX_CLIP_FRAMES} entries, got {}",
            frame_values.len()
        )));
    }
    let frames = frame_values
        .iter()
        .enumerate()
        .map(|(frame, value)| match value {
            Value::String(name) if !name.is_empty() => {
                check_name("frame name", name)
                    .map_err(|message| field(format!("frame {frame}: {message}")))?;
                Ok(ClipFrame::Name(name.clone()))
            }
            Value::Number(number) => number
                .as_u64()
                .and_then(|region| u32::try_from(region).ok())
                .map(ClipFrame::Region)
                .ok_or_else(|| {
                    field(format!(
                        "every frame must be a region name or a cell index in 0..={}, got {number}",
                        u32::MAX
                    ))
                }),
            other => Err(field(format!(
                "every frame must be a region name or a cell index, got {other}"
            ))),
        })
        .collect::<Result<Vec<_>, _>>()?;

    const KNOWN: [&str; 6] = ["format", "version", "sheet", "fps", "loop", "frames"];
    let extra: Map<String, Value> = root
        .iter()
        .filter(|(key, _)| !KNOWN.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Ok(Clip {
        sheet,
        fps: fps as u16,
        r#loop,
        frames,
        extra,
    })
}

/// Serialize one clip in its canonical form: the fixed field order, two-space
/// indentation, frames as the file named them, unknown fields after. The clip
/// is first-party data with string keys, so serialization cannot fail; a
/// silently empty file would be worse than a loud failure.
pub fn write_clip(clip: &Clip) -> String {
    let file = ClipFile {
        format: CLIP_FORMAT,
        version: CLIP_VERSION,
        sheet: &clip.sheet,
        fps: clip.fps,
        r#loop: loop_as_str(clip.r#loop),
        frames: &clip.frames,
        extra: &clip.extra,
    };
    serde_json::to_string_pretty(&file).expect("serializing a clip struct cannot fail")
}

/// Regions the sheet exposes: how many cells it has and their names. A sheet
/// without an atlas grid is one whole-image region.
struct SheetRegions<'a> {
    guid: AssetGuid,
    cells: u32,
    atlas: Option<&'a AtlasSettings>,
}

fn sheet_regions(sheet: AssetGuid, index: &AssetIndex) -> Result<SheetRegions<'_>, ClipError> {
    let unusable = |reason: &str| ClipError::Sheet(format!("{sheet} {reason}"));
    let IndexedAsset { kind, import, .. } = index
        .get_by_guid(sheet)
        .ok_or_else(|| unusable("is not in the asset index"))?;
    if kind != KIND_TEXTURE {
        return Err(unusable("is not a texture"));
    }
    let atlas = import.as_ref().and_then(|import| import.atlas.as_ref());
    let cells = atlas.map_or(1, |atlas| atlas.grid.columns * atlas.grid.rows);
    Ok(SheetRegions {
        guid: sheet,
        cells,
        atlas,
    })
}

/// Resolve one parsed clip against the asset index: every frame becomes a
/// cell number of its sheet. A sheet that is not indexed, and any frame that
/// names no region of it, refuse the whole clip.
pub fn resolve_clip(clip: &Clip, index: &AssetIndex) -> Result<ClipDef, ClipError> {
    let sheet = sheet_regions(clip.sheet, index)?;
    let frames = clip
        .frames
        .iter()
        .enumerate()
        .map(|(frame, entry)| {
            let missing = |message: String| ClipError::Frame { frame, message };
            match entry {
                ClipFrame::Region(region) => {
                    (region < &sheet.cells).then_some(*region).ok_or_else(|| {
                        missing(format!(
                            "sheet {} has {} region(s), got cell {region}",
                            sheet.guid, sheet.cells
                        ))
                    })
                }
                ClipFrame::Name(name) => {
                    check_name("frame name", name).map_err(missing)?;
                    sheet
                        .atlas
                        .and_then(|atlas| atlas.region_of(name))
                        .ok_or_else(|| {
                            missing(format!("sheet {} has no region named {}", sheet.guid, name))
                        })
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ClipDef {
        sheet: clip.sheet,
        frames,
        fps: clip.fps,
        r#loop: clip.r#loop,
    })
}

/// One clip a host hands to the library: its project-relative path, the GUID
/// of its sidecar and the file text.
pub struct ClipEntry {
    pub path: String,
    pub guid: AssetGuid,
    pub text: String,
}

/// How one clip stands after a load: what the table holds, or why nothing does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipStatus {
    /// Project-relative path the clip is keyed by.
    pub path: String,
    pub guid: AssetGuid,
    pub ok: bool,
    /// Frames of the clip the table holds; 0 for a refused clip.
    pub frames: u32,
    /// Frame rate of the clip the table holds; 0 for a refused clip.
    pub fps: u16,
    /// Loop mode of the clip the table holds; `None` for a refused clip.
    pub r#loop: Option<LoopMode>,
    /// Why the clip was refused.
    pub error: Option<String>,
}

impl ClipStatus {
    fn refused(path: String, guid: AssetGuid, error: String) -> Self {
        Self {
            path,
            guid,
            ok: false,
            frames: 0,
            fps: 0,
            r#loop: None,
            error: Some(error),
        }
    }
}

/// The clips a host loaded: the table a world reads, plus how each clip
/// stands. Host-owned like the texture slots; a world never keeps it.
#[derive(Clone, Debug, Default)]
pub struct ClipLibrary {
    table: ClipTable,
    status: Vec<ClipStatus>,
}

impl ClipLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the library with exactly `entries`, each resolved against
    /// `index`. Paths sort first, so the status order and the winner of a
    /// clash are deterministic: of two entries naming one path the first is
    /// loaded and the other is not answered for, and of two clips claiming one
    /// GUID the path-first is kept, as the asset index keeps it. A clip that
    /// does not parse or resolve is refused whole: it leaves the table, so
    /// whatever played it stops on its current frame, and its reason is
    /// reported. A clip absent from `entries` is dropped silently — it is no
    /// longer on disk.
    pub fn load(
        &mut self,
        entries: impl IntoIterator<Item = ClipEntry>,
        index: &AssetIndex,
    ) -> &[ClipStatus] {
        let mut entries: Vec<ClipEntry> = entries.into_iter().collect();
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
            let status = self.load_one(entry, index);
            self.status.push(status);
        }
        &self.status
    }

    fn load_one(&mut self, entry: ClipEntry, index: &AssetIndex) -> ClipStatus {
        let ClipEntry { path, guid, text } = entry;
        let refused = |error: String| ClipStatus::refused(path.clone(), guid, error);
        if path.is_empty() || path.len() > MAX_CLIP_PATH {
            return refused(format!(
                "path must be 1..={MAX_CLIP_PATH} bytes, got {}",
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
        if text.len() > MAX_CLIP_TEXT_BYTES {
            return refused(format!(
                "the file is {} bytes (limit {MAX_CLIP_TEXT_BYTES})",
                text.len()
            ));
        }
        let loaded = parse_clip(&text)
            .and_then(|clip| resolve_clip(&clip, index))
            .map_err(|error| error.to_string());
        match loaded {
            Ok(def) => {
                let status = ClipStatus {
                    path: path.clone(),
                    guid,
                    ok: true,
                    frames: def.frames.len() as u32,
                    fps: def.fps,
                    r#loop: Some(def.r#loop),
                    error: None,
                };
                self.table.insert(guid, path, def);
                status
            }
            Err(error) => refused(error),
        }
    }

    /// The table a world's animators read.
    pub fn table(&self) -> &ClipTable {
        &self.table
    }

    /// How every clip of the last load stands, in path order.
    pub fn status(&self) -> &[ClipStatus] {
        &self.status
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Map};

    use super::*;
    use crate::meta::{write_meta, AssetMeta, AtlasGrid, TextureFilterSetting, MAX_REGION_NAME};

    const SHEET: u128 = 0x5001;

    fn guid(value: u128) -> String {
        AssetGuid::from_u128(value).to_string()
    }

    /// A 3x1 sheet whose cells are named, a whole-image sheet and a clip.
    fn index() -> AssetIndex {
        let mut meta =
            AssetMeta::texture(AssetGuid::from_u128(SHEET), TextureFilterSetting::Nearest);
        meta.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 3,
                rows: 1,
            },
            names: vec!["walk".to_owned(), "run".to_owned(), "idle".to_owned()],
        });
        AssetIndex::rebuild([
            ("assets/sheet.png".to_owned(), write_meta(&meta)),
            (
                "assets/plain.png".to_owned(),
                write_meta(&AssetMeta::texture(
                    AssetGuid::from_u128(0x5002),
                    TextureFilterSetting::Nearest,
                )),
            ),
            (
                "anims/other.clip".to_owned(),
                write_meta(&AssetMeta::clip(AssetGuid::from_u128(0x5003))),
            ),
        ])
        .index
    }

    fn entry(path: &str, guid_value: u128, text: &str) -> ClipEntry {
        ClipEntry {
            path: path.to_owned(),
            guid: AssetGuid::from_u128(guid_value),
            text: text.to_owned(),
        }
    }

    fn clip_text(sheet: &str, frames: Value) -> String {
        json!({
            "format": "colina",
            "version": 1,
            "sheet": sheet,
            "fps": 8,
            "frames": frames,
        })
        .to_string()
    }

    fn refusal(text: &str) -> String {
        parse_clip(text)
            .expect_err("a bad clip must be refused")
            .to_string()
    }

    #[test]
    fn a_clip_round_trips_with_its_unknown_fields() {
        let walk = format!(
            "{{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"sheet\": \"{}\",\n  \"fps\": 8,\n  \"loop\": \"ping_pong\",\n  \"frames\": [\n    \"walk\",\n    2,\n    \"run\"\n  ],\n  \"author\": \"someone\"\n}}",
            guid(SHEET)
        );
        let clip = parse_clip(&walk).expect("the sample clip parses");
        assert_eq!(clip.sheet, AssetGuid::from_u128(SHEET));
        assert_eq!((clip.fps, clip.r#loop), (8, LoopMode::PingPong));
        assert_eq!(
            clip.frames,
            [
                ClipFrame::Name("walk".to_owned()),
                ClipFrame::Region(2),
                ClipFrame::Name("run".to_owned())
            ]
        );
        assert_eq!(write_clip(&clip), walk, "the written form is canonical");

        // `loop` is optional, frames may be bare cell numbers, and a clip
        // written without them reads back the same.
        let bare =
            parse_clip(&clip_text(&guid(SHEET), json!([0, 1, 2]))).expect("a bare clip parses");
        assert_eq!(bare.r#loop, LoopMode::Loop);
        assert_eq!(
            parse_clip(&write_clip(&bare)).expect("the written clip parses"),
            bare
        );
    }

    #[test]
    fn bad_clips_are_refused_whole() {
        let good = json!({
            "format": "colina",
            "version": 1,
            "sheet": guid(SHEET),
            "fps": 8,
            "frames": ["walk"],
        });
        let with = |key: &str, value: Value| {
            let mut bad = good.clone();
            bad[key] = value;
            bad.to_string()
        };
        let cases = [
            ("not json".to_owned(), "malformed .clip JSON"),
            (
                json!({"format": "other", "version": 1}).to_string(),
                "format is \"other\"",
            ),
            (
                json!({"version": 1, "sheet": guid(SHEET), "frames": [0]}).to_string(),
                "missing required field `format`",
            ),
            (with("version", json!(2)), "version 2 is not supported"),
            (with("sheet", json!("nope")), "is not a UUID"),
            (with("sheet", json!(guid(0))), "nil UUID"),
            (with("fps", json!(0)), "fps must be in 1..=60, got 0"),
            (with("fps", json!(61)), "fps must be in 1..=60, got 61"),
            (with("fps", json!(7.5)), "fps must be an integer"),
            (with("loop", json!("forever")), "unknown loop \"forever\""),
            (
                with("frames", json!([])),
                "frames must hold 1..=1024 entries, got 0",
            ),
            (
                with("frames", json!([""])),
                "every frame must be a region name",
            ),
            (
                with("frames", json!([-1])),
                "every frame must be a region name",
            ),
            (
                with("frames", json!(["walk", true])),
                "every frame must be a region name",
            ),
            (
                with("frames", json!([u64::from(u32::MAX) + 1])),
                "every frame must be a region name",
            ),
        ];
        for (text, expected) in cases {
            let text = refusal(&text);
            assert!(text.contains(expected), "{expected:?} not in {text:?}");
        }
        let many = with("frames", json!(vec!["walk"; MAX_CLIP_FRAMES + 1]));
        assert!(
            refusal(&many).contains(&format!("got {}", MAX_CLIP_FRAMES + 1)),
            "the frame cap is named"
        );
    }

    #[test]
    fn frame_names_are_checked_like_region_names() {
        let sheet = guid(SHEET);
        for (frames, needle) in [
            (json!(["a".repeat(MAX_REGION_NAME + 1)]), "bytes (limit 64)"),
            (json!(["walk\tname"]), "control characters"),
            (json!([" walk"]), "whitespace"),
        ] {
            let text = refusal(&clip_text(&sheet, frames));
            assert!(text.contains(needle), "{needle:?} not in {text:?}");
        }

        // A name of exactly the limit parses; whether the sheet names it is
        // the resolver's question.
        let longest = "a".repeat(MAX_REGION_NAME);
        let clip = parse_clip(&clip_text(&sheet, json!([longest.clone()])))
            .expect("a frame name at the limit parses");
        assert_eq!(clip.frames, [ClipFrame::Name(longest)]);
    }

    #[test]
    fn resolve_refuses_a_malformed_frame_name() {
        let index = index();
        let clip = Clip {
            sheet: AssetGuid::from_u128(SHEET),
            fps: 8,
            r#loop: LoopMode::Loop,
            frames: vec![ClipFrame::Name("bad\tname".to_owned())],
            extra: Map::new(),
        };
        let err = resolve_clip(&clip, &index).expect_err("a malformed name is never looked up");
        assert!(matches!(&err, ClipError::Frame { frame: 0, .. }), "{err:?}");
        assert!(err.to_string().contains("control characters"), "{err}");
    }

    #[test]
    fn frames_resolve_to_cells_or_the_clip_is_refused() {
        let index = index();
        let sheet = guid(SHEET);
        let parse = |frames: Value| {
            parse_clip(&clip_text(&sheet, frames)).expect("a well-formed clip parses")
        };

        let resolved =
            resolve_clip(&parse(json!(["walk", 2, "run"])), &index).expect("every frame resolves");
        assert_eq!(
            resolved.frames,
            [0, 2, 1],
            "names become cells in play order"
        );
        assert_eq!(
            (resolved.sheet, resolved.fps, resolved.r#loop),
            (AssetGuid::from_u128(SHEET), 8, LoopMode::Loop)
        );

        let unknown_name = resolve_clip(&parse(json!(["walk", "jump"])), &index)
            .expect_err("one unknown name refuses the clip");
        assert_eq!(
            unknown_name,
            ClipError::Frame {
                frame: 1,
                message: format!("sheet {} has no region named jump", guid(SHEET)),
            }
        );
        let past_grid = resolve_clip(&parse(json!([3])), &index).expect_err("a cell past the grid");
        assert_eq!(
            past_grid,
            ClipError::Frame {
                frame: 0,
                message: format!("sheet {} has 3 region(s), got cell 3", guid(SHEET)),
            }
        );
        // A sheet without a grid is one whole-image region.
        let whole = resolve_clip(
            &parse_clip(&clip_text(&guid(0x5002), json!([0]))).expect("parses"),
            &index,
        )
        .expect("cell 0 is the whole image");
        assert_eq!(whole.frames, [0]);
        let not_a_texture = resolve_clip(
            &parse_clip(&clip_text(&guid(0x5003), json!([0]))).expect("parses"),
            &index,
        )
        .expect_err("the sheet must be a texture");
        assert!(
            matches!(not_a_texture, ClipError::Sheet(_)),
            "{not_a_texture}"
        );
        let missing = resolve_clip(
            &parse_clip(&clip_text(&guid(0x50ff), json!([0]))).expect("parses"),
            &index,
        )
        .expect_err("the sheet must be indexed");
        assert!(matches!(missing, ClipError::Sheet(_)), "{missing}");
    }

    #[test]
    fn the_library_drops_a_broken_clip_and_clips_no_longer_on_disk() {
        let index = index();
        let sheet = guid(SHEET);
        let walk = clip_text(&sheet, json!(["walk", "run"]));
        let idle = clip_text(&sheet, json!(["idle"]));
        let mut library = ClipLibrary::new();

        let clips = [
            entry("anims/z-walk.clip", 0x6001, &walk),
            entry("anims/a-idle.clip", 0x6002, &idle),
        ];
        let status = library.load(clips, &index);
        let rows: Vec<(&str, bool, u32)> = status
            .iter()
            .map(|row| (row.path.as_str(), row.ok, row.frames))
            .collect();
        assert_eq!(
            rows,
            [
                ("anims/a-idle.clip", true, 1),
                ("anims/z-walk.clip", true, 2)
            ],
            "status runs in path order and carries the frame count"
        );
        assert_eq!(library.table().len(), 2);
        assert_eq!(
            library.table().guid_of("anims/z-walk.clip"),
            Some(AssetGuid::from_u128(0x6001))
        );

        // A clip that no longer resolves leaves the table and says why. Clips
        // the host did not hand over left the folder. One path handed twice is
        // answered once, by its first entry.
        let clips = [
            entry(
                "anims/z-walk.clip",
                0x6001,
                &clip_text(&sheet, json!(["walk", "jump"])),
            ),
            entry("anims/ghost.clip", 0x6003, &idle),
            entry("", 0x6004, &walk),
            entry("anims/nil.clip", 0, &walk),
            entry(
                "anims/huge.clip",
                0x6005,
                &" ".repeat(MAX_CLIP_TEXT_BYTES + 1),
            ),
            entry("anims/twin.clip", 0x6006, &walk),
            entry("anims/twin.clip", 0x6007, &walk),
        ];
        library.load(clips, &index);
        let status = library.status();
        let rows: Vec<(&str, bool)> = status
            .iter()
            .map(|row| (row.path.as_str(), row.ok))
            .collect();
        assert_eq!(
            rows,
            [
                ("", false),
                ("anims/ghost.clip", true),
                ("anims/huge.clip", false),
                ("anims/nil.clip", false),
                ("anims/twin.clip", true),
                ("anims/z-walk.clip", false),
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
        assert!(reason("").starts_with("path must be 1..=240 bytes, got 0"),);
        assert!(reason("anims/huge.clip").contains(&format!("limit {MAX_CLIP_TEXT_BYTES}")));
        assert!(reason("anims/nil.clip").contains("nil UUID"));
        assert!(
            reason("anims/z-walk.clip").contains("frame 1"),
            "the frame is named"
        );
        let table = library.table();
        assert_eq!(table.len(), 2, "the ghost clip and the first of the twins");
        assert!(table.get(AssetGuid::from_u128(0x6001)).is_none());
        assert!(table.get(AssetGuid::from_u128(0x6002)).is_none());
        assert_eq!(
            table.guid_of("anims/twin.clip"),
            Some(AssetGuid::from_u128(0x6006))
        );

        // Two paths claiming one GUID keep the path-first, as the index does.
        let clips = [
            entry("anims/b-twin.clip", 0x6008, &walk),
            entry("anims/a-twin.clip", 0x6008, &idle),
        ];
        let status = library.load(clips, &index);
        assert_eq!(status.len(), 2);
        assert_eq!(
            (status[0].path.as_str(), status[0].ok),
            ("anims/a-twin.clip", true)
        );
        assert!(!status[1].ok);
        assert!(
            status[1]
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("anims/a-twin.clip"),
            "{:?}",
            status[1].error
        );
        assert_eq!(library.table().len(), 1);
        assert_eq!(
            library.table().path_of(AssetGuid::from_u128(0x6008)),
            Some("anims/a-twin.clip")
        );

        // Fixed, it is back.
        let clips = [entry("anims/z-walk.clip", 0x6001, &walk)];
        let status = library.load(clips, &index);
        assert_eq!(status.len(), 1);
        assert_eq!(
            (status[0].ok, status[0].fps, status[0].r#loop),
            (true, 8, Some(LoopMode::Loop))
        );
        assert_eq!(library.table().len(), 1);
    }
}
