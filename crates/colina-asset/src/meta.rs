//! `.meta` sidecar: the stable identity of one source file.
//!
//! The sidecar lives next to the source (`logo.png.meta`) and carries the
//! GUID, the asset kind and the importer settings. Unknown fields survive a
//! load/save round trip so an older tool never destroys newer data.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use colina_engine::AssetGuid;

/// Root `format` field every colina data file carries.
pub const META_FORMAT: &str = "colina";
/// Sidecar schema version.
pub const META_VERSION: u32 = 1;
/// Sidecar suffix appended to the source path.
pub const META_SUFFIX: &str = ".meta";
/// `kind` of a texture asset.
pub const KIND_TEXTURE: &str = "texture";
/// `kind` of an animation clip asset.
pub const KIND_CLIP: &str = "clip";
/// `kind` of an animation set asset.
pub const KIND_ANI: &str = "ani";
/// `kind` of an audio asset.
pub const KIND_AUDIO: &str = "audio";
/// `kind` of a data table asset.
pub const KIND_TABLE: &str = "table";
/// `kind` of a prefab asset.
pub const KIND_PREFAB: &str = "prefab";
/// `kind` of a tile set asset.
pub const KIND_TILESET: &str = "tileset";
/// Largest `.meta` text a host may hand over, in bytes. A sidecar carries
/// identity and small importer settings; the bound keeps a hostile file from
/// turning into a large JSON tree.
pub const MAX_META_TEXT_BYTES: usize = 256 * 1024;

/// The sidecar path for one source file (`logo.png` -> `logo.png.meta`).
pub fn meta_path(asset_path: &str) -> String {
    format!("{asset_path}{META_SUFFIX}")
}

/// How a texture is sampled; the importer records it and the runtime picks the
/// matching renderer filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureFilterSetting {
    #[default]
    Nearest,
    Linear,
}

impl TextureFilterSetting {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "nearest" => Ok(Self::Nearest),
            "linear" => Ok(Self::Linear),
            other => Err(format!(
                "unknown texture filter {other:?}: expected nearest or linear"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Linear => "linear",
        }
    }
}

/// Slice a source image into a row-major grid of equally sized regions; the
/// region index (`row * columns + col`) is the sub-asset's stable local id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasGrid {
    pub columns: u32,
    pub rows: u32,
}

impl AtlasGrid {
    /// Per-axis limit; a 256x256 grid is already 65,536 regions.
    pub const MAX_AXIS: u32 = 256;

    /// The axis range rule, shared by [`Self::validate`] and the sidecar
    /// parser so the two gates cannot drift: every axis is 1..=MAX_AXIS.
    fn check_axes(columns: u32, rows: u32) -> Result<(), String> {
        if !(1..=Self::MAX_AXIS).contains(&columns) || !(1..=Self::MAX_AXIS).contains(&rows) {
            return Err(format!(
                "atlas grid {columns}x{rows} is outside the 1..={} per-axis range",
                Self::MAX_AXIS
            ));
        }
        Ok(())
    }

    /// The importer accepts a non-empty grid only when it divides the image
    /// evenly, so every region is the same size.
    pub fn validate(&self, width: u32, height: u32) -> Result<(), String> {
        Self::check_axes(self.columns, self.rows)?;
        if !width.is_multiple_of(self.columns) || !height.is_multiple_of(self.rows) {
            return Err(format!(
                "atlas grid {}x{} does not divide the {width}x{height} image evenly",
                self.columns, self.rows
            ));
        }
        Ok(())
    }
}

/// The importer's atlas block: a row-major grid and, optionally, one name per
/// cell, in the same JSON object. The grid stays a plain `Copy` value for the
/// code that only slices; the names are a layer above the cell numbers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasSettings {
    #[serde(flatten)]
    pub grid: AtlasGrid,
    /// Region names, one per row-major cell (`row * columns + col`); an empty
    /// entry or a missing tail entry leaves that cell unnamed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
}

impl AtlasSettings {
    /// Cell a region name addresses: the position of its exact match, `None`
    /// when no cell carries the name. An empty entry is a cell without a name
    /// and matches nothing, not even the empty string.
    pub fn region_of(&self, name: &str) -> Option<u32> {
        self.names
            .iter()
            .position(|known| !known.is_empty() && known == name)
            .map(|index| index as u32)
    }
}

/// Longest accepted region name, in bytes.
pub const MAX_REGION_NAME: usize = 64;

/// One name's rule, shared by atlas regions and animation-set segments so the
/// two gates cannot drift: at most [`MAX_REGION_NAME`] bytes of UTF-8, no
/// control characters, and no leading or trailing whitespace. `kind` is what a
/// refusal calls the name (`region name`, `segment name`). An empty name is
/// left to the caller: the atlas reads it as an unnamed cell, a segment
/// refuses it.
pub(crate) fn check_name(kind: &str, name: &str) -> Result<(), String> {
    if name.len() > MAX_REGION_NAME {
        return Err(format!(
            "{kind} {name:?} is {} bytes (limit {MAX_REGION_NAME})",
            name.len()
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(format!(
            "{kind} {name:?} must not contain control characters"
        ));
    }
    if name.trim() != name {
        return Err(format!(
            "{kind} {name:?} must not start or end with whitespace"
        ));
    }
    Ok(())
}

/// Region names are optional and exact-match: 1..=64 bytes of UTF-8, no
/// control characters, no leading or trailing whitespace, unique inside one
/// sheet, and never more of them than the grid has cells. An empty string
/// names nothing.
pub fn validate_region_names(names: &[String], grid: AtlasGrid) -> Result<(), String> {
    let cells = grid.columns as usize * grid.rows as usize;
    if names.len() > cells {
        return Err(format!(
            "atlas names {} regions of a {}x{} grid ({} cells)",
            names.len(),
            grid.columns,
            grid.rows,
            cells
        ));
    }
    let mut first_of: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, name) in names.iter().enumerate() {
        if name.is_empty() {
            continue;
        }
        check_name("region name", name)?;
        if let Some(first) = first_of.insert(name.as_str(), index) {
            return Err(format!(
                "region name {name:?} is used by cells {first} and {index}"
            ));
        }
    }
    Ok(())
}

/// Longest accepted pack group name, in bytes.
pub const MAX_PACK_NAME: usize = 64;

/// Validate one pack group name: a file stem beside the sources, never a path.
/// The importer builds `<directory>/<pack>.baked` from it, so separators and a
/// leading dot (hidden file, `..`) are refused here, before any host joins it.
/// A name ending in `.png` (in any case) is refused too: its bake path
/// `<name>.baked` would collide with one source's whole-file bake.
pub fn validate_pack_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_PACK_NAME {
        return Err(format!(
            "pack name must be 1..={MAX_PACK_NAME} bytes, got {}",
            name.len()
        ));
    }
    if name.starts_with('.') {
        return Err(format!("pack name {name:?} must not start with a dot"));
    }
    if name.contains('/') || name.contains('\\') {
        return Err(format!(
            "pack name {name:?} must not contain a path separator"
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(format!(
            "pack name {name:?} must not contain control characters"
        ));
    }
    if name.trim() != name {
        return Err(format!(
            "pack name {name:?} must not start or end with whitespace"
        ));
    }
    if name.to_ascii_lowercase().ends_with(".png") {
        return Err(format!("pack name {name:?} must not end with \".png\""));
    }
    Ok(())
}

/// Importer settings for a texture asset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureImportSettings {
    /// An absent field and an empty import map both mean the default
    /// (nearest), the same answer [`AssetMeta::texture_filter`] gives when the
    /// whole import block is missing.
    #[serde(default)]
    pub filter: TextureFilterSetting,
    /// Grid slicing and region names; `None` imports the image as one
    /// whole-texture region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas: Option<AtlasSettings>,
    /// Pack group: sources in the same directory naming the same group are
    /// baked into one `<pack>.baked` atlas. `None` keeps a whole-file bake.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Default for TextureImportSettings {
    fn default() -> Self {
        Self {
            filter: TextureFilterSetting::Nearest,
            atlas: None,
            pack: None,
            extra: Map::new(),
        }
    }
}

/// One `.meta` sidecar.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetMeta {
    pub format: String,
    pub version: u32,
    pub guid: AssetGuid,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<TextureImportSettings>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl AssetMeta {
    /// A texture sidecar with default importer settings.
    pub fn texture(guid: AssetGuid, filter: TextureFilterSetting) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_TEXTURE.to_owned(),
            import: Some(TextureImportSettings {
                filter,
                ..TextureImportSettings::default()
            }),
            extra: Map::new(),
        }
    }

    /// An animation clip sidecar: identity only, no importer settings.
    pub fn clip(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_CLIP.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// An animation set sidecar: identity only, no importer settings.
    pub fn ani(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_ANI.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// An audio sidecar: identity only, no importer settings (audio is never
    /// baked; the raw bytes go to the browser's decoder).
    pub fn audio(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_AUDIO.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// A data table sidecar: identity only, no importer settings.
    pub fn table(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_TABLE.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// A prefab sidecar: identity only, no importer settings.
    pub fn prefab(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_PREFAB.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// A tile set sidecar: identity only, no importer settings.
    pub fn tileset(guid: AssetGuid) -> Self {
        Self {
            format: META_FORMAT.to_owned(),
            version: META_VERSION,
            guid,
            kind: KIND_TILESET.to_owned(),
            import: None,
            extra: Map::new(),
        }
    }

    /// The importer's filter choice; `None` for anything but a texture.
    pub fn texture_filter(&self) -> Option<TextureFilterSetting> {
        (self.kind == KIND_TEXTURE).then(|| {
            self.import
                .as_ref()
                .map_or(TextureFilterSetting::Nearest, |import| import.filter)
        })
    }
}

/// Why a sidecar could not be read. External data: reported, never panicked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetaError {
    Json(String),
    WrongFormat(String),
    UnsupportedVersion(u32),
    /// The import block declares an unusable atlas: a grid outside the axis range
    /// or region names that are illegal for it.
    Atlas(String),
    /// The import block declares an unusable pack group name.
    Pack(String),
    /// The sidecar GUID is the all-zero UUID, which is never an identity.
    NilGuid,
}

impl std::fmt::Display for MetaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed .meta JSON: {err}"),
            Self::WrongFormat(format) => {
                write!(f, ".meta format is {format:?}, expected {META_FORMAT:?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                ".meta version {version} is not supported (expected {META_VERSION})"
            ),
            Self::Atlas(err) => write!(f, ".meta atlas settings are invalid: {err}"),
            Self::Pack(err) => write!(f, ".meta pack settings are invalid: {err}"),
            Self::NilGuid => write!(f, ".meta guid is the nil UUID"),
        }
    }
}

impl std::error::Error for MetaError {}

/// Parse one sidecar. The format and version gates run on the raw JSON before
/// the typed decode, so a foreign file (say a Lemon `.meta`) is named as such
/// even when its guid is not a UUID.
pub fn parse_meta(text: &str) -> Result<AssetMeta, MetaError> {
    if text.len() > MAX_META_TEXT_BYTES {
        return Err(MetaError::Json(format!(
            "the file is {} bytes (limit {MAX_META_TEXT_BYTES})",
            text.len()
        )));
    }
    let value: Value =
        serde_json::from_str(text).map_err(|err| MetaError::Json(err.to_string()))?;
    match value.get("format").and_then(Value::as_str) {
        Some(META_FORMAT) => {}
        Some(other) => return Err(MetaError::WrongFormat(other.to_owned())),
        None => {
            return Err(MetaError::Json(
                "missing required field `format`".to_owned(),
            ));
        }
    }
    match value.get("version").and_then(Value::as_u64) {
        Some(version) if version == u64::from(META_VERSION) => {}
        Some(version) => {
            return Err(MetaError::UnsupportedVersion(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        None => {
            return Err(MetaError::Json(
                "missing required field `version`".to_owned(),
            ));
        }
    }
    serde_json::from_value(value)
        .map_err(|err| MetaError::Json(err.to_string()))
        .and_then(|meta: AssetMeta| {
            if meta.guid == AssetGuid::nil() {
                return Err(MetaError::NilGuid);
            }
            if let Some(import) = meta.import.as_ref() {
                if let Some(atlas) = import.atlas.as_ref() {
                    AtlasGrid::check_axes(atlas.grid.columns, atlas.grid.rows)
                        .map_err(MetaError::Atlas)?;
                    validate_region_names(&atlas.names, atlas.grid).map_err(MetaError::Atlas)?;
                }
                if let Some(pack) = import.pack.as_deref() {
                    validate_pack_name(pack).map_err(MetaError::Pack)?;
                }
            }
            Ok(meta)
        })
}

/// Serialize one sidecar (pretty, deterministic key order). The fields are
/// first-party data with string keys and finite numbers, so serialization
/// cannot fail; a silently empty sidecar would be worse than a loud failure.
pub fn write_meta(meta: &AssetMeta) -> String {
    serde_json::to_string_pretty(meta).expect("serializing a metadata struct cannot fail")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn guid(n: u128) -> AssetGuid {
        AssetGuid::from_u128(n)
    }

    #[test]
    fn meta_round_trip_keeps_unknown_fields() {
        let mut meta = AssetMeta::texture(guid(7), TextureFilterSetting::Linear);
        meta.extra.insert("future".to_owned(), json!({ "n": 1 }));
        meta.import
            .as_mut()
            .expect("texture meta carries import settings")
            .extra
            .insert("mipmaps".to_owned(), json!(true));
        let text = write_meta(&meta);
        let parsed = parse_meta(&text).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.texture_filter(), Some(TextureFilterSetting::Linear));
        assert_eq!(
            parsed.extra.get("future"),
            Some(&json!({ "n": 1 })),
            "unknown top-level fields survive"
        );
    }

    #[test]
    fn atlas_settings_round_trip_and_validate() {
        let mut meta = AssetMeta::texture(guid(8), TextureFilterSetting::Nearest);
        let import = meta.import.as_mut().expect("import settings");
        import.atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 4,
                rows: 2,
            },
            names: Vec::new(),
        });
        let text = write_meta(&meta);
        let parsed = parse_meta(&text).expect("round trip parses");
        assert_eq!(parsed.import, meta.import);

        let grid = parsed
            .import
            .as_ref()
            .and_then(|import| import.atlas.as_ref())
            .map(|atlas| atlas.grid)
            .expect("atlas");
        assert_eq!(grid.validate(8, 4), Ok(()));
        assert!(
            grid.validate(7, 4).is_err(),
            "columns must divide the width"
        );
        assert!(grid.validate(8, 3).is_err(), "rows must divide the height");
        assert!(AtlasGrid {
            columns: 0,
            rows: 2
        }
        .validate(8, 4)
        .is_err());
        assert!(AtlasGrid {
            columns: AtlasGrid::MAX_AXIS + 1,
            rows: 1
        }
        .validate(4096, 1)
        .is_err());
    }

    #[test]
    fn region_names_live_inside_the_atlas_object_and_validate() {
        let mut meta = AssetMeta::texture(guid(12), TextureFilterSetting::Nearest);
        let atlas = meta.import.as_mut().expect("import settings");
        atlas.atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 3,
                rows: 1,
            },
            names: vec!["walk".to_owned(), String::new(), "idle".to_owned()],
        });
        let text = write_meta(&meta);
        assert!(
            text.contains(
                "\"names\": [\n        \"walk\",\n        \"\",\n        \"idle\"\n      ]"
            ),
            "names sit beside columns and rows: {text}"
        );
        let parsed = parse_meta(&text).expect("round trip parses");
        let atlas = parsed
            .import
            .and_then(|import| import.atlas)
            .expect("the atlas survives");
        assert_eq!(atlas.region_of("walk"), Some(0));
        assert_eq!(atlas.region_of("idle"), Some(2));
        assert_eq!(atlas.region_of(""), None, "an empty entry names nothing");
        assert_eq!(atlas.region_of("Walk"), None, "names are case-sensitive");
        assert_eq!(atlas.region_of("jump"), None, "an unnamed cell has no name");

        for (names, needle) in [
            (
                vec!["a".to_owned(), "a".to_owned()],
                "used by cells 0 and 1",
            ),
            (vec![" a".to_owned()], "whitespace"),
            (vec!["a\tb".to_owned()], "control characters"),
            (vec!["a".repeat(MAX_REGION_NAME + 1)], "bytes (limit 64)"),
            (
                vec![
                    "a".to_owned(),
                    "b".to_owned(),
                    "c".to_owned(),
                    "d".to_owned(),
                ],
                "4 regions of a 3x1 grid",
            ),
        ] {
            let mut meta = AssetMeta::texture(guid(13), TextureFilterSetting::Nearest);
            meta.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
                grid: AtlasGrid {
                    columns: 3,
                    rows: 1,
                },
                names,
            });
            let err =
                parse_meta(&write_meta(&meta)).expect_err("an illegal region name must be refused");
            assert!(matches!(err, MetaError::Atlas(_)), "{err:?}");
            assert!(err.to_string().contains(needle), "{err}");
        }
        let mut meta = AssetMeta::texture(guid(14), TextureFilterSetting::Nearest);
        let longest = "a".repeat(MAX_REGION_NAME);
        meta.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 1,
                rows: 1,
            },
            names: vec![longest.clone()],
        });
        assert_eq!(
            parse_meta(&write_meta(&meta))
                .expect("a name of exactly the limit parses")
                .import
                .and_then(|import| import.atlas)
                .map(|atlas| atlas.names),
            Some(vec![longest])
        );
    }

    #[test]
    fn a_clip_sidecar_carries_identity_only() {
        let meta = AssetMeta::clip(guid(15));
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.kind, KIND_CLIP);
        assert_eq!(parsed.texture_filter(), None);
        assert_eq!(
            write_meta(&AssetMeta::clip(guid(15))),
            "{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"guid\": \"00000000-0000-0000-0000-00000000000f\",\n  \"kind\": \"clip\"\n}"
        );
    }

    #[test]
    fn an_ani_sidecar_carries_identity_only() {
        let meta = AssetMeta::ani(guid(16));
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.kind, KIND_ANI);
        assert_eq!(parsed.texture_filter(), None);
        assert_eq!(
            write_meta(&AssetMeta::ani(guid(16))),
            "{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"guid\": \"00000000-0000-0000-0000-000000000010\",\n  \"kind\": \"ani\"\n}"
        );
    }

    #[test]
    fn a_table_sidecar_carries_identity_only() {
        let meta = AssetMeta::table(guid(17));
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.kind, KIND_TABLE);
        assert_eq!(parsed.import, None);
        assert!(parsed.extra.is_empty());
        assert_eq!(parsed.texture_filter(), None);
        assert_eq!(
            write_meta(&AssetMeta::table(guid(17))),
            "{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"guid\": \"00000000-0000-0000-0000-000000000011\",\n  \"kind\": \"table\"\n}"
        );
    }

    #[test]
    fn a_tileset_sidecar_carries_identity_only() {
        let meta = AssetMeta::tileset(guid(19));
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.kind, KIND_TILESET);
        assert_eq!(parsed.import, None);
        assert!(parsed.extra.is_empty());
        assert_eq!(parsed.texture_filter(), None);
        assert_eq!(
            write_meta(&AssetMeta::tileset(guid(19))),
            "{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"guid\": \"00000000-0000-0000-0000-000000000013\",\n  \"kind\": \"tileset\"\n}"
        );
    }

    #[test]
    fn a_prefab_sidecar_carries_identity_only() {
        let meta = AssetMeta::prefab(guid(18));
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(parsed, meta);
        assert_eq!(parsed.kind, KIND_PREFAB);
        assert_eq!(parsed.import, None);
        assert!(parsed.extra.is_empty());
        assert_eq!(parsed.texture_filter(), None);
        assert_eq!(
            write_meta(&AssetMeta::prefab(guid(18))),
            "{\n  \"format\": \"colina\",\n  \"version\": 1,\n  \"guid\": \"00000000-0000-0000-0000-000000000012\",\n  \"kind\": \"prefab\"\n}"
        );
    }

    #[test]
    fn pack_group_round_trips_and_validates() {
        let mut meta = AssetMeta::texture(guid(10), TextureFilterSetting::Nearest);
        meta.import.as_mut().expect("import settings").pack = Some("hud".to_owned());
        let parsed = parse_meta(&write_meta(&meta)).expect("round trip parses");
        assert_eq!(
            parsed
                .import
                .as_ref()
                .and_then(|import| import.pack.as_deref()),
            Some("hud")
        );

        for bad in [
            "",
            ".hidden",
            "a/b",
            "a\\b",
            "tab\tname",
            " hud ",
            "hud.png",
            "HUD.PNG",
        ] {
            let mut meta = AssetMeta::texture(guid(11), TextureFilterSetting::Nearest);
            meta.import.as_mut().expect("import settings").pack = Some(bad.to_owned());
            assert!(
                matches!(parse_meta(&write_meta(&meta)), Err(MetaError::Pack(_))),
                "{bad:?} must be refused"
            );
        }
        assert_eq!(
            validate_pack_name("hud.png"),
            Err("pack name \"hud.png\" must not end with \".png\"".to_owned())
        );
        assert!(validate_pack_name(&"a".repeat(MAX_PACK_NAME)).is_ok());
        assert!(validate_pack_name(&"a".repeat(MAX_PACK_NAME + 1)).is_err());
    }

    #[test]
    fn meta_rejects_bad_input() {
        assert!(matches!(parse_meta("not json"), Err(MetaError::Json(_))));
        let wrong_format = json!({
            "format": "lemon", "version": 1,
            "guid": "0193c0de-0000-7000-8000-000000000000", "kind": "texture",
        });
        assert!(matches!(
            parse_meta(&wrong_format.to_string()),
            Err(MetaError::WrongFormat(_))
        ));
        let wrong_version = json!({
            "format": "colina", "version": 9,
            "guid": "0193c0de-0000-7000-8000-000000000000", "kind": "texture",
        });
        assert!(matches!(
            parse_meta(&wrong_version.to_string()),
            Err(MetaError::UnsupportedVersion(9))
        ));
        let bad_guid = json!({
            "format": "colina", "version": 1, "guid": "nope", "kind": "texture",
        });
        assert!(matches!(
            parse_meta(&bad_guid.to_string()),
            Err(MetaError::Json(_))
        ));
        // The format gate reads the raw JSON: a foreign file whose guid is not
        // a UUID is still named by its format, not by the guid decode.
        let foreign_with_bad_guid = json!({
            "format": "lemon", "version": 1, "guid": "not-a-uuid", "kind": "texture",
        });
        assert!(matches!(
            parse_meta(&foreign_with_bad_guid.to_string()),
            Err(MetaError::WrongFormat(_))
        ));
    }

    #[test]
    fn a_nil_guid_sidecar_is_refused() {
        let nil = json!({
            "format": "colina", "version": 1,
            "guid": "00000000-0000-0000-0000-000000000000", "kind": "texture",
        });
        let err = parse_meta(&nil.to_string()).expect_err("the nil GUID is not an identity");
        assert!(matches!(err, MetaError::NilGuid), "{err:?}");
        assert!(err.to_string().contains("nil UUID"), "{err}");

        // A non-v7 GUID still parses: identity only rules out the nil UUID.
        let non_v7 = json!({
            "format": "colina", "version": 1,
            "guid": "00000000-0000-0000-0000-000000000001", "kind": "texture",
        });
        assert_eq!(
            parse_meta(&non_v7.to_string())
                .expect("a non-v7 GUID parses")
                .guid,
            guid(1)
        );
    }

    #[test]
    fn a_meta_text_over_the_byte_cap_is_refused() {
        let over = " ".repeat(MAX_META_TEXT_BYTES + 1);
        let err = parse_meta(&over).expect_err("an oversized sidecar is refused");
        assert!(matches!(err, MetaError::Json(_)), "{err:?}");
        assert!(
            err.to_string().contains(&format!(
                "the file is {} bytes (limit {MAX_META_TEXT_BYTES})",
                over.len()
            )),
            "{err}"
        );

        // The cap itself reaches the JSON reader: garbage at the limit is a
        // decode error, not the size gate.
        let at_limit = " ".repeat(MAX_META_TEXT_BYTES);
        let err = parse_meta(&at_limit).expect_err("whitespace is not JSON");
        assert!(!err.to_string().contains("bytes (limit"), "{err}");
    }

    #[test]
    fn empty_or_partial_import_settings_default_the_filter() {
        let meta = json!({
            "format": "colina", "version": 1,
            "guid": "0193c0de-0000-7000-8000-000000000000", "kind": "texture",
            "import": { "mipmaps": true },
        });
        let parsed = parse_meta(&meta.to_string()).expect("partial import settings parse");
        assert_eq!(parsed.texture_filter(), Some(TextureFilterSetting::Nearest));
        assert_eq!(
            parsed
                .import
                .as_ref()
                .and_then(|import| import.extra.get("mipmaps")),
            Some(&json!(true))
        );
        let empty = json!({
            "format": "colina", "version": 1,
            "guid": "0193c0de-0000-7000-8000-000000000000", "kind": "texture",
            "import": {},
        });
        let parsed = parse_meta(&empty.to_string()).expect("empty import block parses");
        assert_eq!(parsed.texture_filter(), Some(TextureFilterSetting::Nearest));
    }

    #[test]
    fn texture_filter_parse_is_strict() {
        assert_eq!(
            TextureFilterSetting::parse("nearest"),
            Ok(TextureFilterSetting::Nearest)
        );
        assert_eq!(
            TextureFilterSetting::parse("linear"),
            Ok(TextureFilterSetting::Linear)
        );
        assert!(TextureFilterSetting::parse("cubic").is_err());
        assert_eq!(meta_path("a/logo.png"), "a/logo.png.meta");
    }
}
