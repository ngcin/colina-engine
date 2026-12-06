//! `.meta` sidecar: the stable identity of one source file.
//!
//! The sidecar lives next to the source (`logo.png.meta`) and carries the
//! GUID, the asset kind and the importer settings. Unknown fields survive a
//! load/save round trip so an older tool never destroys newer data.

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

/// The sidecar path for one source file (`logo.png` -> `logo.png.meta`).
pub fn meta_path(asset_path: &str) -> String {
    format!("{asset_path}{META_SUFFIX}")
}

/// How a texture is sampled; the importer records it and the runtime picks the
/// matching renderer filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureFilterSetting {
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

/// Importer settings for a texture asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureImportSettings {
    pub filter: TextureFilterSetting,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Default for TextureImportSettings {
    fn default() -> Self {
        Self {
            filter: TextureFilterSetting::Nearest,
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
        }
    }
}

impl std::error::Error for MetaError {}

/// Parse one sidecar; the format and version gates run before anything else.
pub fn parse_meta(text: &str) -> Result<AssetMeta, MetaError> {
    let meta: AssetMeta =
        serde_json::from_str(text).map_err(|err| MetaError::Json(err.to_string()))?;
    if meta.format != META_FORMAT {
        return Err(MetaError::WrongFormat(meta.format));
    }
    if meta.version != META_VERSION {
        return Err(MetaError::UnsupportedVersion(meta.version));
    }
    Ok(meta)
}

/// Serialize one sidecar (pretty, deterministic key order).
pub fn write_meta(meta: &AssetMeta) -> String {
    serde_json::to_string_pretty(meta).unwrap_or_default()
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
