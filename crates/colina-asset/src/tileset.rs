//! `.tileset` tile set assets: strict whole-file parsing.
//!
//! A tile set is external data. Parsing rejects the whole file on the first
//! problem — over-size text, malformed JSON including a duplicate JSON key in
//! the root or a source object, a missing or wrong root field, an unsupported
//! version, a bad source GUID, a `solid` cell outside `0..=255`, or too many
//! sources or solid cells — and never panics. `terrains` is kept as raw JSON
//! values for the terrain batch.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::Value;

use colina_engine::AssetGuid;

/// Root `format` field every colina data file carries.
pub const TILESET_FORMAT: &str = "colina";
/// Tile set schema version this build reads and writes.
pub const TILESET_VERSION: u32 = 1;
/// Root `kind` value of a tile set file.
pub const TILESET_KIND: &str = "tileset";
/// Largest `.tileset` text a host may hand over, in bytes.
pub const MAX_TILESET_TEXT_BYTES: usize = 256 * 1024;
/// Atlas sources one tile set may list.
pub const MAX_TILESET_SOURCES: usize = 256;
/// Solid cells one source may declare.
pub const MAX_TILESET_SOLID: usize = 4096;
/// Largest valid solid coordinate on either axis, matching the tile key's
/// `col` / `row` bytes.
pub const MAX_TILESET_COORD: u16 = 255;
/// Smallest accepted tile edge, in pixels.
pub const MIN_TILESET_TILE_SIZE: u32 = 4;
/// Largest accepted tile edge, in pixels.
pub const MAX_TILESET_TILE_SIZE: u32 = 128;

/// One atlas source of a tile set: the texture GUID and the solid cells of
/// its grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSetSource {
    pub texture: AssetGuid,
    pub solid: Vec<[u8; 2]>,
}

/// One parsed `.tileset` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSet {
    pub kind: String,
    pub tile_size: [u32; 2],
    pub sources: Vec<TileSetSource>,
    pub terrains: Vec<Value>,
    pub extra: BTreeMap<String, Value>,
}

/// Why a tile set could not be parsed. Every variant is English user-facing
/// text; external file content never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileSetError {
    /// Over the byte cap, malformed JSON or a duplicate JSON key.
    Json(String),
    WrongFormat(String),
    WrongKind(String),
    UnsupportedVersion(String),
    /// A root field is missing or of the wrong type.
    Field(String),
    /// A source entry is invalid; the message names the source index.
    Source {
        source: usize,
        message: String,
    },
}

impl std::fmt::Display for TileSetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed .tileset JSON: {err}"),
            Self::WrongFormat(format) => write!(
                f,
                ".tileset format is {format:?}, expected {TILESET_FORMAT:?}"
            ),
            Self::WrongKind(kind) => {
                write!(f, ".tileset kind is {kind:?}, expected {TILESET_KIND:?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                ".tileset version {version} is not supported (expected {TILESET_VERSION})"
            ),
            Self::Field(message) => write!(f, ".tileset field is invalid: {message}"),
            Self::Source { source, message } => write!(f, "source {source}: {message}"),
        }
    }
}

impl std::error::Error for TileSetError {}

struct RawTileSet {
    format: Option<Value>,
    version: Option<Value>,
    kind: Option<Value>,
    tile_size: Option<Value>,
    sources: Option<Vec<RawSource>>,
    terrains: Option<Value>,
    extra: BTreeMap<String, Value>,
}

struct RawSource {
    texture: Option<Value>,
    solid: Option<Value>,
}

impl<'de> Deserialize<'de> for RawTileSet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TileSetVisitor;

        impl<'de> Visitor<'de> for TileSetVisitor {
            type Value = RawTileSet;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a colina tileset object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut raw = RawTileSet {
                    format: None,
                    version: None,
                    kind: None,
                    tile_size: None,
                    sources: None,
                    terrains: None,
                    extra: BTreeMap::new(),
                };
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate JSON key {key:?}")));
                    }
                    match key.as_str() {
                        "format" => raw.format = Some(map.next_value::<Value>()?),
                        "version" => raw.version = Some(map.next_value::<Value>()?),
                        "kind" => raw.kind = Some(map.next_value::<Value>()?),
                        "tile_size" => raw.tile_size = Some(map.next_value::<Value>()?),
                        "sources" => raw.sources = Some(map.next_value_seed(SourcesSeed)?),
                        "terrains" => raw.terrains = Some(map.next_value::<Value>()?),
                        _ => {
                            raw.extra.insert(key, map.next_value::<Value>()?);
                        }
                    }
                }
                Ok(raw)
            }
        }

        deserializer.deserialize_map(TileSetVisitor)
    }
}

struct SourcesSeed;

impl<'de> DeserializeSeed<'de> for SourcesSeed {
    type Value = Vec<RawSource>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct SourcesVisitor;

        impl<'de> Visitor<'de> for SourcesVisitor {
            type Value = Vec<RawSource>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an array of source objects")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut sources = Vec::new();
                while let Some(source) = seq.next_element_seed(SourceSeed(sources.len()))? {
                    sources.push(source);
                }
                Ok(sources)
            }
        }

        deserializer.deserialize_seq(SourcesVisitor)
    }
}

struct SourceSeed(usize);

impl<'de> DeserializeSeed<'de> for SourceSeed {
    type Value = RawSource;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct SourceVisitor(usize);

        impl<'de> Visitor<'de> for SourceVisitor {
            type Value = RawSource;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    formatter,
                    "source {}: an object with `texture` and `solid`",
                    self.0
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut texture = None;
                let mut solid = None;
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "source {}: duplicate JSON key {key:?}",
                            self.0
                        )));
                    }
                    match key.as_str() {
                        "texture" => texture = Some(map.next_value::<Value>()?),
                        "solid" => solid = Some(map.next_value::<Value>()?),
                        _ => {
                            return Err(de::Error::custom(format!(
                                "source {}: unknown key {key:?}, expected `texture` and `solid`",
                                self.0
                            )));
                        }
                    }
                }
                Ok(RawSource { texture, solid })
            }
        }

        deserializer.deserialize_map(SourceVisitor(self.0))
    }
}

/// Parse one `.tileset` file. Over-size input is refused before JSON parsing;
/// every structural and value check rejects the whole file with one English
/// error.
pub fn parse_tileset(text: &str) -> Result<TileSet, TileSetError> {
    if text.len() > MAX_TILESET_TEXT_BYTES {
        return Err(TileSetError::Json(format!(
            "the file is {} bytes (limit {MAX_TILESET_TEXT_BYTES})",
            text.len()
        )));
    }
    let raw: RawTileSet =
        serde_json::from_str(text).map_err(|err| TileSetError::Json(err.to_string()))?;

    match raw.format {
        Some(Value::String(format)) if format == TILESET_FORMAT => {}
        Some(Value::String(format)) => return Err(TileSetError::WrongFormat(format)),
        Some(other) => {
            return Err(TileSetError::Field(format!(
                "`format` must be a string, got {other}"
            )));
        }
        None => {
            return Err(TileSetError::Field(
                "missing required field `format`".to_owned(),
            ));
        }
    }
    match raw.version {
        Some(version) if version.as_u64() == Some(u64::from(TILESET_VERSION)) => {}
        Some(version) => return Err(TileSetError::UnsupportedVersion(version.to_string())),
        None => {
            return Err(TileSetError::Field(
                "missing required field `version`".to_owned(),
            ));
        }
    }
    let kind = match raw.kind {
        None => TILESET_KIND.to_owned(),
        Some(Value::String(kind)) if kind == TILESET_KIND => kind,
        Some(Value::String(kind)) => return Err(TileSetError::WrongKind(kind)),
        Some(other) => {
            return Err(TileSetError::Field(format!(
                "`kind` must be a string, got {other}"
            )));
        }
    };

    let tile_size_value = raw
        .tile_size
        .ok_or_else(|| TileSetError::Field("missing required field `tile_size`".to_owned()))?;
    let tile_size = parse_tile_size(&tile_size_value)?;

    let raw_sources = raw
        .sources
        .ok_or_else(|| TileSetError::Field("missing required field `sources`".to_owned()))?;
    if raw_sources.len() > MAX_TILESET_SOURCES {
        return Err(TileSetError::Field(format!(
            "sources must hold 0..={MAX_TILESET_SOURCES} entries, got {}",
            raw_sources.len()
        )));
    }
    let mut sources = Vec::with_capacity(raw_sources.len());
    for (source, raw_source) in raw_sources.into_iter().enumerate() {
        let texture_value = raw_source.texture.ok_or_else(|| TileSetError::Source {
            source,
            message: "missing `texture`".to_owned(),
        })?;
        let Value::String(texture_text) = texture_value else {
            return Err(TileSetError::Source {
                source,
                message: format!("`texture` must be a string, got {texture_value}"),
            });
        };
        let texture = AssetGuid::parse(&texture_text).map_err(|err| TileSetError::Source {
            source,
            message: format!("texture GUID {texture_text:?} is not a UUID: {err}"),
        })?;
        if texture == AssetGuid::nil() {
            return Err(TileSetError::Source {
                source,
                message: "texture GUID is the nil UUID".to_owned(),
            });
        }
        let solid_value = raw_source.solid.ok_or_else(|| TileSetError::Source {
            source,
            message: "missing `solid`".to_owned(),
        })?;
        let solid = parse_solid(source, &solid_value)?;
        sources.push(TileSetSource { texture, solid });
    }

    let terrains_value = raw
        .terrains
        .ok_or_else(|| TileSetError::Field("missing required field `terrains`".to_owned()))?;
    let Value::Array(terrains) = terrains_value else {
        return Err(TileSetError::Field(format!(
            "`terrains` must be an array, got {terrains_value}"
        )));
    };

    Ok(TileSet {
        kind,
        tile_size,
        sources,
        terrains,
        extra: raw.extra,
    })
}

fn parse_tile_size(value: &Value) -> Result<[u32; 2], TileSetError> {
    let Value::Array(axes) = value else {
        return Err(TileSetError::Field(format!(
            "`tile_size` must be [w, h], got {value}"
        )));
    };
    if axes.len() != 2 {
        return Err(TileSetError::Field(format!(
            "`tile_size` must have two axes, got {}",
            axes.len()
        )));
    }
    let axis = |raw: &Value, name: &str| -> Result<u32, TileSetError> {
        let number = raw.as_u64().ok_or_else(|| {
            TileSetError::Field(format!(
                "`tile_size` {name} must be a non-negative integer, got {raw}"
            ))
        })?;
        let size = u32::try_from(number).map_err(|_| {
            TileSetError::Field(format!("`tile_size` {name} {number} is out of range"))
        })?;
        if !(MIN_TILESET_TILE_SIZE..=MAX_TILESET_TILE_SIZE).contains(&size) {
            return Err(TileSetError::Field(format!(
                "`tile_size` {name} {size} is outside {MIN_TILESET_TILE_SIZE}..={MAX_TILESET_TILE_SIZE}"
            )));
        }
        Ok(size)
    };
    let width = axis(&axes[0], "width")?;
    let height = axis(&axes[1], "height")?;
    if width != height {
        return Err(TileSetError::Field(format!(
            "`tile_size` must be square, got {width} x {height}"
        )));
    }
    Ok([width, height])
}

fn parse_solid(source: usize, value: &Value) -> Result<Vec<[u8; 2]>, TileSetError> {
    let Value::Array(cells) = value else {
        return Err(TileSetError::Source {
            source,
            message: format!("`solid` must be an array of [col, row] pairs, got {value}"),
        });
    };
    if cells.len() > MAX_TILESET_SOLID {
        return Err(TileSetError::Source {
            source,
            message: format!(
                "`solid` must hold 0..={MAX_TILESET_SOLID} entries, got {}",
                cells.len()
            ),
        });
    }
    let mut solid = Vec::with_capacity(cells.len());
    for (index, cell) in cells.iter().enumerate() {
        let Value::Array(pair) = cell else {
            return Err(TileSetError::Source {
                source,
                message: format!("solid {index} must be [col, row], got {cell}"),
            });
        };
        if pair.len() != 2 {
            return Err(TileSetError::Source {
                source,
                message: format!(
                    "solid {index} must have two coordinates, got {}",
                    pair.len()
                ),
            });
        }
        let coord = |raw: &Value, axis: &str| -> Result<u8, TileSetError> {
            let number = raw.as_u64().ok_or_else(|| TileSetError::Source {
                source,
                message: format!("solid {index} {axis} must be an integer, got {raw}"),
            })?;
            if number > u64::from(MAX_TILESET_COORD) {
                return Err(TileSetError::Source {
                    source,
                    message: format!(
                        "solid {index} {axis} {number} is outside 0..={MAX_TILESET_COORD}"
                    ),
                });
            }
            Ok(number as u8)
        };
        solid.push([coord(&pair[0], "col")?, coord(&pair[1], "row")?]);
    }
    Ok(solid)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample() -> Value {
        json!({
            "format": "colina",
            "version": 1,
            "kind": "tileset",
            "tile_size": [16, 16],
            "sources": [
                {
                    "texture": "0193c0de-0000-7000-8000-000000000001",
                    "solid": [[0, 3], [1, 1]]
                }
            ],
            "terrains": []
        })
    }

    fn mutated(mutate: impl FnOnce(&mut Value)) -> String {
        let mut tileset = sample();
        mutate(&mut tileset);
        tileset.to_string()
    }

    #[test]
    fn a_good_tileset_parses_and_keeps_unknown_root_fields() {
        let mut tileset = sample();
        tileset["future"] = json!({ "n": 1 });
        let parsed = parse_tileset(&tileset.to_string()).expect("the sample tileset parses");
        assert_eq!(parsed.tile_size, [16, 16]);
        assert_eq!(
            parsed.sources,
            vec![TileSetSource {
                texture: AssetGuid::parse("0193c0de-0000-7000-8000-000000000001")
                    .expect("fixed guid parses"),
                solid: vec![[0, 3], [1, 1]],
            }]
        );
        assert!(parsed.terrains.is_empty());
        assert_eq!(parsed.extra.get("future"), Some(&json!({ "n": 1 })));

        let without_kind =
            r#"{"format":"colina","version":1,"tile_size":[8,8],"sources":[],"terrains":[]}"#;
        let parsed = parse_tileset(without_kind).expect("kind is optional and defaults");
        assert_eq!(parsed.kind, TILESET_KIND);
        assert!(parsed.sources.is_empty());
    }

    #[test]
    fn bad_tileset_rows_are_refused_whole() {
        let mut cases: Vec<(String, &str)> = Vec::new();
        let mut add = |text: String, needle: &'static str| cases.push((text, needle));

        add(
            "{\"format\":\"colina\"".to_owned(),
            "malformed .tileset JSON",
        );
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("format");
            }),
            "missing required field `format`",
        );
        add(
            mutated(|t| t["format"] = json!("other")),
            "format is \"other\"",
        );
        add(mutated(|t| t["version"] = json!(2)), "version 2");
        add(mutated(|t| t["version"] = json!(1.0)), "version 1.0");
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("version");
            }),
            "missing required field `version`",
        );
        add(mutated(|t| t["kind"] = json!("table")), "kind is \"table\"");
        add(
            mutated(|t| t["tile_size"] = json!([16])),
            "`tile_size` must have two axes",
        );
        add(
            mutated(|t| t["tile_size"] = json!([16, 32])),
            "`tile_size` must be square",
        );
        add(
            mutated(|t| t["tile_size"] = json!([0, 0])),
            "outside 4..=128",
        );
        add(
            mutated(|t| t["sources"][0]["texture"] = json!("nope")),
            "is not a UUID",
        );
        add(
            mutated(|t| t["sources"][0]["texture"] = json!("00000000-0000-0000-0000-000000000000")),
            "nil UUID",
        );
        add(
            mutated(|t| t["sources"][0]["solid"] = json!([[0, 256]])),
            "outside 0..=255",
        );
        add(
            mutated(|t| t["sources"][0]["solid"] = json!([[-1, 0]])),
            "must be an integer",
        );
        add(
            mutated(|t| t["sources"][0]["future"] = json!(1)),
            "unknown key \"future\"",
        );
        add(
            mutated(|t| {
                let sources: Vec<Value> = (0..=MAX_TILESET_SOURCES)
                    .map(|_| {
                        json!({
                            "texture": "0193c0de-0000-7000-8000-000000000001",
                            "solid": []
                        })
                    })
                    .collect();
                t["sources"] = Value::Array(sources);
            }),
            "sources must hold 0..=256 entries, got 257",
        );
        add(
            mutated(|t| {
                let solid: Vec<Value> = (0..=MAX_TILESET_SOLID).map(|_| json!([0, 0])).collect();
                t["sources"][0]["solid"] = Value::Array(solid);
            }),
            "`solid` must hold 0..=4096 entries, got 4097",
        );
        add(
            format!("{} ", " ".repeat(MAX_TILESET_TEXT_BYTES)),
            "the file is 262145 bytes (limit 262144)",
        );
        add(
            r#"{"format":"colina","format":"colina","version":1,"tile_size":[16,16],"sources":[],"terrains":[]}"#
                .to_owned(),
            "duplicate JSON key \"format\"",
        );
        add(
            r#"{"format":"colina","version":1,"tile_size":[16,16],"sources":[{"texture":"0193c0de-0000-7000-8000-000000000001","solid":[],"solid":[]}],"terrains":[]}"#
                .to_owned(),
            "source 0: duplicate JSON key \"solid\"",
        );
        add(
            mutated(|t| t["terrains"] = json!({})),
            "`terrains` must be an array",
        );

        for (text, needle) in cases {
            let error = parse_tileset(&text).expect_err("a bad tileset must be refused");
            let message = error.to_string();
            assert!(
                message.contains(needle),
                "{needle:?} not in {message:?} (input: {text:.120})"
            );
        }
    }

    #[test]
    fn a_deeply_nested_tileset_value_is_refused_without_overflowing() {
        for depth in [200usize, 5_000, 100_000] {
            let mut text = mutated(|t| {
                t["sources"][0]["solid"] = json!([[0, 0]]);
            });
            let bomb = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            text = text.replace(&json!([[0, 0]]).to_string(), &format!("[{bomb}]"));
            let error = parse_tileset(&text).expect_err("a nesting bomb must be refused");
            assert!(
                error.to_string().contains("malformed"),
                "depth {depth}: {error}"
            );
        }
        let mut text = mutated(|t| {
            t["terrains"] = json!([{}]);
        });
        let bomb = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        text = text.replace(&json!([{}]).to_string(), &format!("[{bomb}]"));
        let error = parse_tileset(&text).expect_err("a terrains bomb must be refused");
        assert!(error.to_string().contains("malformed"), "{error}");
    }

    #[test]
    fn tileset_text_at_the_byte_cap_is_accepted_and_one_over_is_refused() {
        let minimal =
            r#"{"format":"colina","version":1,"tile_size":[16,16],"sources":[],"terrains":[]}"#;
        let pad = MAX_TILESET_TEXT_BYTES - minimal.len();
        let at_limit = format!("{minimal}{}", " ".repeat(pad));
        assert_eq!(at_limit.len(), MAX_TILESET_TEXT_BYTES);
        assert!(
            parse_tileset(&at_limit).is_ok(),
            "text at exactly the byte cap parses"
        );
        let error = parse_tileset(&format!("{at_limit} ")).expect_err("one byte over is refused");
        assert!(error.to_string().contains("limit 262144"), "{error}");
    }
}
