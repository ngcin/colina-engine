//! Runtime data tables: the parsed table shape, its canonical serialization
//! and the world resource a session reads.
//!
//! A data table file is external data parsed by `colina-asset`; this module
//! owns the types the engine and the script API share so the core never
//! depends on the asset pipeline. The canonical `Serialize` implementations
//! emit the fixed file order (`format`, `kind`, `version`, `columns`, `rows`,
//! sorted extra fields; columns `name`, `type`; rows `id` then the columns in
//! declaration order) without relying on `serde_json::Map` ordering.
//!
//! [`TableStore`] is a world resource a host installs before a script
//! resumes: it holds one pre-serialized `{path, columns, rows}` JSON text per
//! loaded table and the digest of the raw files it was built from. The digest
//! is not part of the simulation state hash; saves carry it in their own
//! container block.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bevy_ecs::prelude::Resource;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::identity::AssetGuid;
use crate::state_hash::{StateDigest, StateHasher};

/// Root `format` value of a data table file.
pub const TABLE_FORMAT: &str = "colina";
/// Root `kind` value of a data table file.
const TABLE_KIND: &str = "table";
/// Data table file schema version this build reads and writes.
pub const TABLE_VERSION: u32 = 1;

/// The scalar type of one table column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataColumnType {
    Number,
    Boolean,
    String,
}

impl DataColumnType {
    /// The type name as a table file spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::String => "string",
        }
    }
}

/// One column declaration: its name and scalar type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataColumn {
    pub name: String,
    pub kind: DataColumnType,
}

/// One scalar cell value, normalized for storage (`-0` is already `+0`).
#[derive(Clone, Debug, PartialEq)]
pub enum DataValue {
    Number(f64),
    Boolean(bool),
    String(String),
}

/// One parsed table row: the row id and one `(column name, value)` pair per
/// declared column, in the column declaration order.
#[derive(Clone, Debug, PartialEq)]
pub struct DataRow {
    pub id: String,
    pub values: Vec<(String, DataValue)>,
}

/// One parsed data table: its column declarations, its rows and the unknown
/// root fields the file carried, which survive a canonical rewrite.
#[derive(Clone, Debug, PartialEq)]
pub struct DataTable {
    pub columns: Vec<DataColumn>,
    pub rows: Vec<DataRow>,
    pub extra: BTreeMap<String, Value>,
}

impl Serialize for DataColumnType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl Serialize for DataColumn {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("name", &self.name)?;
        map.serialize_entry("type", &self.kind)?;
        map.end()
    }
}

impl Serialize for DataValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Number(number) => {
                let number = if *number == 0.0 { 0.0 } else { *number };
                serializer.serialize_f64(number)
            }
            Self::Boolean(flag) => serializer.serialize_bool(*flag),
            Self::String(text) => serializer.serialize_str(text),
        }
    }
}

impl Serialize for DataRow {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(1 + self.values.len()))?;
        map.serialize_entry("id", &self.id)?;
        for (name, value) in &self.values {
            map.serialize_entry(name, value)?;
        }
        map.end()
    }
}

impl Serialize for DataTable {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(5 + self.extra.len()))?;
        map.serialize_entry("format", TABLE_FORMAT)?;
        map.serialize_entry("kind", TABLE_KIND)?;
        map.serialize_entry("version", &TABLE_VERSION)?;
        map.serialize_entry("columns", &self.columns)?;
        map.serialize_entry("rows", &self.rows)?;
        for (key, value) in &self.extra {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// Digest of an empty table set: the fresh [`StateHasher`] state, which is
/// not equal to `script_digest("")`.
pub fn empty_table_digest() -> StateDigest {
    StateHasher::new().finish()
}

/// Digest of a loaded table set: the caller passes `(path, raw file text)`
/// pairs already sorted by path and deduplicated, and each pair feeds
/// `write_str(path)` then `write_str(raw_text)`.
pub fn table_entries_digest<'a>(entries: impl Iterator<Item = (&'a str, &'a str)>) -> StateDigest {
    let mut hasher = StateHasher::new();
    for (path, raw_text) in entries {
        hasher.write_str(path);
        hasher.write_str(raw_text);
    }
    hasher.finish()
}

/// The loaded tables a session reads, as one world resource.
///
/// Values are the pre-serialized `{path, columns, rows}` JSON text so the
/// script API answers a hit without re-serializing; `digest` is the digest of
/// the raw files the store was built from.
#[derive(Resource, Clone, Debug)]
pub struct TableStore {
    pub digest: StateDigest,
    entries: BTreeMap<String, Arc<str>>,
}

impl TableStore {
    pub fn new(entries: BTreeMap<String, Arc<str>>, digest: StateDigest) -> Self {
        Self { digest, entries }
    }

    /// The pre-serialized table entry for one project-relative path.
    pub fn lookup_json(&self, path: &str) -> Option<&str> {
        self.entries.get(path).map(|entry| &**entry)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Default for TableStore {
    fn default() -> Self {
        Self {
            digest: empty_table_digest(),
            entries: BTreeMap::new(),
        }
    }
}

/// One atlas source of a loaded tile set: the texture asset it binds and the
/// row-major grid that texture's `.meta` declared. Zero columns or rows means
/// the host did not know the grid; the renderer derives it from the texture
/// binding when it can.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileSetSourceEntry {
    /// Texture asset GUID the source names.
    pub texture: AssetGuid,
    /// Atlas grid columns of that texture; zero when unknown.
    pub columns: u32,
    /// Atlas grid rows of that texture; zero when unknown.
    pub rows: u32,
}

/// One atlas cell of a terrain definition: the source index and the grid
/// coordinates inside that source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainTileRef {
    /// Atlas source index in the tile set's source list.
    pub source: u8,
    /// Column inside the source grid.
    pub col: u8,
    /// Row inside the source grid.
    pub row: u8,
}

impl TerrainTileRef {
    /// The packed tile key (`1 + (source << 16 | row << 8 | col)`) this
    /// reference names, the same encoding `TileCells` uses.
    pub fn tile_key(self) -> u32 {
        1 + (u32::from(self.source) << 16 | u32::from(self.row) << 8 | u32::from(self.col))
    }
}

/// One terrain of a loaded tile set: its identity, display stack level,
/// collision flag and the 16 corner-mask slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainEntry {
    /// Terrain id written into `TerrainCells`; zero is never a terrain.
    pub id: u16,
    /// Display name from the `.tileset` file.
    pub name: String,
    /// Stack level; higher draws on top of lower levels.
    pub level: u16,
    /// Whether a cell holding this terrain blocks movement.
    pub blocking: bool,
    /// Display tile per corner mask `0..=15`; `None` draws nothing. Index zero
    /// is the empty mask and is never drawn.
    pub tiles: [Option<TerrainTileRef>; 16],
}

/// One loaded tile set as the simulation reads it: the pixel edge of its grid,
/// the packed solid cells of every atlas source, the terrain definitions and
/// the source bindings the renderer resolves atlas regions through.
///
/// A tile key (`TileCells`) is `1 + (source << 16 | row << 8 | col)`; the
/// solid set stores those packed triples directly (the tile key minus one),
/// so a collision query is one lookup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileSetEntry {
    /// Square tile edge in pixels declared by the `.tileset` file.
    pub tile_size: [u32; 2],
    /// Packed `source << 16 | row << 8 | col` solid cells.
    pub solid: BTreeSet<u32>,
    /// Atlas sources in tile-key source order.
    pub sources: Vec<TileSetSourceEntry>,
    /// Terrain definitions from the `.tileset` file, in file order.
    pub terrains: Vec<TerrainEntry>,
}

impl TileSetEntry {
    /// One packed solid cell key for a source index and grid coordinate.
    pub fn solid_key(source: u8, col: u8, row: u8) -> u32 {
        (u32::from(source) << 16) | (u32::from(row) << 8) | u32::from(col)
    }

    /// Whether a tile key names a solid cell of this tile set; zero is the
    /// empty cell and never solid.
    pub fn is_solid(&self, tile_key: u32) -> bool {
        tile_key != 0 && self.solid.contains(&(tile_key - 1))
    }

    /// The terrain definition with `id`, if this tile set declares one.
    pub fn terrain(&self, id: u16) -> Option<&TerrainEntry> {
        if id == 0 {
            return None;
        }
        self.terrains.iter().find(|terrain| terrain.id == id)
    }

    /// Whether the terrain `id` of this tile set blocks movement; an unknown
    /// or unset id never blocks.
    pub fn is_terrain_blocking(&self, id: u16) -> bool {
        self.terrain(id).is_some_and(|terrain| terrain.blocking)
    }
}

/// The loaded tile sets a session reads, as one world resource keyed by the
/// GUID of each `.tileset.meta` sidecar.
#[derive(Resource, Clone, Debug, Default)]
pub struct TileSetStore {
    entries: BTreeMap<AssetGuid, Arc<TileSetEntry>>,
}

impl TileSetStore {
    pub fn new(entries: BTreeMap<AssetGuid, Arc<TileSetEntry>>) -> Self {
        Self { entries }
    }

    /// The parsed tile set bound to `guid`.
    pub fn get(&self, guid: AssetGuid) -> Option<&TileSetEntry> {
        self.entries.get(&guid).map(|entry| &**entry)
    }

    /// Look up one tile layer's GUID text; malformed text or an unloaded set
    /// answers `None`.
    pub fn lookup_text(&self, guid_text: &str) -> Option<&TileSetEntry> {
        AssetGuid::parse(guid_text)
            .ok()
            .and_then(|guid| self.get(guid))
    }

    /// A copy a world can read: the host keeps updating its own store while a
    /// running world keeps the snapshot it entered with.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::save::script_digest;

    #[test]
    fn an_empty_store_has_the_empty_digest() {
        let store = TableStore::default();
        assert!(store.is_empty());
        assert_eq!(store.digest, empty_table_digest());
        assert_eq!(store.lookup_json("data/a.asset"), None);
        assert_eq!(empty_table_digest(), StateHasher::new().finish());
        assert_ne!(
            empty_table_digest(),
            script_digest(""),
            "the empty table digest is its own domain"
        );
        assert_eq!(
            table_entries_digest(std::iter::empty()),
            empty_table_digest()
        );
    }

    #[test]
    fn the_entries_digest_covers_paths_and_raw_bytes() {
        let one = table_entries_digest(std::iter::once(("data/a.asset", "a")));
        let again = table_entries_digest(std::iter::once(("data/a.asset", "a")));
        assert_eq!(one, again, "one input keeps one digest");
        assert_ne!(
            one,
            table_entries_digest(std::iter::once(("data/b.asset", "a"))),
            "the path is part of the digest"
        );
        assert_ne!(
            one,
            table_entries_digest(std::iter::once(("data/a.asset", "b"))),
            "the raw bytes are part of the digest"
        );
        assert_ne!(
            table_entries_digest(std::iter::once(("a", "b"))),
            table_entries_digest(std::iter::once(("ab", ""))),
            "write_str length prefixes keep pairs unambiguous"
        );
        let two = table_entries_digest([("a", "1"), ("b", "2")].into_iter());
        assert_eq!(
            two,
            table_entries_digest([("a", "1"), ("b", "2")].into_iter())
        );
        assert_ne!(
            two,
            table_entries_digest([("a", "12"), ("b", "")].into_iter()),
            "different splits with the same concatenation differ"
        );
    }

    #[test]
    fn a_store_looks_up_only_what_was_built_into_it() {
        let mut entries = BTreeMap::new();
        entries.insert(
            "data/demo.asset".to_owned(),
            Arc::from("{\"path\":\"data/demo.asset\"}"),
        );
        let digest = table_entries_digest(std::iter::once(("data/demo.asset", "raw")));
        let store = TableStore::new(entries, digest);
        assert!(!store.is_empty());
        assert_eq!(store.digest, digest);
        assert_eq!(
            store.lookup_json("data/demo.asset"),
            Some("{\"path\":\"data/demo.asset\"}")
        );
        assert_eq!(store.lookup_json("data/other.asset"), None);
    }

    #[test]
    fn a_tile_set_entry_answers_solid_keys_and_the_store_looks_up_guids() {
        let mut entry = TileSetEntry {
            tile_size: [16, 16],
            ..TileSetEntry::default()
        };
        entry.solid.insert(TileSetEntry::solid_key(0, 4, 0));
        entry.solid.insert(TileSetEntry::solid_key(1, 255, 255));
        assert!(entry.is_solid(1 + TileSetEntry::solid_key(0, 4, 0)));
        assert!(entry.is_solid(1 + TileSetEntry::solid_key(1, 255, 255)));
        assert!(!entry.is_solid(0), "the empty cell is never solid");
        assert!(!entry.is_solid(2), "an unlisted cell is not solid");

        let guid = AssetGuid::parse("0193c0de-0000-7000-8000-000000000001").expect("guid");
        let mut entries = BTreeMap::new();
        entries.insert(guid, Arc::new(entry));
        let store = TileSetStore::new(entries);
        assert_eq!(store.len(), 1);
        assert!(!store.is_empty());
        assert!(store.get(guid).is_some());
        assert!(
            store
                .lookup_text("0193C0DE-0000-7000-8000-000000000001")
                .is_some(),
            "GUID text is normalized before lookup"
        );
        assert!(store.lookup_text("not-a-guid").is_none());
        assert!(store
            .lookup_text("00000000-0000-0000-0000-000000000000")
            .is_none());
        assert!(TileSetStore::default().is_empty());
    }

    #[test]
    fn the_canonical_table_order_is_fixed_regardless_of_extra_order() {
        let table = DataTable {
            columns: vec![
                DataColumn {
                    name: "cost".to_owned(),
                    kind: DataColumnType::Number,
                },
                DataColumn {
                    name: "name".to_owned(),
                    kind: DataColumnType::String,
                },
                DataColumn {
                    name: "active".to_owned(),
                    kind: DataColumnType::Boolean,
                },
            ],
            rows: vec![DataRow {
                id: "arrow".to_owned(),
                values: vec![
                    ("cost".to_owned(), DataValue::Number(50.0)),
                    ("name".to_owned(), DataValue::String("Arrow".to_owned())),
                    ("active".to_owned(), DataValue::Boolean(true)),
                ],
            }],
            extra: [
                ("zeta".to_owned(), Value::from(2)),
                ("alpha".to_owned(), Value::from(1)),
            ]
            .into_iter()
            .collect(),
        };
        let text = serde_json::to_string(&table).expect("a table serializes");
        assert_eq!(
            text,
            "{\"format\":\"colina\",\"kind\":\"table\",\"version\":1,\"columns\":[{\"name\":\"cost\",\"type\":\"number\"},{\"name\":\"name\",\"type\":\"string\"},{\"name\":\"active\",\"type\":\"boolean\"}],\"rows\":[{\"id\":\"arrow\",\"cost\":50.0,\"name\":\"Arrow\",\"active\":true}],\"alpha\":1,\"zeta\":2}"
        );
    }
}
