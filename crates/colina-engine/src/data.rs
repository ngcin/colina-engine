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

use std::collections::BTreeMap;
use std::sync::Arc;

use bevy_ecs::prelude::Resource;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::Value;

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
