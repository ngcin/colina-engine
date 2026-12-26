//! `.asset` data tables: strict parsing, canonical rewrite and the library a
//! host loads from project files.
//!
//! A table is external data. Parsing rejects the whole table on the first
//! problem — a missing or unknown root field, a duplicate JSON key anywhere
//! in the root, a column or row object, an out-of-range count or name, a row
//! whose key set is not exactly `id` plus the declared columns, or a cell of
//! the wrong type — and never panics. The canonical serializer writes the
//! fixed key order the data page keeps on disk, without relying on
//! `serde_json::Map` ordering.
//!
//! The crate is IO-free: a host reads the files and hands them to
//! [`TableLibrary`], which keeps the pre-serialized entry JSON a world reads
//! and the digest of the raw files it was built from.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use colina_engine::{
    empty_table_digest, table_entries_digest, DataColumn, DataColumnType, DataRow, DataTable,
    DataValue, StateDigest, TableStore,
};
pub use colina_engine::{TABLE_FORMAT, TABLE_VERSION};

use crate::meta::KIND_TABLE;

/// Longest accepted table path, in bytes.
pub const MAX_TABLE_PATH: usize = 1024;
/// Largest table text a host may hand over, in bytes. Rejected before
/// parsing so a hostile file cannot turn into a large JSON tree.
pub const MAX_TABLE_TEXT_BYTES: usize = 256 * 1024;
/// Columns a table may declare.
pub const MAX_TABLE_COLUMNS: usize = 64;
/// Rows a table may hold.
pub const MAX_TABLE_ROWS: usize = 4096;
/// Longest accepted column name or row id, in bytes.
pub const MAX_TABLE_NAME_BYTES: usize = 64;
/// Longest accepted string cell, in bytes.
pub const MAX_TABLE_STRING_BYTES: usize = 1024;

/// Why a table could not be parsed. Every variant is English user-facing
/// text; external file content never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TableError {
    /// The file is over the byte cap or is not valid JSON, including a
    /// duplicate JSON key in any root, column or row object.
    Json(String),
    WrongFormat(String),
    WrongKind(String),
    UnsupportedVersion(String),
    /// A column declaration is invalid; the message names the column index.
    Column {
        column: usize,
        message: String,
    },
    /// A row is invalid; the message names the row index and the column or
    /// key involved.
    Row {
        row: usize,
        message: String,
    },
    /// A root field is missing or of the wrong type.
    Field(String),
}

impl std::fmt::Display for TableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed .asset table JSON: {err}"),
            Self::WrongFormat(format) => {
                write!(
                    f,
                    ".asset table format is {format:?}, expected {TABLE_FORMAT:?}"
                )
            }
            Self::WrongKind(kind) => {
                write!(f, ".asset table kind is {kind:?}, expected {KIND_TABLE:?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                ".asset table version {version} is not supported (expected {TABLE_VERSION})"
            ),
            Self::Column { column, message } => write!(f, "column {column}: {message}"),
            Self::Row { row, message } => write!(f, "row {row}: {message}"),
            Self::Field(message) => write!(f, ".asset table field is invalid: {message}"),
        }
    }
}

impl std::error::Error for TableError {}

struct RawTable {
    format: Option<Value>,
    kind: Option<Value>,
    version: Option<Value>,
    columns: Option<Vec<RawColumn>>,
    rows: Option<Vec<RawRow>>,
    extra: BTreeMap<String, Value>,
}

struct RawColumn {
    name: Value,
    kind: Value,
}

struct RawRow {
    entries: Vec<(String, Value)>,
}

impl<'de> Deserialize<'de> for RawTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TableVisitor;

        impl<'de> Visitor<'de> for TableVisitor {
            type Value = RawTable;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a colina table object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut raw = RawTable {
                    format: None,
                    kind: None,
                    version: None,
                    columns: None,
                    rows: None,
                    extra: BTreeMap::new(),
                };
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate JSON key {key:?}")));
                    }
                    match key.as_str() {
                        "format" => raw.format = Some(map.next_value::<Value>()?),
                        "kind" => raw.kind = Some(map.next_value::<Value>()?),
                        "version" => raw.version = Some(map.next_value::<Value>()?),
                        "columns" => raw.columns = Some(map.next_value_seed(ColumnsSeed)?),
                        "rows" => raw.rows = Some(map.next_value_seed(RowsSeed)?),
                        _ => {
                            raw.extra.insert(key, map.next_value::<Value>()?);
                        }
                    }
                }
                Ok(raw)
            }
        }

        deserializer.deserialize_map(TableVisitor)
    }
}

struct ColumnsSeed;

impl<'de> DeserializeSeed<'de> for ColumnsSeed {
    type Value = Vec<RawColumn>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct ColumnsVisitor;

        impl<'de> Visitor<'de> for ColumnsVisitor {
            type Value = Vec<RawColumn>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an array of column objects")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut columns = Vec::new();
                while let Some(column) = seq.next_element_seed(ColumnSeed(columns.len()))? {
                    columns.push(column);
                }
                Ok(columns)
            }
        }

        deserializer.deserialize_seq(ColumnsVisitor)
    }
}

struct ColumnSeed(usize);

impl<'de> DeserializeSeed<'de> for ColumnSeed {
    type Value = RawColumn;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct ColumnVisitor(usize);

        impl<'de> Visitor<'de> for ColumnVisitor {
            type Value = RawColumn;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    formatter,
                    "column {}: an object with `name` and `type`",
                    self.0
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut name = None;
                let mut kind = None;
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "column {}: duplicate JSON key {key:?}",
                            self.0
                        )));
                    }
                    match key.as_str() {
                        "name" => name = Some(map.next_value::<Value>()?),
                        "type" => kind = Some(map.next_value::<Value>()?),
                        _ => {
                            return Err(de::Error::custom(format!(
                                "column {}: unknown key {key:?}, expected `name` and `type`",
                                self.0
                            )));
                        }
                    }
                }
                let name = name.ok_or_else(|| {
                    de::Error::custom(format!("column {}: missing key `name`", self.0))
                })?;
                let kind = kind.ok_or_else(|| {
                    de::Error::custom(format!("column {}: missing key `type`", self.0))
                })?;
                Ok(RawColumn { name, kind })
            }
        }

        deserializer.deserialize_map(ColumnVisitor(self.0))
    }
}

struct RowsSeed;

impl<'de> DeserializeSeed<'de> for RowsSeed {
    type Value = Vec<RawRow>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct RowsVisitor;

        impl<'de> Visitor<'de> for RowsVisitor {
            type Value = Vec<RawRow>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an array of row objects")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut rows = Vec::new();
                while let Some(row) = seq.next_element_seed(RowSeed(rows.len()))? {
                    rows.push(row);
                }
                Ok(rows)
            }
        }

        deserializer.deserialize_seq(RowsVisitor)
    }
}

struct RowSeed(usize);

impl<'de> DeserializeSeed<'de> for RowSeed {
    type Value = RawRow;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct RowVisitor(usize);

        impl<'de> Visitor<'de> for RowVisitor {
            type Value = RawRow;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "row {}: an object", self.0)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                let mut entries = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "row {}: duplicate JSON key {key:?}",
                            self.0
                        )));
                    }
                    let value: Value = map.next_value()?;
                    entries.push((key, value));
                }
                Ok(RawRow { entries })
            }
        }

        deserializer.deserialize_map(RowVisitor(self.0))
    }
}

/// Parse one `.asset` table file. Over-size input is refused before JSON
/// parsing; all structural and type checks reject the whole table with one
/// English error.
pub fn parse_table(text: &str) -> Result<DataTable, TableError> {
    if text.len() > MAX_TABLE_TEXT_BYTES {
        return Err(TableError::Json(format!(
            "the file is {} bytes (limit {MAX_TABLE_TEXT_BYTES})",
            text.len()
        )));
    }
    let raw: RawTable =
        serde_json::from_str(text).map_err(|err| TableError::Json(err.to_string()))?;

    match raw.format {
        Some(Value::String(format)) if format == TABLE_FORMAT => {}
        Some(Value::String(format)) => return Err(TableError::WrongFormat(format)),
        Some(other) => {
            return Err(TableError::Field(format!(
                "`format` must be a string, got {other}"
            )));
        }
        None => {
            return Err(TableError::Field(
                "missing required field `format`".to_owned(),
            ))
        }
    }
    match raw.kind {
        Some(Value::String(kind)) if kind == KIND_TABLE => {}
        Some(Value::String(kind)) => return Err(TableError::WrongKind(kind)),
        Some(other) => {
            return Err(TableError::Field(format!(
                "`kind` must be a string, got {other}"
            )));
        }
        None => {
            return Err(TableError::Field(
                "missing required field `kind`".to_owned(),
            ))
        }
    }
    match raw.version {
        Some(version) if version.as_u64() == Some(u64::from(TABLE_VERSION)) => {}
        Some(version) => return Err(TableError::UnsupportedVersion(version.to_string())),
        None => {
            return Err(TableError::Field(
                "missing required field `version`".to_owned(),
            ))
        }
    }

    let raw_columns = raw
        .columns
        .ok_or_else(|| TableError::Field("missing required field `columns`".to_owned()))?;
    if raw_columns.len() > MAX_TABLE_COLUMNS {
        return Err(TableError::Field(format!(
            "columns must hold 0..={MAX_TABLE_COLUMNS} entries, got {}",
            raw_columns.len()
        )));
    }
    let mut columns = Vec::with_capacity(raw_columns.len());
    let mut column_names = BTreeSet::new();
    for (column, raw_column) in raw_columns.into_iter().enumerate() {
        let name = match raw_column.name {
            Value::String(name) => name,
            other => {
                return Err(TableError::Column {
                    column,
                    message: format!("`name` must be a string, got {other}"),
                });
            }
        };
        if name.is_empty() || name.len() > MAX_TABLE_NAME_BYTES {
            return Err(TableError::Column {
                column,
                message: format!(
                    "name must be 1..={MAX_TABLE_NAME_BYTES} bytes, got {}",
                    name.len()
                ),
            });
        }
        if name == "id" {
            return Err(TableError::Column {
                column,
                message: "name \"id\" is reserved for the row id".to_owned(),
            });
        }
        if !column_names.insert(name.clone()) {
            return Err(TableError::Column {
                column,
                message: format!("duplicate column name {name:?}"),
            });
        }
        let kind = match raw_column.kind {
            Value::String(kind) => match kind.as_str() {
                "number" => DataColumnType::Number,
                "boolean" => DataColumnType::Boolean,
                "string" => DataColumnType::String,
                _ => {
                    return Err(TableError::Column {
                        column,
                        message: format!(
                            "unknown type {kind:?}: expected number, boolean or string"
                        ),
                    });
                }
            },
            other => {
                return Err(TableError::Column {
                    column,
                    message: format!("`type` must be a string, got {other}"),
                });
            }
        };
        columns.push(DataColumn { name, kind });
    }

    let raw_rows = raw
        .rows
        .ok_or_else(|| TableError::Field("missing required field `rows`".to_owned()))?;
    if raw_rows.len() > MAX_TABLE_ROWS {
        return Err(TableError::Field(format!(
            "rows must hold 0..={MAX_TABLE_ROWS} entries, got {}",
            raw_rows.len()
        )));
    }
    let column_of: BTreeMap<&str, usize> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| (column.name.as_str(), index))
        .collect();
    let mut seen_ids = BTreeSet::new();
    let mut rows = Vec::with_capacity(raw_rows.len());
    for (row, raw_row) in raw_rows.into_iter().enumerate() {
        let mut id: Option<String> = None;
        let mut values: Vec<Option<DataValue>> = vec![None; columns.len()];
        for (key, value) in raw_row.entries {
            if key == "id" {
                let Value::String(text) = value else {
                    return Err(TableError::Row {
                        row,
                        message: format!("`id` must be a string, got {value}"),
                    });
                };
                if text.is_empty() || text.len() > MAX_TABLE_NAME_BYTES {
                    return Err(TableError::Row {
                        row,
                        message: format!(
                            "id must be 1..={MAX_TABLE_NAME_BYTES} bytes, got {}",
                            text.len()
                        ),
                    });
                }
                id = Some(text);
                continue;
            }
            let Some(&column_index) = column_of.get(key.as_str()) else {
                return Err(TableError::Row {
                    row,
                    message: format!("unknown column {key:?}"),
                });
            };
            let column = &columns[column_index];
            values[column_index] = Some(parse_cell(row, &column.name, column.kind, value)?);
        }
        let Some(id) = id else {
            return Err(TableError::Row {
                row,
                message: "missing `id`".to_owned(),
            });
        };
        if !seen_ids.insert(id.clone()) {
            return Err(TableError::Row {
                row,
                message: format!("duplicate row id {id:?}"),
            });
        }
        let mut row_values = Vec::with_capacity(columns.len());
        for (index, column) in columns.iter().enumerate() {
            match values[index].take() {
                Some(value) => row_values.push((column.name.clone(), value)),
                None => {
                    return Err(TableError::Row {
                        row,
                        message: format!("missing column {:?}", column.name),
                    });
                }
            }
        }
        rows.push(DataRow {
            id,
            values: row_values,
        });
    }

    Ok(DataTable {
        columns,
        rows,
        extra: raw.extra,
    })
}

fn parse_cell(
    row: usize,
    column: &str,
    kind: DataColumnType,
    value: Value,
) -> Result<DataValue, TableError> {
    match (kind, value) {
        (DataColumnType::Number, Value::Number(number)) => {
            let Some(number) = number.as_f64().filter(|number| number.is_finite()) else {
                return Err(TableError::Row {
                    row,
                    message: format!("column {column:?} must be a finite number, got {number}"),
                });
            };
            Ok(DataValue::Number(if number == 0.0 { 0.0 } else { number }))
        }
        (DataColumnType::Number, other) => Err(TableError::Row {
            row,
            message: format!("column {column:?} must be a number, got {other}"),
        }),
        (DataColumnType::Boolean, Value::Bool(flag)) => Ok(DataValue::Boolean(flag)),
        (DataColumnType::Boolean, other) => Err(TableError::Row {
            row,
            message: format!("column {column:?} must be a boolean, got {other}"),
        }),
        (DataColumnType::String, Value::String(text)) => {
            if text.len() > MAX_TABLE_STRING_BYTES {
                return Err(TableError::Row {
                    row,
                    message: format!(
                        "column {column:?} string is {} bytes (limit {MAX_TABLE_STRING_BYTES})",
                        text.len()
                    ),
                });
            }
            Ok(DataValue::String(text))
        }
        (DataColumnType::String, other) => Err(TableError::Row {
            row,
            message: format!("column {column:?} must be a string, got {other}"),
        }),
    }
}

/// Serialize one table in its canonical form: fixed root, column and row key
/// order, two-space indentation and exactly one trailing newline.
pub fn write_table(table: &DataTable) -> String {
    let mut text =
        serde_json::to_string_pretty(table).expect("serializing a data table cannot fail");
    text.push('\n');
    text
}

/// Pre-serialized `{path, columns, rows}` JSON text cached in a [`TableStore`].
pub(crate) fn table_entry_json(path: &str, table: &DataTable) -> String {
    #[derive(Serialize)]
    struct TableEntryRef<'a> {
        path: &'a str,
        columns: &'a [DataColumn],
        rows: &'a [DataRow],
    }

    serde_json::to_string(&TableEntryRef {
        path,
        columns: &table.columns,
        rows: &table.rows,
    })
    .expect("serializing a data table entry cannot fail")
}

/// One table a host hands to the library: its project-relative path and the
/// raw file text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableEntry {
    pub path: String,
    pub text: String,
}

/// How one table stands after a load: what the library holds, or why not.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TableStatus {
    /// Project-relative path the table is keyed by.
    pub path: String,
    pub ok: bool,
    /// Rows of the table the library holds; 0 for a refused table.
    pub rows: u32,
    /// Why the table was refused.
    pub error: Option<String>,
}

/// The tables a host loaded: pre-serialized entries, the digest of the raw
/// files and the last load status. Host-owned like the clip library; a world
/// reads a [`TableStore`] snapshot, never this.
#[derive(Clone, Debug)]
pub struct TableLibrary {
    entries: BTreeMap<String, Arc<str>>,
    digest: StateDigest,
    status: Vec<TableStatus>,
}

impl Default for TableLibrary {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            digest: empty_table_digest(),
            status: Vec::new(),
        }
    }
}

impl TableLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the library with exactly `entries`. Entries sort by path
    /// (stable), so the status order and the winner of a duplicate path are
    /// deterministic: the first entry naming a path is parsed, later ones are
    /// refused as duplicates and never enter the library or the digest. A
    /// table that fails to parse is refused on its own; the rest of the
    /// library is still rebuilt.
    pub fn load(&mut self, entries: impl IntoIterator<Item = TableEntry>) -> &[TableStatus] {
        let mut entries: Vec<TableEntry> = entries.into_iter().collect();
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        let mut kept_entries = BTreeMap::new();
        let mut digest_entries: Vec<(String, String)> = Vec::new();
        let mut statuses = Vec::with_capacity(entries.len());
        let mut seen_paths = BTreeSet::new();
        for entry in entries {
            let TableEntry { path, text } = entry;
            if let Err(reason) = validate_table_path(&path) {
                statuses.push(TableStatus {
                    path,
                    ok: false,
                    rows: 0,
                    error: Some(reason),
                });
                continue;
            }
            if !seen_paths.insert(path.clone()) {
                statuses.push(TableStatus {
                    path: path.clone(),
                    ok: false,
                    rows: 0,
                    error: Some(format!(
                        "duplicate table path {path:?}; keeping the first entry"
                    )),
                });
                continue;
            }
            match parse_table(&text) {
                Ok(table) => {
                    let rows = table.rows.len() as u32;
                    let json = table_entry_json(&path, &table);
                    kept_entries.insert(path.clone(), Arc::from(json.as_str()));
                    digest_entries.push((path.clone(), text));
                    statuses.push(TableStatus {
                        path,
                        ok: true,
                        rows,
                        error: None,
                    });
                }
                Err(error) => {
                    statuses.push(TableStatus {
                        path,
                        ok: false,
                        rows: 0,
                        error: Some(error.to_string()),
                    });
                }
            }
        }
        self.digest = table_entries_digest(
            digest_entries
                .iter()
                .map(|(path, text)| (path.as_str(), text.as_str())),
        );
        self.entries = kept_entries;
        self.status = statuses;
        &self.status
    }

    /// Digest of the raw files the current library was built from.
    pub fn digest(&self) -> StateDigest {
        self.digest
    }

    /// The world-facing snapshot of the current library.
    pub fn snapshot(&self) -> TableStore {
        TableStore::new(self.entries.clone(), self.digest)
    }

    /// How every table of the last load stands, in path order.
    pub fn status(&self) -> &[TableStatus] {
        &self.status
    }

    /// `{"tables":[...],"errors":[...]}` JSON report of the last load.
    pub fn report(&self) -> String {
        #[derive(Serialize)]
        struct TableReport<'a> {
            tables: &'a [TableStatus],
            errors: Vec<&'a str>,
        }

        let report = TableReport {
            tables: &self.status,
            errors: self
                .status
                .iter()
                .filter_map(|status| status.error.as_deref())
                .collect(),
        };
        serde_json::to_string(&report).unwrap_or_else(|_| {
            r#"{"tables":[],"errors":["table report failed to serialize"]}"#.to_owned()
        })
    }
}

/// Whether `path` is a safe project-relative asset path: 1..=1024 bytes,
/// forward slashes only, no `..` segment and not absolute. The table library,
/// the scene library and a build manifest's scene keys share this rule.
pub fn validate_table_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.len() > MAX_TABLE_PATH {
        return Err(format!(
            "path must be 1..={MAX_TABLE_PATH} bytes, got {}",
            path.len()
        ));
    }
    if path.starts_with('/') {
        return Err(format!("path {path:?} must not start with `/`"));
    }
    if path.contains('\\') {
        return Err(format!("path {path:?} must not contain `\\`"));
    }
    if path.split('/').any(|segment| segment == "..") {
        return Err(format!("path {path:?} must not contain a `..` segment"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample() -> Value {
        json!({
            "format": "colina",
            "kind": "table",
            "version": 1,
            "columns": [
                {"name": "cost", "type": "number"},
                {"name": "name", "type": "string"},
                {"name": "active", "type": "boolean"}
            ],
            "rows": [
                {"id": "arrow", "cost": 50, "name": "Arrow", "active": true}
            ]
        })
    }

    fn mutated(mutate: impl FnOnce(&mut Value)) -> String {
        let mut table = sample();
        mutate(&mut table);
        table.to_string()
    }

    fn table_text(id: &str) -> String {
        format!(
            "{{\"format\":\"colina\",\"kind\":\"table\",\"version\":1,\"columns\":[],\"rows\":[{{\"id\":\"{id}\"}}]}}"
        )
    }

    const SAMPLE: &str = r#"{
  "rows": [
    { "splash": -0.0, "name": "箭塔", "cost": 50, "id": "arrow" }
  ],
  "zeta": 2,
  "columns": [
    { "type": "number", "name": "cost" },
    { "type": "string", "name": "name" },
    { "type": "number", "name": "splash" }
  ],
  "alpha": true,
  "kind": "table",
  "version": 1,
  "format": "colina"
}"#;

    const SAMPLE_CANONICAL: &str = "{\n  \"format\": \"colina\",\n  \"kind\": \"table\",\n  \"version\": 1,\n  \"columns\": [\n    {\n      \"name\": \"cost\",\n      \"type\": \"number\"\n    },\n    {\n      \"name\": \"name\",\n      \"type\": \"string\"\n    },\n    {\n      \"name\": \"splash\",\n      \"type\": \"number\"\n    }\n  ],\n  \"rows\": [\n    {\n      \"id\": \"arrow\",\n      \"cost\": 50.0,\n      \"name\": \"箭塔\",\n      \"splash\": 0.0\n    }\n  ],\n  \"alpha\": true,\n  \"zeta\": 2\n}\n";

    #[test]
    fn a_good_table_parses_utf8_zero_columns_and_normalizes_negative_zero() {
        let table = parse_table(SAMPLE).expect("the sample table parses");
        assert_eq!(
            table.columns,
            [
                DataColumn {
                    name: "cost".to_owned(),
                    kind: DataColumnType::Number
                },
                DataColumn {
                    name: "name".to_owned(),
                    kind: DataColumnType::String
                },
                DataColumn {
                    name: "splash".to_owned(),
                    kind: DataColumnType::Number
                }
            ]
        );
        assert_eq!(table.rows.len(), 1);
        assert_eq!(table.rows[0].id, "arrow");
        assert_eq!(
            table.rows[0].values,
            [
                ("cost".to_owned(), DataValue::Number(50.0)),
                ("name".to_owned(), DataValue::String("箭塔".to_owned())),
                ("splash".to_owned(), DataValue::Number(0.0)),
            ]
        );
        match table.rows[0].values[2].1 {
            DataValue::Number(number) => assert_eq!(number.to_bits(), 0, "-0 is +0"),
            ref other => panic!("expected a number, got {other:?}"),
        }
        assert_eq!(table.extra.get("alpha"), Some(&json!(true)));
        assert_eq!(table.extra.get("zeta"), Some(&json!(2)));

        let zero_columns = r#"{"columns":[],"format":"colina","kind":"table","rows":[{"id":"a"},{"id":"b"}],"version":1}"#;
        let table = parse_table(zero_columns).expect("a zero-column table parses");
        assert!(table.columns.is_empty());
        assert_eq!(table.rows.len(), 2);
        assert!(table.rows[0].values.is_empty());

        let unicode_column = r#"{"columns":[{"name":"列 名","type":"string"}],"format":"colina","kind":"table","rows":[{"id":"r","列 名":"值"}],"version":1}"#;
        assert!(
            parse_table(unicode_column).is_ok(),
            "column names carry no charset restriction"
        );
    }

    #[test]
    fn bad_tables_are_refused_whole() {
        let mut cases: Vec<(String, &str)> = Vec::new();
        let mut add = |text: String, needle: &'static str| cases.push((text, needle));

        add("not json".to_owned(), "malformed .asset table JSON");
        add(
            mutated(|t| t["format"] = json!("other")),
            "format is \"other\"",
        );
        add(mutated(|t| t["kind"] = json!("other")), "kind is \"other\"");
        add(mutated(|t| t["version"] = json!(2)), "version 2");
        add(mutated(|t| t["version"] = json!(1.0)), "version 1.0");
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("format");
            }),
            "missing required field `format`",
        );
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("kind");
            }),
            "missing required field `kind`",
        );
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("version");
            }),
            "missing required field `version`",
        );
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("columns");
            }),
            "missing required field `columns`",
        );
        add(
            mutated(|t| {
                t.as_object_mut().expect("object").remove("rows");
            }),
            "missing required field `rows`",
        );
        add(
            mutated(|t| t["columns"][0]["name"] = json!("")),
            "column 0: name must be 1..=64 bytes, got 0",
        );
        add(
            mutated(|t| t["columns"][0]["name"] = json!("a".repeat(MAX_TABLE_NAME_BYTES + 1))),
            "column 0: name must be 1..=64 bytes, got 65",
        );
        add(
            mutated(|t| t["columns"][0]["name"] = json!("id")),
            "name \"id\" is reserved",
        );
        add(
            mutated(|t| t["columns"][1]["name"] = json!("cost")),
            "duplicate column name \"cost\"",
        );
        add(
            mutated(|t| t["columns"][0]["extra"] = json!(1)),
            "column 0: unknown key \"extra\"",
        );
        add(
            mutated(|t| {
                t["columns"][0]
                    .as_object_mut()
                    .expect("column")
                    .remove("type");
            }),
            "column 0: missing key `type`",
        );
        add(
            mutated(|t| t["columns"][0]["type"] = json!("int")),
            "unknown type \"int\"",
        );
        add(
            mutated(|t| t["columns"][0]["type"] = json!(5)),
            "column 0: `type` must be a string",
        );
        add(
            mutated(|t| {
                let columns: Vec<Value> = (0..=MAX_TABLE_COLUMNS)
                    .map(|index| json!({"name": format!("c{index}"), "type": "number"}))
                    .collect();
                t["columns"] = Value::Array(columns);
                t["rows"] = json!([]);
            }),
            "columns must hold 0..=64 entries, got 65",
        );
        add(
            mutated(|t| t["rows"][0]["id"] = json!("")),
            "row 0: id must be 1..=64 bytes, got 0",
        );
        add(
            mutated(|t| t["rows"][0]["id"] = json!("a".repeat(MAX_TABLE_NAME_BYTES + 1))),
            "row 0: id must be 1..=64 bytes, got 65",
        );
        add(
            mutated(|t| t["rows"][0]["id"] = json!(5)),
            "row 0: `id` must be a string",
        );
        add(
            mutated(|t| {
                t["rows"][0].as_object_mut().expect("row").remove("id");
            }),
            "row 0: missing `id`",
        );
        add(
            mutated(|t| {
                t["rows"] = json!([
                    {"id": "a", "cost": 1, "name": "x", "active": true},
                    {"id": "a", "cost": 2, "name": "y", "active": false}
                ]);
            }),
            "row 1: duplicate row id \"a\"",
        );
        add(
            mutated(|t| {
                t["rows"][0].as_object_mut().expect("row").remove("cost");
            }),
            "row 0: missing column \"cost\"",
        );
        add(
            mutated(|t| t["rows"][0]["extra"] = json!(1)),
            "row 0: unknown column \"extra\"",
        );
        add(
            mutated(|t| t["rows"][0]["cost"] = json!("50")),
            "row 0: column \"cost\" must be a number",
        );
        add(
            mutated(|t| t["rows"][0]["active"] = json!(1)),
            "row 0: column \"active\" must be a boolean",
        );
        add(
            mutated(|t| t["rows"][0]["name"] = json!(7)),
            "row 0: column \"name\" must be a string",
        );
        add(
            mutated(|t| t["rows"][0]["name"] = json!("a".repeat(MAX_TABLE_STRING_BYTES + 1))),
            "row 0: column \"name\" string is 1025 bytes (limit 1024)",
        );
        add(
            mutated(|t| {
                let rows: Vec<Value> = (0..=MAX_TABLE_ROWS)
                    .map(|index| json!({"id": format!("r{index}")}))
                    .collect();
                t["columns"] = json!([]);
                t["rows"] = Value::Array(rows);
            }),
            "rows must hold 0..=4096 entries, got 4097",
        );
        add(
            format!("{} ", " ".repeat(MAX_TABLE_TEXT_BYTES)),
            "the file is 262145 bytes (limit 262144)",
        );
        add(
            r#"{"format":"colina","format":"colina","kind":"table","version":1,"columns":[],"rows":[]}"#
                .to_owned(),
            "duplicate JSON key \"format\"",
        );
        add(
            r#"{"format":"colina","kind":"table","version":1,"columns":[],"rows":[],"x":1,"x":2}"#
                .to_owned(),
            "duplicate JSON key \"x\"",
        );
        add(
            r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"a","name":"b","type":"number"}],"rows":[]}"#
                .to_owned(),
            "column 0: duplicate JSON key \"name\"",
        );
        add(
            r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"a","type":"number"}],"rows":[{"id":"r","a":1,"a":2}]}"#
                .to_owned(),
            "row 0: duplicate JSON key \"a\"",
        );
        add(
            r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"a","type":"number"}],"rows":[{"id":"r","id":"s","a":1}]}"#
                .to_owned(),
            "row 0: duplicate JSON key \"id\"",
        );
        add(
            r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"a","type":"number"}],"rows":[{"id":"r","a":1e400}]}"#
                .to_owned(),
            "number out of range",
        );

        for (text, needle) in cases {
            let error = parse_table(&text).expect_err("a bad table must be refused");
            let message = error.to_string();
            assert!(
                message.contains(needle),
                "{needle:?} not in {message:?} (input: {text:.120})"
            );
        }
    }

    #[test]
    fn the_canonical_rewrite_matches_the_fixed_key_order() {
        let table = parse_table(SAMPLE).expect("the sample parses");
        let canonical = write_table(&table);
        assert_eq!(canonical, SAMPLE_CANONICAL);
        assert!(
            canonical.ends_with("}\n") && !canonical.ends_with("\n\n"),
            "exactly one trailing newline"
        );
        assert_eq!(
            write_table(&parse_table(&canonical).expect("the canonical text parses")),
            canonical,
            "a canonical rewrite is a fixed point"
        );

        let zero = parse_table(
            r#"{"rows":[{"id":"a"}],"columns":[],"format":"colina","kind":"table","version":1}"#,
        )
        .expect("zero columns parses");
        assert_eq!(
            write_table(&zero),
            "{\n  \"format\": \"colina\",\n  \"kind\": \"table\",\n  \"version\": 1,\n  \"columns\": [],\n  \"rows\": [\n    {\n      \"id\": \"a\"\n    }\n  ]\n}\n"
        );
    }

    #[test]
    fn the_entry_json_has_the_path_columns_rows_key_order() {
        let table = parse_table(SAMPLE).expect("the sample parses");
        assert_eq!(
            table_entry_json("data/demo.asset", &table),
            r#"{"path":"data/demo.asset","columns":[{"name":"cost","type":"number"},{"name":"name","type":"string"},{"name":"splash","type":"number"}],"rows":[{"id":"arrow","cost":50.0,"name":"箭塔","splash":0.0}]}"#
        );
    }

    #[test]
    fn the_library_loads_valid_tables_and_reports_sorted_status() {
        let raw_a = table_text("a");
        let raw_b = table_text("b");
        let mut library = TableLibrary::new();
        let entries = vec![
            TableEntry {
                path: "data/b.asset".to_owned(),
                text: raw_b.clone(),
            },
            TableEntry {
                path: "data/a.asset".to_owned(),
                text: raw_a.clone(),
            },
        ];
        let status = library.load(entries);
        assert_eq!(status.len(), 2);
        assert_eq!(
            (status[0].path.as_str(), status[0].ok, status[0].rows),
            ("data/a.asset", true, 1)
        );
        assert!(status[0].error.is_none());
        assert_eq!(
            (status[1].path.as_str(), status[1].ok, status[1].rows),
            ("data/b.asset", true, 1)
        );
        assert!(status[1].error.is_none());
        assert_eq!(
            library.digest(),
            table_entries_digest(
                [
                    ("data/a.asset", raw_a.as_str()),
                    ("data/b.asset", raw_b.as_str())
                ]
                .into_iter()
            )
        );
        let snapshot = library.snapshot();
        assert!(!snapshot.is_empty());
        assert_eq!(snapshot.digest, library.digest());
        let expected_a =
            table_entry_json("data/a.asset", &parse_table(&raw_a).expect("raw_a parses"));
        assert_eq!(
            snapshot.lookup_json("data/a.asset"),
            Some(expected_a.as_str())
        );
        assert_eq!(snapshot.lookup_json("data/missing.asset"), None);

        let report: Value = serde_json::from_str(&library.report()).expect("report is JSON");
        assert_eq!(report["tables"][0]["path"], json!("data/a.asset"));
        assert_eq!(report["tables"][0]["ok"], json!(true));
        assert_eq!(report["tables"][0]["rows"], json!(1));
        assert!(report["tables"][0]["error"].is_null());
        assert_eq!(report["errors"], json!([]));
    }

    #[test]
    fn the_library_isolates_bad_tables_and_duplicate_paths() {
        let good = table_text("a");
        let good_again = format!("{good}\n");
        let long_path = "a".repeat(MAX_TABLE_PATH + 1);
        let mut library = TableLibrary::default();
        let entries = vec![
            TableEntry {
                path: "data/good.asset".to_owned(),
                text: good.clone(),
            },
            TableEntry {
                path: "data/bad.asset".to_owned(),
                text: "not json".to_owned(),
            },
            TableEntry {
                path: "data/good.asset".to_owned(),
                text: good_again.clone(),
            },
            TableEntry {
                path: "data/win\\path.asset".to_owned(),
                text: good.clone(),
            },
            TableEntry {
                path: "data/../escape.asset".to_owned(),
                text: good.clone(),
            },
            TableEntry {
                path: "/abs.asset".to_owned(),
                text: good.clone(),
            },
            TableEntry {
                path: String::new(),
                text: good.clone(),
            },
            TableEntry {
                path: long_path.clone(),
                text: good.clone(),
            },
        ];
        let status = library.load(entries);
        assert_eq!(status.len(), 8);
        assert!(
            status.windows(2).all(|pair| pair[0].path <= pair[1].path),
            "status rows sort by path"
        );
        let by_path = |path: &str| {
            status
                .iter()
                .filter(|row| row.path == path)
                .collect::<Vec<_>>()
        };
        assert_eq!(by_path("").len(), 1);
        assert!(!by_path("")[0].ok);
        assert!(by_path("")[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("path must be 1..=1024 bytes, got 0"));
        assert!(by_path("/abs.asset")[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("must not start with `/`"));
        assert!(by_path("data/../escape.asset")[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("`..` segment"));
        assert!(by_path("data/win\\path.asset")[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("must not contain `\\`"));
        assert!(by_path(&long_path)[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("1024"));
        assert!(!by_path("data/bad.asset")[0].ok);
        assert!(by_path("data/bad.asset")[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("malformed .asset table JSON"));

        let good_rows = by_path("data/good.asset");
        assert_eq!(good_rows.len(), 2);
        assert!(good_rows[0].ok && good_rows[0].rows == 1);
        assert!(!good_rows[1].ok);
        assert!(good_rows[1]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("duplicate table path \"data/good.asset\""));

        let snapshot = library.snapshot();
        assert!(!snapshot.is_empty());
        assert!(snapshot.lookup_json("data/bad.asset").is_none());
        assert!(snapshot.lookup_json("data/good.asset").is_some());
        let expected_digest =
            table_entries_digest(std::iter::once(("data/good.asset", good.as_str())));
        assert_eq!(
            library.digest(),
            expected_digest,
            "refused entries and duplicates stay out of the digest"
        );
        assert_ne!(
            library.digest(),
            table_entries_digest(std::iter::once(("data/good.asset", good_again.as_str()))),
            "the duplicate's bytes are not the kept bytes"
        );

        let report: Value = serde_json::from_str(&library.report()).expect("report is JSON");
        let errors = report["errors"].as_array().expect("errors is an array");
        assert_eq!(errors.len(), 7, "every refused entry contributes one error");
        assert!(errors
            .iter()
            .all(|error| error.as_str().is_some_and(|text| !text.is_empty())));

        let status = library.load([TableEntry {
            path: "data/next.asset".to_owned(),
            text: good,
        }]);
        assert_eq!(status.len(), 1);
        assert!(status[0].ok);
        assert!(
            library.snapshot().lookup_json("data/good.asset").is_none(),
            "a new load drops tables no longer listed"
        );
    }

    #[test]
    fn the_library_digest_is_empty_when_empty_and_covers_path_and_raw_bytes() {
        let mut empty = TableLibrary::default();
        assert_eq!(empty.digest(), empty_table_digest());
        assert!(empty.snapshot().is_empty());
        assert_eq!(empty.snapshot().digest, empty_table_digest());
        assert_eq!(empty.report(), r#"{"tables":[],"errors":[]}"#);
        assert!(empty.load(std::iter::empty()).is_empty());
        assert_eq!(empty.digest(), empty_table_digest());

        let text = table_text("a");
        let digest_of = |path: &str, raw: &str| {
            let mut library = TableLibrary::default();
            library.load([TableEntry {
                path: path.to_owned(),
                text: raw.to_owned(),
            }]);
            library.digest()
        };
        let base = digest_of("data/a.asset", &text);
        assert_ne!(base, empty_table_digest());
        assert_ne!(
            base,
            digest_of("data/b.asset", &text),
            "the path is part of the digest"
        );
        assert_ne!(
            base,
            digest_of("data/a.asset", &format!("{text}\n")),
            "different raw bytes for the same path yield another digest"
        );
        assert_eq!(base, digest_of("data/a.asset", &text));
    }
}
