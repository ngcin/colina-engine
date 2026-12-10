//! `project.cln`: the project manifest at the repository root.
//!
//! It identifies the project root and schema version. Assets are found by the
//! directory convention and the generated index, so no asset list lives here.
//! Unknown fields survive a load/save round trip.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Manifest file name at the project root.
pub const PROJECT_FILE: &str = "project.cln";
/// Root `format` field every colina data file carries.
pub const PROJECT_FORMAT: &str = "colina";
/// Manifest schema version.
pub const PROJECT_VERSION: u32 = 1;
/// Largest `project.cln` text a host may hand over, in bytes. The manifest is
/// a small root record; the bound keeps a hostile file from turning into a
/// large JSON tree.
pub const MAX_PROJECT_TEXT_BYTES: usize = 256 * 1024;

/// One parsed `project.cln`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub format: String,
    pub version: u32,
    pub name: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ProjectManifest {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            format: PROJECT_FORMAT.to_owned(),
            version: PROJECT_VERSION,
            name: name.into(),
            extra: Map::new(),
        }
    }
}

/// Why a manifest could not be read. External data: reported, never panicked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectError {
    Json(String),
    WrongFormat(String),
    UnsupportedVersion(u32),
}

impl std::fmt::Display for ProjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(err) => write!(f, "malformed {PROJECT_FILE} JSON: {err}"),
            Self::WrongFormat(format) => {
                write!(
                    f,
                    "{PROJECT_FILE} format is {format:?}, expected {PROJECT_FORMAT:?}"
                )
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                "{PROJECT_FILE} version {version} is not supported (expected {PROJECT_VERSION})"
            ),
        }
    }
}

impl std::error::Error for ProjectError {}

/// Parse one manifest. Like the `.meta` reader, the format and version gates
/// run on the raw JSON so a foreign file is named before any typed decode.
pub fn parse_project(text: &str) -> Result<ProjectManifest, ProjectError> {
    if text.len() > MAX_PROJECT_TEXT_BYTES {
        return Err(ProjectError::Json(format!(
            "the file is {} bytes (limit {MAX_PROJECT_TEXT_BYTES})",
            text.len()
        )));
    }
    let value: Value =
        serde_json::from_str(text).map_err(|err| ProjectError::Json(err.to_string()))?;
    match value.get("format").and_then(Value::as_str) {
        Some(PROJECT_FORMAT) => {}
        Some(other) => return Err(ProjectError::WrongFormat(other.to_owned())),
        None => {
            return Err(ProjectError::Json(
                "missing required field `format`".to_owned(),
            ));
        }
    }
    match value.get("version").and_then(Value::as_u64) {
        Some(version) if version == u64::from(PROJECT_VERSION) => {}
        Some(version) => {
            return Err(ProjectError::UnsupportedVersion(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        None => {
            return Err(ProjectError::Json(
                "missing required field `version`".to_owned(),
            ));
        }
    }
    serde_json::from_value(value).map_err(|err| ProjectError::Json(err.to_string()))
}

/// Serialize one manifest; first-party data, so serialization cannot fail and
/// a silently empty manifest would be worse than a loud one.
pub fn write_project(manifest: &ProjectManifest) -> String {
    serde_json::to_string_pretty(manifest).expect("serializing a manifest cannot fail")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn manifest_round_trip_keeps_unknown_fields() {
        let mut manifest = ProjectManifest::new("arena");
        manifest
            .extra
            .insert("asset_roots".to_owned(), json!(["assets"]));
        let text = write_project(&manifest);
        assert_eq!(parse_project(&text), Ok(manifest));
    }

    #[test]
    fn a_project_text_over_the_byte_cap_is_refused() {
        let over = " ".repeat(MAX_PROJECT_TEXT_BYTES + 1);
        let err = parse_project(&over).expect_err("an oversized manifest is refused");
        assert!(matches!(err, ProjectError::Json(_)), "{err:?}");
        assert!(
            err.to_string().contains(&format!(
                "the file is {} bytes (limit {MAX_PROJECT_TEXT_BYTES})",
                over.len()
            )),
            "{err}"
        );

        // The cap itself reaches the JSON reader: garbage at the limit is a
        // decode error, not the size gate.
        let at_limit = " ".repeat(MAX_PROJECT_TEXT_BYTES);
        let err = parse_project(&at_limit).expect_err("whitespace is not JSON");
        assert!(!err.to_string().contains("bytes (limit"), "{err}");
    }

    #[test]
    fn manifest_rejects_bad_input() {
        assert!(matches!(parse_project("[]"), Err(ProjectError::Json(_))));
        assert!(matches!(
            parse_project(r#"{"format":"lemon","version":1,"name":"x"}"#),
            Err(ProjectError::WrongFormat(_))
        ));
        // The format gate reads the raw JSON: a foreign manifest is named even
        // when fields the typed decode requires are missing.
        assert!(matches!(
            parse_project(r#"{"format":"lemon"}"#),
            Err(ProjectError::WrongFormat(_))
        ));
        assert!(matches!(
            parse_project(r#"{"format":"colina","version":2,"name":"x"}"#),
            Err(ProjectError::UnsupportedVersion(2))
        ));
    }
}
