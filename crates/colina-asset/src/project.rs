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

pub fn parse_project(text: &str) -> Result<ProjectManifest, ProjectError> {
    let manifest: ProjectManifest =
        serde_json::from_str(text).map_err(|err| ProjectError::Json(err.to_string()))?;
    if manifest.format != PROJECT_FORMAT {
        return Err(ProjectError::WrongFormat(manifest.format));
    }
    if manifest.version != PROJECT_VERSION {
        return Err(ProjectError::UnsupportedVersion(manifest.version));
    }
    Ok(manifest)
}

pub fn write_project(manifest: &ProjectManifest) -> String {
    serde_json::to_string_pretty(manifest).unwrap_or_default()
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
    fn manifest_rejects_bad_input() {
        assert!(matches!(parse_project("[]"), Err(ProjectError::Json(_))));
        assert!(matches!(
            parse_project(r#"{"format":"lemon","version":1,"name":"x"}"#),
            Err(ProjectError::WrongFormat(_))
        ));
        assert!(matches!(
            parse_project(r#"{"format":"colina","version":2,"name":"x"}"#),
            Err(ProjectError::UnsupportedVersion(2))
        ));
    }
}
