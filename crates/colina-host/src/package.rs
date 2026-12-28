//! Build manifest parsing and validation.
//!
//! A build manifest is external data: malformed rows are reported and skipped
//! one at a time, while a bad root field or one of the three required file
//! references ends the boot with an English error.

use serde_json::Value;

/// Which shell the manifest was built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestKind {
    Web,
    Desktop,
}

/// One relative file reference in a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRef {
    pub file: String,
}

/// The project identity used for saves and the window title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRef {
    pub name: String,
}

/// One index row: a key and its metadata text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRow {
    pub key: String,
    pub meta: String,
}

/// One guid-addressed file row used by textures and audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuidFileRow {
    pub guid: String,
    pub key: String,
    pub file: String,
}

/// One pack row naming a guid list and the baked file that holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackRow {
    pub guids: Vec<String>,
    pub file: String,
}

/// One text payload row used by clips, tables and sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRow {
    pub key: String,
    pub guid: String,
    pub text: String,
}

/// One packaged project scene: its project-relative key and the package file
/// that holds the `.scene` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneRow {
    pub key: String,
    pub file: String,
}

/// The normalized build manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildManifest {
    pub kind: ManifestKind,
    pub engine: Option<String>,
    pub project: Option<ProjectRef>,
    pub entry_scene: FileRef,
    pub script: FileRef,
    pub font: FileRef,
    pub index: Vec<IndexRow>,
    pub textures: Vec<GuidFileRow>,
    pub packs: Vec<PackRow>,
    pub clips: Vec<TextRow>,
    pub tables: Vec<TextRow>,
    pub prefabs: Vec<TextRow>,
    pub tilesets: Vec<TextRow>,
    pub sets: Vec<TextRow>,
    pub scenes: Vec<SceneRow>,
    pub audio: Vec<GuidFileRow>,
}

/// Result of validating one manifest: the normalized manifest when no fatal
/// field failed, the fatal lines, and the per-row and project warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestCheck {
    pub manifest: Option<BuildManifest>,
    pub fatal: Vec<String>,
    pub errors: Vec<String>,
}

/// Parse and validate manifest JSON text. Non-JSON is an `Err`; a JSON value
/// with bad fields is a `ManifestCheck` with its fatal lines.
pub fn parse_manifest(text: &str) -> Result<ManifestCheck, String> {
    let raw: Value = serde_json::from_str(text)
        .map_err(|error| format!("manifest is not valid JSON: {error}"))?;
    Ok(validate_manifest(&raw))
}

/// True when `value` is a safe relative file reference: no protocol or host,
/// no backslash, no leading `/`, and no `..` segment after one percent decode.
/// A malformed escape or decoded bytes that are not valid UTF-8 are refused.
pub fn is_safe_file_ref(value: &str) -> bool {
    if value.is_empty() {
        return false;
    }
    if has_protocol(value) {
        return false;
    }
    if value.starts_with("//") {
        return false;
    }
    if value.contains('\\') {
        return false;
    }
    let Some(decoded) = percent_decode(value) else {
        return false;
    };
    if decoded.contains('\\') {
        return false;
    }
    if decoded.starts_with('/') {
        return false;
    }
    if decoded.split('/').any(|segment| segment == "..") {
        return false;
    }
    true
}

/// Validate one build manifest value. Root fields and the entry scene,
/// script and font are fatal; each asset row is checked alone, so a bad row
/// costs that row and nothing else.
pub fn validate_manifest(raw: &Value) -> ManifestCheck {
    let mut errors = Vec::new();
    let Some(root) = raw.as_object() else {
        return ManifestCheck {
            manifest: None,
            fatal: vec!["manifest: root must be a JSON object".to_owned()],
            errors,
        };
    };

    let mut fatal = Vec::new();
    if root.get("format").and_then(Value::as_str) != Some("colina") {
        fatal.push("manifest format must be \"colina\"".to_owned());
    }
    let mut kind = None;
    match root.get("kind").and_then(Value::as_str) {
        Some("web") => kind = Some(ManifestKind::Web),
        Some("desktop") => kind = Some(ManifestKind::Desktop),
        _ => fatal.push("manifest kind must be \"web\" or \"desktop\"".to_owned()),
    }
    if root.get("version").and_then(Value::as_f64) != Some(1.0) {
        fatal.push("manifest version must be 1".to_owned());
    }
    let entry_scene = file_row(root.get("entryScene"), "entryScene", &mut fatal);
    let script = file_row(root.get("script"), "script", &mut fatal);
    let font = file_row(root.get("font"), "font", &mut fatal);
    if !fatal.is_empty() {
        return ManifestCheck {
            manifest: None,
            fatal,
            errors,
        };
    }
    let (Some(kind), Some(entry_scene), Some(script), Some(font)) =
        (kind, entry_scene, script, font)
    else {
        return ManifestCheck {
            manifest: None,
            fatal,
            errors,
        };
    };

    let project = root
        .get("project")
        .and_then(Value::as_object)
        .and_then(|project| project.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .map(|name| ProjectRef {
            name: name.to_owned(),
        });
    if project.is_none() {
        errors.push(
            "manifest project.name: missing or not a string, saves are disabled for this run"
                .to_owned(),
        );
    }

    let manifest = BuildManifest {
        kind,
        engine: root
            .get("engine")
            .and_then(Value::as_str)
            .map(str::to_owned),
        project,
        entry_scene,
        script,
        font,
        index: rows(root.get("index"), "index", &mut errors, index_row),
        textures: rows(root.get("textures"), "textures", &mut errors, guid_file_row),
        packs: rows(root.get("packs"), "packs", &mut errors, pack_row),
        clips: rows(root.get("clips"), "clips", &mut errors, text_row),
        tables: rows(root.get("tables"), "tables", &mut errors, text_row),
        prefabs: rows(root.get("prefabs"), "prefabs", &mut errors, text_row),
        tilesets: rows(root.get("tilesets"), "tilesets", &mut errors, text_row),
        sets: rows(root.get("sets"), "sets", &mut errors, text_row),
        scenes: rows(root.get("scenes"), "scenes", &mut errors, scene_row),
        audio: rows(root.get("audio"), "audio", &mut errors, guid_file_row),
    };
    ManifestCheck {
        manifest: Some(manifest),
        fatal: Vec::new(),
        errors,
    }
}

fn has_protocol(value: &str) -> bool {
    let mut bytes = value.bytes();
    match bytes.next() {
        Some(first) if first.is_ascii_alphabetic() => {}
        _ => return false,
    }
    for byte in bytes {
        if byte == b':' {
            return true;
        }
        if !(byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'.' | b'-')) {
            return false;
        }
    }
    false
}

fn percent_decode(value: &str) -> Option<String> {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len() {
                return None;
            }
            let high = hex_value(bytes[index + 1])?;
            let low = hex_value(bytes[index + 2])?;
            out.push((high << 4) | low);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn file_row(value: Option<&Value>, field: &str, fatal: &mut Vec<String>) -> Option<FileRef> {
    let Some(row) = value.and_then(Value::as_object) else {
        fatal.push(format!("manifest {field}: missing or not an object"));
        return None;
    };
    let Some(file) = safe_file(row.get("file")) else {
        fatal.push(format!("manifest {field}.file: not a safe relative path"));
        return None;
    };
    Some(FileRef {
        file: file.to_owned(),
    })
}

fn rows<T>(
    value: Option<&Value>,
    field: &str,
    errors: &mut Vec<String>,
    validate: impl Fn(&Value) -> Option<T>,
) -> Vec<T> {
    let Some(value) = value else {
        return Vec::new();
    };
    let Some(rows) = value.as_array() else {
        errors.push(format!("manifest {field}: not an array, skipped"));
        return Vec::new();
    };
    let mut out = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match validate(row) {
            Some(kept) => out.push(kept),
            None => errors.push(format!("manifest {field}[{index}]: skipped, malformed row")),
        }
    }
    out
}

fn non_empty_str(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}

fn safe_file(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|value| is_safe_file_ref(value))
}

fn index_row(row: &Value) -> Option<IndexRow> {
    let row = row.as_object()?;
    let key = non_empty_str(row.get("key"))?;
    let meta = row.get("meta")?.as_str()?;
    Some(IndexRow {
        key: key.to_owned(),
        meta: meta.to_owned(),
    })
}

fn guid_file_row(row: &Value) -> Option<GuidFileRow> {
    let row = row.as_object()?;
    let guid = non_empty_str(row.get("guid"))?;
    let key = non_empty_str(row.get("key"))?;
    let file = safe_file(row.get("file"))?;
    Some(GuidFileRow {
        guid: guid.to_owned(),
        key: key.to_owned(),
        file: file.to_owned(),
    })
}

fn pack_row(row: &Value) -> Option<PackRow> {
    let row = row.as_object()?;
    let guids_value = row.get("guids")?.as_array()?;
    if guids_value.is_empty() {
        return None;
    }
    let mut guids = Vec::with_capacity(guids_value.len());
    for guid in guids_value {
        let guid = guid.as_str()?;
        if guid.is_empty() {
            return None;
        }
        guids.push(guid.to_owned());
    }
    let file = safe_file(row.get("file"))?;
    Some(PackRow {
        guids,
        file: file.to_owned(),
    })
}

fn text_row(row: &Value) -> Option<TextRow> {
    let row = row.as_object()?;
    let key = non_empty_str(row.get("key"))?;
    let guid = non_empty_str(row.get("guid"))?;
    let text = row.get("text")?.as_str()?;
    Some(TextRow {
        key: key.to_owned(),
        guid: guid.to_owned(),
        text: text.to_owned(),
    })
}

fn scene_row(row: &Value) -> Option<SceneRow> {
    let row = row.as_object()?;
    let key = row.get("key")?.as_str()?;
    if colina_asset::validate_table_path(key).is_err() {
        return None;
    }
    let file = safe_file(row.get("file"))?;
    Some(SceneRow {
        key: key.to_owned(),
        file: file.to_owned(),
    })
}
