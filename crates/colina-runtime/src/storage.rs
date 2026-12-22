//! Save and preference storage: the on-disk store under the user data root
//! (`saves/slot-<n>.cln`, `saves/index.json`, `prefs.json`) with the editor's
//! byte formats, and the in-memory table as the fallback. Every disk file is
//! external data: damage is one English stderr line and an empty table, never
//! a panic. The file system sits behind `StoreIo` so the rules are unit-tested
//! without real IO; `FsIo` is the production adapter over `std::fs`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use colina_binding::app::{valid_prefs_key, PrefValue, PrefWrite, SaveSlotInfo};
use serde_json::Value;

/// Slot range the script surface uses.
const SAVE_SLOT_MIN: u32 = 1;
const SAVE_SLOT_MAX: u32 = 8;
/// Longest save label in bytes.
const SAVE_MAX_LABEL_BYTES: usize = 64;
/// One save body cap, the same 32 MiB the binary asset reads use.
const SAVE_MAX_BODY_BYTES: u64 = 32 * 1024 * 1024;
/// Longest index file read; a damaged or hostile file is bounded before read.
const SAVE_MAX_INDEX_BYTES: u64 = 64 * 1024;
const SAVE_DIR: &str = "saves";
const SAVE_INDEX_FILE: &str = "index.json";
const SAVE_FORMAT: &str = "colina";
const SAVE_INDEX_VERSION: u64 = 1;

/// Longest key in bytes; the pattern below already caps its length.
const PREFS_MAX_KEY_BYTES: usize = 64;
/// Longest text value in UTF-8 bytes.
const PREFS_MAX_VALUE_BYTES: usize = 256;
/// Most keys one table may hold.
const PREFS_MAX_ENTRIES: usize = 64;
/// Whole-file cap, checked before the text is parsed.
const PREFS_MAX_FILE_BYTES: u64 = 64 * 1024;
const PREFS_FILE: &str = "prefs.json";
const PREFS_FORMAT: &str = "colina";
const PREFS_VERSION: u64 = 1;

/// The file system the two stores need; tests inject a recorder.
pub(crate) trait StoreIo {
    fn size(&self, path: &Path) -> Result<Option<u64>, String>;
    fn read_bytes(&self, path: &Path) -> Result<Vec<u8>, String>;
    fn read_text(&self, path: &Path) -> Result<String, String>;
    fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String>;
    fn sync(&mut self, path: &Path) -> Result<(), String>;
    fn rename(&mut self, from: &Path, to: &Path) -> Result<(), String>;
    fn copy(&mut self, from: &Path, to: &Path) -> Result<(), String>;
    fn mkdir(&mut self, path: &Path) -> Result<(), String>;
}

/// The production adapter over `std::fs`.
pub(crate) struct FsIo;

impl StoreIo for FsIo {
    fn size(&self, path: &Path) -> Result<Option<u64>, String> {
        match std::fs::metadata(path) {
            Ok(metadata) => Ok(Some(metadata.len())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    fn read_bytes(&self, path: &Path) -> Result<Vec<u8>, String> {
        std::fs::read(path).map_err(|error| error.to_string())
    }

    fn read_text(&self, path: &Path) -> Result<String, String> {
        std::fs::read_to_string(path).map_err(|error| error.to_string())
    }

    fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        std::fs::write(path, bytes).map_err(|error| error.to_string())
    }

    fn sync(&mut self, path: &Path) -> Result<(), String> {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())
    }

    fn rename(&mut self, from: &Path, to: &Path) -> Result<(), String> {
        std::fs::rename(from, to).map_err(|error| error.to_string())
    }

    fn copy(&mut self, from: &Path, to: &Path) -> Result<(), String> {
        std::fs::copy(from, to)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn mkdir(&mut self, path: &Path) -> Result<(), String> {
        std::fs::create_dir_all(path).map_err(|error| error.to_string())
    }
}

/// `path` with a suffix appended to its last component (`.bak`, `.tmp`).
fn suffixed(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Backup, tmp, sync, rename: the editor's atomic write, step for step.
pub(crate) fn atomic_write(io: &mut dyn StoreIo, path: &Path, bytes: &[u8]) -> Result<(), String> {
    let existing = io
        .size(path)
        .map_err(|reason| format!("cannot read {}: {reason}", path.display()))?;
    if existing.is_some() {
        let backup = suffixed(path, ".bak");
        io.copy(path, &backup)
            .map_err(|reason| format!("backup {} failed: {reason}", backup.display()))?;
    }
    let tmp = suffixed(path, ".tmp");
    io.write(&tmp, bytes)
        .map_err(|reason| format!("write {} failed: {reason}", tmp.display()))?;
    io.sync(&tmp)
        .map_err(|reason| format!("sync {} failed: {reason}", tmp.display()))?;
    io.rename(&tmp, path)
        .map_err(|reason| format!("rename {} failed: {reason}", tmp.display()))?;
    Ok(())
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The per-project directory segment under the user data root: a name of at
/// most 64 bytes of `[A-Za-z0-9_-]` verbatim, anything else
/// `game-<FNV-1a 64 of the UTF-8 name, 16 lowercase hex>`. The hash is fixed:
/// changing it would lose every existing save folder.
pub(crate) fn data_segment(name: &str) -> String {
    let safe = !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'));
    if safe {
        return name.to_owned();
    }
    let mut hash = FNV_OFFSET_BASIS;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("game-{hash:016x}")
}

/// User data root for a macOS host: `$HOME/Library/Application Support/colina`.
#[allow(dead_code)]
pub(crate) fn macos_user_root(home: Option<&str>) -> Result<PathBuf, String> {
    match home {
        Some(home) if !home.is_empty() => Ok(Path::new(home)
            .join("Library")
            .join("Application Support")
            .join("colina")),
        _ => Err("HOME is not set".to_owned()),
    }
}

/// User data root for a Windows host: `%APPDATA%\colina`, else
/// `%USERPROFILE%\AppData\Roaming\colina`.
#[allow(dead_code)]
pub(crate) fn windows_user_root(
    appdata: Option<&str>,
    userprofile: Option<&str>,
) -> Result<PathBuf, String> {
    if let Some(appdata) = appdata.filter(|value| !value.is_empty()) {
        return Ok(Path::new(appdata).join("colina"));
    }
    if let Some(userprofile) = userprofile.filter(|value| !value.is_empty()) {
        return Ok(Path::new(userprofile)
            .join("AppData")
            .join("Roaming")
            .join("colina"));
    }
    Err("APPDATA is not set".to_owned())
}

/// The user data root: `--user-dir` when given, else the platform root
/// (`$HOME/Library/Application Support/colina` on macOS, `%APPDATA%\colina`
/// on Windows).
fn user_data_root(user_dir: Option<&Path>, home: Option<&str>) -> Result<PathBuf, String> {
    if let Some(dir) = user_dir {
        return Ok(dir.to_path_buf());
    }
    #[cfg(target_os = "windows")]
    {
        let _ = home;
        let appdata = std::env::var("APPDATA").ok();
        let userprofile = std::env::var("USERPROFILE").ok();
        windows_user_root(appdata.as_deref(), userprofile.as_deref())
    }
    #[cfg(not(target_os = "windows"))]
    {
        macos_user_root(home)
    }
}

/// The data directory for one project: `<user data root>/<segment>`.
/// `Ok(None)` when the project has no name, which keeps saves in memory.
pub(crate) fn storage_root(
    project_name: Option<&str>,
    user_dir: Option<&Path>,
    home: Option<&str>,
) -> Result<Option<PathBuf>, String> {
    let Some(name) = project_name.filter(|name| !name.is_empty()) else {
        return Ok(None);
    };
    let root = user_data_root(user_dir, home)?;
    Ok(Some(root.join(data_segment(name))))
}

/// The store the package pump talks to: the in-memory table or the on-disk one.
pub(crate) trait Storage {
    /// The slot table in ascending slot order.
    fn list(&self) -> Vec<SaveSlotInfo>;
    /// One slot's bytes; an empty slot is an English error.
    fn read(&self, slot: u32) -> Result<Vec<u8>, String>;
    /// Store one slot and return the confirmed slot table.
    fn write(&mut self, slot: u32, label: String, bytes: Vec<u8>) -> Vec<SaveSlotInfo>;
    /// Merge preference writes into the table (the last write per key wins)
    /// and return the table in ascending key order.
    fn write_prefs(&mut self, requests: Vec<PrefWrite>) -> Vec<PrefWrite>;
    /// The current preferences table in ascending key order.
    fn prefs_table(&self) -> Vec<PrefWrite>;
}

/// Saves and preferences kept in memory for one process: a slot table keyed by
/// slot number and a merged preferences table keyed in ascending order.
pub(crate) struct MemoryStorage {
    slots: BTreeMap<u32, (String, Vec<u8>)>,
    prefs: Vec<PrefWrite>,
}

impl Default for MemoryStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryStorage {
    pub(crate) fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
            prefs: Vec::new(),
        }
    }
}

impl Storage for MemoryStorage {
    fn list(&self) -> Vec<SaveSlotInfo> {
        self.slots
            .iter()
            .map(|(slot, (label, _))| SaveSlotInfo {
                slot: *slot,
                label: label.clone(),
            })
            .collect()
    }

    fn read(&self, slot: u32) -> Result<Vec<u8>, String> {
        match self.slots.get(&slot) {
            Some((_, bytes)) => Ok(bytes.clone()),
            None => Err(format!("save slot {slot} is empty")),
        }
    }

    fn write(&mut self, slot: u32, label: String, bytes: Vec<u8>) -> Vec<SaveSlotInfo> {
        self.slots.insert(slot, (label, bytes));
        self.list()
    }

    fn write_prefs(&mut self, requests: Vec<PrefWrite>) -> Vec<PrefWrite> {
        for write in requests {
            match self.prefs.iter_mut().find(|row| row.key == write.key) {
                Some(row) => row.value = write.value,
                None => self.prefs.push(write),
            }
        }
        self.prefs.sort_by(|a, b| a.key.cmp(&b.key));
        self.prefs.clone()
    }

    fn prefs_table(&self) -> Vec<PrefWrite> {
        self.prefs.clone()
    }
}

/// One read of the on-disk index: the labels when readable, and the reason
/// for the one error line when not.
struct IndexRead {
    labels: BTreeMap<u32, String>,
    error: Option<String>,
}

/// Saves and preferences on disk under `<root>/`: `saves/slot-<n>.cln`,
/// `saves/index.json` and `prefs.json`, byte-for-byte the editor's formats.
pub(crate) struct DiskStorage {
    io: Box<dyn StoreIo>,
    root: PathBuf,
    prefs: RefCell<Option<BTreeMap<String, PrefValue>>>,
}

impl DiskStorage {
    pub(crate) fn new(io: Box<dyn StoreIo>, root: PathBuf) -> Self {
        Self {
            io,
            root,
            prefs: RefCell::new(None),
        }
    }

    /// Open the store, creating the `saves` folder up front; the caller falls
    /// back to memory on an error.
    pub(crate) fn open(mut io: Box<dyn StoreIo>, root: PathBuf) -> Result<Self, String> {
        let saves = root.join(SAVE_DIR);
        io.mkdir(&saves)
            .map_err(|error| format!("save folder failed: {}: {error}", saves.display()))?;
        Ok(Self::new(io, root))
    }

    fn saves_dir(&self) -> PathBuf {
        self.root.join(SAVE_DIR)
    }

    fn index_path(&self) -> PathBuf {
        self.saves_dir().join(SAVE_INDEX_FILE)
    }

    fn slot_path(&self, slot: u32) -> PathBuf {
        self.saves_dir().join(format!("slot-{slot}.cln"))
    }

    fn prefs_path(&self) -> PathBuf {
        self.root.join(PREFS_FILE)
    }

    /// Read the index; a missing file is an empty table, damage is `error`.
    fn read_index(&self) -> IndexRead {
        let path = self.index_path();
        let corrupt = |why: String| IndexRead {
            labels: BTreeMap::new(),
            error: Some(format!("{}: {why}", path.display())),
        };
        let size = match self.io.size(&path) {
            Ok(size) => size,
            Err(error) => {
                return IndexRead {
                    labels: BTreeMap::new(),
                    error: Some(format!("cannot read {}: {error}", path.display())),
                };
            }
        };
        let Some(size) = size else {
            return IndexRead {
                labels: BTreeMap::new(),
                error: None,
            };
        };
        if size > SAVE_MAX_INDEX_BYTES {
            return corrupt(format!(
                "{size} bytes is over the {SAVE_MAX_INDEX_BYTES}-byte cap"
            ));
        }
        let text = match self.io.read_text(&path) {
            Ok(text) => text,
            Err(error) => {
                return IndexRead {
                    labels: BTreeMap::new(),
                    error: Some(format!("cannot read {}: {error}", path.display())),
                };
            }
        };
        if text.len() as u64 > SAVE_MAX_INDEX_BYTES {
            return corrupt(format!(
                "{} bytes is over the {SAVE_MAX_INDEX_BYTES}-byte cap",
                text.len()
            ));
        }
        match parse_index_text(&text) {
            Ok(labels) => IndexRead {
                labels,
                error: None,
            },
            Err(why) => corrupt(why),
        }
    }

    /// Read and validate the prefs file; any damage prints one line and reads
    /// as an empty table, a missing file is empty and silent.
    fn read_prefs_file(&self) -> BTreeMap<String, PrefValue> {
        let path = self.prefs_path();
        let corrupt = |why: String| {
            eprintln!("prefs file is corrupt: {why}; starting from an empty table");
            BTreeMap::new()
        };
        let size = match self.io.size(&path) {
            Ok(size) => size,
            Err(error) => return corrupt(error),
        };
        let Some(size) = size else {
            return BTreeMap::new();
        };
        if size > PREFS_MAX_FILE_BYTES {
            return corrupt(format!(
                "{size} bytes is over the {PREFS_MAX_FILE_BYTES}-byte cap"
            ));
        }
        let text = match self.io.read_text(&path) {
            Ok(text) => text,
            Err(error) => return corrupt(error),
        };
        if text.len() as u64 > PREFS_MAX_FILE_BYTES {
            return corrupt(format!(
                "{} bytes is over the {PREFS_MAX_FILE_BYTES}-byte cap",
                text.len()
            ));
        }
        match parse_prefs_text(&text) {
            Ok(prefs) => prefs,
            Err(why) => corrupt(why),
        }
    }

    fn loaded_prefs(&self) -> BTreeMap<String, PrefValue> {
        let mut cache = self.prefs.borrow_mut();
        if cache.is_none() {
            let table = self.read_prefs_file();
            *cache = Some(table);
        }
        cache.clone().unwrap_or_default()
    }

    /// One save write; returns the confirmed table and the index rebuild
    /// warning when the old index was damaged.
    fn try_write(
        &mut self,
        slot: u32,
        label: String,
        bytes: Vec<u8>,
    ) -> Result<(Vec<SaveSlotInfo>, Option<String>), String> {
        if !(SAVE_SLOT_MIN..=SAVE_SLOT_MAX).contains(&slot) {
            return Err(format!(
                "save write refused: slot {slot} is out of range {SAVE_SLOT_MIN}-{SAVE_SLOT_MAX}"
            ));
        }
        if label.len() > SAVE_MAX_LABEL_BYTES {
            return Err(format!(
                "save write refused: save label is {} bytes (limit {SAVE_MAX_LABEL_BYTES})",
                label.len()
            ));
        }
        if bytes.len() as u64 > SAVE_MAX_BODY_BYTES {
            return Err(format!(
                "save write refused: save body is {} bytes (limit {SAVE_MAX_BODY_BYTES})",
                bytes.len()
            ));
        }
        let dir = self.saves_dir();
        self.io.mkdir(&dir).map_err(|error| {
            format!(
                "save write failed: save folder failed: {}: {error}",
                dir.display()
            )
        })?;
        let slot_path = self.slot_path(slot);
        atomic_write(self.io.as_mut(), &slot_path, &bytes)
            .map_err(|error| format!("save write failed: {error}"))?;
        let mut index = self.read_index();
        let warning = index
            .error
            .take()
            .map(|error| format!("save index rebuilt: {error}"));
        index.labels.insert(slot, label);
        let index_path = self.index_path();
        let text = index_text(&index.labels);
        atomic_write(self.io.as_mut(), &index_path, text.as_bytes())
            .map_err(|error| format!("save index write failed: {error}"))?;
        Ok((slots_of(&index.labels), warning))
    }
}

impl Storage for DiskStorage {
    fn list(&self) -> Vec<SaveSlotInfo> {
        let index = self.read_index();
        if let Some(error) = index.error {
            eprintln!("save index is corrupt: {error}");
            return Vec::new();
        }
        slots_of(&index.labels)
    }

    fn read(&self, slot: u32) -> Result<Vec<u8>, String> {
        if !(SAVE_SLOT_MIN..=SAVE_SLOT_MAX).contains(&slot) {
            return Err(format!(
                "slot {slot} is out of range {SAVE_SLOT_MIN}-{SAVE_SLOT_MAX}"
            ));
        }
        let path = self.slot_path(slot);
        let size = match self.io.size(&path) {
            Ok(size) => size,
            Err(error) => return Err(format!("{}: {error}", path.display())),
        };
        let Some(size) = size else {
            return Err(format!("save slot {slot} is empty"));
        };
        if size > SAVE_MAX_BODY_BYTES {
            return Err(format!(
                "save slot {slot} is too large: {size} bytes (limit {SAVE_MAX_BODY_BYTES})"
            ));
        }
        let bytes = match self.io.read_bytes(&path) {
            Ok(bytes) => bytes,
            Err(error) => return Err(format!("{}: {error}", path.display())),
        };
        if bytes.len() as u64 > SAVE_MAX_BODY_BYTES {
            return Err(format!(
                "save slot {slot} is too large: {} bytes (limit {SAVE_MAX_BODY_BYTES})",
                bytes.len()
            ));
        }
        Ok(bytes)
    }

    fn write(&mut self, slot: u32, label: String, bytes: Vec<u8>) -> Vec<SaveSlotInfo> {
        match self.try_write(slot, label, bytes) {
            Ok((table, warning)) => {
                if let Some(warning) = warning {
                    eprintln!("{warning}");
                }
                table
            }
            Err(line) => {
                eprintln!("{line}");
                self.list()
            }
        }
    }

    fn write_prefs(&mut self, requests: Vec<PrefWrite>) -> Vec<PrefWrite> {
        let previous = self.loaded_prefs();
        if requests.is_empty() {
            return prefs_rows(&previous);
        }
        if let Err(problem) = prefs_problem(&requests) {
            eprintln!("prefs write refused: {problem}");
            return prefs_rows(&previous);
        }
        let mut merged = previous.clone();
        for request in requests {
            merged.insert(request.key, request.value);
        }
        if merged.len() > PREFS_MAX_ENTRIES {
            eprintln!(
                "prefs write refused: prefs holds {} keys (limit {PREFS_MAX_ENTRIES})",
                merged.len()
            );
            return prefs_rows(&previous);
        }
        let folder = self.root.clone();
        if let Err(error) = self.io.mkdir(&folder) {
            eprintln!(
                "prefs write failed: prefs folder failed: {}: {error}",
                folder.display()
            );
            return prefs_rows(&previous);
        }
        let path = self.prefs_path();
        let rows = prefs_rows(&merged);
        let text = serialize_prefs_container(&rows);
        if let Err(error) = atomic_write(self.io.as_mut(), &path, text.as_bytes()) {
            eprintln!("prefs write failed: {error}");
            return prefs_rows(&previous);
        }
        *self.prefs.borrow_mut() = Some(merged);
        rows
    }

    fn prefs_table(&self) -> Vec<PrefWrite> {
        prefs_rows(&self.loaded_prefs())
    }
}

/// Pick the save and prefs store for a run: the project's data folder on disk
/// when the platform root resolves and the folder can be created, the memory
/// table otherwise with one English line.
pub(crate) fn select_storage(
    project_name: Option<&str>,
    user_dir: Option<&Path>,
) -> Box<dyn Storage> {
    let home = std::env::var("HOME").ok();
    let root = match storage_root(project_name, user_dir, home.as_deref()) {
        Ok(Some(root)) => root,
        Ok(None) => return Box::new(MemoryStorage::new()),
        Err(reason) => {
            eprintln!("storage unavailable: {reason}; using the memory table");
            return Box::new(MemoryStorage::new());
        }
    };
    match DiskStorage::open(Box::new(FsIo), root) {
        Ok(disk) => Box::new(disk),
        Err(reason) => {
            eprintln!("storage unavailable: {reason}; using the memory table");
            Box::new(MemoryStorage::new())
        }
    }
}

fn slots_of(labels: &BTreeMap<u32, String>) -> Vec<SaveSlotInfo> {
    labels
        .iter()
        .map(|(slot, label)| SaveSlotInfo {
            slot: *slot,
            label: label.clone(),
        })
        .collect()
}

fn prefs_rows(table: &BTreeMap<String, PrefValue>) -> Vec<PrefWrite> {
    table
        .iter()
        .map(|(key, value)| PrefWrite {
            key: key.clone(),
            value: value.clone(),
        })
        .collect()
}

/// JSON string literal, byte-for-byte `JSON.stringify` for a UTF-8 string.
fn json_string(text: &str) -> String {
    Value::String(text.to_owned()).to_string()
}

/// ECMAScript `Number::toString` for finite doubles, the exact text
/// `JSON.stringify(number)` writes.
fn js_number(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let negative = value.is_sign_negative();
    let scientific = format!("{:e}", value.abs());
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let Ok(exponent) = exponent.parse::<i32>() else {
        return scientific;
    };
    let digits: String = mantissa.chars().filter(|ch| *ch != '.').collect();
    let k = digits.len() as i32;
    let n = exponent + 1;
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if k <= n && n <= 21 {
        out.push_str(&digits);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..-n {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        let adjusted = n - 1;
        if adjusted >= 0 {
            out.push('+');
        }
        out.push_str(&adjusted.to_string());
    }
    out
}

fn json_pref_value(value: &PrefValue) -> String {
    match value {
        PrefValue::Bool(flag) => flag.to_string(),
        PrefValue::Number(number) if number.is_finite() => js_number(*number),
        PrefValue::Number(_) => "null".to_owned(),
        PrefValue::Text(text) => json_string(text),
    }
}

/// JavaScript `String(value)` for a parsed JSON value, used in error messages.
fn js_string(value: Option<&Value>) -> String {
    match value {
        None => "undefined".to_owned(),
        Some(Value::Null) => "null".to_owned(),
        Some(Value::Bool(flag)) => flag.to_string(),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(js_number)
            .unwrap_or_else(|| number.to_string()),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item {
                Value::Null => String::new(),
                other => js_string(Some(other)),
            })
            .collect::<Vec<_>>()
            .join(","),
        Some(Value::Object(_)) => "[object Object]".to_owned(),
    }
}

fn index_text(labels: &BTreeMap<u32, String>) -> String {
    if labels.is_empty() {
        return format!(
            "{{\n  \"format\": {},\n  \"version\": {SAVE_INDEX_VERSION},\n  \"slots\": {{}}\n}}\n",
            json_string(SAVE_FORMAT)
        );
    }
    let rows: Vec<String> = labels
        .iter()
        .map(|(slot, label)| format!("    \"{slot}\": {}", json_string(label)))
        .collect();
    format!(
        "{{\n  \"format\": {},\n  \"version\": {SAVE_INDEX_VERSION},\n  \"slots\": {{\n{}\n  }}\n}}\n",
        json_string(SAVE_FORMAT),
        rows.join(",\n")
    )
}

/// The prefs container: a key table under the standard root fields, ascending
/// by key, byte-for-byte `serializePrefsContainer` in the editor.
fn prefs_container_text(table: &BTreeMap<String, PrefValue>) -> String {
    let rows: Vec<String> = table
        .iter()
        .map(|(key, value)| format!("    {}: {}", json_string(key), json_pref_value(value)))
        .collect();
    let table_text = if rows.is_empty() {
        "{}".to_owned()
    } else {
        format!("{{\n{}\n  }}", rows.join(",\n"))
    };
    format!(
        "{{\n  \"format\": {},\n  \"version\": {PREFS_VERSION},\n  \"prefs\": {table_text}\n}}\n",
        json_string(PREFS_FORMAT)
    )
}

/// Serialize a prefs table: duplicate rows resolve last-wins, ascending by key.
fn serialize_prefs_container(prefs: &[PrefWrite]) -> String {
    let mut table = BTreeMap::new();
    for row in prefs {
        table.insert(row.key.clone(), row.value.clone());
    }
    prefs_container_text(&table)
}

/// Validate an index file's text, mirroring `readIndex` in `save_file.ts`.
fn parse_index_text(text: &str) -> Result<BTreeMap<u32, String>, String> {
    let parsed: Value =
        serde_json::from_str(text).map_err(|error| format!("not JSON ({error})"))?;
    let Some(root) = parsed.as_object() else {
        return Err("not an object".to_owned());
    };
    if root.get("format").and_then(Value::as_str) != Some(SAVE_FORMAT) {
        return Err(format!("missing format \"{SAVE_FORMAT}\""));
    }
    if root.get("version").and_then(Value::as_f64) != Some(SAVE_INDEX_VERSION as f64) {
        return Err(format!(
            "unsupported version {}",
            js_string(root.get("version"))
        ));
    }
    let Some(slots) = root.get("slots").and_then(Value::as_object) else {
        return Err("slots is not an object".to_owned());
    };
    let mut labels = BTreeMap::new();
    for (key, label) in slots {
        let slot = match key.parse::<u32>() {
            Ok(slot) if (SAVE_SLOT_MIN..=SAVE_SLOT_MAX).contains(&slot) => slot,
            _ => return Err(format!("slot {key} is out of range")),
        };
        let Some(label) = label.as_str() else {
            return Err(format!("slot {key} is not a label"));
        };
        labels.insert(slot, label.to_owned());
    }
    Ok(labels)
}

fn prefs_value_problem(key: &str, value: &PrefValue) -> Option<String> {
    match value {
        PrefValue::Bool(_) => None,
        PrefValue::Number(number) if number.is_finite() => None,
        PrefValue::Number(_) => Some(format!("pref \"{key}\" is not a finite number")),
        PrefValue::Text(text) if text.len() <= PREFS_MAX_VALUE_BYTES => None,
        PrefValue::Text(text) => Some(format!(
            "pref \"{key}\" is {} bytes (limit {PREFS_MAX_VALUE_BYTES})",
            text.len()
        )),
    }
}

fn prefs_key_problem(key: &str) -> String {
    format!(
        "pref key {} must be 1-{PREFS_MAX_KEY_BYTES} characters of A-Z a-z 0-9 _ . -",
        json_string(key)
    )
}

/// One table: valid returns `Ok`, everything else one English reason.
fn prefs_problem(prefs: &[PrefWrite]) -> Result<(), String> {
    if prefs.len() > PREFS_MAX_ENTRIES {
        return Err(format!(
            "prefs holds {} keys (limit {PREFS_MAX_ENTRIES})",
            prefs.len()
        ));
    }
    for row in prefs {
        if !valid_prefs_key(&row.key) {
            return Err(prefs_key_problem(&row.key));
        }
        if let Some(problem) = prefs_value_problem(&row.key, &row.value) {
            return Err(problem);
        }
    }
    Ok(())
}

/// Validate a prefs file's text, mirroring `parsePrefsContainer` in
/// `prefs_contract.ts`; the table comes back ascending by key.
fn parse_prefs_text(text: &str) -> Result<BTreeMap<String, PrefValue>, String> {
    let parsed: Value =
        serde_json::from_str(text).map_err(|error| format!("not JSON ({error})"))?;
    let Some(root) = parsed.as_object() else {
        return Err("root is not an object".to_owned());
    };
    if root.get("format").and_then(Value::as_str) != Some(PREFS_FORMAT) {
        return Err(format!("format is not \"{PREFS_FORMAT}\""));
    }
    if root.get("version").and_then(Value::as_f64) != Some(PREFS_VERSION as f64) {
        return Err(format!(
            "unsupported version {}",
            js_string(root.get("version"))
        ));
    }
    let Some(table) = root.get("prefs").and_then(Value::as_object) else {
        return Err("prefs is not an object".to_owned());
    };
    if table.len() > PREFS_MAX_ENTRIES {
        return Err(format!(
            "prefs holds {} keys (limit {PREFS_MAX_ENTRIES})",
            table.len()
        ));
    }
    let mut prefs = BTreeMap::new();
    for (key, value) in table {
        if !valid_prefs_key(key) {
            return Err(prefs_key_problem(key));
        }
        let value = match value {
            Value::Bool(flag) => PrefValue::Bool(*flag),
            Value::Number(number) => match number.as_f64() {
                Some(value) if value.is_finite() => PrefValue::Number(value),
                _ => return Err(format!("pref \"{key}\" is not a finite number")),
            },
            Value::String(text) => {
                if text.len() > PREFS_MAX_VALUE_BYTES {
                    return Err(format!(
                        "pref \"{key}\" is {} bytes (limit {PREFS_MAX_VALUE_BYTES})",
                        text.len()
                    ));
                }
                PrefValue::Text(text.clone())
            }
            _ => {
                return Err(format!(
                    "pref \"{key}\" is not a boolean, a finite number or a string"
                ));
            }
        };
        prefs.insert(key.clone(), value);
    }
    Ok(prefs)
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::rc::Rc;

    use super::*;

    const STORE_ROOT: &str = "/store/myriad";
    const INDEX_PATH: &str = "/store/myriad/saves/index.json";
    const SLOT1_PATH: &str = "/store/myriad/saves/slot-1.cln";
    const SLOT2_PATH: &str = "/store/myriad/saves/slot-2.cln";
    const PREFS_PATH: &str = "/store/myriad/prefs.json";

    #[derive(Default)]
    struct MemState {
        files: HashMap<PathBuf, Vec<u8>>,
        sizes: HashMap<PathBuf, u64>,
        fail: HashSet<&'static str>,
        fail_paths: HashSet<PathBuf>,
        calls: Vec<String>,
    }

    /// Recording stand-in for the file system: one file store, a size
    /// override for the cap cases, per-operation failure switches and an
    /// ordered call log.
    #[derive(Clone, Default)]
    struct MemIo {
        state: Rc<RefCell<MemState>>,
    }

    impl MemIo {
        fn set_file(&self, path: &str, bytes: &[u8]) {
            self.state
                .borrow_mut()
                .files
                .insert(PathBuf::from(path), bytes.to_vec());
        }

        fn text(&self, path: &str) -> Option<String> {
            let state = self.state.borrow();
            state
                .files
                .get(Path::new(path))
                .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        }

        fn bytes(&self, path: &str) -> Option<Vec<u8>> {
            self.state.borrow().files.get(Path::new(path)).cloned()
        }

        fn set_size(&self, path: &str, size: u64) {
            self.state
                .borrow_mut()
                .sizes
                .insert(PathBuf::from(path), size);
        }

        fn fail(&self, op: &'static str) {
            self.state.borrow_mut().fail.insert(op);
        }

        fn fail_path(&self, path: &str) {
            self.state
                .borrow_mut()
                .fail_paths
                .insert(PathBuf::from(path));
        }

        fn calls(&self) -> Vec<String> {
            self.state.borrow().calls.clone()
        }
    }

    impl StoreIo for MemIo {
        fn size(&self, path: &Path) -> Result<Option<u64>, String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("size {}", path.display()));
            if state.fail.contains("size") {
                return Err("size failed in the fake".to_owned());
            }
            if let Some(size) = state.sizes.get(path) {
                return Ok(Some(*size));
            }
            Ok(state.files.get(path).map(|bytes| bytes.len() as u64))
        }

        fn read_bytes(&self, path: &Path) -> Result<Vec<u8>, String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("read-bytes {}", path.display()));
            if state.fail.contains("read") {
                return Err("read failed in the fake".to_owned());
            }
            state
                .files
                .get(path)
                .cloned()
                .ok_or_else(|| format!("ENOENT: {}", path.display()))
        }

        fn read_text(&self, path: &Path) -> Result<String, String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("read-text {}", path.display()));
            if state.fail.contains("read-text") {
                return Err("read-text failed in the fake".to_owned());
            }
            let bytes = state
                .files
                .get(path)
                .cloned()
                .ok_or_else(|| format!("ENOENT: {}", path.display()))?;
            String::from_utf8(bytes).map_err(|error| error.to_string())
        }

        fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("write {}", path.display()));
            if state.fail.contains("write") || state.fail_paths.contains(path) {
                return Err("write failed in the fake".to_owned());
            }
            state.files.insert(path.to_path_buf(), bytes.to_vec());
            Ok(())
        }

        fn sync(&mut self, path: &Path) -> Result<(), String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("sync {}", path.display()));
            if state.fail.contains("sync") {
                return Err("sync failed in the fake".to_owned());
            }
            if !state.files.contains_key(path) {
                return Err(format!("ENOENT: {}", path.display()));
            }
            Ok(())
        }

        fn rename(&mut self, from: &Path, to: &Path) -> Result<(), String> {
            let mut state = self.state.borrow_mut();
            state
                .calls
                .push(format!("rename {} -> {}", from.display(), to.display()));
            if state.fail.contains("rename") {
                return Err("rename failed in the fake".to_owned());
            }
            let bytes = state
                .files
                .remove(from)
                .ok_or_else(|| format!("ENOENT: {}", from.display()))?;
            state.files.insert(to.to_path_buf(), bytes);
            Ok(())
        }

        fn copy(&mut self, from: &Path, to: &Path) -> Result<(), String> {
            let mut state = self.state.borrow_mut();
            state
                .calls
                .push(format!("copy {} -> {}", from.display(), to.display()));
            if state.fail.contains("copy") {
                return Err("copy failed in the fake".to_owned());
            }
            let bytes = state
                .files
                .get(from)
                .cloned()
                .ok_or_else(|| format!("ENOENT: {}", from.display()))?;
            state.files.insert(to.to_path_buf(), bytes);
            Ok(())
        }

        fn mkdir(&mut self, path: &Path) -> Result<(), String> {
            let mut state = self.state.borrow_mut();
            state.calls.push(format!("mkdir {}", path.display()));
            if state.fail.contains("mkdir") {
                return Err("mkdir failed in the fake".to_owned());
            }
            Ok(())
        }
    }

    fn disk(mem: &MemIo) -> DiskStorage {
        DiskStorage::new(Box::new(mem.clone()), PathBuf::from(STORE_ROOT))
    }

    fn pref(key: &str, value: PrefValue) -> PrefWrite {
        PrefWrite {
            key: key.to_owned(),
            value,
        }
    }

    const FIXTURES: [(&str, &str, &str, &str); 3] = [
        (
            "empty",
            include_str!("../tests/fixtures/storage/empty.json"),
            include_str!("../tests/fixtures/storage/empty.index.txt"),
            include_str!("../tests/fixtures/storage/empty.prefs.txt"),
        ),
        (
            "one-slot",
            include_str!("../tests/fixtures/storage/one-slot.json"),
            include_str!("../tests/fixtures/storage/one-slot.index.txt"),
            include_str!("../tests/fixtures/storage/one-slot.prefs.txt"),
        ),
        (
            "unicode-eight-slots",
            include_str!("../tests/fixtures/storage/unicode-eight-slots.json"),
            include_str!("../tests/fixtures/storage/unicode-eight-slots.index.txt"),
            include_str!("../tests/fixtures/storage/unicode-eight-slots.prefs.txt"),
        ),
    ];

    fn fixture_input(input: &str) -> (BTreeMap<u32, String>, Vec<PrefWrite>) {
        let value: Value = serde_json::from_str(input).expect("fixture JSON");
        let mut slots = BTreeMap::new();
        for (key, label) in value["slots"].as_object().expect("slots object") {
            slots.insert(
                key.parse::<u32>().expect("slot key"),
                label.as_str().expect("slot label").to_owned(),
            );
        }
        let prefs = value["prefs"]
            .as_array()
            .expect("prefs array")
            .iter()
            .map(|row| {
                let key = row["key"].as_str().expect("pref key").to_owned();
                let value = match &row["value"] {
                    Value::Bool(flag) => PrefValue::Bool(*flag),
                    Value::Number(number) => {
                        PrefValue::Number(number.as_f64().expect("pref number"))
                    }
                    Value::String(text) => PrefValue::Text(text.clone()),
                    _ => panic!("pref value"),
                };
                PrefWrite { key, value }
            })
            .collect();
        (slots, prefs)
    }

    #[test]
    fn data_segment_keeps_safe_names_and_hashes_the_rest() {
        assert_eq!(data_segment("myriad"), "myriad");
        assert_eq!(data_segment("a-Z_09"), "a-Z_09");
        let longest = "a".repeat(64);
        assert_eq!(data_segment(&longest), longest);
        // Pinned FNV-1a 64 vectors: the folder names must never change.
        assert_eq!(data_segment("hello world"), "game-779a65e7023cd2e7");
        assert_eq!(data_segment("万潮"), "game-b4f6967a0cb28897");
        assert_eq!(data_segment("a/b"), "game-e620c3190468cf61");
        assert_eq!(data_segment("../evil"), "game-d55e2318efd094d0");
        let too_long = "a".repeat(65);
        let segment = data_segment(&too_long);
        assert_eq!(segment.len(), 21);
        assert!(segment
            .strip_prefix("game-")
            .is_some_and(|hex| hex.len() == 16
                && hex
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))));
        assert!(!data_segment("../evil").contains('/'));
    }

    #[test]
    fn storage_root_resolves_user_dir_home_and_missing_names() {
        assert_eq!(
            storage_root(Some("myriad"), None, Some("/tmp/homes/me")),
            Ok(Some(PathBuf::from(
                "/tmp/homes/me/Library/Application Support/colina/myriad"
            )))
        );
        assert_eq!(
            storage_root(Some("myriad"), Some(Path::new("/tmp/colina")), None),
            Ok(Some(PathBuf::from("/tmp/colina/myriad")))
        );
        assert_eq!(storage_root(None, None, Some("/tmp/homes/me")), Ok(None));
        assert_eq!(
            storage_root(Some(""), None, Some("/tmp/homes/me")),
            Ok(None)
        );
        assert_eq!(
            storage_root(Some("myriad"), None, None),
            Err("HOME is not set".to_owned())
        );
        assert_eq!(
            storage_root(Some("万潮 / 测试"), None, Some("/tmp/homes/me")),
            Ok(Some(PathBuf::from(
                "/tmp/homes/me/Library/Application Support/colina/game-9489d48236acfd48"
            )))
        );
    }

    #[test]
    fn macos_user_root_resolves_home_or_errors() {
        assert_eq!(
            macos_user_root(Some("/tmp/homes/me")),
            Ok(PathBuf::from(
                "/tmp/homes/me/Library/Application Support/colina"
            ))
        );
        assert_eq!(macos_user_root(None), Err("HOME is not set".to_owned()));
        assert_eq!(macos_user_root(Some("")), Err("HOME is not set".to_owned()));
    }

    #[test]
    fn windows_user_root_resolves_appdata_userprofile_or_errors() {
        assert_eq!(
            windows_user_root(Some("/tmp/homes/me/AppData/Roaming"), Some("/tmp/homes/me")),
            Ok(PathBuf::from("/tmp/homes/me/AppData/Roaming/colina"))
        );
        assert_eq!(
            windows_user_root(None, Some("/tmp/homes/me")),
            Ok(PathBuf::from("/tmp/homes/me/AppData/Roaming/colina"))
        );
        assert_eq!(
            windows_user_root(Some(""), Some("/tmp/homes/me")),
            Ok(PathBuf::from("/tmp/homes/me/AppData/Roaming/colina"))
        );
        assert_eq!(
            windows_user_root(None, None),
            Err("APPDATA is not set".to_owned())
        );
        assert_eq!(
            windows_user_root(Some(""), Some("")),
            Err("APPDATA is not set".to_owned())
        );
    }

    #[test]
    fn storage_root_user_dir_overrides_the_platform_root() {
        assert_eq!(
            storage_root(
                Some("myriad"),
                Some(Path::new("/tmp/colina")),
                Some("/tmp/homes/me")
            ),
            Ok(Some(PathBuf::from("/tmp/colina/myriad")))
        );
        assert_eq!(
            storage_root(Some("hello world"), Some(Path::new("/tmp/colina")), None),
            Ok(Some(PathBuf::from("/tmp/colina/game-779a65e7023cd2e7")))
        );
    }

    #[test]
    fn atomic_write_backs_up_then_syncs_tmp_and_renames() {
        let mut io = MemIo::default();
        let path = PathBuf::from(SLOT1_PATH);
        atomic_write(&mut io, &path, b"new").expect("fresh write");
        assert_eq!(
            io.calls(),
            vec![
                format!("size {SLOT1_PATH}"),
                format!("write {SLOT1_PATH}.tmp"),
                format!("sync {SLOT1_PATH}.tmp"),
                format!("rename {SLOT1_PATH}.tmp -> {SLOT1_PATH}"),
            ]
        );
        assert_eq!(io.bytes(SLOT1_PATH), Some(b"new".to_vec()));
        assert_eq!(io.bytes(&format!("{SLOT1_PATH}.bak")), None);

        io.set_file(SLOT1_PATH, b"old");
        io.state.borrow_mut().calls.clear();
        atomic_write(&mut io, &path, b"newer").expect("overwrite");
        assert_eq!(
            io.calls(),
            vec![
                format!("size {SLOT1_PATH}"),
                format!("copy {SLOT1_PATH} -> {SLOT1_PATH}.bak"),
                format!("write {SLOT1_PATH}.tmp"),
                format!("sync {SLOT1_PATH}.tmp"),
                format!("rename {SLOT1_PATH}.tmp -> {SLOT1_PATH}"),
            ]
        );
        assert_eq!(io.bytes(SLOT1_PATH), Some(b"newer".to_vec()));
        assert_eq!(
            io.bytes(&format!("{SLOT1_PATH}.bak")),
            Some(b"old".to_vec())
        );
        assert_eq!(io.bytes(&format!("{SLOT1_PATH}.tmp")), None);
    }

    #[test]
    fn atomic_write_failure_midway_leaves_target_and_backup() {
        let path = PathBuf::from(SLOT1_PATH);
        for op in ["write", "sync", "rename"] {
            let mut io = MemIo::default();
            io.set_file(SLOT1_PATH, b"old");
            io.fail(op);
            let error = atomic_write(&mut io, &path, b"new").expect_err("step fails");
            assert!(error.contains("failed in the fake"), "{op}: {error}");
            assert_eq!(io.bytes(SLOT1_PATH), Some(b"old".to_vec()), "{op}");
            assert_eq!(
                io.bytes(&format!("{SLOT1_PATH}.bak")),
                Some(b"old".to_vec()),
                "{op}: backup stays after the failed step"
            );
            if op == "write" {
                assert_eq!(io.bytes(&format!("{SLOT1_PATH}.tmp")), None, "{op}");
            } else {
                assert_eq!(
                    io.bytes(&format!("{SLOT1_PATH}.tmp")),
                    Some(b"new".to_vec()),
                    "{op}: the tmp file is left behind, no rollback"
                );
            }
        }

        let mut io = MemIo::default();
        io.set_file(SLOT1_PATH, b"old");
        io.fail("copy");
        let error = atomic_write(&mut io, &path, b"new").expect_err("backup fails");
        assert_eq!(
            error,
            format!("backup {SLOT1_PATH}.bak failed: copy failed in the fake")
        );
        assert_eq!(io.bytes(SLOT1_PATH), Some(b"old".to_vec()));
        assert_eq!(io.bytes(&format!("{SLOT1_PATH}.tmp")), None);
    }

    #[test]
    fn index_parse_matches_the_editor_rules() {
        let valid = r#"{"format":"colina","version":1,"slots":{"5":"five","1":"one"}}"#;
        let labels = parse_index_text(valid).expect("valid index");
        assert_eq!(
            labels.into_iter().collect::<Vec<_>>(),
            vec![(1, "one".to_owned()), (5, "five".to_owned())]
        );

        let cases: [(&str, &str); 7] = [
            ("{ not json", "not JSON ("),
            ("[]", "not an object"),
            (r#"{"version":1,"slots":{}}"#, "missing format \"colina\""),
            (
                r#"{"format":"colina","version":99,"slots":{}}"#,
                "unsupported version 99",
            ),
            (
                r#"{"format":"colina","version":1,"slots":[]}"#,
                "slots is not an object",
            ),
            (
                r#"{"format":"colina","version":1,"slots":{"9":"x"}}"#,
                "slot 9 is out of range",
            ),
            (
                r#"{"format":"colina","version":1,"slots":{"1":7}}"#,
                "slot 1 is not a label",
            ),
        ];
        for (text, expected) in cases {
            let error = parse_index_text(text).expect_err(text);
            assert!(error.starts_with(expected), "{text}: {error}");
        }
    }

    #[test]
    fn corrupt_index_lists_empty_and_write_rebuilds_it() {
        let mem = MemIo::default();
        mem.set_file(INDEX_PATH, b"{ not json");
        let mut storage = disk(&mem);
        assert!(storage.read_index().error.is_some());
        assert!(storage.list().is_empty());

        let (table, warning) = storage
            .try_write(2, "two".to_owned(), vec![2, 2])
            .expect("write over corrupt index");
        assert_eq!(
            table,
            vec![SaveSlotInfo {
                slot: 2,
                label: "two".to_owned(),
            }]
        );
        let warning = warning.expect("rebuild warning");
        assert!(warning.starts_with("save index rebuilt: "), "{warning}");
        assert!(warning.contains(INDEX_PATH), "{warning}");
        assert_eq!(
            mem.text(INDEX_PATH),
            Some(index_text(&BTreeMap::from([(2, "two".to_owned())])))
        );
    }

    #[test]
    fn disk_storage_writes_lists_and_reads_slots() {
        let mem = MemIo::default();
        let mut storage = disk(&mem);
        assert!(storage.list().is_empty());
        assert_eq!(storage.read(1), Err("save slot 1 is empty".to_owned()));

        let table = storage.write(2, "second".to_owned(), vec![2, 2]);
        assert_eq!(
            table,
            vec![SaveSlotInfo {
                slot: 2,
                label: "second".to_owned(),
            }]
        );
        assert_eq!(mem.bytes(SLOT2_PATH), Some(vec![2, 2]));
        let table = storage.write(1, "first".to_owned(), vec![1, 1, 1]);
        assert_eq!(
            table.iter().map(|row| row.slot).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(storage.read(1), Ok(vec![1, 1, 1]));
        assert_eq!(storage.read(2), Ok(vec![2, 2]));

        let table = storage.write(1, "updated".to_owned(), vec![9]);
        assert_eq!(table.len(), 2);
        assert_eq!(table[0].label, "updated");
        assert_eq!(mem.bytes(&format!("{SLOT1_PATH}.bak")), Some(vec![1, 1, 1]));
        assert_eq!(storage.read(1), Ok(vec![9]));
    }

    #[test]
    fn failed_index_write_leaves_the_slot_but_not_the_table() {
        let mem = MemIo::default();
        let mut storage = disk(&mem);
        mem.fail_path("/store/myriad/saves/index.json.tmp");
        let table = storage.write(1, "run 1".to_owned(), vec![7]);
        assert!(table.is_empty(), "the index did not land");
        assert_eq!(mem.bytes(SLOT1_PATH), Some(vec![7]));
        assert!(mem.bytes(INDEX_PATH).is_none());
    }

    #[test]
    fn disk_storage_caps_body_size_before_reading() {
        let mem = MemIo::default();
        mem.set_file(SLOT1_PATH, b"tiny");
        mem.set_size(SLOT1_PATH, SAVE_MAX_BODY_BYTES + 1);
        let storage = disk(&mem);
        let error = storage.read(1).expect_err("over cap");
        assert!(error.contains("too large"), "{error}");
        assert!(error.contains("limit 33554432"), "{error}");
        assert_eq!(mem.calls(), vec![format!("size {SLOT1_PATH}")]);

        let mut storage = disk(&MemIo::default());
        let oversized = vec![0u8; SAVE_MAX_BODY_BYTES as usize + 1];
        let error = storage
            .try_write(1, "big".to_owned(), oversized)
            .expect_err("rejected");
        assert!(error.contains("save body is"), "{error}");
        assert!(error.contains("limit 33554432"), "{error}");
    }

    #[test]
    fn fixture_bytes_match_the_editor_formats() {
        for (name, input, expected_index, expected_prefs) in FIXTURES {
            let (slots, prefs) = fixture_input(input);
            assert_eq!(index_text(&slots), expected_index, "{name}: index text");
            assert_eq!(
                serialize_prefs_container(&prefs),
                expected_prefs,
                "{name}: prefs text"
            );

            let mem = MemIo::default();
            let mut storage = disk(&mem);
            for (slot, label) in slots.iter().rev() {
                storage.write(*slot, label.clone(), vec![*slot as u8]);
            }
            if slots.is_empty() {
                assert!(storage.list().is_empty(), "{name}: no slots");
                assert!(mem.bytes(INDEX_PATH).is_none(), "{name}: no index file");
            } else {
                assert_eq!(
                    mem.text(INDEX_PATH),
                    Some(expected_index.to_owned()),
                    "{name}: index file"
                );
            }
            if prefs.is_empty() {
                assert!(storage.prefs_table().is_empty(), "{name}: no prefs");
                assert!(mem.bytes(PREFS_PATH).is_none(), "{name}: no prefs file");
            } else {
                let rows = storage.write_prefs(prefs.clone());
                assert_eq!(
                    mem.text(PREFS_PATH),
                    Some(expected_prefs.to_owned()),
                    "{name}: prefs file"
                );
                assert_eq!(rows, prefs_rows(&normalized(&prefs)), "{name}: table");
            }
        }
    }

    fn normalized(prefs: &[PrefWrite]) -> BTreeMap<String, PrefValue> {
        let mut table = BTreeMap::new();
        for row in prefs {
            table.insert(row.key.clone(), row.value.clone());
        }
        table
    }

    #[test]
    fn prefs_limits_reject_before_write() {
        assert!(prefs_problem(&[]).is_ok());
        assert!(prefs_problem(&[pref("a", PrefValue::Text("x".repeat(256)))]).is_ok());
        assert!(prefs_problem(&[pref(&"a".repeat(64), PrefValue::Bool(true))]).is_ok());
        assert!(prefs_problem(&[pref("x", PrefValue::Number(f64::NAN))]).is_err());
        assert!(prefs_problem(&[pref("x", PrefValue::Number(f64::INFINITY))]).is_err());
        assert!(prefs_problem(&[pref("bad key", PrefValue::Bool(true))]).is_err());
        assert!(prefs_problem(&[pref("a/b", PrefValue::Bool(true))]).is_err());
        assert!(prefs_problem(&[pref("", PrefValue::Bool(true))]).is_err());
        let long_text = "é".repeat(129);
        let problem =
            prefs_problem(&[pref("x", PrefValue::Text(long_text))]).expect_err("258 bytes");
        assert!(
            problem.contains("pref \"x\" is 258 bytes (limit 256)"),
            "{problem}"
        );
        let many: Vec<PrefWrite> = (0..65)
            .map(|index| pref(&format!("k{index}"), PrefValue::Bool(true)))
            .collect();
        let problem = prefs_problem(&many).expect_err("too many");
        assert!(
            problem.contains("prefs holds 65 keys (limit 64)"),
            "{problem}"
        );

        let mem = MemIo::default();
        let mut storage = disk(&mem);
        let table = storage.write_prefs(vec![pref("bad key", PrefValue::Bool(true))]);
        assert!(table.is_empty());
        assert!(mem.bytes(PREFS_PATH).is_none());
        assert!(!mem.calls().iter().any(|call| call.starts_with("write ")));

        let mut storage = disk(&mem);
        for index in 0..64 {
            storage.write_prefs(vec![pref(&format!("k{index}"), PrefValue::Bool(true))]);
        }
        let before = mem.bytes(PREFS_PATH);
        let table = storage.write_prefs(vec![pref("overflow", PrefValue::Bool(true))]);
        assert_eq!(table.len(), 64);
        assert!(table.iter().all(|row| row.key != "overflow"));
        assert_eq!(mem.bytes(PREFS_PATH), before);
    }

    #[test]
    fn prefs_parse_and_corrupt_file_fail_soft() {
        let valid = r#"{"format":"colina","version":1,"prefs":{"b":2,"a":true}}"#;
        let table = parse_prefs_text(valid).expect("valid prefs");
        assert_eq!(
            prefs_rows(&table),
            vec![
                pref("a", PrefValue::Bool(true)),
                pref("b", PrefValue::Number(2.0))
            ]
        );

        let cases: [(&str, &str); 7] = [
            ("{ not json", "not JSON ("),
            ("[]", "root is not an object"),
            (r#"{"version":1,"prefs":{}}"#, "format is not \"colina\""),
            (
                r#"{"format":"colina","version":2,"prefs":{}}"#,
                "unsupported version 2",
            ),
            (
                r#"{"format":"colina","version":1,"prefs":[]}"#,
                "prefs is not an object",
            ),
            (
                r#"{"format":"colina","version":1,"prefs":{"a":null}}"#,
                "pref \"a\" is not a boolean, a finite number or a string",
            ),
            (
                r#"{"format":"colina","version":1,"prefs":{"bad key":true}}"#,
                "pref key \"bad key\" must be 1-64 characters of A-Z a-z 0-9 _ . -",
            ),
        ];
        for (text, expected) in cases {
            let error = parse_prefs_text(text).expect_err(text);
            assert!(error.starts_with(expected), "{text}: {error}");
        }
        let oversized = format!(
            r#"{{"format":"colina","version":1,"prefs":{{"x":"{}"}}}}"#,
            "x".repeat(257)
        );
        let error = parse_prefs_text(&oversized).expect_err("long text");
        assert!(
            error.starts_with("pref \"x\" is 257 bytes (limit 256)"),
            "{error}"
        );

        let mem = MemIo::default();
        mem.set_file(PREFS_PATH, b"{ not json");
        let mut storage = disk(&mem);
        assert!(storage.prefs_table().is_empty());
        let rows = storage.write_prefs(vec![pref("volume", PrefValue::Number(0.5))]);
        assert_eq!(rows, vec![pref("volume", PrefValue::Number(0.5))]);
        assert_eq!(
            mem.text(PREFS_PATH),
            Some(prefs_container_text(&normalized(&[pref(
                "volume",
                PrefValue::Number(0.5)
            )])))
        );
    }

    #[test]
    fn prefs_file_size_is_capped_before_reading() {
        let mem = MemIo::default();
        mem.set_size(PREFS_PATH, PREFS_MAX_FILE_BYTES + 1);
        let storage = disk(&mem);
        assert!(storage.prefs_table().is_empty());
        assert_eq!(mem.calls(), vec![format!("size {PREFS_PATH}")]);
    }

    #[test]
    fn write_limits_reject_before_io() {
        let mem = MemIo::default();
        let mut storage = disk(&mem);
        let error = storage
            .try_write(0, "zero".to_owned(), vec![1])
            .expect_err("slot 0");
        assert!(error.contains("out of range"), "{error}");
        let error = storage
            .try_write(9, "nine".to_owned(), vec![1])
            .expect_err("slot 9");
        assert!(error.contains("out of range"), "{error}");
        let error = storage
            .try_write(1, "x".repeat(65), vec![1])
            .expect_err("long label");
        assert!(
            error.contains("save label is 65 bytes (limit 64)"),
            "{error}"
        );
        assert!(mem.calls().is_empty());
    }

    #[test]
    fn open_creates_the_saves_folder_and_reports_failure() {
        let mem = MemIo::default();
        let storage = DiskStorage::open(Box::new(mem.clone()), PathBuf::from(STORE_ROOT));
        assert!(storage.is_ok());
        assert_eq!(mem.calls(), vec![format!("mkdir {STORE_ROOT}/saves")]);

        let failing = MemIo::default();
        failing.fail("mkdir");
        let error = DiskStorage::open(Box::new(failing.clone()), PathBuf::from(STORE_ROOT))
            .err()
            .expect("mkdir fails");
        assert!(error.contains("save folder failed"), "{error}");
        assert!(error.contains("/store/myriad/saves"), "{error}");
    }
}
