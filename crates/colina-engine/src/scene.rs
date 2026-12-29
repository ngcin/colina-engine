//! `.scene` / `.prefab` authoring data model.
//!
//! Flat node table + `parent` / `order` + a `next_local_id` high-water mark.
//! Unknown top-level fields, unknown components and unknown component fields are
//! kept verbatim in `extra` maps so older authoring tools never destroy new data.
//!
//! File-level corruption (bad JSON, duplicate node ids, parent cycles, wrong
//! version) is reported as `Err(SceneError)`, never a panic. Missing
//! prefab references and orphan overrides degrade to warnings.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use bevy_ecs::prelude::{QueryState, Resource, World};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::identity::AssetGuid;
use crate::scene_runtime::SceneNodeMeta;

pub const SCENE_FORMAT: &str = "colina";
pub const SCENE_VERSION: u32 = 1;

/// Deepest parent chain [`SceneFile::validate`] accepts. The ancestor walk
/// stops one step past this, so a long chain or cycle cannot turn validation
/// quadratic (or hang).
pub const MAX_SCENE_DEPTH: usize = 256;

/// Deepest nesting [`SceneFile::resolve`] follows through prefab expansion.
/// A subtree that would go deeper degrades to one placeholder node with a
/// [`SceneWarning::ResolveDepthExceeded`] warning.
pub const MAX_RESOLVED_DEPTH: usize = 512;

/// Most nodes one [`SceneFile::resolve`] may expand to, prefab expansion
/// included. A branching prefab graph could otherwise grow exponentially;
/// past this limit the resolve fails with [`SceneError::TooManyNodes`].
pub const MAX_RESOLVED_NODES: usize = 65_536;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneKind {
    #[default]
    Scene,
    Prefab,
}

/// Prefab instance reference hung off a scene node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefabRef {
    pub guid: AssetGuid,
    #[serde(default)]
    pub overrides: Vec<PropertyOverride>,
    /// Components added on a prefab instance or one of its internal nodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_components: Vec<AddedComponent>,
    /// Prefab-declared components removed from an instance or internal node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_components: Vec<RemovedComponent>,
    /// Scene-declared nodes hung under prefab-internal nodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_nodes: Vec<SceneNode>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One component added on a prefab instance or internal node; `node` is the
/// prefab-local node id and `value` has the same shape as a node's component
/// block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AddedComponent {
    pub node: u32,
    pub component: String,
    pub value: Value,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One prefab-declared component removed from an instance or internal node;
/// `node` is the prefab-local node id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RemovedComponent {
    pub node: u32,
    pub component: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Property-level override into a prefab-local node.
///
/// `field` uses `component field paths` such as `"translation.x"`; the `node`
/// is a prefab-local node id, so sibling reordering never shifts the target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropertyOverride {
    pub node: u32,
    pub component: String,
    pub field: String,
    pub value: Value,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One node of the flat authoring table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    pub id: u32,
    #[serde(default)]
    pub parent: Option<u32>,
    pub order: u32,
    pub name: String,
    /// Per-node eye state; an older file omits it and loads visible.
    #[serde(default = "default_visible", skip_serializing_if = "is_visible")]
    pub visible: bool,
    /// Per-node lock: the viewport does not pick a locked node.
    #[serde(default, skip_serializing_if = "is_false")]
    pub locked: bool,
    #[serde(default)]
    pub components: Map<String, Value>,
    /// Node-level RLE cell text of a tile or collision layer. A known field
    /// (never kept in `extra`) so the loader parses it and the export can
    /// write the live cells; kept as raw JSON so a malformed value degrades
    /// instead of rejecting the whole scene.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab: Option<PrefabRef>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_visible() -> bool {
    true
}

fn is_visible(visible: &bool) -> bool {
    *visible
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Root of a `.scene` or `.prefab` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneFile {
    pub format: String,
    pub version: u32,
    pub kind: SceneKind,
    pub next_local_id: u32,
    #[serde(default)]
    pub nodes: Vec<SceneNode>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl SceneFile {
    pub fn new(kind: SceneKind) -> Self {
        Self {
            format: SCENE_FORMAT.to_owned(),
            version: SCENE_VERSION,
            kind,
            next_local_id: 1,
            nodes: Vec::new(),
            extra: Map::new(),
        }
    }

    /// Allocate a fresh file-local node id (monotonic, never reused).
    pub fn alloc_local_id(&mut self) -> u32 {
        let id = self.next_local_id;
        self.next_local_id = self.next_local_id.saturating_add(1);
        id
    }

    /// Append a root node; root order is the current root count (append at end).
    pub fn add_root(&mut self, name: impl Into<String>) -> u32 {
        let id = self.alloc_local_id();
        let order = self.nodes.iter().filter(|n| n.parent.is_none()).count() as u32;
        self.nodes.push(SceneNode {
            id,
            parent: None,
            order,
            name: name.into(),
            visible: true,
            locked: false,
            components: Map::new(),
            cells: None,
            prefab: None,
            extra: Map::new(),
        });
        id
    }

    /// Append a child node; the parent is validated later by [`SceneFile::validate`].
    pub fn add_child(&mut self, parent: u32, name: impl Into<String>) -> u32 {
        let id = self.alloc_local_id();
        let order = self
            .nodes
            .iter()
            .filter(|n| n.parent == Some(parent))
            .count() as u32;
        self.nodes.push(SceneNode {
            id,
            parent: Some(parent),
            order,
            name: name.into(),
            visible: true,
            locked: false,
            components: Map::new(),
            cells: None,
            prefab: None,
            extra: Map::new(),
        });
        id
    }

    pub fn node(&self, id: u32) -> Option<&SceneNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn node_mut(&mut self, id: u32) -> Option<&mut SceneNode> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// Insert / replace one component value on a node.
    pub fn set_component(
        &mut self,
        id: u32,
        component: &str,
        value: Value,
    ) -> Result<(), SceneError> {
        let node = self
            .node_mut(id)
            .ok_or_else(|| SceneError::Json(format!("node {id} not found")))?;
        node.components.insert(component.to_owned(), value);
        Ok(())
    }

    pub fn validate(&self) -> Result<(), Vec<SceneError>> {
        let mut errors = Vec::new();

        // Duplicate ids first, in file order.
        let mut seen = BTreeSet::new();
        for node in &self.nodes {
            if !seen.insert(node.id) {
                errors.push(SceneError::DuplicateNodeId(node.id));
            }
        }

        // Parents must exist in this file.
        for node in &self.nodes {
            if let Some(parent) = node.parent {
                if !seen.contains(&parent) {
                    errors.push(SceneError::MissingParent {
                        node: node.id,
                        parent,
                    });
                }
            }
        }

        // A parent walk that revisits any node is a cycle. The walk also counts
        // parent hops: past `MAX_SCENE_DEPTH` the chain is rejected, which keeps
        // validation linear and catches cycles longer than the cap. Report per
        // starting node so the first error stays deterministic.
        let parents: BTreeMap<u32, u32> = self
            .nodes
            .iter()
            .filter_map(|node| node.parent.map(|parent| (node.id, parent)))
            .collect();
        for node in &self.nodes {
            let mut visited = BTreeSet::new();
            let mut current = Some(node.id);
            let mut depth = 0usize;
            while let Some(id) = current {
                if !visited.insert(id) {
                    errors.push(SceneError::ParentCycle { node: node.id });
                    break;
                }
                if depth > MAX_SCENE_DEPTH {
                    errors.push(SceneError::MaxDepthExceeded {
                        node: node.id,
                        depth,
                    });
                    break;
                }
                current = parents.get(&id).copied();
                depth += 1;
            }
        }

        // The high-water mark must stay above every allocated id.
        if let Some(max_id) = self.nodes.iter().map(|node| node.id).max() {
            if self.next_local_id <= max_id {
                errors.push(SceneError::NextLocalIdTooSmall {
                    next_local_id: self.next_local_id,
                    max_id,
                });
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Rebuild the nested tree, ordering siblings by `(order, id)`.
    pub fn tree(&self) -> Result<SceneTree, Vec<SceneError>> {
        self.validate()?;
        let index = NodeIndex::build(self);
        let roots = index
            .roots()
            .iter()
            .map(|&root_id| index.build_tree(root_id))
            .collect();
        Ok(SceneTree { roots })
    }

    pub fn to_json_string(&self) -> Result<String, SceneError> {
        serde_json::to_string(self).map_err(|error| SceneError::Json(error.to_string()))
    }

    pub fn to_json_string_pretty(&self) -> Result<String, SceneError> {
        serde_json::to_string_pretty(self).map_err(|error| SceneError::Json(error.to_string()))
    }

    pub fn from_json_str(json: &str) -> Result<Self, SceneError> {
        let scene: SceneFile =
            serde_json::from_str(json).map_err(|error| SceneError::Json(error.to_string()))?;

        if scene.format != SCENE_FORMAT {
            return Err(SceneError::InvalidFormat {
                expected: SCENE_FORMAT,
                actual: scene.format,
            });
        }
        if scene.version != SCENE_VERSION {
            return Err(SceneError::UnsupportedVersion(scene.version));
        }
        // Structural errors are reported one at a time; the rest of the list
        // stays available through `validate` for callers that want detail.
        if let Err(errors) = scene.validate() {
            if let Some(first) = errors.into_iter().next() {
                return Err(first);
            }
        }
        Ok(scene)
    }

    /// Expand prefab references (nested, DFS) into a flat resolved node list.
    pub fn resolve(
        &self,
        scene_guid: AssetGuid,
        prefabs: &PrefabLibrary,
    ) -> Result<ResolvedScene, Vec<SceneError>> {
        self.validate()?;

        let index = NodeIndex::build(self);
        let mut resolver = Resolver {
            prefabs,
            nodes: Vec::new(),
            warnings: Vec::new(),
            next_local_id: 1,
            declared_ids: BTreeMap::new(),
        };

        let mut roots = Vec::new();
        for &root_id in index.roots() {
            if let Some(root) = index.node(root_id) {
                roots.push(
                    resolver
                        .expand_declared(scene_guid, &index, root, None, &[], 0)
                        .map_err(|error| vec![error])?,
                );
            }
        }

        Ok(ResolvedScene {
            nodes: resolver.nodes,
            roots,
            warnings: resolver.warnings,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneTree {
    pub roots: Vec<TreeNode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeNode {
    pub id: u32,
    pub name: String,
    pub order: u32,
    pub children: Vec<TreeNode>,
}

/// Prefab asset store keyed by GUID (loaded files, resolved on demand).
#[derive(Default)]
pub struct PrefabLibrary {
    prefabs: BTreeMap<AssetGuid, SceneFile>,
}

impl PrefabLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one prefab file. The file must have `kind == "prefab"` and
    /// exactly one root node (Unity-style single-root prefab).
    pub fn insert(&mut self, guid: AssetGuid, prefab: SceneFile) -> Result<(), SceneError> {
        if prefab.kind != SceneKind::Prefab {
            return Err(SceneError::NotAPrefab);
        }
        let roots = prefab.nodes.iter().filter(|n| n.parent.is_none()).count();
        if roots != 1 {
            return Err(SceneError::PrefabMultipleRoots { guid, roots });
        }
        // A structurally broken prefab must never enter the library; report its
        // first error and leave the previous entry untouched.
        if let Err(errors) = prefab.validate() {
            if let Some(first) = errors.into_iter().next() {
                return Err(first);
            }
        }
        self.prefabs.insert(guid, prefab);
        Ok(())
    }

    /// A copy of this library with one prefab added: every existing entry is
    /// re-registered through [`insert`](Self::insert) and then the new one is
    /// inserted. Any failure returns `Err` without producing a half-built
    /// library; `self` stays untouched.
    pub fn with_entry(
        &self,
        guid: AssetGuid,
        prefab: SceneFile,
    ) -> Result<PrefabLibrary, SceneError> {
        let mut library = PrefabLibrary::new();
        for (entry_guid, file) in self.iter() {
            library.insert(entry_guid, file.clone())?;
        }
        library.insert(guid, prefab)?;
        Ok(library)
    }

    pub fn get(&self, guid: AssetGuid) -> Option<&SceneFile> {
        self.prefabs.get(&guid)
    }

    /// Every registered prefab keyed by its GUID, in ascending GUID order.
    pub fn iter(&self) -> impl Iterator<Item = (AssetGuid, &SceneFile)> {
        self.prefabs.iter().map(|(guid, file)| (*guid, file))
    }

    pub fn len(&self) -> usize {
        self.prefabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prefabs.is_empty()
    }
}

/// One prefab a host hands to [`prefab_library`]: the project-relative path,
/// the sidecar GUID it is stored under and the `.prefab` file text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefabLibraryEntry {
    pub path: String,
    pub guid: AssetGuid,
    pub text: String,
}

/// What [`prefab_library`] did with one entry; `ok` is false with an English
/// reason when the entry was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefabEntryStatus {
    pub path: String,
    pub guid: AssetGuid,
    pub ok: bool,
    pub error: Option<String>,
}

/// Longest prefab path accepted from a host, in bytes.
const MAX_PREFAB_PATH_BYTES: usize = 1024;

/// Whether `path` is a safe project-relative prefab path: non-empty, within
/// the byte bound, forward slashes only, no `..` segment and not absolute.
pub(crate) fn valid_prefab_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err(format!("prefab path {path:?} is empty"));
    }
    if path.len() > MAX_PREFAB_PATH_BYTES {
        return Err(format!(
            "prefab path {path:?} is {} bytes (limit {MAX_PREFAB_PATH_BYTES})",
            path.len()
        ));
    }
    if path.contains('\\') {
        return Err(format!("prefab path {path:?} contains a backslash"));
    }
    if path.starts_with('/') {
        return Err(format!("prefab path {path:?} must be project-relative"));
    }
    if path.split('/').any(|segment| segment == "..") {
        return Err(format!("prefab path {path:?} contains a `..` segment"));
    }
    Ok(())
}

/// Build a prefab library from host entries and report each entry's outcome.
///
/// Entries are processed in stable `path` order. An invalid path or nil GUID,
/// a duplicate path or GUID (the later entry is refused, never replacing the
/// first) and a file that fails to parse, expand or validate are refused in
/// isolation: every other entry still enters the library.
pub fn prefab_library(entries: &[PrefabLibraryEntry]) -> (PrefabLibrary, Vec<PrefabEntryStatus>) {
    let mut order: Vec<&PrefabLibraryEntry> = entries.iter().collect();
    order.sort_by(|a, b| a.path.cmp(&b.path));

    let mut library = PrefabLibrary::new();
    let mut statuses = Vec::with_capacity(order.len());
    let mut seen_paths: BTreeMap<&str, AssetGuid> = BTreeMap::new();
    let mut seen_guids: BTreeMap<AssetGuid, &str> = BTreeMap::new();

    for entry in order {
        let mut status = PrefabEntryStatus {
            path: entry.path.clone(),
            guid: entry.guid,
            ok: false,
            error: None,
        };
        if let Err(reason) = valid_prefab_path(&entry.path) {
            status.error = Some(reason);
            statuses.push(status);
            continue;
        }
        if entry.guid == AssetGuid::nil() {
            status.error = Some(format!("prefab path {:?} has a nil GUID", entry.path));
            statuses.push(status);
            continue;
        }
        if let Some(first) = seen_paths.get(entry.path.as_str()) {
            status.error = Some(format!(
                "prefab path {:?} conflicts with the earlier entry for GUID {first}",
                entry.path
            ));
            statuses.push(status);
            continue;
        }
        if let Some(first_path) = seen_guids.get(&entry.guid) {
            status.error = Some(format!(
                "prefab path {:?} has GUID {} already loaded from {first_path:?}",
                entry.path, entry.guid
            ));
            statuses.push(status);
            continue;
        }
        let outcome =
            SceneFile::from_json_str(&entry.text).and_then(|file| library.insert(entry.guid, file));
        match outcome {
            Ok(()) => {
                status.ok = true;
                // Only an entry that entered the library claims its path and
                // GUID; a refused entry must not block a later valid one.
                seen_paths.insert(entry.path.as_str(), entry.guid);
                seen_guids.insert(entry.guid, entry.path.as_str());
            }
            Err(error) => {
                status.error = Some(format!("prefab path {:?}: {error}", entry.path));
            }
        }
        statuses.push(status);
    }

    (library, statuses)
}

/// World resource binding a world snapshot to the prefab library it resolves
/// against and the path -> GUID table runtime spawns look paths up in.
#[derive(Resource, Clone)]
pub struct PrefabStore {
    pub library: Arc<PrefabLibrary>,
    pub paths: BTreeMap<String, AssetGuid>,
}

impl PrefabStore {
    /// A copy of this store with one prefab entry added, plus whether the
    /// entry was added (`false` when the GUID was already in the library and
    /// the store is returned unchanged).
    ///
    /// Only adds, never replaces: a refused call returns `Err` and leaves the
    /// original store untouched.
    pub fn with_entry(
        &self,
        path: &str,
        guid: AssetGuid,
        text: &str,
    ) -> Result<(PrefabStore, bool), String> {
        valid_prefab_path(path)?;
        if guid == AssetGuid::nil() {
            return Err(format!("prefab path {path:?} has a nil GUID"));
        }
        if self.library.get(guid).is_some() {
            return Ok((self.clone(), false));
        }
        if let Some(existing) = self.paths.get(path) {
            if *existing != guid {
                return Err(format!(
                    "prefab path {path:?} conflicts with the earlier entry for GUID {existing}"
                ));
            }
        }
        let file = SceneFile::from_json_str(text)
            .map_err(|error| format!("prefab path {path:?}: {error}"))?;
        let library = self
            .library
            .with_entry(guid, file)
            .map_err(|error| format!("prefab path {path:?}: {error}"))?;
        let mut paths = self.paths.clone();
        paths.insert(path.to_owned(), guid);
        Ok((
            PrefabStore {
                library: Arc::new(library),
                paths,
            },
            true,
        ))
    }
}

/// Ensure the authoring prefab store holds one entry, unless the scene still
/// has placeholder rows waiting on that GUID.
///
/// A placeholder instance root in `world` means the scene was expanded without
/// the prefab: adding its entry now without re-expanding would turn the
/// placeholder's default values into overrides, so the call is refused and
/// tells the host to reopen the scene. Otherwise the entry is added through
/// [`PrefabStore::with_entry`]; neither the world nor the store is changed on
/// `Err`.
pub fn ensure_prefab_entry(
    world: &World,
    store: &PrefabStore,
    path: &str,
    guid: AssetGuid,
    text: &str,
) -> Result<(PrefabStore, bool), String> {
    if store.library.get(guid).is_none() {
        let has_placeholder = QueryState::<&SceneNodeMeta>::try_new(world).is_some_and(|query| {
            query
                .iter_manual(world)
                .any(|meta| meta.instance_of == Some(guid))
        });
        if has_placeholder {
            return Err(format!(
                "prefab {guid} has placeholder instances in this scene; reopen the scene"
            ));
        }
    }
    store.with_entry(path, guid, text)
}

/// Canonical single-root `.prefab` text for one exported subtree, plus one
/// trailing newline.
///
/// The file's kind is set to [`SceneKind::Prefab`] and admitted through the
/// same gate as a loaded prefab (one root, validated). A nil GUID or a file
/// the gate refuses returns `Err`; the pretty serde form keeps float literals
/// such as `1.0` distinct from integers.
pub fn prefab_text(mut file: SceneFile, guid: AssetGuid) -> Result<String, SceneError> {
    if guid == AssetGuid::nil() {
        return Err(SceneError::Json("prefab has a nil GUID".to_owned()));
    }
    file.kind = SceneKind::Prefab;
    PrefabLibrary::new().insert(guid, file.clone())?;
    let mut text = file.to_json_string_pretty()?;
    text.push('\n');
    Ok(text)
}

/// Canonical single-root `.prefab` text for a new variant of `base_guid`: one
/// root node carrying an instance reference to the base with no overrides,
/// plus one trailing newline. `guid` is the variant's own prefab GUID (from
/// its sidecar). A nil GUID, a nil base GUID or an empty name returns `Err`.
pub fn variant_prefab_text(
    base_guid: AssetGuid,
    name: &str,
    guid: AssetGuid,
) -> Result<String, SceneError> {
    if base_guid == AssetGuid::nil() {
        return Err(SceneError::Json(
            "variant has a nil base prefab GUID".to_owned(),
        ));
    }
    if name.trim().is_empty() {
        return Err(SceneError::Json("variant root name is empty".to_owned()));
    }
    let mut file = SceneFile::new(SceneKind::Prefab);
    let id = file.add_root(name);
    if let Some(row) = file.node_mut(id) {
        row.prefab = Some(PrefabRef {
            guid: base_guid,
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        });
    }
    prefab_text(file, guid)
}

/// The project scenes a session can switch to, as one world resource.
///
/// Keys are project-relative paths and values are parsed, validated scene
/// documents; a host installs the store before a script resumes and
/// `engine.scene.load` resolves paths against it. Cloning shares the map.
#[derive(Resource, Clone, Debug, Default)]
pub struct SceneStore {
    entries: Arc<BTreeMap<String, Arc<SceneFile>>>,
}

impl SceneStore {
    pub fn new(entries: BTreeMap<String, Arc<SceneFile>>) -> Self {
        Self {
            entries: Arc::new(entries),
        }
    }

    /// The document under one project-relative path, if loaded.
    pub fn get(&self, path: &str) -> Option<Arc<SceneFile>> {
        self.entries.get(path).cloned()
    }

    /// A copy of this store with one entry added or replaced.
    pub fn with_entry(&self, path: &str, file: Arc<SceneFile>) -> Self {
        let mut entries = (*self.entries).clone();
        entries.insert(path.to_owned(), file);
        Self {
            entries: Arc::new(entries),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// One fully expanded node after prefab resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNode {
    /// Scene-local id after expansion (unique within the resolved scene).
    pub local_id: u32,
    /// Node id in the file that declares this node.
    pub source_id: u32,
    /// Asset that declares this node (scene or prefab file).
    pub source_asset: AssetGuid,
    pub parent: Option<u32>,
    pub order: u32,
    pub name: String,
    /// Authoring eye / lock state; `hidden` is derived at spawn time.
    pub visible: bool,
    pub locked: bool,
    pub components: Map<String, Value>,
    /// Node-level `cells` field carried into the spawner, where a layer parses
    /// it against its nearest ancestor Tilemap.
    pub cells: Option<Value>,
    /// Prefab instance chain from the scene down to this node (empty = scene-owned).
    pub prefab_path: Vec<AssetGuid>,
    /// Prefab GUID when this node is an expanded instance root or a
    /// placeholder standing in for a missing prefab instance.
    pub instance_of: Option<AssetGuid>,
    /// Authoring-only list of prefab-declared component ids removed by a
    /// structural override; the spawner carries it as an inert marker.
    pub removed_components: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedScene {
    pub nodes: Vec<ResolvedNode>,
    pub roots: Vec<u32>,
    pub warnings: Vec<SceneWarning>,
}

impl ResolvedScene {
    /// Rebuild the expanded scene tree; siblings order by `(order, local_id)`.
    ///
    /// `TreeNode::id` is the resolved `local_id` (not the declaring file's
    /// `source_id`). Unknown parents degrade to roots and a node is projected at
    /// most once, so a corrupt but resolvable list can never hang or overflow
    /// the stack.
    pub fn tree(&self) -> SceneTree {
        let index = ResolvedIndex::build(self);
        let mut visited = BTreeSet::new();
        let mut roots = Vec::new();
        for &root_id in &self.roots {
            if index.nodes.contains_key(&root_id) && visited.insert(root_id) {
                roots.push(index.build_tree(root_id, &mut visited));
            }
        }
        SceneTree { roots }
    }
}

/// Read-only lookup over one resolved node list: children sorted by
/// `(order, local_id)`.
struct ResolvedIndex<'a> {
    nodes: BTreeMap<u32, &'a ResolvedNode>,
    children: BTreeMap<Option<u32>, Vec<u32>>,
}

impl<'a> ResolvedIndex<'a> {
    fn build(scene: &'a ResolvedScene) -> Self {
        let mut nodes = BTreeMap::new();
        for node in &scene.nodes {
            nodes.insert(node.local_id, node);
        }
        let mut children: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
        for node in &scene.nodes {
            let parent = node.parent.filter(|parent| nodes.contains_key(parent));
            children.entry(parent).or_default().push(node.local_id);
        }
        for ids in children.values_mut() {
            // Ids came from the node list, so the lookup is total; defaulting
            // keeps the sort panic-free anyway.
            ids.sort_by_key(|id| {
                nodes
                    .get(id)
                    .map(|node| (node.order, node.local_id))
                    .unwrap_or((0, *id))
            });
        }
        Self { nodes, children }
    }

    /// Iterative so corrupt-but-valid deep chains cannot overflow the call
    /// stack; `visited` cuts any cycle in the parent graph.
    fn build_tree(&self, root_id: u32, visited: &mut BTreeSet<u32>) -> TreeNode {
        struct Frame {
            node: TreeNode,
            children: Vec<u32>,
            next_child: usize,
        }

        fn frame(index: &ResolvedIndex<'_>, id: u32) -> Frame {
            let source = index.nodes.get(&id).copied();
            Frame {
                node: TreeNode {
                    id,
                    name: source.map(|node| node.name.clone()).unwrap_or_default(),
                    order: source.map(|node| node.order).unwrap_or(0),
                    children: Vec::new(),
                },
                children: index.children.get(&Some(id)).cloned().unwrap_or_default(),
                next_child: 0,
            }
        }

        let mut stack = vec![frame(self, root_id)];
        loop {
            let Some(top) = stack.last() else {
                // Unreachable: the loop only empties after returning a tree.
                return frame(self, root_id).node;
            };
            match top.children.get(top.next_child).copied() {
                Some(child_id) => {
                    if let Some(top) = stack.last_mut() {
                        top.next_child += 1;
                    }
                    if visited.insert(child_id) {
                        stack.push(frame(self, child_id));
                    }
                }
                None => {
                    let Some(finished) = stack.pop().map(|frame| frame.node) else {
                        return frame(self, root_id).node;
                    };
                    match stack.last_mut() {
                        Some(parent) => parent.node.children.push(finished),
                        None => return finished,
                    }
                }
            }
        }
    }
}

/// Degradations that do not abort scene loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneWarning {
    MissingPrefab {
        guid: AssetGuid,
        node: u32,
    },
    PrefabCycle {
        guid: AssetGuid,
        node: u32,
    },
    OrphanOverride {
        node: u32,
        component: String,
        field: String,
    },
    UnknownComponent {
        node: u32,
        component: String,
    },
    /// A recognized component whose JSON shape or value is invalid; the node
    /// still spawns with that component degraded to its default.
    MalformedComponent {
        node: u32,
        component: String,
        message: String,
    },
    /// Prefab expansion reached [`MAX_RESOLVED_DEPTH`]; the node stays as one
    /// placeholder and its subtree is not expanded.
    ResolveDepthExceeded {
        node: u32,
        depth: usize,
    },
    /// One structural override entry (added/removed component or added node)
    /// was dropped: unknown target, unknown component, bad value or duplicate
    /// id. The rest of the scene still loads.
    StructuralOverride {
        node: u32,
        message: String,
    },
}

impl fmt::Display for SceneWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneWarning::MissingPrefab { guid, node } => {
                write!(f, "node {node}: prefab {guid} is missing")
            }
            SceneWarning::PrefabCycle { guid, node } => {
                write!(f, "node {node}: prefab cycle involving {guid}")
            }
            SceneWarning::OrphanOverride {
                node,
                component,
                field,
            } => write!(
                f,
                "override on node {node} has no target ({component}.{field})"
            ),
            SceneWarning::UnknownComponent { node, component } => {
                write!(f, "node {node}: unknown component \"{component}\"")
            }
            SceneWarning::MalformedComponent {
                node,
                component,
                message,
            } => write!(
                f,
                "node {node}: component \"{component}\" is malformed: {message}"
            ),
            SceneWarning::ResolveDepthExceeded { node, depth } => write!(
                f,
                "node {node}: prefab expansion depth {depth} exceeds the limit of {MAX_RESOLVED_DEPTH}"
            ),
            SceneWarning::StructuralOverride { node, message } => {
                write!(f, "node {node}: structural override dropped: {message}")
            }
        }
    }
}

/// File-level corruption: returned as red text, never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneError {
    InvalidFormat {
        expected: &'static str,
        actual: String,
    },
    UnsupportedVersion(u32),
    Json(String),
    DuplicateNodeId(u32),
    MissingParent {
        node: u32,
        parent: u32,
    },
    ParentCycle {
        node: u32,
    },
    /// The parent chain is deeper than [`MAX_SCENE_DEPTH`].
    MaxDepthExceeded {
        node: u32,
        depth: usize,
    },
    /// Prefab expansion would produce more than [`MAX_RESOLVED_NODES`] nodes.
    TooManyNodes {
        limit: usize,
    },
    NextLocalIdTooSmall {
        next_local_id: u32,
        max_id: u32,
    },
    NotAPrefab,
    PrefabMultipleRoots {
        guid: AssetGuid,
        roots: usize,
    },
    PrefabCycle {
        guid: AssetGuid,
    },
    Io(String),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneError::InvalidFormat { expected, actual } => {
                write!(
                    f,
                    "invalid scene format: expected \"{expected}\", got \"{actual}\""
                )
            }
            SceneError::UnsupportedVersion(version) => {
                write!(f, "unsupported scene version {version}")
            }
            SceneError::Json(message) => write!(f, "scene JSON error: {message}"),
            SceneError::DuplicateNodeId(id) => write!(f, "duplicate node id {id}"),
            SceneError::MissingParent { node, parent } => {
                write!(f, "node {node} references missing parent {parent}")
            }
            SceneError::ParentCycle { node } => {
                write!(f, "parent cycle involving node {node}")
            }
            SceneError::MaxDepthExceeded { node, depth } => write!(
                f,
                "node {node}: parent chain depth {depth} exceeds the limit of {MAX_SCENE_DEPTH}"
            ),
            SceneError::TooManyNodes { limit } => {
                write!(f, "scene expansion exceeded the limit of {limit} nodes")
            }
            SceneError::NextLocalIdTooSmall {
                next_local_id,
                max_id,
            } => write!(
                f,
                "next_local_id {next_local_id} is not above max node id {max_id}"
            ),
            SceneError::NotAPrefab => write!(f, "scene file is not a prefab"),
            SceneError::PrefabMultipleRoots { guid, roots } => {
                write!(f, "prefab {guid} has {roots} roots (expected exactly 1)")
            }
            SceneError::PrefabCycle { guid } => write!(f, "prefab cycle involving {guid}"),
            SceneError::Io(message) => write!(f, "scene I/O error: {message}"),
        }
    }
}

impl std::error::Error for SceneError {}

/// Read-only lookup over one flat node table: children sorted by `(order, id)`.
struct NodeIndex<'a> {
    nodes: BTreeMap<u32, &'a SceneNode>,
    children: BTreeMap<Option<u32>, Vec<u32>>,
}

impl<'a> NodeIndex<'a> {
    fn build(file: &'a SceneFile) -> Self {
        let mut nodes = BTreeMap::new();
        let mut children: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
        for node in &file.nodes {
            nodes.insert(node.id, node);
            children.entry(node.parent).or_default().push(node.id);
        }
        for ids in children.values_mut() {
            // Every id came from the same node list, so the lookup is total;
            // defaulting keeps the sort panic-free anyway.
            ids.sort_by_key(|id| (nodes.get(id).map(|node| node.order).unwrap_or(0), *id));
        }
        Self { nodes, children }
    }

    fn node(&self, id: u32) -> Option<&'a SceneNode> {
        self.nodes.get(&id).copied()
    }

    fn roots(&self) -> &[u32] {
        self.children.get(&None).map(Vec::as_slice).unwrap_or(&[])
    }

    fn children_of(&self, parent: u32) -> &[u32] {
        self.children
            .get(&Some(parent))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Project one validated subtree. Iterative so corrupt-but-valid deep
    /// chains cannot overflow the call stack.
    fn build_tree(&self, root_id: u32) -> TreeNode {
        struct Frame {
            node: TreeNode,
            children: Vec<u32>,
            next_child: usize,
        }

        fn frame(index: &NodeIndex<'_>, id: u32) -> Frame {
            let source = index.node(id);
            Frame {
                node: TreeNode {
                    id,
                    name: source.map(|n| n.name.clone()).unwrap_or_default(),
                    order: source.map(|n| n.order).unwrap_or(0),
                    children: Vec::new(),
                },
                children: index.children_of(id).to_vec(),
                next_child: 0,
            }
        }

        let mut stack = vec![frame(self, root_id)];
        loop {
            let Some(top) = stack.last() else {
                // Unreachable: the loop only empties after returning a tree.
                return frame(self, root_id).node;
            };
            let next_child = top.children.get(top.next_child).copied();
            match next_child {
                Some(child_id) => {
                    if let Some(top) = stack.last_mut() {
                        top.next_child += 1;
                    }
                    stack.push(frame(self, child_id));
                }
                None => {
                    let Some(finished) = stack.pop().map(|frame| frame.node) else {
                        return frame(self, root_id).node;
                    };
                    match stack.last_mut() {
                        Some(parent) => parent.node.children.push(finished),
                        None => return finished,
                    }
                }
            }
        }
    }
}

/// Expansion state for [`SceneFile::resolve`].
struct Resolver<'a> {
    prefabs: &'a PrefabLibrary,
    nodes: Vec<ResolvedNode>,
    warnings: Vec<SceneWarning>,
    next_local_id: u32,
    /// Scene-local node ids already claimed by added nodes, per declaring file.
    declared_ids: BTreeMap<AssetGuid, BTreeSet<u32>>,
}

impl Resolver<'_> {
    fn alloc_local_id(&mut self) -> Result<u32, SceneError> {
        if self.nodes.len() >= MAX_RESOLVED_NODES {
            return Err(SceneError::TooManyNodes {
                limit: MAX_RESOLVED_NODES,
            });
        }
        let local_id = self.next_local_id;
        self.next_local_id = self.next_local_id.saturating_add(1);
        Ok(local_id)
    }

    fn node_mut(&mut self, local_id: u32) -> Option<&mut ResolvedNode> {
        let index = usize::try_from(local_id.checked_sub(1)?).ok()?;
        self.nodes
            .get_mut(index)
            .filter(|node| node.local_id == local_id)
    }

    /// Append one declared node of `file` and its declared children; returns
    /// the resolved local id standing in for it.
    ///
    /// `depth` counts expansion nesting. At [`MAX_RESOLVED_DEPTH`] the node
    /// degrades to one placeholder and its subtree is skipped, so hostile
    /// nesting cannot exhaust the call stack. Past [`MAX_RESOLVED_NODES`] the
    /// expansion stops with [`SceneError::TooManyNodes`] instead of growing.
    fn expand_declared(
        &mut self,
        file_guid: AssetGuid,
        index: &NodeIndex<'_>,
        node: &SceneNode,
        parent: Option<u32>,
        chain: &[AssetGuid],
        depth: usize,
    ) -> Result<u32, SceneError> {
        if depth >= MAX_RESOLVED_DEPTH {
            let local_id = self.push_placeholder(file_guid, node, parent, chain)?;
            self.warnings.push(SceneWarning::ResolveDepthExceeded {
                node: node.id,
                depth,
            });
            return Ok(local_id);
        }
        if node.prefab.is_some() {
            return self.expand_instance(file_guid, index, node, parent, chain, depth, true);
        }

        let local_id = self.alloc_local_id()?;
        self.nodes.push(ResolvedNode {
            local_id,
            source_id: node.id,
            source_asset: file_guid,
            parent,
            order: node.order,
            name: node.name.clone(),
            visible: node.visible,
            locked: node.locked,
            components: node.components.clone(),
            cells: node.cells.clone(),
            prefab_path: chain.to_vec(),
            instance_of: None,
            removed_components: Vec::new(),
        });
        self.expand_declared_children(file_guid, index, node, local_id, chain, depth)?;
        Ok(local_id)
    }

    fn expand_declared_children(
        &mut self,
        file_guid: AssetGuid,
        index: &NodeIndex<'_>,
        node: &SceneNode,
        parent_local: u32,
        chain: &[AssetGuid],
        depth: usize,
    ) -> Result<(), SceneError> {
        for &child_id in index.children_of(node.id) {
            if let Some(child) = index.node(child_id) {
                self.expand_declared(
                    file_guid,
                    index,
                    child,
                    Some(parent_local),
                    chain,
                    depth + 1,
                )?;
            }
        }
        Ok(())
    }

    /// A node whose prefab cannot be expanded stays as one placeholder node;
    /// its explicit children are expanded afterwards by the caller.
    fn push_placeholder(
        &mut self,
        file_guid: AssetGuid,
        node: &SceneNode,
        parent: Option<u32>,
        chain: &[AssetGuid],
    ) -> Result<u32, SceneError> {
        let local_id = self.alloc_local_id()?;
        self.nodes.push(ResolvedNode {
            local_id,
            source_id: node.id,
            source_asset: file_guid,
            parent,
            order: node.order,
            name: node.name.clone(),
            visible: node.visible,
            locked: node.locked,
            components: node.components.clone(),
            cells: node.cells.clone(),
            prefab_path: chain.to_vec(),
            instance_of: node.prefab.as_ref().map(|prefab| prefab.guid),
            removed_components: Vec::new(),
        });
        Ok(local_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_instance(
        &mut self,
        file_guid: AssetGuid,
        index: &NodeIndex<'_>,
        node: &SceneNode,
        parent: Option<u32>,
        chain: &[AssetGuid],
        depth: usize,
        expand_file_children: bool,
    ) -> Result<u32, SceneError> {
        let Some(prefab_ref) = node.prefab.as_ref() else {
            return self.expand_declared(file_guid, index, node, parent, chain, depth);
        };
        let target = prefab_ref.guid;

        // A guid already on the chain would recurse forever: stop at one
        // placeholder and keep the explicit children of the instance.
        if chain.contains(&target) {
            let local_id = self.push_placeholder(file_guid, node, parent, chain)?;
            self.warnings.push(SceneWarning::PrefabCycle {
                guid: target,
                node: node.id,
            });
            if expand_file_children {
                self.expand_declared_children(file_guid, index, node, local_id, chain, depth)?;
            }
            return Ok(local_id);
        }

        // Copy the shared library reference so the target file borrow does not
        // conflict with `&mut self` during expansion.
        let prefabs: &PrefabLibrary = self.prefabs;
        let Some(prefab_file) = prefabs.get(target) else {
            let local_id = self.push_placeholder(file_guid, node, parent, chain)?;
            self.warnings.push(SceneWarning::MissingPrefab {
                guid: target,
                node: node.id,
            });
            if expand_file_children {
                self.expand_declared_children(file_guid, index, node, local_id, chain, depth)?;
            }
            return Ok(local_id);
        };

        let prefab_index = NodeIndex::build(prefab_file);
        let Some(prefab_root) = prefab_index
            .roots()
            .first()
            .and_then(|root_id| prefab_index.node(*root_id))
        else {
            // `PrefabLibrary::insert` rejects root-less files; degrade the same
            // way as a missing prefab instead of panicking.
            let local_id = self.push_placeholder(file_guid, node, parent, chain)?;
            self.warnings.push(SceneWarning::MissingPrefab {
                guid: target,
                node: node.id,
            });
            if expand_file_children {
                self.expand_declared_children(file_guid, index, node, local_id, chain, depth)?;
            }
            return Ok(local_id);
        };

        let mut nested_chain = chain.to_vec();
        nested_chain.push(target);

        // The prefab root does not add a node of its own: its expanded node is
        // the instance node itself.
        let start = self.nodes.len();
        let root_local = self.expand_declared(
            target,
            &prefab_index,
            prefab_root,
            parent,
            &nested_chain,
            depth + 1,
        )?;

        // Prefab-local id -> resolved id, built before the root provenance is
        // rewritten. Only nodes declared by the target file qualify.
        let mut source_map: BTreeMap<u32, u32> = BTreeMap::new();
        for resolved in &self.nodes[start..] {
            if resolved.source_asset == target {
                source_map.insert(resolved.source_id, resolved.local_id);
            }
        }
        // Parent keys of added nodes may also name a nested prefab's internal
        // node (a scene child hung under a nested instance's internal node).
        // Nested internal ids win over a colliding nested-instance row id, while
        // the outer prefab's own ordinary nodes still win over nested ids.
        let mut added_parent_map: BTreeMap<u32, u32> = BTreeMap::new();
        for resolved in &self.nodes[start..] {
            if resolved.source_asset != target {
                added_parent_map.insert(resolved.source_id, resolved.local_id);
            }
        }
        for resolved in &self.nodes[start..] {
            if resolved.source_asset == target {
                if resolved.instance_of.is_some() {
                    added_parent_map
                        .entry(resolved.source_id)
                        .or_insert(resolved.local_id);
                } else {
                    added_parent_map.insert(resolved.source_id, resolved.local_id);
                }
            }
        }

        for property in &prefab_ref.overrides {
            let applied = source_map
                .get(&property.node)
                .and_then(|&local_id| self.node_mut(local_id))
                .map(|resolved| {
                    crate::scene_runtime::apply_property_override(
                        &mut resolved.components,
                        &property.component,
                        &property.field,
                        &property.value,
                    )
                });
            match applied {
                Some(Ok(())) => {}
                // Unknown target node/component or a bad path: warn and skip
                // this override, never abort the scene.
                Some(Err(_)) | None => self.warnings.push(SceneWarning::OrphanOverride {
                    node: property.node,
                    component: property.component.clone(),
                    field: property.field.clone(),
                }),
            }
        }

        // Structural overrides run after property overrides: removed
        // components, then added components, then added nodes.
        for removed in &prefab_ref.removed_components {
            let Some(&local_id) = source_map.get(&removed.node) else {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: removed.node,
                    message: format!(
                        "removed component {:?}: target node is not in the prefab",
                        removed.component
                    ),
                });
                continue;
            };
            let Some(spec) = crate::scene_runtime::component_specs()
                .iter()
                .find(|spec| spec.id == removed.component)
            else {
                if removed.component == crate::scene_runtime::USER_FIELDS_ID {
                    if let Some(resolved) = self.node_mut(local_id) {
                        resolved.components.remove(&removed.component);
                        if !resolved.removed_components.contains(&removed.component) {
                            resolved.removed_components.push(removed.component.clone());
                        }
                    }
                    continue;
                }
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: removed.node,
                    message: format!("unknown component {:?}", removed.component),
                });
                continue;
            };
            if spec.implicit {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: removed.node,
                    message: format!(
                        "component {:?} is implicit and cannot be removed",
                        removed.component
                    ),
                });
                continue;
            }
            let Some(resolved) = self.node_mut(local_id) else {
                continue;
            };
            resolved.components.remove(&removed.component);
            if !resolved.removed_components.contains(&removed.component) {
                resolved.removed_components.push(removed.component.clone());
            }
        }

        for added in &prefab_ref.added_components {
            let Some(&local_id) = source_map.get(&added.node) else {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.node,
                    message: format!(
                        "added component {:?}: target node is not in the prefab",
                        added.component
                    ),
                });
                continue;
            };
            let is_user_fields = added.component == crate::scene_runtime::USER_FIELDS_ID;
            let spec = crate::scene_runtime::component_specs()
                .iter()
                .find(|spec| spec.id == added.component);
            if !is_user_fields && spec.is_none() {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.node,
                    message: format!("unknown component {:?}", added.component),
                });
                continue;
            }
            let valid = if is_user_fields {
                crate::user::parse_user_fields_block(&added.value).is_ok()
            } else {
                let mut probe = Map::new();
                probe.insert(added.component.clone(), added.value.clone());
                let loaded = crate::scene_runtime::load_node_state(&probe, added.node);
                matches!(
                    loaded.state(&added.component),
                    Some(crate::scene_runtime::LoadedState::Parsed(_))
                )
            };
            if !valid {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.node,
                    message: format!(
                        "component {:?} value does not match its schema",
                        added.component
                    ),
                });
                continue;
            }
            let Some(resolved) = self.node_mut(local_id) else {
                continue;
            };
            let implicit_present = spec.is_some_and(|spec| spec.implicit);
            if implicit_present || resolved.components.contains_key(&added.component) {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.node,
                    message: format!(
                        "component {:?} is already present on the node",
                        added.component
                    ),
                });
                continue;
            }
            resolved
                .components
                .insert(added.component.clone(), added.value.clone());
        }

        if let Some(root) = self.node_mut(root_local) {
            // Instance components sit on top of the prefab defaults.
            merge_objects(&mut root.components, &node.components);
            root.source_asset = file_guid;
            root.source_id = node.id;
            root.name = node.name.clone();
            root.visible = node.visible;
            root.locked = node.locked;
            root.parent = parent;
            root.order = node.order;
            if node.cells.is_some() {
                root.cells = node.cells.clone();
            }
            root.prefab_path = nested_chain;
            root.instance_of = Some(target);
        }

        self.expand_added_nodes(
            file_guid,
            index,
            &prefab_ref.added_nodes,
            root_local,
            &added_parent_map,
            chain,
            depth,
        )?;

        // Children declared on the instance node live in the current file, so
        // they keep the current chain (without the target guid).
        if expand_file_children {
            self.expand_declared_children(file_guid, index, node, root_local, chain, depth)?;
        }
        Ok(root_local)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_added_nodes(
        &mut self,
        file_guid: AssetGuid,
        index: &NodeIndex<'_>,
        added_nodes: &[SceneNode],
        root_local: u32,
        source_map: &BTreeMap<u32, u32>,
        chain: &[AssetGuid],
        depth: usize,
    ) -> Result<(), SceneError> {
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut accepted: Vec<&SceneNode> = Vec::new();
        for added in added_nodes {
            if !seen.insert(added.id) {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.id,
                    message: "duplicate added node id; entry skipped".to_owned(),
                });
                continue;
            }
            if index.node(added.id).is_some()
                || self
                    .declared_ids
                    .get(&file_guid)
                    .is_some_and(|ids| ids.contains(&added.id))
            {
                self.warnings.push(SceneWarning::StructuralOverride {
                    node: added.id,
                    message: "added node id collides with a declared node id; entry skipped"
                        .to_owned(),
                });
                continue;
            }
            accepted.push(added);
        }
        if accepted.is_empty() {
            return Ok(());
        }
        for added in &accepted {
            self.declared_ids
                .entry(file_guid)
                .or_default()
                .insert(added.id);
        }
        let accepted_ids: BTreeSet<u32> = accepted.iter().map(|node| node.id).collect();
        enum ParentRef {
            Fixed(u32),
            Added(u32),
        }
        // Classify every accepted entry by its parent in one pass so the
        // resolution below is linear and array order cannot make it quadratic.
        let mut parent_refs: BTreeMap<u32, ParentRef> = BTreeMap::new();
        for added in &accepted {
            let parent_ref = match added.parent {
                None => ParentRef::Fixed(root_local),
                Some(parent_id) => {
                    if accepted_ids.contains(&parent_id) {
                        ParentRef::Added(parent_id)
                    } else if let Some(&local) = source_map.get(&parent_id) {
                        ParentRef::Fixed(local)
                    } else {
                        self.warnings.push(SceneWarning::StructuralOverride {
                            node: added.id,
                            message: format!(
                                "added node parent {parent_id} is not a prefab node or added node; attached to the instance root"
                            ),
                        });
                        ParentRef::Fixed(root_local)
                    }
                }
            };
            parent_refs.insert(added.id, parent_ref);
        }
        let by_id: BTreeMap<u32, &SceneNode> =
            accepted.iter().map(|node| (node.id, *node)).collect();
        let mut added_locals: BTreeMap<u32, u32> = BTreeMap::new();
        let mut failed: BTreeSet<u32> = BTreeSet::new();
        for added in &accepted {
            if added_locals.contains_key(&added.id) || failed.contains(&added.id) {
                continue;
            }
            // Walk the parent chain until a resolved parent or a fixed one is
            // reached; each node is spawned on the way back, so a child listed
            // before its parent spawns in the same linear walk.
            let mut path: Vec<u32> = Vec::new();
            let mut on_path: BTreeSet<u32> = BTreeSet::new();
            let mut current = added.id;
            let parent_local: Option<u32>;
            loop {
                if let Some(&local) = added_locals.get(&current) {
                    parent_local = Some(local);
                    break;
                }
                if failed.contains(&current)
                    || !on_path.insert(current)
                    || !by_id.contains_key(&current)
                {
                    parent_local = None;
                    break;
                }
                path.push(current);
                match parent_refs.get(&current) {
                    Some(ParentRef::Fixed(local)) => {
                        parent_local = Some(*local);
                        break;
                    }
                    Some(ParentRef::Added(parent_id)) => {
                        current = *parent_id;
                    }
                    None => {
                        parent_local = None;
                        break;
                    }
                }
            }
            let Some(mut carry_local) = parent_local else {
                failed.extend(path);
                continue;
            };
            for node_id in path.into_iter().rev() {
                let Some(node) = by_id.get(&node_id).copied() else {
                    break;
                };
                let local_id = if node.prefab.is_some() {
                    self.expand_instance(
                        file_guid,
                        index,
                        node,
                        Some(carry_local),
                        chain,
                        depth,
                        false,
                    )?
                } else {
                    self.push_added_plain(file_guid, node, carry_local, chain)?
                };
                added_locals.insert(node_id, local_id);
                carry_local = local_id;
            }
        }
        // Entries left over (a parent cycle) degrade to the instance root with
        // one warning each, in declaration order.
        for added in &accepted {
            if added_locals.contains_key(&added.id) {
                continue;
            }
            self.warnings.push(SceneWarning::StructuralOverride {
                node: added.id,
                message:
                    "added node parent chain cannot be resolved; attached to the instance root"
                        .to_owned(),
            });
            let local_id = if added.prefab.is_some() {
                self.expand_instance(
                    file_guid,
                    index,
                    added,
                    Some(root_local),
                    chain,
                    depth,
                    false,
                )?
            } else {
                self.push_added_plain(file_guid, added, root_local, chain)?
            };
            added_locals.insert(added.id, local_id);
        }
        Ok(())
    }

    fn push_added_plain(
        &mut self,
        file_guid: AssetGuid,
        node: &SceneNode,
        parent_local: u32,
        chain: &[AssetGuid],
    ) -> Result<u32, SceneError> {
        let local_id = self.alloc_local_id()?;
        self.nodes.push(ResolvedNode {
            local_id,
            source_id: node.id,
            source_asset: file_guid,
            parent: Some(parent_local),
            order: node.order,
            name: node.name.clone(),
            visible: node.visible,
            locked: node.locked,
            components: node.components.clone(),
            cells: node.cells.clone(),
            prefab_path: chain.to_vec(),
            instance_of: None,
            removed_components: Vec::new(),
        });
        Ok(local_id)
    }
}

/// Recursively merge `source` into `target`: objects merge by key, arrays and
/// scalars replace wholesale.
fn merge_objects(target: &mut Map<String, Value>, source: &Map<String, Value>) {
    for (key, source_value) in source {
        match (target.get_mut(key), source_value) {
            (Some(Value::Object(target_object)), Value::Object(source_object)) => {
                merge_objects(target_object, source_object);
            }
            _ => {
                target.insert(key.clone(), source_value.clone());
            }
        }
    }
}
