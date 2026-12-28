//! Sandbox validation for the authoring document.
//!
//! The authoring world never runs game scripts. A script edit or a scene load
//! exports the authoring document, assembles a throwaway world from it in a
//! fresh script context and evaluates the source there; only the report
//! survives, the sandbox world and its QuickJS runtime are dropped whole.
//!
//! The sandbox is the real engine, not a syntax check: a runtime failure is
//! the same red text a play session would produce. The document world it was
//! built from is only read, so its entity hashes cannot move.

use colina_binding::AppSim;
use colina_engine::{
    ComponentRegistry, EngineWorld, PrefabLibrary, PrefabStore, SceneFile, SceneStore, ScriptState,
    SpriteKeyTable, TableStore, TileSetStore, BOOT_SCENE,
};

use crate::ui_state::UiState;

/// Logical viewport the sandbox applies UI commands against. Layout is not
/// the point here — only the reasons the tree refuses a command — so any
/// surface size works; this one is the engine's reference arena.
const SANDBOX_VIEWPORT: (f32, f32) = (1280.0, 720.0);

/// Outcome of one sandbox validation. Everything the host reports about the
/// authoring script comes from here: the document world has no VM to read.
#[derive(Clone, Debug, Default)]
pub struct ScriptCheck {
    /// The sandbox's QuickJS runtime came up (false = degraded mode).
    pub available: bool,
    /// The top-level evaluation failure, if any: the host's red text.
    pub error: Option<String>,
    /// Failures the fuse counted, the top-level throw included.
    pub errors: u32,
    /// The fuse tripped: callbacks would stop (a watchdog cut trips at once).
    pub fuse: bool,
    /// Declared state the top level left behind.
    pub state: Option<ScriptState>,
    /// Why the script's `engine.ui.*` commands were refused, style errors
    /// included. The tree itself is dropped with the sandbox.
    pub ui_errors: Vec<String>,
}

impl ScriptCheck {
    /// A check that never reached a sandbox (the document did not export or
    /// the sandbox world did not assemble).
    fn failed(error: String) -> Self {
        Self {
            error: Some(error),
            ..Self::default()
        }
    }
}

/// The built-in boot document, parsed. A first-party file a test pins, so a
/// parse failure is a build defect.
pub fn boot_document() -> SceneFile {
    SceneFile::from_json_str(BOOT_SCENE).expect("the built-in boot scene parses")
}

/// Evaluate `src` in a fresh context on `engine` and collect what a play
/// session would report: the fuse, the declared state, and the reasons the
/// panel tree refused a command. The world is consumed and dropped with the
/// VM.
pub fn check(engine: EngineWorld, src: &str) -> ScriptCheck {
    let mut sim = AppSim::resume(engine, src);
    let available = sim.script_available();
    let error = sim.last_script_error().map(str::to_owned);
    let errors = sim.script_error_count();
    let fuse = sim.fuse_tripped();
    let state = sim.engine.borrow().script_state().cloned();
    // The panel tree belongs to the script context: apply what the top level
    // queued to a throwaway tree, keep only the refusal reasons.
    let mut ui = UiState::new();
    let (commands, dropped) = sim.drain_ui_commands();
    ui.apply(commands, dropped, SANDBOX_VIEWPORT);
    let ui_errors = ui.errors();
    ScriptCheck {
        available,
        error,
        errors,
        fuse,
        state,
        ui_errors,
    }
}

/// Validate `src` against the document `world` exports. The authoring world is
/// only read (an export walks the ECS and the source document); the sandbox
/// world is assembled from that export with `prefabs`, receives the host table
/// and tile set snapshots, the authoring world's [`PrefabStore`] and the host
/// scene library before the script top level runs, and is dropped before this
/// returns.
pub fn check_world(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    src: &str,
    tables: &TableStore,
    tilesets: &TileSetStore,
    prefabs: &PrefabLibrary,
    scenes: &SceneStore,
) -> ScriptCheck {
    let document = match world.export_scene_file(registry) {
        Ok(document) => document,
        Err(error) => {
            return ScriptCheck::failed(format!("the authoring world does not export: {error}"))
        }
    };
    let author_store = world.world().get_resource::<PrefabStore>().cloned();
    match EngineWorld::from_scene_document(document, world.seed(), world.layer_mask(), prefabs) {
        Ok((mut sandbox, _report)) => {
            sandbox.world_mut().insert_resource(tables.clone());
            sandbox.world_mut().insert_resource(tilesets.clone());
            sandbox.world_mut().insert_resource(scenes.clone());
            if let Some(store) = author_store {
                sandbox.world_mut().insert_resource(store);
            }
            check(sandbox, src)
        }
        Err(error) => ScriptCheck::failed(format!("the sandbox world does not assemble: {error}")),
    }
}

/// Fold one validation into what a host holds. A passing check becomes the
/// record — its source is the script a play session will run — and a refused
/// one leaves `held` as it is: the readings keep describing the held source,
/// not the script just refused, whose text comes back as the red line.
pub fn adopt(check: ScriptCheck, held: &ScriptCheck) -> (ScriptCheck, Option<String>) {
    match check.error.clone() {
        Some(error) => (held.clone(), Some(error)),
        None => (check, None),
    }
}

/// The world one play session runs: export the authoring document, assemble a
/// fresh world from it at the author's seed and visibility mask with
/// `prefabs`, and install the sprite key table before any script runs (the
/// session script's top level may spawn sprites). Only document nodes enter
/// the session: entities the authoring world generated at runtime have no row
/// to export. The exported document is returned too: the caller registers it
/// in the session's [`SceneStore`] under the boot scene path without
/// serializing it again.
///
/// The export computes its prefab-instance differences against the authoring
/// world's [`PrefabStore`] library while the new world resolves against
/// `prefabs` — the host library snapshot taken at session entry. The returned
/// warnings are the export's warnings followed by the assembly report's.
///
/// The caller resumes the returned world with the script source; the prefab
/// and table snapshots, texture slots and the clip table are installed around
/// that, the same order a world swap has always used.
pub fn session_world(
    author: &EngineWorld,
    registry: &ComponentRegistry,
    sprite_keys: SpriteKeyTable,
    prefabs: &PrefabLibrary,
) -> Result<(EngineWorld, SceneFile, Vec<String>), String> {
    let (document, mut warnings) = author
        .export_scene_file_with_warnings(registry)
        .map_err(|error| format!("the authoring world does not export: {error}"))?;
    let (mut world, report) = EngineWorld::from_scene_document(
        document.clone(),
        author.seed(),
        author.layer_mask(),
        prefabs,
    )
    .map_err(|error| format!("the session world does not assemble: {error}"))?;
    warnings.extend(report.warnings);
    world.world_mut().insert_resource(sprite_keys);
    Ok((world, document, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use colina_binding::SCRIPT_FUSE_THRESHOLD;
    use colina_engine::{entity_hashes, state_hash, DEFAULT_SEED};

    const ALL_VISIBLE: u32 = u32::MAX;

    fn prefab_guid() -> colina_engine::AssetGuid {
        colina_engine::AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_00f1)
    }

    fn turret_prefab(root_x: f32) -> SceneFile {
        let mut prefab = SceneFile::new(colina_engine::SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(
                root,
                "Transform",
                serde_json::json!({ "translation": [root_x, 0.0] }),
            )
            .expect("root transform");
        let child = prefab.add_child(root, "Barrel");
        prefab
            .set_component(
                child,
                "Transform",
                serde_json::json!({ "translation": [10.0, 0.0] }),
            )
            .expect("child transform");
        prefab
    }

    fn instance_scene(guid: colina_engine::AssetGuid) -> SceneFile {
        let mut scene = SceneFile::new(colina_engine::SceneKind::Scene);
        let row = scene.add_root("Instance");
        scene.node_mut(row).expect("row exists").prefab = Some(colina_engine::PrefabRef {
            guid,
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: serde_json::Map::new(),
        });
        scene
    }

    fn library_with(guid: colina_engine::AssetGuid, file: SceneFile) -> PrefabLibrary {
        let mut library = PrefabLibrary::new();
        library.insert(guid, file).expect("prefab registers");
        library
    }

    fn prefab_store(
        library: Arc<PrefabLibrary>,
        paths: &[(&str, colina_engine::AssetGuid)],
    ) -> PrefabStore {
        PrefabStore {
            library,
            paths: paths
                .iter()
                .map(|(path, guid)| ((*path).to_owned(), *guid))
                .collect(),
        }
    }

    fn boot_world() -> EngineWorld {
        let (world, report) = EngineWorld::from_scene_document(
            boot_document(),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &PrefabLibrary::new(),
        )
        .expect("the boot document loads");
        assert_eq!(report.nodes, 122, "61 roots plus one Hitbox child each");
        world
    }

    #[test]
    fn a_world_from_the_document_carries_its_seed_and_mask() {
        let (world, report) = EngineWorld::from_scene_document(
            boot_document(),
            DEFAULT_SEED,
            0x1,
            &PrefabLibrary::new(),
        )
        .expect("assembles");
        assert_eq!(report.nodes, 122);
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(world.layer_mask(), 0x1, "the given mask is installed");
        assert_eq!(world.seed(), DEFAULT_SEED);
    }

    #[test]
    fn an_export_reassembles_to_the_same_entity_hashes() {
        let world = boot_world();
        let document = world
            .export_scene_file(&ComponentRegistry::with_builtins())
            .expect("the boot world exports");
        let (rebuilt, report) = EngineWorld::from_scene_document(
            document,
            world.seed(),
            world.layer_mask(),
            &PrefabLibrary::new(),
        )
        .expect("the export reloads");
        assert_eq!(report.nodes, 122);
        assert_eq!(
            entity_hashes(world.world()).expect("hashes the source world"),
            entity_hashes(rebuilt.world()).expect("hashes the rebuilt world"),
            "every document entity keeps its digest across export and reload"
        );
        assert_eq!(
            state_hash(world.world()).expect("hashes the source world"),
            state_hash(rebuilt.world()).expect("hashes the rebuilt world"),
            "the whole world digest matches, not only the entity rows"
        );
    }

    #[test]
    fn a_check_reads_the_document_and_leaves_its_world_untouched() {
        let world = boot_world();
        let before = state_hash(world.world()).expect("hashes before the check");
        let src = r#"
            const state = engine.state.declare({ monsters: engine.count("monster"), spawned: 0 });
            state.spawned = 2;
        "#;
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            src,
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available, "the sandbox VM comes up");
        assert_eq!(check.error, None, "{:?}", check.error);
        assert_eq!(check.errors, 0);
        assert!(!check.fuse);
        let state = check.state.expect("the top level declared state");
        assert_eq!(
            state.read("monsters").expect("declared"),
            &colina_engine::StateValue::Number(60.0),
            "the sandbox ran on the exported document"
        );
        assert_eq!(
            state.read("spawned").expect("declared"),
            &colina_engine::StateValue::Number(2.0)
        );
        assert_eq!(
            state_hash(world.world()).expect("hashes after the check"),
            before,
            "validation only reads the authoring world"
        );
    }

    #[test]
    fn a_top_level_throw_counts_once() {
        let world = boot_world();
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            r#"throw new Error("sandbox boom");"#,
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available);
        let error = check.error.expect("the throw is kept as red text");
        assert!(error.contains("sandbox boom"), "{error}");
        assert_eq!(check.errors, 1, "one throw is one strike, not a fuse trip");
        assert!(!check.fuse);
        assert!(check.ui_errors.is_empty(), "{:?}", check.ui_errors);
    }

    #[test]
    fn a_watchdog_cut_trips_the_fuse() {
        let world = boot_world();
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            "while (true) {}",
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available, "the runtime came up; the script ran away");
        assert!(check.error.is_some(), "the cut is reported");
        assert_eq!(
            check.errors, SCRIPT_FUSE_THRESHOLD,
            "a watchdog cut trips the fuse at once"
        );
        assert!(check.fuse);
    }

    #[test]
    fn ui_style_errors_reach_the_record() {
        let world = boot_world();
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            r##"engine.ui.panel(0, { bgg: "#FFFFFF" });"##,
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert_eq!(check.error, None, "{:?}", check.error);
        assert!(
            check.ui_errors.iter().any(|error| error.contains("bgg")),
            "the tree's refusal reason is kept: {:?}",
            check.ui_errors
        );
    }

    #[test]
    fn an_empty_world_exports_and_checks_as_an_empty_document() {
        let world = EngineWorld::new();
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            "var ok = 1;",
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available);
        assert_eq!(check.error, None);
    }

    #[test]
    fn the_sandbox_sees_the_table_snapshot_before_the_top_level_runs() {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use colina_engine::{table_entries_digest, StateValue};

        let world = boot_world();
        let mut entries = BTreeMap::new();
        entries.insert(
            "data/demo.asset".to_owned(),
            Arc::from(r#"{"path":"data/demo.asset","columns":[],"rows":[{"id":"a"},{"id":"b"}]}"#),
        );
        let digest = table_entries_digest(std::iter::once(("data/demo.asset", "raw")));
        let tables = TableStore::new(entries, digest);
        let src = r#"
            const demo = engine.data.table("data/demo.asset");
            if (demo === null || demo.rows.length !== 2) throw new Error("table not loaded");
            const state = engine.state.declare({ rows: demo.rows.length });
        "#;
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            src,
            &tables,
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available);
        assert_eq!(check.error, None, "{:?}", check.error);
        let state = check.state.expect("the top level declared state");
        assert_eq!(
            state.read("rows").expect("declared"),
            &StateValue::Number(2.0)
        );

        let missing = r#"if (engine.data.table("data/demo.asset") !== null) throw new Error("unexpected table");"#;
        let check = check_world(
            &world,
            &ComponentRegistry::with_builtins(),
            missing,
            &TableStore::default(),
            &TileSetStore::default(),
            &PrefabLibrary::new(),
            &SceneStore::default(),
        );
        assert!(check.available);
        assert_eq!(check.error, None, "{:?}", check.error);
    }

    #[test]
    fn session_world_resolves_with_the_given_library_but_diffs_against_the_author_store() {
        use colina_engine::pick::resolve_handle_in;
        use colina_engine::{EntityHandle, LocalTransform};

        let registry = ComponentRegistry::with_builtins();
        let guid = prefab_guid();
        let old_lib = Arc::new(library_with(guid, turret_prefab(0.0)));
        let new_lib = Arc::new(library_with(guid, turret_prefab(5.0)));
        let (mut author, report) = EngineWorld::from_scene_document(
            instance_scene(guid),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &old_lib,
        )
        .expect("author scene loads");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        author
            .world_mut()
            .insert_resource(prefab_store(Arc::clone(&old_lib), &[]));

        let (session, _document, warnings) =
            session_world(&author, &registry, SpriteKeyTable::new(), &new_lib)
                .expect("session assembles");
        assert!(warnings.is_empty(), "{warnings:?}");
        let root = resolve_handle_in(
            session.world(),
            colina_engine::AssetGuid::nil(),
            EntityHandle::Local(1),
        )
        .expect("instance root");
        assert_eq!(
            session
                .world()
                .get::<LocalTransform>(root)
                .expect("root local")
                .translation
                .x,
            5.0,
            "the session resolves with the given library"
        );
        let author_root = resolve_handle_in(
            author.world(),
            colina_engine::AssetGuid::nil(),
            EntityHandle::Local(1),
        )
        .expect("author instance root");
        assert_eq!(
            author
                .world()
                .get::<LocalTransform>(author_root)
                .expect("author root local")
                .translation
                .x,
            0.0,
            "the authoring world keeps its snapshot"
        );
    }

    #[test]
    fn session_world_merges_export_and_resolve_warnings() {
        use colina_engine::pick::resolve_handle_in;
        use colina_engine::{AssetGuid, EntityHandle};

        let registry = ComponentRegistry::with_builtins();
        let guid = prefab_guid();
        let (mut author, _report) = EngineWorld::from_scene_document(
            instance_scene(guid),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &PrefabLibrary::new(),
        )
        .expect("a missing prefab still loads as a placeholder");
        author
            .world_mut()
            .insert_resource(prefab_store(Arc::new(PrefabLibrary::new()), &[]));

        let (session, _document, warnings) = session_world(
            &author,
            &registry,
            SpriteKeyTable::new(),
            &PrefabLibrary::new(),
        )
        .expect("session assembles");
        let guid_text = guid.to_string();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("not loaded in the scene library") && w.contains(&guid_text)),
            "export warnings are reported: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("is missing") && w.contains(&guid_text)),
            "resolve warnings are reported: {warnings:?}"
        );
        assert!(
            resolve_handle_in(session.world(), AssetGuid::nil(), EntityHandle::Local(1)).is_some(),
            "the placeholder root still loads"
        );
    }

    #[test]
    fn the_sandbox_resolves_and_spawns_from_the_author_prefab_store() {
        use colina_engine::StateValue;

        let registry = ComponentRegistry::with_builtins();
        let guid = prefab_guid();
        let library = Arc::new(library_with(guid, turret_prefab(0.0)));
        let (mut author, _report) = EngineWorld::from_scene_document(
            instance_scene(guid),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &library,
        )
        .expect("author scene loads");
        author.world_mut().insert_resource(prefab_store(
            Arc::clone(&library),
            &[("prefabs/turret.prefab", guid)],
        ));
        let src = r#"
            const id = engine.prefab.spawn("prefabs/turret.prefab", 30, 40);
            engine.state.declare({ spawned: id !== 0 });
        "#;
        let check = check_world(
            &author,
            &registry,
            src,
            &TableStore::default(),
            &TileSetStore::default(),
            &library,
            &SceneStore::default(),
        );
        assert!(check.available, "the sandbox VM comes up");
        assert_eq!(check.error, None, "{:?}", check.error);
        let state = check.state.expect("the top level declared state");
        assert_eq!(
            state.read("spawned").expect("declared"),
            &StateValue::Bool(true),
            "the sandbox spawns through the author world's prefab store"
        );
    }

    #[test]
    fn a_refused_source_leaves_the_held_record_in_place() {
        let held = ScriptCheck {
            available: true,
            state: Some(ScriptState::default()),
            ..ScriptCheck::default()
        };
        let (kept, error) = adopt(ScriptCheck::failed("unexpected token".to_owned()), &held);
        assert_eq!(error.as_deref(), Some("unexpected token"));
        assert!(kept.state.is_some(), "the held source's record survives");

        let (next, error) = adopt(
            ScriptCheck {
                available: true,
                ..ScriptCheck::default()
            },
            &held,
        );
        assert_eq!(error, None);
        assert!(next.state.is_none(), "a passing check becomes the record");
    }

    fn local_hashes(world: &EngineWorld) -> Vec<colina_engine::EntityHash> {
        entity_hashes(world.world())
            .expect("the world hashes")
            .into_iter()
            .filter(|row| row.handle.starts_with("local:"))
            .collect()
    }

    #[test]
    fn a_session_world_starts_at_tick_zero_and_keeps_the_author_seed_and_mask() {
        let (author, _report) =
            EngineWorld::from_scene_document(boot_document(), 4242, 0x5, &PrefabLibrary::new())
                .expect("assembles");
        let (session, _document, warnings) = session_world(
            &author,
            &ComponentRegistry::with_builtins(),
            SpriteKeyTable::new(),
            &PrefabLibrary::new(),
        )
        .expect("a session assembles from the document");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(session.sim_tick().tick, 0, "every session starts at tick 0");
        assert_eq!(session.sim_tick().epoch, 0);
        assert_eq!(session.elapsed(), 0.0, "no time has run before the resume");
        assert_eq!(
            session.seed(),
            author.seed(),
            "the author seed carries over"
        );
        assert_eq!(
            session.layer_mask(),
            author.layer_mask(),
            "the author visibility mask carries over"
        );
    }

    #[test]
    fn a_session_world_holds_only_document_nodes_with_the_same_hashes() {
        let (mut author, _report) = EngineWorld::from_scene_document(
            boot_document(),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &PrefabLibrary::new(),
        )
        .expect("assembles");
        let author_nodes = local_hashes(&author).len();
        let entities_before = author.entity_count();
        author.spawn_monster(1.0, 2.0);
        assert!(
            author.entity_count() > entities_before,
            "the runtime spawn lands in the authoring world"
        );
        let author_hashes = entity_hashes(author.world()).expect("the author world hashes");
        assert!(
            author_hashes
                .iter()
                .any(|row| row.handle.starts_with("entity:")),
            "the runtime entity is visible in the authoring hashes"
        );

        let (session, _document, warnings) = session_world(
            &author,
            &ComponentRegistry::with_builtins(),
            SpriteKeyTable::new(),
            &PrefabLibrary::new(),
        )
        .expect("a session assembles from the document");
        assert!(warnings.is_empty(), "{warnings:?}");
        let session_hashes = entity_hashes(session.world()).expect("the session world hashes");
        assert!(
            session_hashes
                .iter()
                .all(|row| row.handle.starts_with("local:")),
            "a runtime entity has no document row and must not enter the session: {session_hashes:?}"
        );
        let author_local: Vec<_> = author_hashes
            .into_iter()
            .filter(|row| row.handle.starts_with("local:"))
            .collect();
        // A prefab-internal node would answer `entity:<bits>` and be
        // world-local; only scene rows (`local:`) compare row-for-row here.
        assert_eq!(
            session_hashes, author_local,
            "every document node keeps its digest into the session"
        );
        assert_eq!(
            session_hashes.len(),
            author_nodes,
            "the session holds the document nodes only"
        );
    }
    /// Play runs what the author edited: a field write and a deletion made on
    /// the authoring world reach the session, and the document the session
    /// started from is not the one that was loaded.
    #[test]
    fn a_session_world_carries_author_edits() {
        use colina_engine::pick::{resolve_handle, snapshot};
        use colina_engine::EntityHandle;

        let registry = ComponentRegistry::with_builtins();
        let (mut author, _report) = EngineWorld::from_scene_document(
            boot_document(),
            DEFAULT_SEED,
            ALL_VISIBLE,
            &PrefabLibrary::new(),
        )
        .expect("assembles");
        let player = EntityHandle::parse("local:1").expect("the player handle parses");
        let monster = EntityHandle::parse("local:3").expect("a monster handle parses");
        author
            .set_world_position(player, 100.0, 200.0)
            .expect("the player moves");
        author
            .despawn_node(monster)
            .expect("the monster is deleted");

        let (session, _document, _warnings) = session_world(
            &author,
            &registry,
            SpriteKeyTable::new(),
            &PrefabLibrary::new(),
        )
        .expect("a session assembles from the edited document");

        let entity = resolve_handle(session.world(), player).expect("the player is in the session");
        let snap = snapshot(session.world(), entity).expect("the player snapshots");
        assert_eq!((snap.x, snap.y), (100.0, 200.0), "the edited position runs");
        let handles: Vec<_> = entity_hashes(session.world())
            .expect("the session hashes")
            .into_iter()
            .map(|row| row.handle)
            .collect();
        assert!(
            !handles.iter().any(|handle| handle == "local:3"),
            "{handles:?}"
        );
        assert!(
            !handles.iter().any(|handle| handle == "local:4"),
            "the deleted monster's child goes with it: {handles:?}"
        );
        assert_eq!(handles.len(), 120, "two nodes left the document");
    }
}
