//! Platform interfaces the shared host runtime reads instead of a shell.
//!
//! `View` is the surface a frame draws into and `Services` holds the platform
//! calls the runtime makes; each host shell implements both.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use colina_asset::{parse_tileset, TableEntry, TableLibrary, TextureFilterSetting, TextureLibrary};
use colina_audio::AudioSink;
use colina_binding::app::{
    valid_prefs_key, PrefValue, PrefWrite, SaveRequest, SaveSlotInfo, MAX_PREFS_ENTRIES,
    MAX_PREFS_VALUE_BYTES,
};
use colina_binding::{AppSim, ScriptMetrics, BOOT_JS};
use colina_engine::component::ComponentRegistry;
use colina_engine::layers::LAYER_MASK_ALL;
use colina_engine::play::{enter_warnings, play_failure_json, PlayEnter, PlayFailure};
use colina_engine::{
    entity_hashes, inspect, prefab_library, AssetGuid, Camera2d, CameraTarget, EngineWorld,
    EntityHash, Fit, GpuCounts, OverlayQuad, ParticleCols, PrefabEntryStatus, PrefabLibrary,
    PrefabLibraryEntry, PrefabStore, ScaleCols, SceneFile, SceneKind, SceneStore, ScriptApi,
    ScriptEvent, SpriteCols, SpriteFlashTable, StatsPayload, SwarmMeters, TerrainEntry,
    TerrainTileRef, TextCols, TextureBinding, TextureSlots, TileCols, TileSetEntry,
    TileSetSourceEntry, TileSetStore, UiCols, UiHover, UiPointerKind, UiScroll, UiViewport,
    DEFAULT_SEED,
};
use colina_ui::{UiImage, UiImageRef};
use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::audio_state::AudioState;
use crate::camera_state::{fit_from_code, CameraState};
use crate::clip_state::ClipState;
use crate::fx_state::FxState;
use crate::limits;
use crate::scale_state::ScaleState;
use crate::session::{self, ScriptCheck};
use crate::text_state::TextState;
use crate::ui_state::UiState;

/// Platform services the runtime reads instead of a web API.
pub trait Services {
    /// Wall-clock milliseconds for the frame timers.
    fn now_ms(&self) -> f64;
    /// A fresh metering clock for a simulation that has none.
    fn sim_clock(&self) -> Box<dyn FnMut() -> f64>;
    /// One red line on the host's console.
    fn error(&self, line: &str);
}

/// The surface a frame draws into.
pub trait View {
    fn size(&self) -> (u32, u32);
    fn visible_sprites(&self) -> u32;
    /// Sprite texture draw runs submitted by the last drawn frame; zero for a
    /// view that does not track runs.
    fn draw_runs(&self) -> u32 {
        0
    }
    fn gpu_counts(&self) -> GpuCounts;
    fn upload_texture(
        &mut self,
        slot: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
        filter: TextureFilterSetting,
    ) -> Result<(), String>;
    fn release_texture(&mut self, slot: u32);
    fn upload_text_atlas(
        &mut self,
        page: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String>;
    fn set_camera(&mut self, camera: Camera2d, fit: Fit);
    fn render(
        &mut self,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String>;
    /// Draw one frame with the tile chunk plane beside the sprite columns.
    /// The default drops the tile plane and draws the sprite frame, so views
    /// that track no tiles keep working unchanged.
    #[allow(clippy::too_many_arguments)]
    fn render_with_tiles(
        &mut self,
        cols: SpriteCols<'_>,
        tiles: Option<TileCols<'_>>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        let _ = tiles;
        self.render(cols, overlay, particles, text, ui, scale)
    }
}

/// What one frame may call back into the shell for.
pub struct FrameHooks<'a> {
    /// Whether the viewport follows the script camera this frame.
    pub follow_script_camera: bool,
    /// Called once, after the script camera step and before the text and
    /// panel steps; returns the quad drawn under the sprites. The closure
    /// owns the selection and clears it itself when the entity is gone.
    pub overlay: &'a mut dyn FnMut(&EngineWorld, f32) -> Option<OverlayQuad>,
}

/// Host-side ring of events drained from the engine after each frame. The UI
/// batch will consume them here; today they are a tooling/report witness.
const SCRIPT_EVENT_RING: usize = 64;
/// A panel-layer image whose asset is not ready yet draws the white texture:
/// the node shows where the image will be, and the image replaces it.
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Script source of the running simulation. A play session evaluates the same
/// source in its fresh context, so a world keeps the script it was built with.
#[derive(Clone, PartialEq, Eq)]
enum ScriptSource {
    /// The built-in boot script (the start world and the scene presets).
    Boot,
    /// No script: a world loaded from a scene file.
    None,
    /// A project script the editor loaded; the source is the built JS text.
    Project(String),
}

impl ScriptSource {
    pub fn src(&self) -> &str {
        match self {
            Self::Boot => BOOT_JS,
            Self::None => "",
            Self::Project(source) => source,
        }
    }
}

/// The authoring simulation while a play session runs, parked with the camera
/// the session started from.
struct Parked {
    sim: AppSim,
    /// The camera the host showed as the session started: a script camera is
    /// session display state, so Stop puts this one back and pushes it to the
    /// renderer.
    camera: Option<(Camera2d, Fit)>,
}

/// Readings taken as a session starts, for the shell to reconcile on exit.
pub struct SessionReadings {
    pub entry: Vec<EntityHash>,
    pub gpu: GpuCounts,
    pub textures: u32,
    pub text_atlas: bool,
}

/// One row of the host-pushed prefs table. A value that is none of the three
/// kinds fails this parse and the whole table is refused.
#[derive(Deserialize)]
pub struct PrefWriteIn {
    key: String,
    value: PrefValueIn,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum PrefValueIn {
    Bool(bool),
    Number(f64),
    Text(String),
}

/// One host-pushed prefs row after the binding's value limits: text within
/// [`MAX_PREFS_VALUE_BYTES`], numbers finite, keys well formed. `Err` carries
/// the English reason the whole table is refused.
fn checked_pref_write(row: PrefWriteIn) -> Result<PrefWrite, String> {
    if !valid_prefs_key(&row.key) {
        return Err("key must be 1..64 bytes of [A-Za-z0-9_.-]".to_owned());
    }
    let value = match row.value {
        PrefValueIn::Bool(flag) => PrefValue::Bool(flag),
        PrefValueIn::Number(number) if number.is_finite() => PrefValue::Number(number),
        PrefValueIn::Number(_) => return Err("value must be a finite number".to_owned()),
        PrefValueIn::Text(text) if text.len() > MAX_PREFS_VALUE_BYTES => {
            return Err(format!(
                "value is {} bytes (limit {MAX_PREFS_VALUE_BYTES})",
                text.len()
            ))
        }
        PrefValueIn::Text(text) => PrefValue::Text(text),
    };
    Ok(PrefWrite {
        key: row.key,
        value,
    })
}

/// Where a panel-layer image draws from: its asset's slot, the rectangle it
/// names and that rectangle's source pixel size. An asset that holds no slot
/// yet (not loaded, or a failed bake) draws the white texture until it does —
/// except a sliced image, which has no region size to place its lines with and
/// draws nothing. An asset name that is not a GUID draws nothing.
fn resolve_ui_image(textures: &TextureLibrary, image: &UiImage) -> Option<UiImageRef> {
    let guid = AssetGuid::parse(&image.asset).ok()?;
    let sliced = image
        .slice
        .is_some_and(|slice| slice.iter().any(|edge| *edge > 0.0));
    let Some((slot, regions, region_pixels)) = textures.binding(guid) else {
        return (!sliced).then_some(UiImageRef {
            slot: 0,
            uv: FULL_UV,
            region_pixels: [0.0; 2],
        });
    };
    let region = image.region as usize;
    let uv = image
        .uv
        .or_else(|| regions.get(region).copied())
        .unwrap_or(FULL_UV);
    let region_pixels = region_pixels
        .get(region)
        .map(|pixels| [pixels[2] as f32, pixels[3] as f32])
        .unwrap_or([0.0; 2]);
    if sliced && (region_pixels[0] <= 0.0 || region_pixels[1] <= 0.0) {
        return None;
    }
    Some(UiImageRef {
        slot,
        uv,
        region_pixels,
    })
}

/// One texture row of [`Runtime::asset_report`].
#[derive(Serialize)]
pub struct TextureReportRow<'a> {
    pub guid: String,
    pub state: &'static str,
    pub slot: Option<u32>,
    /// Region count of the last good bake; 0 = the whole image. `u32` on
    /// purpose: a `usize` would cross the JS boundary as a bigint.
    pub regions: u32,
    pub error: Option<&'a str>,
}

#[derive(Serialize)]
pub struct TextureReport<'a> {
    pub textures: Vec<TextureReportRow<'a>>,
}

/// The glyph page size in a [`TextReport`].
#[derive(Serialize)]
pub struct TextAtlasReport {
    pub width: u32,
    pub height: u32,
}

/// Text display state for host UI and the gates.
#[derive(Serialize)]
pub struct TextReport {
    pub faces: u32,
    pub labels: u32,
    pub quads: u32,
    pub glyphs: u32,
    pub skipped: u32,
    pub missing: Vec<u32>,
    pub pages: u32,
    pub atlas: Option<TextAtlasReport>,
    pub errors: Vec<String>,
}

/// One row of the `load_tables` payload: the project-relative path and the
/// raw table file text. Unknown keys are ignored.
#[derive(Deserialize)]
struct TablesPayloadRow {
    path: String,
    text: String,
}

/// The answer a `load_tables` call gives when its outer payload cannot be
/// read; the kept library stays as it was.
const INVALID_LOAD_TABLES_REPORT: &str =
    r#"{"tables":[],"errors":["load_tables: invalid entries payload"]}"#;

/// One row of the `load_tilesets` payload: the project-relative path, the
/// sidecar GUID and the raw `.tileset` file text. Unknown keys are ignored.
#[derive(Deserialize)]
struct TilesetsPayloadRow {
    path: String,
    guid: String,
    text: String,
}

/// One row of a `load_tilesets` report.
#[derive(Serialize)]
struct TilesetReportRow {
    path: String,
    guid: String,
    ok: bool,
    error: Option<String>,
}

/// What `load_tilesets` answers: every entry in path order and the problems of
/// the refused ones.
#[derive(Serialize)]
struct TilesetsReport {
    tilesets: Vec<TilesetReportRow>,
    errors: Vec<String>,
}

/// The answer a `load_tilesets` call gives when its outer payload cannot be
/// read; the kept store stays as it was.
const INVALID_LOAD_TILESETS_REPORT: &str =
    r#"{"tilesets":[],"errors":["load_tilesets: invalid entries payload"]}"#;

/// One row of the `load_prefabs` payload: the project-relative path, the
/// sidecar GUID and the `.prefab` file text. Unknown keys are ignored.
#[derive(Deserialize)]
struct PrefabsPayloadRow {
    path: String,
    guid: String,
    text: String,
}

/// One row of a `load_prefabs` report.
#[derive(Serialize)]
struct PrefabReportRow {
    path: String,
    guid: String,
    ok: bool,
    error: Option<String>,
}

/// What `load_prefabs` answers: every entry in path order and the problems of
/// the refused ones.
#[derive(Serialize)]
struct PrefabsReport {
    prefabs: Vec<PrefabReportRow>,
    errors: Vec<String>,
}

/// The answer a `load_prefabs` call gives when its outer payload cannot be
/// read; the kept library stays as it was.
const INVALID_LOAD_PREFABS_REPORT: &str =
    r#"{"prefabs":[],"errors":["load_prefabs: invalid entries payload"]}"#;

/// One row of the `load_scenes` payload: the project-relative path and the
/// raw `.scene` file text. Unknown keys are ignored.
#[derive(Deserialize)]
struct ScenesPayloadRow {
    path: String,
    text: String,
}

/// One row of a `load_scenes` report.
#[derive(Serialize)]
struct SceneReportRow {
    path: String,
    ok: bool,
    nodes: u32,
    error: Option<String>,
}

/// What `load_scenes` answers: every entry in path order and the problems of
/// the refused ones.
#[derive(Serialize)]
struct ScenesReport {
    scenes: Vec<SceneReportRow>,
    errors: Vec<String>,
}

/// The answer a `load_scenes` call gives when its outer payload cannot be
/// read; the kept library stays as it was.
const INVALID_LOAD_SCENES_REPORT: &str =
    r#"{"scenes":[],"errors":["load_scenes: invalid entries payload"]}"#;

/// Whether `path` names a project-relative `.scene` file a session's scene
/// store can hold under the boot scene path: the shared asset path rule and
/// the `.scene` suffix (case-insensitive).
fn valid_boot_scene_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".scene") && colina_asset::validate_table_path(path).is_ok()
}

/// The shared runtime state and the methods one frame drives.
pub struct Runtime {
    sim: AppSim,
    /// Script the current simulation runs; see [`ScriptSource`].
    script: ScriptSource,
    /// Result of the latest sandbox validation. The authoring world has no
    /// VM, so every authoring script reading — availability, errors, fuse,
    /// declared state, panel-layer reasons — comes from here.
    script_check: ScriptCheck,
    /// `Some` exactly while a play session runs: `sim` is then the session.
    parked: Option<Parked>,
    /// Whether the running play session is a UI preview: it came from
    /// [`EngineHost::enter_play`] with `preview` set, so its save surface
    /// refuses (counted by the session, never in a world or a save). Cleared
    /// by `exit_play`; `false` outside a session.
    ui_preview: bool,
    /// The last camera target the running script queued. The Scene view
    /// records targets without applying them, so switching back to Game can
    /// retarget to the newest one; reset on enter and exit.
    last_play_camera: Option<CameraTarget>,
    /// Component registry shared by the component-info export and per-entity reads.
    registry: ComponentRegistry,
    /// The last valid camera a host set; the screen -> world inverse for
    /// picking. Display state, never part of a world.
    camera: CameraState,
    /// Baked-texture states and the GUID-to-slot table the active world binds
    /// against; host-owned, so it survives play sessions and world swaps.
    textures: TextureLibrary,
    /// The clips the host loaded and the table the active world's animators
    /// read; host-owned like the textures, so it survives play sessions and
    /// world swaps and never enters a world body.
    clips: ClipState,
    /// The data tables the host loaded; host-owned like the clips. A session
    /// receives a [`colina_engine::TableStore`] snapshot before its script top
    /// level runs, and `load_tables` replaces this library without touching a
    /// running session.
    tables: TableLibrary,
    /// The tile sets the host loaded, keyed by sidecar GUID; host-owned like
    /// the tables. A world snapshot receives a [`TileSetStore`] before its
    /// script runs, and `load_tilesets` replaces this store and installs a
    /// fresh snapshot into the authoring world; a running play session keeps
    /// its own snapshot.
    tilesets: TileSetStore,
    /// The prefabs the host loaded; host-owned like the tables. A world
    /// snapshot receives a [`PrefabStore`] over this library when it is built,
    /// and `load_prefabs` replaces this library; with the merge flag set it
    /// first merges changed definitions into the open authoring world, while a
    /// running session keeps its snapshot.
    prefabs: Arc<PrefabLibrary>,
    /// Project-relative path to GUID of the prefabs that entered the library
    /// on the last `load_prefabs` call (`ok` entries only).
    prefab_paths: BTreeMap<String, AssetGuid>,
    /// The scenes the host loaded; host-owned like the tables and prefabs. A
    /// session receives a [`SceneStore`] snapshot before its script top level
    /// runs, and `load_scenes` replaces this library without touching a
    /// running session.
    scenes: SceneStore,
    /// Fonts, labels and the glyph page: display data, host-owned like the
    /// selection, never part of a world.
    text: TextState,
    /// The panel layer the running script drives through `engine.ui.*`: the
    /// same kind of host display data, and it belongs to one script context —
    /// a new context starts an empty tree.
    ui: UiState,
    /// White-flash timers the running script started through
    /// `engine.sprite.flash`, keyed by entity bits. Display state: it never
    /// enters a world, a save or the digest, and Play entry, Stop and a loaded
    /// save each clear it.
    flashes: SpriteFlashTable,
    /// The running session's presentation particles. `Some` exactly while a
    /// play session runs; Play entry, Stop and a loaded save rebuild it.
    /// Display state: it never enters a world, a save or the digest.
    fx: Option<FxState>,
    /// The running session's scale-layer pools (health bars, fading corpses,
    /// floating damage numbers). `Some` exactly while a play session runs;
    /// Play entry, Stop and a loaded save rebuild it. Display state: it never
    /// enters a world, a save or the digest.
    scale: Option<ScaleState>,
    /// Host-owned audio: the project index, the decoded clips and one play
    /// session's policy. Display state, host-owned like the textures.
    audio: AudioState,
    /// The audio output: WebAudio when the environment has a context, the
    /// recording silent sink otherwise.
    audio_sink: Box<dyn AudioSink>,
    paused: bool,
    frames: u64,
    last_error: Option<String>,
    /// Last frame's sim+render time (ms, Date clock — for host UI and smoke assertions).
    last_frame_ms: f64,
    /// Last frame's render call wall time (ms, Date clock; zero when the
    /// clock does not advance).
    render_ms: f64,
    /// `engine.emit` events drained from the engine after each frame, last 64.
    script_events: VecDeque<ScriptEvent>,
    /// Events the engine queue or this ring dropped since the last report/drain.
    script_events_dropped: u64,
    /// Save requests the script queued, waiting for the host's frame drain.
    save_requests: Vec<SaveRequest>,
    /// The last slot table the editor pushed. A resume (Play entry, a loaded
    /// world) builds a fresh save channel with an empty table, so the host
    /// re-pushes this one after each advanced tick; the editor only sends it
    /// when a write is confirmed.
    save_slots: Vec<SaveSlotInfo>,
    /// The prefs table the host last confirmed (key ascending, one row per
    /// key): the values a play session's script reads through
    /// `engine.prefs.get`. Host state like the slot table, never part of a
    /// world, the state hash or a save body. Play entry installs it, a drained
    /// write updates it, and `sync_prefs` replaces it.
    prefs_table: Vec<PrefWrite>,
    /// Successful `set_script` calls (the first load included).
    script_applies: u64,
    /// Last failed `set_script` text; a host call, not a game throw.
    script_error: Option<String>,
    /// Script cost of the last host frame (taken after `advance`).
    script_metrics: ScriptMetrics,
    /// Swarm beat meters of the last host frame (taken after `advance`).
    swarm_metrics: SwarmMeters,
    /// Last frame's panel-layer layout and paint time (ms, Date clock — for
    /// host UI and smoke assertions).
    ui_frame_ms: f64,
    pub(crate) services: Box<dyn Services>,
}

impl Runtime {
    pub fn new(services: Box<dyn Services>, sink: Box<dyn AudioSink>) -> Self {
        // The authoring world is the boot document with no script context. The
        // boot script is validated in a sandbox like a project script; the host
        // never evaluates it on the world it shows.
        let prefabs = Arc::new(PrefabLibrary::new());
        let prefab_paths = BTreeMap::new();
        let (mut engine, _report) = EngineWorld::from_scene_document(
            session::boot_document(),
            DEFAULT_SEED,
            LAYER_MASK_ALL,
            &prefabs,
        )
        .expect("the built-in boot scene loads");
        engine.world_mut().insert_resource(PrefabStore {
            library: Arc::clone(&prefabs),
            paths: prefab_paths.clone(),
        });
        engine.world_mut().insert_resource(TileSetStore::default());
        let mut runtime = Runtime {
            sim: AppSim::without_script(engine),
            script: ScriptSource::Boot,
            script_check: ScriptCheck::default(),
            parked: None,
            ui_preview: false,
            last_play_camera: None,
            registry: ComponentRegistry::with_builtins(),
            camera: CameraState::new(),
            textures: TextureLibrary::new(),
            clips: ClipState::default(),
            tables: TableLibrary::new(),
            tilesets: TileSetStore::default(),
            prefabs,
            prefab_paths,
            scenes: SceneStore::default(),
            text: TextState::new(),
            ui: UiState::new(),
            flashes: SpriteFlashTable::default(),
            fx: None,
            scale: None,
            audio: AudioState::new(),
            audio_sink: sink,
            paused: false,
            frames: 0,
            last_error: None,
            last_frame_ms: 0.0,
            render_ms: 0.0,
            script_events: VecDeque::new(),
            script_events_dropped: 0,
            save_requests: Vec::new(),
            save_slots: Vec::new(),
            prefs_table: Vec::new(),
            script_applies: 0,
            script_error: None,
            script_metrics: ScriptMetrics::default(),
            swarm_metrics: SwarmMeters::default(),
            ui_frame_ms: 0.0,
            services,
        };
        runtime.script_check = runtime.validate_script(BOOT_JS);
        runtime.script_error = runtime.script_check.error.clone();
        runtime
    }

    /// Advance the sim (unless paused) and draw one frame. The panel layer
    /// goes with it whether or not the sim advances: what the script queued
    /// is applied, laid out and drawn after the world text.
    pub fn frame(
        &mut self,
        dt: f32,
        view: &mut dyn View,
        hooks: FrameHooks<'_>,
    ) -> Result<(), String> {
        let t0 = self.services.now_ms();
        // The host hands one clamped delta to the sim and the particle pool:
        // both advance by the same frame time.
        let step_dt = dt.clamp(0.0, 0.1);
        if !self.sim.has_clock() {
            let clock = self.services.sim_clock();
            self.sim.set_clock(clock);
        }
        if !self.paused {
            // A delivered save or an `engine.scene.load` switch applies at the
            // tick boundary and replaces the whole script context: the new
            // `engine.ui.*` ids restart at 1, so the old panel tree and its
            // pointer state must go with it. Comparing the counter before and
            // after the step (instead of keeping a baseline) leaves Play
            // entry/exit alone: those swap the sim and the ui together, so
            // neither side sees a load.
            let loads = self.sim.load_count();
            self.sim.advance(step_dt);
            if self.sim.load_count() != loads {
                self.ui.reset();
                self.reset_ui_input();
                // A loaded world has different entity bits: a flash from the
                // replaced world has nothing left to name.
                self.clear_sprite_flash();
                // The particle pool belongs to the replaced session: rebuild
                // it from the loaded world's seed, with its counters at zero.
                if self.fx.is_some() {
                    self.fx = Some(FxState::new(self.sim.engine.borrow().seed()));
                }
                // The scale-layer pools belong to the replaced session too:
                // rebuild them from the loaded world's seed, empty.
                if self.scale.is_some() {
                    self.scale = Some(ScaleState::new(self.sim.engine.borrow().seed()));
                }
                // The audio ledger belongs to the replaced script context:
                // every voice stops and the tick anchor follows the load.
                let loaded_tick = self.sim.engine.borrow().sim_tick().tick;
                self.audio
                    .reload_session(self.audio_sink.as_mut(), loaded_tick);
            }
            self.frames += 1;
            // A load applied at the tick boundary replaces the whole
            // simulation, and a fresh save channel starts with an empty slot
            // table. The host owns the last table the editor pushed, so it
            // re-installs it before the script's next callbacks.
            self.sim.set_save_slots(&self.save_slots);
        } else {
            // A paused document stands still: draw the current tick, never a
            // stale interpolation share. Authoring edits show up immediately.
            self.sim.set_draw_current(true);
        }

        // Particles are display data too: step the pool by this frame's
        // delta (frozen while paused), then drain the bursts the tick queued.
        // A paused frame still drains, so a console burst shows up at once and
        // waits at its origin until the document runs again.
        if let Some(fx) = &mut self.fx {
            let mut engine = self.sim.engine.borrow_mut();
            fx.frame(&mut engine, (!self.paused).then_some(step_dt));
        }
        // The scale layer is display data too: drain the combat events the
        // tick queued, step corpses and floats (frozen while paused) and
        // refresh the health-bar buffer from the live members.
        if let Some(scale) = &mut self.scale {
            let mut engine = self.sim.engine.borrow_mut();
            scale.frame(&mut engine, (!self.paused).then_some(step_dt));
        }
        // Audio is display data too: decodes land here, then the session
        // policy drains the tick's commands and hands the ops to the sink.
        // Outside a session nothing is drained: there is no script context.
        self.absorb_audio_decodes();
        if self.parked.is_some() {
            let Self {
                sim,
                audio,
                audio_sink,
                ..
            } = self;
            let mut engine = sim.engine.borrow_mut();
            audio.frame(&mut engine, audio_sink.as_mut());
        }

        // The world can change with no tick to publish it (a scene switch or a
        // script callback that spawns after its tick's refresh); bring the
        // columns up to date so this frame draws the world as it is now.
        self.sim.refresh_columns();
        // Rebuild the tile chunk plane after the sprite columns: its merged
        // draw index mirrors the current sprite permutation and draw order.
        self.sim.engine.borrow_mut().refresh_tiles();
        // White flashes are display data too: advance the host timers (frozen
        // while paused) and publish their amounts for this frame's draw.
        self.update_sprite_flash(dt);
        // A script camera target is display data too: apply the last one the
        // step queued before anything reads the camera or draws.
        self.apply_script_camera(hooks.follow_script_camera, view);
        // Host events are display data: take them after the sim step, before
        // the draw, so a future UI consumer sees one batch per frame.
        self.absorb_script_events();
        self.absorb_save_requests();

        // The shell's overlay (its selection ring) reads this frame's pose
        // here: after the script camera and before the text and panel layers.
        let overlay = {
            let engine = self.sim.engine.borrow();
            (hooks.overlay)(&engine, self.sim.draw_alpha())
        };

        // Text and the panel layer are display data, and the frame's text
        // runs in three steps so the layer can sit inside it. Every glyph
        // page starts the frame unused; the world labels are laid out; then
        // — before the upload — the panel layer applies what the script
        // queued and paints its labels against the same pages, which is what
        // keeps a page a UI label uses from being recycled. The upload
        // follows, then the draw: world, world text, and — in a play session
        // only — the panel layer.
        let text_error = {
            let Self {
                sim,
                text,
                ui,
                textures,
                scale: scale_state,
                ..
            } = self;
            text.begin_frame();
            text.layout_world();
            if let Some(scale_state) = scale_state.as_mut() {
                text.layout_floats(scale_state.floats_mut());
                let float_quads = scale_state.floats_mut().quads();
                text.append_quads(float_quads);
            }
            let (commands, dropped) = sim.drain_ui_commands();
            let (width, height) = view.size();
            let scale = ui.scale();
            let viewport = UiViewport {
                w: width as f32 / scale,
                h: height as f32 / scale,
            };
            // Display-only: the next simulation step's `engine.ui.viewport()`
            // reads this; the world starts with the default `(0, 0)`.
            sim.engine
                .borrow_mut()
                .world_mut()
                .insert_resource(viewport);
            ui.apply(commands, dropped, (viewport.w, viewport.h));
            let started = self.services.now_ms();
            ui.frame(text, &mut |image| resolve_ui_image(textures, image));
            // The hover is state, not a queued event: the world mirrors it
            // only when it moved, so sweeping a grid cannot flood anything.
            if let Some(hover) = ui.take_hover_change() {
                let (px, py) = ui.pointer().unwrap_or((0.0, 0.0));
                sim.set_ui_hover(hover.map(|hit| UiHover {
                    node: hit.node.0,
                    path: hit.path.iter().map(|node| node.0).collect(),
                    x: px,
                    y: py,
                }));
            }
            self.ui_frame_ms = self.services.now_ms() - started;
            text.finish(|page, width, height, rgba| {
                view.upload_text_atlas(page, width, height, rgba)
            })
            .err()
        };
        // The panel layer is the running game's UI: a play session draws it,
        // the authoring viewport keeps to the world. Layout, hover and the
        // reports above still run, so `ui_rect` and `ui input` do not care.
        let in_play = self.parked.is_some();
        let Self {
            sim,
            fx,
            text,
            ui,
            scale,
            last_frame_ms,
            render_ms: frame_render_ms,
            script_metrics,
            swarm_metrics,
            services,
            ..
        } = self;
        // The session's particles draw between the sprites and the world
        // text; authoring has no pool and passes none.
        let particle_cols = fx.as_mut().map(|fx| fx.cols());
        let text_cols = text.cols();
        let ui_cols = if in_play { ui.cols() } else { None };
        let render_started = services.now_ms();
        let rendered = sim.with_sprite_and_tile_columns(|cols, tiles| {
            let scale_cols = scale.as_mut().map(|scale| {
                scale.pack(&cols);
                scale.cols()
            });
            view.render_with_tiles(
                cols,
                tiles,
                overlay,
                particle_cols,
                text_cols,
                ui_cols,
                scale_cols,
            )
        });
        *frame_render_ms = services.now_ms() - render_started;
        *last_frame_ms = services.now_ms() - t0;
        *script_metrics = sim.take_script_metrics();
        *swarm_metrics = sim.engine.borrow_mut().take_swarm_meters();
        let rendered = match (rendered, text_error) {
            (Err(error), _) => Err(error),
            (Ok(()), Some(error)) => Err(error),
            (Ok(()), None) => Ok(()),
        };
        match rendered {
            Ok(()) => {
                self.last_error = None;
                Ok(())
            }
            Err(err) => {
                // Surface loss during resize is common; report once, keep going.
                if self.last_error.as_deref() != Some(err.as_str()) {
                    self.last_error = Some(err.clone());
                    return Err(err);
                }
                Ok(())
            }
        }
    }

    /// Move events from the engine queue into the bounded host ring. The UI
    /// batch consumes this ring; until then it is the report/drain witness.
    fn absorb_script_events(&mut self) {
        let (events, dropped) = self.sim.drain_script_events();
        self.script_events_dropped += dropped;
        for event in events {
            if self.script_events.len() == SCRIPT_EVENT_RING {
                self.script_events.pop_front();
                self.script_events_dropped += 1;
            }
            self.script_events.push_back(event);
        }
    }

    /// Move the save requests the script queued into the host's outbox. The
    /// editor drains them after the frame and owns the disk side.
    fn absorb_save_requests(&mut self) {
        let requests = self.sim.take_save_requests();
        self.save_requests.extend(requests);
    }

    /// Move finished audio decodes into the clip registry. A failed decode is
    /// counted and logged in red; the game keeps running.
    fn absorb_audio_decodes(&mut self) {
        let results = self.audio_sink.take_decodes();
        for result in results {
            match result.error {
                None => {
                    if let Err(reason) = self.audio.register_decoded(result.clip, result.seconds) {
                        self.services.error(&format!(
                            "[audio] clip {} discarded: {reason}",
                            result.clip.0
                        ));
                    }
                }
                Some(error) => {
                    self.audio.decode_failed(result.clip);
                    self.services.error(&format!(
                        "[audio] clip {} failed to decode: {error}",
                        result.clip.0
                    ));
                }
            }
        }
    }

    /// Keep the newest script camera target the tick loop latched and — in
    /// the Game view — show the blended one. The sim blends between the last
    /// two tick targets by the sprite interpolation share, so the camera and
    /// the sprites always span the same two ticks: a target applied at its
    /// own tick runs one tick ahead of the drawn world, and a target taken
    /// once per frame drops the middle of a frame that ran several ticks.
    /// The Scene view only records the target: the host owns the camera there.
    fn apply_script_camera(&mut self, follow: bool, view: &mut dyn View) {
        if let Some(latest) = self.sim.latest_script_camera() {
            self.last_play_camera = Some(latest);
        }
        if !follow {
            return;
        }
        let Some(drawn) = self.sim.draw_script_camera() else {
            return;
        };
        if let Some((camera, fit)) = self.camera.retarget(drawn.center, drawn.zoom) {
            view.set_camera(camera, fit);
        }
    }

    /// Advance the host's white-flash timers and publish their amounts into the
    /// sprite column this frame draws. A paused document passes no delta, so
    /// the flash holds its brightness; a request queued during the tick starts
    /// at full after the tick's own advance. The frame's `dt` is clamped like
    /// the simulation step, and a non-finite value counts as no time.
    fn update_sprite_flash(&mut self, dt: f32) {
        let requests: Vec<(u64, f32)> = self
            .sim
            .engine
            .borrow_mut()
            .take_sprite_flash_requests()
            .into_iter()
            .map(|(entity, seconds)| (entity.to_bits(), seconds))
            .collect();
        let dt = if self.paused {
            None
        } else if dt.is_finite() {
            Some(dt.clamp(0.0, 0.1))
        } else {
            Some(0.0)
        };
        let mut engine = self.sim.engine.borrow_mut();
        self.flashes.frame(engine.sprites_mut(), dt, &requests);
    }

    /// Drop every white flash and zero the column rows it wrote. Play entry,
    /// Stop and a loaded save each call this: a flash belongs to one session.
    fn clear_sprite_flash(&mut self) {
        let mut engine = self.sim.engine.borrow_mut();
        self.flashes.clear(engine.sprites_mut());
    }

    /// Mirror a hover change into the world, when the host-side state moved.
    fn push_hover_change(&mut self) {
        if let Some(hover) = self.ui.take_hover_change() {
            let (x, y) = self.ui.pointer().unwrap_or((0.0, 0.0));
            self.sim.set_ui_hover(hover.map(|hit| UiHover {
                node: hit.node.0,
                path: hit.path.iter().map(|node| node.0).collect(),
                x,
                y,
            }));
        }
    }

    /// A UI context is being replaced: drop the pointer state and both sides
    /// of the input queues, so no stale hover or click survives into the new
    /// script context.
    fn reset_ui_input(&mut self) {
        self.ui.clear_pointer();
        self.sim.clear_ui_events();
    }

    /// Reinstall the host's GUID-to-slot table into the active world and
    /// re-read the columns. World swaps (scene load/reset, play enter/exit)
    /// and finished uploads go through here: none of them bump `StructureRev`,
    /// so a staleness check would skip the update.
    fn apply_texture_slots(&mut self) {
        let mut slots = TextureSlots::new();
        for (guid, slot, regions, sizes) in self.textures.bindings() {
            slots.set_binding(
                guid,
                TextureBinding::with_regions_and_sizes(slot, regions, sizes),
            );
        }
        let mut engine = self.sim.engine.borrow_mut();
        engine.world_mut().insert_resource(slots);
        drop(engine);
        self.sim.sync_after_edit();
    }

    /// Put the host's sprite key table into the active world. The table derives
    /// from the asset index, so it changes only when the index does; a world
    /// swap installs a world without it, exactly as it does without the texture
    /// slots.
    fn apply_sprite_keys(&mut self) {
        let keys = self.clips.sprite_keys();
        self.sim
            .engine
            .borrow_mut()
            .world_mut()
            .insert_resource(keys);
    }

    /// Put the host's clips, animation sets and sprite key table into the
    /// active world. A world swap — scene load or reset, play enter or exit —
    /// installs a world without them, exactly as it does without the texture
    /// slots.
    fn apply_clip_table(&mut self) {
        let (table, sets, keys) = (
            self.clips.table(),
            self.clips.set_table(),
            self.clips.sprite_keys(),
        );
        let mut engine = self.sim.engine.borrow_mut();
        let world = engine.world_mut();
        world.insert_resource(table);
        world.insert_resource(sets);
        world.insert_resource(keys);
    }

    /// Validate `src` against the document the authoring world exports, in a
    /// throwaway sandbox world (see [`crate::session`]). The authoring world
    /// is only read; the sandbox and its VM are dropped before this returns.
    fn validate_script(&self, src: &str) -> ScriptCheck {
        let engine = self.sim.engine.borrow();
        let tables = self.tables.snapshot();
        let tilesets = self.tilesets.snapshot();
        // The sandbox resolves against the authoring world's prefab snapshot
        // and receives the same [`PrefabStore`] before its script runs.
        let prefabs = engine
            .world()
            .get_resource::<PrefabStore>()
            .map(|store| Arc::clone(&store.library))
            .unwrap_or_else(|| Arc::clone(&self.prefabs));
        session::check_world(
            &engine,
            &self.registry,
            src,
            &tables,
            &tilesets,
            &prefabs,
            &self.scenes,
        )
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        // The policy's pause gate and the loop suspensions follow the
        // document; the sink applies the suspend/resume ops at once.
        self.audio.set_paused(paused, self.audio_sink.as_mut());
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Snapshot for host statistics displays, shaped like `StatsPayload`:
    /// counters, script state, the time controls, whether a play session runs,
    /// and the renderer's live GPU objects.
    ///
    /// The script readings follow the active context: a play session reads
    /// its live VM; the authoring view reads the last sandbox validation,
    /// because the document world runs no script. The per-frame sim meters
    /// (script, swarm and column-store work) are zero while authoring; the
    /// tile chunk plane meters are read from the live world in both states.
    pub fn stats(&self, view: &dyn View) -> StatsPayload {
        let engine = self.sim.engine.borrow();
        let playing = self.parked.is_some();
        let (script_available, script_errors, fuse_tripped, script_error) = if playing {
            (
                self.sim.script_available(),
                self.sim.script_error_count(),
                self.sim.fuse_tripped(),
                self.sim.last_script_error().map(str::to_owned),
            )
        } else {
            (
                self.script_check.available,
                self.script_check.errors,
                self.script_check.fuse,
                self.script_check.error.clone(),
            )
        };
        let metrics = if playing {
            self.script_metrics
        } else {
            ScriptMetrics::default()
        };
        let swarm = if playing {
            self.swarm_metrics
        } else {
            SwarmMeters::default()
        };
        let (particles_alive, particles_dropped) = self.fx.as_ref().map_or((0, 0), FxState::counts);
        let (tile_chunks, tile_dirty) = if playing {
            (metrics.tile_chunks, metrics.tile_dirty)
        } else {
            let meters = engine.tile_meters();
            (meters.chunks, meters.dirty)
        };
        let payload = StatsPayload {
            entities: engine.entity_count() as f64,
            monsters: engine.count_monsters() as f64,
            players: engine.count_players() as f64,
            sprites: engine.sprites().len() as f64,
            visible: view.visible_sprites() as f64,
            structure: engine.structure_rev() as f64,
            script_available,
            elapsed: engine.elapsed(),
            frames: self.frames as f64,
            paused: self.paused,
            playing,
            frame_ms: self.last_frame_ms,
            script_errors,
            fuse_tripped,
            script_error,
            script_entity_calls: metrics.entity_calls as f64,
            script_frame_ms: metrics.frame_ms,
            script_allocs: metrics.allocs as f64,
            collision_queries: metrics.collision_queries as f64,
            collision_pair_tests: metrics.collision_pair_tests as f64,
            collision_ms: metrics.collision_ms,
            particles_alive: u32::try_from(particles_alive).unwrap_or(u32::MAX),
            particles_dropped: u32::try_from(particles_dropped).unwrap_or(u32::MAX),
            swarm_live: swarm.live,
            swarm_unresolved: swarm.unresolved,
            swarm_beats: swarm.beats as f64,
            swarm_candidate_tests: swarm.candidate_tests as f64,
            swarm_dropped: swarm.dropped as f64,
            render_ms: self.render_ms,
            draw_runs: view.draw_runs() as f64,
            sprite_rows: metrics.sprite_rows as f64,
            sprite_sorts: metrics.sprite_sorts as f64,
            sprite_structural: metrics.sprite_structural as f64,
            tile_chunks: tile_chunks as f64,
            tile_dirty: tile_dirty as f64,
            swarm_rebuilds: metrics.swarm_rebuilds as f64,
            swarm_rows: metrics.swarm_rows as f64,
            swarm_phase_rows: metrics.swarm_phase_rows as f64,
            gpu: view.gpu_counts(),
        };
        payload
    }

    /// The simulation state digest as 32 lowercase hex digits. It folds the
    /// simulation state only; host display state stays out.
    // Native shell only: the runtime probe calls this; the wasm hand-off does not.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn state_hash(&self) -> Result<String, String> {
        let engine = self.sim.engine.borrow();
        colina_engine::state_hash(engine.world())
            .map(|digest| digest.to_hex())
            .map_err(|error| error.to_string())
    }

    pub fn in_session(&self) -> bool {
        self.parked.is_some()
    }

    /// A play session runs its own world, assembled from the document:
    /// nothing may edit the document, replace the world or export it until
    /// the session ends. The call is refused with English text and the worlds
    /// stay as they are.
    pub fn require_authoring(&self, call: &str) -> Result<(), String> {
        if self.parked.is_some() {
            return Err(format!(
                "{call} is unavailable while a play session runs; stop Play first"
            ));
        }
        Ok(())
    }

    /// A runtime write needs the play session's world: outside one there is
    /// nothing to write and the call is refused with English text.
    pub fn require_play(&self, call: &str) -> Result<(), String> {
        if self.parked.is_none() {
            return Err(format!(
                "{call} is only available while a play session runs"
            ));
        }
        Ok(())
    }

    pub fn sim(&self) -> &AppSim {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut AppSim {
        &mut self.sim
    }

    pub fn registry(&self) -> &ComponentRegistry {
        &self.registry
    }

    pub fn sync_after_edit(&mut self) {
        self.sim.sync_after_edit();
    }

    /// The simulation and the registry together, for a caller that writes a component leaf.
    pub fn parts_mut(&mut self) -> (&mut AppSim, &ComponentRegistry) {
        (&mut self.sim, &self.registry)
    }

    pub fn bound_texture_count(&self) -> u32 {
        self.textures.bound_count()
    }

    pub fn has_text_page(&self) -> bool {
        self.text.has_page()
    }

    /// Start a play session. The authoring document is exported and a fresh
    /// session world is assembled from it at the authoring seed and visibility
    /// mask; the host then runs that world in a fresh script context that
    /// evaluates the same script source without calling `init` (the document
    /// already composed the world). Per-entity digests of the authoring world,
    /// the renderer's GPU counts and the number of texture assets holding a
    /// slot are taken now, for the shell to reconcile on exit.
    /// Nothing is journaled here: a session is the host's transient state.
    ///
    /// Every session is assembled from the current authoring document: a
    /// session that exited before leaves nothing behind to resume, and
    /// entities the authoring world generated at runtime have no document row
    /// and never enter a session.
    ///
    /// `preview` makes it a UI preview session: the same world and callbacks
    /// with the save surface refusing (`engine.save.store` / `load` answer
    /// `false`, `list` an empty table, each counted; see `script_report`).
    /// Nothing else forks — the frame, the drains and the slot re-push are the
    /// Play ones.
    ///
    /// The host's prefs table (the last one installed through
    /// [`Runtime::set_prefs_table`]) is put in place before the session
    /// script's top level runs. The host's save slot table (the last one
    /// installed through [`Runtime::set_save_slots`]) is installed into the
    /// session before any script callback runs.
    ///
    /// The session's scene library starts from the host's loaded scenes; when
    /// `boot_scene_path` names a project-relative `.scene` file (passed
    /// through the shared asset path rule), the entry under that path is
    /// replaced by the live exported document this session starts from, so a
    /// later `engine.scene.load` back to it returns the live scene.
    ///
    /// Returns the session world's audited entity count and the
    /// ten-thousand-entity warning with the readings taken on entry when the
    /// session starts, or a refusal carrying English text when a session
    /// already runs or the authoring document cannot be hashed, exported or
    /// assembled. A refusal leaves the world untouched.
    pub fn start_session(
        &mut self,
        preview: bool,
        view: &dyn View,
        boot_scene_path: Option<&str>,
    ) -> Result<(PlayEnter, SessionReadings), PlayFailure> {
        if self.parked.is_some() {
            return Err(PlayFailure {
                ok: false,
                error: "a play session is already running".to_owned(),
            });
        }
        // The session starts from the authoring view and restores it on
        // exit. A script camera target latched in the authoring world belongs to
        // that world, not the session: the parked sim resumes without it.
        let camera = self.camera.current();
        self.sim.clear_script_camera();
        // A white flash belongs to the document that started it: the session
        // starts with no timer and the authoring picture returns clean.
        self.clear_sprite_flash();
        // The authoring digests are taken for every session: exit reconciles
        // the parked world against them, and a session never edits it.
        let entry = {
            let engine = self.sim.engine.borrow();
            match entity_hashes(engine.world()) {
                Ok(entry) => entry,
                Err(error) => {
                    return Err(PlayFailure {
                        ok: false,
                        error: format!("the authoring world does not hash: {error}"),
                    })
                }
            }
        };
        // The session world is assembled from the exported document, not
        // copied from the authoring world: only document nodes enter, and its
        // script top level runs on a world that was never edited in place.
        let session_lib = Arc::clone(&self.prefabs);
        let (mut world, document, session_warnings) = match session::session_world(
            &self.sim.engine.borrow(),
            &self.registry,
            self.clips.sprite_keys(),
            &session_lib,
        ) {
            Ok(result) => result,
            Err(error) => return Err(PlayFailure { ok: false, error }),
        };
        // The session script's top level reads the table snapshot the host
        // holds now; a later `load_tables` replaces the host library only.
        world.world_mut().insert_resource(self.tables.snapshot());
        world.world_mut().insert_resource(self.tilesets.snapshot());
        // The session's prefab snapshot is fixed at entry too; a later
        // `load_prefabs` never reaches this session's store.
        world.world_mut().insert_resource(PrefabStore {
            library: Arc::clone(&session_lib),
            paths: self.prefab_paths.clone(),
        });
        // The scene library starts from the host's loaded scenes; the boot
        // scene path is replaced by the live exported document instead of the
        // disk file, so switching back returns this session's scene.
        let mut scenes = self.scenes.clone();
        if let Some(path) = boot_scene_path {
            if valid_boot_scene_path(path) {
                scenes = scenes.with_entry(path, Arc::new(document));
            }
        }
        world.world_mut().insert_resource(scenes);
        // The audited count describes the world the session runs, the same
        // metric the entry digests use; an entity the authoring world
        // generated at runtime has no document row and is not in it.
        let entities = entity_hashes(world.world()).map_or(entry.len(), |hashes| hashes.len());
        let swarm_members = world.swarm_member_count();
        let mut warnings = enter_warnings(entities, swarm_members);
        warnings.extend(session_warnings);
        let gpu = view.gpu_counts();
        let textures = self.textures.bound_count();
        let text_atlas = self.text.has_page();
        // The host's prefs table is installed before the session script's top
        // level runs, so a boot-time `engine.prefs.get` already answers. A
        // loaded save keeps the binding's prefs channel, so nothing is
        // re-pushed after a load.
        let session =
            AppSim::resume_with_prefs(world, self.script.src(), &self.prefs_table, preview);
        // The particle pool starts with the session world's seed and no
        // particles; Stop drops it whole.
        let session_seed = session.engine.borrow().seed();
        // Input is host data: a key held before Play must not reach the new
        // session (the assembly does not carry `InputState`).
        session.engine.borrow_mut().clear_input();
        // The session's script evaluates from the top, so it builds its own
        // panel layer: every session starts from an empty tree at the same
        // scale, and pointer state parks empty so no click from before the
        // session lands in it.
        self.ui.reset();
        self.sim.clear_ui_events();
        self.parked = Some(Parked {
            sim: std::mem::replace(&mut self.sim, session),
            camera,
        });
        // The host's slot table rides into the new session like the prefs
        // table, so the first callback already reads `engine.save.list`.
        self.sim.set_save_slots(&self.save_slots);
        // Recorded only once the session stands: a refused entry leaves the
        // host in the authoring state it was in, preview flag included.
        self.ui_preview = preview;
        // Every session starts in the Game view with no recorded target: the
        // authoring camera is restored on exit, never resumed from here.
        self.last_play_camera = None;
        self.reset_ui_input();
        self.fx = Some(FxState::new(session_seed));
        self.scale = Some(ScaleState::new(session_seed));
        // The audio policy starts from the session seed; every voice is new.
        let session_tick = self.sim.engine.borrow().sim_tick().tick;
        self.audio.begin_session(session_seed, session_tick);
        self.apply_texture_slots();
        self.apply_clip_table();
        Ok((
            PlayEnter {
                ok: true,
                entities,
                warnings,
            },
            SessionReadings {
                entry,
                gpu,
                textures,
                text_atlas,
            },
        ))
    }

    /// End the play session. The play simulation is dropped and the parked
    /// authoring simulation is swapped back in — whatever happens, the host
    /// never keeps showing the session world.
    ///
    /// The session world is dropped whole and its panel layer with it: the
    /// authoring view starts from an empty tree at the current scale, and the
    /// next session is assembled from the authoring document again, so no
    /// session state outlives Stop. A UI preview session's flag and refusal
    /// counts end with it.
    ///
    /// Returns `Err` with English text when no session runs.
    pub fn end_session(&mut self, view: &mut dyn View) -> Result<(), PlayFailure> {
        let Some(parked) = self.parked.take() else {
            return Err(PlayFailure {
                ok: false,
                error: "no play session is running".to_owned(),
            });
        };
        // The preview flag describes the session that just ended; the
        // authoring state it returns to is never a preview.
        self.ui_preview = false;
        // The session's flashes end with it; the authoring world comes back
        // with the column it had, which Play entry already cleared.
        self.clear_sprite_flash();
        // The particle pool belongs to the session and is dropped whole.
        self.fx = None;
        // The scale-layer pools belong to the session and are dropped whole.
        self.scale = None;
        // The session's voices end with it: Stop and a cleared ledger.
        self.audio.end_session(self.audio_sink.as_mut());
        self.sim = parked.sim;
        // Keys held in the play session (or before it) do not survive Stop.
        self.sim.engine.borrow_mut().clear_input();
        // The authoring document has no script-built tree: the panel layer is
        // a fresh empty tree, at the scale the host last set.
        self.ui.reset();
        self.reset_ui_input();
        self.apply_texture_slots();
        self.apply_clip_table();
        // The session owned the camera while it ran; the authoring view comes
        // back exactly as it was, renderer included (the editor's doc-camera
        // push cache still holds this value, so it will not re-push). The
        // session's view choice and script target do not outlive it.
        self.last_play_camera = None;
        self.camera.restore(parked.camera);
        if let Some((camera, fit)) = parked.camera {
            view.set_camera(camera, fit);
        }
        Ok(())
    }

    /// The camera target the running session script queued, for a shell that
    /// switches back to the Game view.
    pub fn session_camera_target(&self) -> Option<CameraTarget> {
        self.sim.draw_script_camera().or(self.last_play_camera)
    }

    /// Retarget the host camera to a script target and forward the accepted
    /// camera to the view.
    pub fn retarget_camera(&mut self, center: Vec2, zoom: Option<f32>, view: &mut dyn View) {
        if let Some((camera, fit)) = self.camera.retarget(center, zoom) {
            view.set_camera(camera, fit);
        }
    }

    /// Draw through a camera: centre, zoom, rotation (radians), the logical
    /// design viewport and the fit mode (`0` contain, `1` cover). A
    /// non-finite or non-positive value, or an unknown fit, is ignored: the
    /// last valid camera stays (a bad host value must not blank the viewport).
    #[allow(clippy::too_many_arguments)]
    pub fn set_camera(
        &mut self,
        center_x: f32,
        center_y: f32,
        zoom: f32,
        rotation: f32,
        viewport_width: f32,
        viewport_height: f32,
        fit: u32,
        view: &mut dyn View,
    ) {
        let Some(fit) = fit_from_code(fit) else {
            return;
        };
        let camera = Camera2d::new(
            Vec2::new(center_x, center_y),
            zoom,
            rotation,
            Vec2::new(viewport_width, viewport_height),
        );
        if self.camera.set(camera, fit) {
            view.set_camera(camera, fit);
        }
    }

    /// Convert a surface pixel to a world point through the last valid
    /// camera, in the same pixel space as `resize`.
    pub fn screen_to_world(
        &self,
        x: f32,
        y: f32,
        surface_width: f32,
        surface_height: f32,
    ) -> Option<Vec2> {
        self.camera
            .screen_to_world(Vec2::new(x, y), Vec2::new(surface_width, surface_height))
    }

    /// Settle one host-measured suspend gap in a single script `settle(seconds)`
    /// callback (the same path for the authoring world and a Play session). A
    /// paused host refuses: the document stands still, so the gap is not
    /// offline time. Returns true when the gap was accepted.
    pub fn settle_suspended(&mut self, seconds: f64) -> bool {
        if self.paused {
            return false;
        }
        self.sim.settle_suspended(seconds)
    }

    /// Replace the authoring world with the nodes of one scene file (prefab
    /// instances resolve against the host's loaded library). The new world is
    /// built first and swapped in only when the file loads; on failure the
    /// current world is untouched. The visibility mask carries over to the new
    /// world.
    ///
    /// The new world is a document: no script is evaluated on it. An open
    /// project script stays the current source and is re-validated in a
    /// sandbox against the new document; a failure leaves the scene loaded
    /// and reports a soft warning.
    /// Returns `{"ok":true,"nodes":<n>,"warnings":[…]}` or
    /// `{"ok":false,"error":"…"}` — never throws.
    pub fn load_scene(&mut self, json: &str) -> Result<String, String> {
        if let Err(err) = self.require_authoring("load_scene") {
            return Err(play_failure_json(&PlayFailure {
                ok: false,
                error: err,
            }));
        }
        // A new document replaces the current world; the current world
        // stays valid when the load fails.
        let mask = self.sim.engine.borrow().layer_mask();
        let seed = self.sim.engine.borrow().seed();
        let project = match &self.script {
            ScriptSource::Project(source) => Some(source.clone()),
            _ => None,
        };
        let file = match SceneFile::from_json_str(json) {
            Ok(file) => file,
            Err(err) => return Err(inspect::load_error_json(&err)),
        };
        let (mut engine, mut report) =
            match EngineWorld::from_scene_document(file, seed, mask, &self.prefabs) {
                Ok(assembled) => assembled,
                Err(err) => return Err(inspect::load_error_json(&err)),
            };
        engine.world_mut().insert_resource(PrefabStore {
            library: Arc::clone(&self.prefabs),
            paths: self.prefab_paths.clone(),
        });
        engine.world_mut().insert_resource(self.tilesets.snapshot());
        // The load succeeded: the old document is gone, and the new one never
        // runs a script.
        self.sim = AppSim::without_script(engine);
        self.ui.reset();
        self.reset_ui_input();
        self.apply_texture_slots();
        self.apply_clip_table();
        match project {
            Some(source) => {
                // A scene file carries no script, but an open project does:
                // validate it against the new document, in a sandbox.
                let check = self.validate_script(&source);
                if let Some(error) = &check.error {
                    report
                        .warnings
                        .push(format!("project script not loaded: {error}"));
                }
                self.script_error = check.error.clone();
                self.script_check = check;
                self.script = ScriptSource::Project(source);
            }
            None => {
                self.script = ScriptSource::None;
                self.script_error = None;
                self.script_check = ScriptCheck::default();
            }
        }
        Ok(inspect::load_report_json(&report))
    }

    /// Replace the authoring world with the built-in boot world (the boot
    /// scene document, no script context); the visibility mask carries over.
    /// The boot script is validated in a sandbox like a project script.
    /// Refused while a play session runs.
    pub fn reset_scene(&mut self) -> Result<(), String> {
        self.require_authoring("reset_scene")?;
        let mask = self.sim.engine.borrow().layer_mask();
        let (mut engine, _report) = EngineWorld::from_scene_document(
            session::boot_document(),
            DEFAULT_SEED,
            mask,
            &self.prefabs,
        )
        .map_err(|error| format!("the boot scene does not load: {error}"))?;
        engine.world_mut().insert_resource(PrefabStore {
            library: Arc::clone(&self.prefabs),
            paths: self.prefab_paths.clone(),
        });
        engine.world_mut().insert_resource(self.tilesets.snapshot());
        self.sim = AppSim::without_script(engine);
        self.script = ScriptSource::Boot;
        self.ui.reset();
        self.reset_ui_input();
        self.apply_texture_slots();
        self.apply_clip_table();
        let check = self.validate_script(BOOT_JS);
        self.script_error = check.error.clone();
        self.script_check = check;
        Ok(())
    }

    /// Replace the authoring project script source (the editor's save /
    /// hot-reload path). The source is never evaluated on the authoring world:
    /// the document is exported, a throwaway world is assembled from it and
    /// the source runs there. A failure keeps the old source, records the
    /// English text for the next validation report and does not touch the
    /// authoring world. Refused while a play session runs — the editor
    /// re-applies after Stop Play.
    pub fn set_script(&mut self, src: &str) -> Result<(), String> {
        self.require_authoring("set_script")?;
        if let Err(error) = limits::check_script_source(src) {
            self.script_error = Some(error.clone());
            return Err(error);
        }
        // The record follows the source the host holds: a refused source
        // leaves it describing the held one, and only its text is the red line.
        let (check, error) = session::adopt(self.validate_script(src), &self.script_check);
        self.script_error = error.clone();
        match error {
            Some(error) => Err(error),
            None => {
                self.script_check = check;
                self.script = ScriptSource::Project(src.to_owned());
                self.script_applies += 1;
                Ok(())
            }
        }
    }

    /// Script state for the shell and the smoke gate, as JSON text:
    /// `{"source":"boot|none|project","bytes":n,"applies":n,"playing":bool,
    /// "events":n,"dropped":n,"reload_error":string|null,"ui_preview":bool,
    /// "save_refused":{"store":n,"load":n,"list":n},"prefs_refused":{"set":n}}`.
    /// `ui_preview` names the running session (always `false` outside one),
    /// `save_refused` counts the save calls it refused, per call, and
    /// `prefs_refused` the `engine.prefs.set` calls.
    pub fn script_report(&self) -> String {
        let source = match &self.script {
            ScriptSource::Boot => "boot",
            ScriptSource::None => "none",
            ScriptSource::Project(_) => "project",
        };
        // A play session reads the live context; the authoring world has no
        // VM, so its declared state is the last sandbox validation's snapshot.
        let state = if self.parked.is_some() {
            self.sim.engine.borrow().script_state().cloned()
        } else {
            self.script_check.state.clone()
        };
        let (state_fields, state_hash) = match state {
            Some(state) => {
                let fields = state
                    .fields()
                    .map(|(name, field)| {
                        serde_json::json!({
                            "name": name,
                            "kind": field.kind.as_str(),
                            "value": &field.value,
                        })
                    })
                    .collect::<Vec<_>>();
                (fields, state.digest().to_hex())
            }
            None => (Vec::new(), String::new()),
        };
        let refusals = self.sim.save_refusals();
        let prefs_refused = self.sim.prefs_refusals();
        serde_json::json!({
            "source": source,
            "bytes": self.script.src().len(),
            "applies": self.script_applies,
            "playing": self.parked.is_some(),
            "events": self.script_events.len(),
            "dropped": self.script_events_dropped,
            "reload_error": self.script_error,
            "ui_preview": self.ui_preview,
            "save_refused": {
                "store": refusals.store,
                "load": refusals.load,
                "list": refusals.list,
            },
            "prefs_refused": { "set": prefs_refused },
            "state": {
                "count": state_fields.len(),
                "hash": state_hash,
                "fields": state_fields,
            },
        })
        .to_string()
    }

    /// Take the host events `engine.emit` queued, oldest first, plus the drops
    /// since the last call, as JSON text:
    /// `{"events":[{"name":…,"payload":…}],"dropped":n}`. Payloads are JSON
    /// text (the VM wrapper stringifies them); the host owns their schema.
    pub fn drain_script_events(&mut self) -> String {
        self.absorb_script_events();
        let dropped = self.script_events_dropped;
        let events: Vec<ScriptEvent> = self.script_events.drain(..).collect();
        self.script_events_dropped = 0;
        serde_json::json!({ "events": events, "dropped": dropped }).to_string()
    }

    /// Replace the host's prefs table: `[{key,value}]` with `value` a boolean,
    /// a number or a string. The host re-checks every row against the
    /// binding's limits (row count, key shape, finite numbers, text length);
    /// a malformed table is refused with the reason and leaves the cached
    /// table and, while a session runs, the session's table untouched. A valid
    /// table replaces the cache, and a running session's table with it.
    pub fn set_prefs_table(&mut self, rows: Vec<PrefWriteIn>) -> Result<(), String> {
        if rows.len() > MAX_PREFS_ENTRIES {
            return Err(format!(
                "the table holds {} rows (limit {MAX_PREFS_ENTRIES})",
                rows.len()
            ));
        }
        let mut merged: Vec<PrefWrite> = Vec::with_capacity(rows.len());
        for row in rows {
            let write = checked_pref_write(row)?;
            match merged.iter_mut().find(|entry| entry.key == write.key) {
                Some(entry) => entry.value = write.value,
                None => merged.push(write),
            }
        }
        self.apply_prefs_table(merged);
        Ok(())
    }

    /// Store a validated prefs table in ascending key order and hand it to a
    /// running session.
    fn apply_prefs_table(&mut self, mut table: Vec<PrefWrite>) {
        table.sort_by(|a, b| a.key.cmp(&b.key));
        self.prefs_table = table;
        if self.parked.is_some() {
            self.sim.set_prefs_table(&self.prefs_table);
        }
    }

    /// Install a prefs table from a host that already holds binding-typed rows,
    /// skipping the input limits: keys are stored in ascending order and a
    /// running session receives the table.
    // Native shell only: the package runner hands over pre-built rows; the wasm hand-off does not.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_prefs_table(&mut self, table: Vec<PrefWrite>) {
        self.apply_prefs_table(table);
    }

    /// Take the script's save requests since the last call, oldest first.
    pub fn take_save_requests(&mut self) -> Vec<SaveRequest> {
        self.absorb_save_requests();
        std::mem::take(&mut self.save_requests)
    }

    /// Replace the host's save slot table (the display cache behind
    /// `engine.save.list`) and install it into the active world.
    pub fn set_save_slots(&mut self, mut table: Vec<SaveSlotInfo>) {
        table.sort_by_key(|entry| entry.slot);
        self.sim.set_save_slots(&table);
        self.save_slots = table;
    }

    /// Take the prefs writes the script queued since the last call, oldest
    /// first, and merge them into the host's cached table as they leave (key
    /// ascending, the last write per key winning).
    pub fn take_prefs_requests(&mut self) -> Vec<PrefWrite> {
        let requests = self.sim.take_prefs_requests();
        for request in &requests {
            match self
                .prefs_table
                .iter_mut()
                .find(|row| row.key == request.key)
            {
                Some(row) => row.value = request.value.clone(),
                None => self.prefs_table.push(request.clone()),
            }
        }
        self.prefs_table.sort_by(|a, b| a.key.cmp(&b.key));
        requests
    }

    /// Hand the bytes the host read for `slot` to the simulation.
    pub fn deliver_save_bytes(&mut self, slot: u32, bytes: Vec<u8>) -> bool {
        self.sim.deliver_save_bytes(slot, &bytes)
    }

    /// Take the `engine.log` lines the script wrote since the last call,
    /// oldest first.
    pub fn drain_logs(&mut self) -> Vec<String> {
        self.sim.drain_script_log()
    }

    /// Take the `engine.warn` lines the script wrote since the last call,
    /// oldest first.
    pub fn drain_warnings(&mut self) -> Vec<String> {
        self.sim.drain_script_warnings()
    }

    /// Spawn `n` monsters on a deterministic lattice (host stress test).
    /// `n` is clamped to [`colina_engine::PLAY_ENTITY_SOFT_LIMIT`] (10_000):
    /// this is a host debugging helper, not the simulation surface.
    pub fn spawn_burst(&mut self, n: u32) {
        limits::spawn_burst(&mut self.sim, n);
    }

    pub fn clear_monsters(&mut self) {
        self.sim.engine.borrow_mut().clear_monsters();
        self.sim.refresh_columns();
    }

    /// Deterministic stepping for tests / step-debugging. `n` is clamped to
    /// 100_000 frames: this is a host debugging helper, not the simulation
    /// surface.
    pub fn tick_n(&mut self, n: u32) {
        self.frames += u64::from(limits::tick_n(&mut self.sim, n));
    }

    /// Evaluate a snippet in the running session's QuickJS context
    /// (`engine.*` available). Only a play session has a script context: in
    /// the authoring view the call is refused with one line of English.
    /// Tooling surface: errors surface to the caller but do not count toward
    /// the script fuse; success resets it (hot-swap recovery). A source over
    /// the `set_script` cap is refused and leaves the context untouched.
    pub fn eval(&mut self, src: &str) -> Result<(), String> {
        if self.parked.is_none() {
            return Err(
                "eval: enter Play first; the authoring document has no script context".to_owned(),
            );
        }
        limits::eval_script(&mut self.sim, src)
    }

    /// Call a script function defined in the running session's context (e.g.
    /// "report"). Game callback: counts toward the script fuse. Outside a play
    /// session nothing runs; one English line goes to the script log (the same
    /// channel `engine.log` uses).
    pub fn call_script(&mut self, name: &str) {
        if self.parked.is_none() {
            let line = format!("call_script: enter Play first; '{name}' was not called");
            self.sim.engine.borrow_mut().api_log(&line);
            return;
        }
        self.sim.call_script(name);
    }

    /// Rebuild the generated asset index from `[{path, meta}]` rows with the
    /// same Rust parser the rest of the pipeline trusts, keep it, and install
    /// the sprite key table derived from it into the active world. The next
    /// `load_clips` resolves every clip's frames against it. Returns JSON text
    /// `{assets:[{path,guid,kind,filter,atlas:{columns,rows,names},pack}],errors:[…]}`;
    /// malformed input degrades to an error list and leaves the kept index and
    /// key table as they were, never a throw.
    pub fn rebuild_asset_index(&mut self, entries_json: &str) -> String {
        let report = self.clips.rebuild_index(entries_json);
        self.apply_sprite_keys();
        report
    }

    /// Load every clip of the project at once: `[{path, guid, text}]`, the
    /// project-relative path, the GUID of the clip's sidecar and the file
    /// text. Each clip is parsed and its frames resolved against the asset
    /// index of the last `rebuild_asset_index`; the table is rebuilt from
    /// exactly this list and put into the active world, so a clip missing
    /// from it is no longer on disk and is dropped.
    ///
    /// Returns JSON text `{clips:[{path,guid,ok,frames,fps,loop,sheet,error}],errors}`.
    /// A clip that does not parse or resolve is a refused row (`ok:false`)
    /// and leaves the table: whatever played it stops on its current frame
    /// until the file is fixed. A payload that cannot be read at all is one
    /// error line, and the loaded clips stay. Never throws.
    pub fn load_clips(&mut self, entries_json: &str) -> String {
        let report = self.clips.load(entries_json);
        self.apply_clip_table();
        report
    }

    /// How every loaded clip stands, in the shape of a `load_clips` answer.
    pub fn clip_report(&self) -> String {
        self.clips.report()
    }

    /// Load every animation set of the project at once, from the same
    /// `[{path, guid, text}]` rows `load_clips` takes. Each set is parsed and
    /// the set table is rebuilt from exactly this list and put into the active
    /// world. A segment names a clip by GUID; whether that clip is loaded is
    /// read off the clip table at every report, so this may run before or
    /// after the clips change.
    ///
    /// Returns JSON text `{sets:[{path,guid,ok,segments:[{name,clip,ok,error}],error}],errors}`.
    /// A set that does not parse is a refused row (`ok:false`) and leaves the
    /// table; a segment whose clip is not loaded is `ok:false` on its own. A
    /// payload that cannot be read at all is one error line, and the loaded
    /// sets stay. Never throws.
    pub fn load_sets(&mut self, entries_json: &str) -> String {
        let report = self.clips.load_sets(entries_json);
        self.apply_clip_table();
        report
    }

    /// How every loaded set stands, in the shape of a `load_sets` answer.
    pub fn set_report(&self) -> String {
        self.clips.set_report()
    }

    /// Load every data table of the project at once: a JSON array of
    /// `{path, text}` rows (the project-relative path and the raw file text;
    /// other keys are ignored). The library is rebuilt from exactly this list,
    /// and the last load's report is returned as
    /// `{"tables":[{path,ok,rows,error}],"errors":[...]}`. A payload that is
    /// not a JSON array of rows carrying both string fields is refused whole:
    /// one English error line back and the previous library stays. The
    /// running world's `TableStore` is never modified; the next session or
    /// sandbox validation takes a fresh snapshot. Never throws.
    pub fn load_tables(&mut self, entries_json: &str) -> String {
        let rows: Vec<TablesPayloadRow> = match serde_json::from_str(entries_json) {
            Ok(rows) => rows,
            Err(_) => return INVALID_LOAD_TABLES_REPORT.to_owned(),
        };
        let entries = rows.into_iter().map(|row| TableEntry {
            path: row.path,
            text: row.text,
        });
        self.tables.load(entries);
        self.tables.report()
    }

    /// Load every tile set of the project at once: a JSON array of
    /// `{path, guid, text}` rows (the project-relative path, the GUID of the
    /// `.tileset.meta` sidecar and the raw `.tileset` text; other keys are
    /// ignored). The store is rebuilt from exactly this list in stable path
    /// order: a bad path or GUID and a `.tileset` the parser refuses are
    /// refused in isolation, while every other row enters. Returns
    /// `{"tilesets":[{path,guid,ok,error}],"errors":[...]}`. A payload that is
    /// not a JSON array of rows carrying all three string fields is refused
    /// whole: one English error line back and the previous store stays. The
    /// authoring world receives a fresh [`TileSetStore`] snapshot at once, so
    /// an open scene sees the new tile sets without a reload; while a play
    /// session runs only the host store changes, and the next session and
    /// sandbox validation take a fresh snapshot. Never throws.
    pub fn load_tilesets(&mut self, entries_json: &str) -> String {
        let mut rows: Vec<TilesetsPayloadRow> = match serde_json::from_str(entries_json) {
            Ok(rows) => rows,
            Err(_) => return INVALID_LOAD_TILESETS_REPORT.to_owned(),
        };
        rows.sort_by(|a, b| a.path.cmp(&b.path));
        let mut entries = BTreeMap::new();
        let mut seen_paths: BTreeMap<String, AssetGuid> = BTreeMap::new();
        let mut seen_guids: BTreeMap<AssetGuid, String> = BTreeMap::new();
        let mut statuses = Vec::with_capacity(rows.len());
        for row in rows {
            let mut status = TilesetReportRow {
                path: row.path.clone(),
                guid: row.guid.clone(),
                ok: false,
                error: None,
            };
            if let Err(reason) = colina_asset::validate_table_path(&row.path) {
                status.error = Some(reason);
                statuses.push(status);
                continue;
            }
            let guid = match AssetGuid::parse(&row.guid) {
                Ok(guid) if guid != AssetGuid::nil() => guid,
                Ok(_) => {
                    status.error = Some(format!("tileset path {:?} has a nil GUID", row.path));
                    statuses.push(status);
                    continue;
                }
                Err(error) => {
                    status.error = Some(format!("invalid GUID {}: {error}", row.guid));
                    statuses.push(status);
                    continue;
                }
            };
            status.guid = guid.to_string();
            if let Some(first) = seen_paths.get(&row.path) {
                status.error = Some(format!(
                    "tileset path {:?} conflicts with the earlier entry for GUID {first}",
                    row.path
                ));
                statuses.push(status);
                continue;
            }
            if let Some(first_path) = seen_guids.get(&guid) {
                status.error = Some(format!(
                    "tileset path {:?} has GUID {} already loaded from {first_path:?}",
                    row.path, guid
                ));
                statuses.push(status);
                continue;
            }
            match parse_tileset(&row.text) {
                Ok(tileset) => {
                    let mut entry = TileSetEntry {
                        tile_size: tileset.tile_size,
                        solid: BTreeSet::new(),
                        sources: Vec::new(),
                        terrains: tileset
                            .terrains
                            .iter()
                            .map(|terrain| TerrainEntry {
                                id: terrain.id,
                                name: terrain.name.clone(),
                                level: terrain.level,
                                blocking: terrain.blocking,
                                tiles: terrain.tiles.map(|tile| {
                                    tile.map(|tile| TerrainTileRef {
                                        source: tile.source,
                                        col: tile.col,
                                        row: tile.row,
                                    })
                                }),
                            })
                            .collect(),
                    };
                    for (index, source) in tileset.sources.iter().enumerate() {
                        let (columns, rows) =
                            self.clips.atlas_grid(source.texture).unwrap_or((0, 0));
                        entry.sources.push(TileSetSourceEntry {
                            texture: source.texture,
                            columns,
                            rows,
                        });
                        let Ok(source_index) = u8::try_from(index) else {
                            continue;
                        };
                        for [col, row] in &source.solid {
                            entry
                                .solid
                                .insert(TileSetEntry::solid_key(source_index, *col, *row));
                        }
                    }
                    entries.insert(guid, Arc::new(entry));
                    seen_paths.insert(row.path.clone(), guid);
                    seen_guids.insert(guid, row.path.clone());
                    status.ok = true;
                }
                Err(error) => {
                    status.error = Some(format!("tileset path {:?}: {error}", row.path));
                }
            }
            statuses.push(status);
        }
        let errors = statuses
            .iter()
            .filter_map(|status| status.error.clone())
            .collect();
        self.tilesets = TileSetStore::new(entries);
        if !self.in_session() {
            {
                let mut engine = self.sim.engine.borrow_mut();
                engine.world_mut().insert_resource(self.tilesets.snapshot());
            }
            self.sim.sync_after_edit();
        }
        let report = TilesetsReport {
            tilesets: statuses,
            errors,
        };
        serde_json::to_string(&report).unwrap_or_else(|_| {
            r#"{"tilesets":[],"errors":["tileset report failed to serialize"]}"#.to_owned()
        })
    }

    /// Load every project scene at once: a JSON array of `{path, text}` rows
    /// (the project-relative path and the raw `.scene` file text; other keys
    /// are ignored). The library is rebuilt from exactly this list in stable
    /// path order: a path the shared asset rule refuses, a duplicate path, a
    /// document that does not parse or is not a scene, and a scene whose
    /// expansion against the host's prefab library fails are refused in
    /// isolation (the later duplicate never replaces the first), while every
    /// other row enters. Returns `{"scenes":[{path,ok,nodes,error}],"errors":[…]}`.
    /// A payload that is not a JSON array of rows carrying both string fields
    /// is refused whole: one English error line back and the previous library
    /// stays. A running session keeps its own [`SceneStore`] snapshot: the
    /// next Play takes the new library. Never throws.
    pub fn load_scenes(&mut self, entries_json: &str) -> String {
        let mut rows: Vec<ScenesPayloadRow> = match serde_json::from_str(entries_json) {
            Ok(rows) => rows,
            Err(_) => return INVALID_LOAD_SCENES_REPORT.to_owned(),
        };
        rows.sort_by(|a, b| a.path.cmp(&b.path));
        let mut kept: BTreeMap<String, Arc<SceneFile>> = BTreeMap::new();
        let mut statuses: Vec<SceneReportRow> = Vec::with_capacity(rows.len());
        let mut seen_paths: BTreeMap<String, ()> = BTreeMap::new();
        for row in rows {
            let mut status = SceneReportRow {
                path: row.path.clone(),
                ok: false,
                nodes: 0,
                error: None,
            };
            if let Err(reason) = colina_asset::validate_table_path(&row.path) {
                status.error = Some(reason);
                statuses.push(status);
                continue;
            }
            if seen_paths.insert(row.path.clone(), ()).is_some() {
                status.error = Some(format!(
                    "duplicate scene path {:?}; keeping the first entry",
                    row.path
                ));
                statuses.push(status);
                continue;
            }
            let file = match SceneFile::from_json_str(&row.text) {
                Ok(file) => file,
                Err(error) => {
                    status.error = Some(error.to_string());
                    statuses.push(status);
                    continue;
                }
            };
            if file.kind != SceneKind::Scene {
                status.error = Some(format!("scene path {:?} is not a scene file", row.path));
                statuses.push(status);
                continue;
            }
            match file.resolve(AssetGuid::nil(), &self.prefabs) {
                Ok(resolved) => {
                    status.ok = true;
                    status.nodes = resolved.nodes.len() as u32;
                    kept.insert(row.path, Arc::new(file));
                }
                Err(errors) => {
                    status.error = Some(
                        errors
                            .into_iter()
                            .next()
                            .map(|error| error.to_string())
                            .unwrap_or_else(|| "scene expansion failed".to_owned()),
                    );
                }
            }
            statuses.push(status);
        }
        let errors: Vec<String> = statuses
            .iter()
            .filter(|status| !status.ok)
            .filter_map(|status| status.error.clone())
            .collect();
        self.scenes = SceneStore::new(kept);
        let report = ScenesReport {
            scenes: statuses,
            errors,
        };
        serde_json::to_string(&report).unwrap_or_else(|_| {
            r#"{"scenes":[],"errors":["scene report failed to serialize"]}"#.to_owned()
        })
    }

    /// Load every prefab of the project at once: a JSON array of
    /// `{path, guid, text}` rows (the project-relative path, the sidecar GUID
    /// text and the raw `.prefab` text; other keys are ignored).
    ///
    /// The host library is rebuilt from exactly this list: every valid entry
    /// enters, a path or GUID problem only refuses that row, and a row whose
    /// `guid` is not a GUID is refused on its own with a nil GUID status.
    /// Returns `{"prefabs":[{path,guid,ok,error}],"errors":[...]}`. A payload
    /// that is not a JSON array of rows carrying all three string fields is
    /// refused whole and the previous library stays.
    ///
    /// With `merge_live` set, every prefab whose definition changed is merged
    /// into the open authoring world before the new library becomes its
    /// [`PrefabStore`]: live instances follow in place and nested instances
    /// included. A running play session keeps its snapshot and is never
    /// touched. Merge warnings are queued on the authoring world's warning
    /// sink as English lines. With `merge_live` false the authoring world's
    /// store is left alone, so the next scene load, session or sandbox
    /// validation takes the new library. Never throws.
    pub fn load_prefabs(&mut self, entries_json: &str, merge_live: bool) -> String {
        let rows: Vec<PrefabsPayloadRow> = match serde_json::from_str(entries_json) {
            Ok(rows) => rows,
            Err(_) => return INVALID_LOAD_PREFABS_REPORT.to_owned(),
        };
        let mut entries = Vec::new();
        let mut rejected: Vec<PrefabEntryStatus> = Vec::new();
        for row in rows {
            match AssetGuid::parse(&row.guid) {
                Ok(guid) => entries.push(PrefabLibraryEntry {
                    path: row.path,
                    guid,
                    text: row.text,
                }),
                Err(error) => rejected.push(PrefabEntryStatus {
                    path: row.path,
                    guid: AssetGuid::nil(),
                    ok: false,
                    error: Some(format!("invalid GUID {}: {error}", row.guid)),
                }),
            }
        }
        let (library, mut statuses) = prefab_library(&entries);
        statuses.extend(rejected);
        statuses.sort_by(|a, b| a.path.cmp(&b.path));
        let report = PrefabsReport {
            prefabs: statuses
                .iter()
                .map(|status| PrefabReportRow {
                    path: status.path.clone(),
                    guid: status.guid.to_string(),
                    ok: status.ok,
                    error: status.error.clone(),
                })
                .collect(),
            errors: statuses
                .iter()
                .filter(|status| !status.ok)
                .filter_map(|status| status.error.clone())
                .collect(),
        };
        let new_paths: BTreeMap<String, AssetGuid> = statuses
            .iter()
            .filter(|status| status.ok)
            .map(|status| (status.path.clone(), status.guid))
            .collect();
        let new_library = Arc::new(library);
        if merge_live {
            let old_library = Arc::clone(&self.prefabs);
            let changed: Vec<AssetGuid> = new_library
                .iter()
                .filter_map(|(guid, file)| {
                    let changed = old_library.get(guid).is_none_or(|old| old != file);
                    changed.then_some(guid)
                })
                .collect();
            let mut warnings = Vec::new();
            let (parked, author) = (&mut self.parked, &mut self.sim);
            let target = match parked {
                Some(parked) => &mut parked.sim,
                None => author,
            };
            {
                let mut engine = target.engine.borrow_mut();
                for guid in changed {
                    let outcome = engine.merge_prefab_instances(
                        &self.registry,
                        guid,
                        &old_library,
                        &new_library,
                    );
                    warnings.extend(outcome.warnings);
                }
                engine.world_mut().insert_resource(PrefabStore {
                    library: Arc::clone(&new_library),
                    paths: new_paths.clone(),
                });
                for line in warnings {
                    engine.push_script_warning(&line);
                }
            }
            target.sync_after_edit();
        }
        self.prefab_paths = new_paths;
        self.prefabs = new_library;
        serde_json::to_string(&report).unwrap_or_else(|_| {
            r#"{"prefabs":[],"errors":["prefab report failed to serialize"]}"#.to_owned()
        })
    }

    /// The prefab library snapshot the host holds now. An authoring world
    /// without a [`PrefabStore`] resource falls back to this library when the
    /// host expands a restored or spawned instance node.
    pub fn prefab_library_snapshot(&self) -> Arc<PrefabLibrary> {
        Arc::clone(&self.prefabs)
    }

    /// Mark one asset as loading. The host application owns the IO: it calls
    /// this before it starts reading the `.baked` bytes.
    pub fn begin_texture_load(&mut self, guid: AssetGuid) -> Result<(), String> {
        self.textures.begin(guid)
    }

    /// Mark a bound texture for refresh (hot reload). The slot and the
    /// previous pixels stay until `finish_texture_load` succeeds; a failed
    /// refresh keeps them and records the reason in the asset report.
    pub fn reload_texture_load(&mut self, guid: AssetGuid) -> Result<(), String> {
        self.textures.reload(guid)
    }

    /// Hand over the baked bytes a pending request produced: decode, upload
    /// into its texture slot (an existing slot on a reload, a fresh one on the
    /// first load), bind the GUID and redraw. A corrupt bake or a rejected
    /// upload lands in the failed list and throws the reason; on a reload the
    /// previous pixels stay bound.
    pub fn finish_texture_load(
        &mut self,
        guid: AssetGuid,
        baked: &[u8],
        view: &mut dyn View,
    ) -> Result<u32, String> {
        let outcome = self.textures.finish(guid, baked, |texture, slot| {
            view.upload_texture(
                slot,
                texture.width,
                texture.height,
                &texture.rgba,
                texture.filter,
            )
        });
        match outcome {
            Ok(slot) => {
                self.apply_texture_slots();
                Ok(slot)
            }
            Err(reason) => Err(reason),
        }
    }

    /// Report a read that will produce no bytes (missing file, denied access).
    pub fn fail_texture_load(&mut self, guid: AssetGuid, reason: &str) -> Result<(), String> {
        self.textures.fail(guid, reason);
        Ok(())
    }

    /// Mark every source of one pack as loading (the first load). The host
    /// application owns the IO and calls this before reading the `.baked`.
    pub fn begin_texture_pack_load(&mut self, guids: Vec<AssetGuid>) -> Result<(), String> {
        self.textures.begin_pack(&guids)
    }

    /// Mark a bound packed atlas for refresh (hot reload). The shared slot and
    /// the previous pixels stay until `finish_texture_pack_load` succeeds; a
    /// failed refresh keeps them and records the reason in the asset report.
    pub fn reload_texture_pack_load(&mut self, guids: Vec<AssetGuid>) -> Result<(), String> {
        self.textures.reload_pack(&guids)
    }

    /// Hand over the baked atlas a pending pack request produced: decode,
    /// check that the parts match the named sources, upload once into the
    /// shared slot and bind every GUID. A corrupt or mismatched bake throws
    /// its reason; a failed first load lands every member in the failed list.
    pub fn finish_texture_pack_load(
        &mut self,
        guids: Vec<AssetGuid>,
        baked: &[u8],
        view: &mut dyn View,
    ) -> Result<u32, String> {
        let outcome = self.textures.finish_pack(&guids, baked, |texture, slot| {
            view.upload_texture(
                slot,
                texture.width,
                texture.height,
                &texture.rgba,
                texture.filter,
            )
        });
        match outcome {
            Ok(slot) => {
                self.apply_texture_slots();
                Ok(slot)
            }
            Err(reason) => Err(reason),
        }
    }

    /// Report a read that will produce no bytes for a packed atlas.
    pub fn fail_texture_pack_load(
        &mut self,
        guids: Vec<AssetGuid>,
        reason: &str,
    ) -> Result<(), String> {
        self.textures.fail_pack(&guids, reason);
        Ok(())
    }

    /// Unload one rendered texture or a whole packed atlas: the loader drops
    /// every named GUID from its shared slot, the renderer releases that slot
    /// and the remaining table is rebound. A partial list, a member that is
    /// not ready or a foreign asset on the slot throws, leaving the loader
    /// and the renderer untouched.
    pub fn unload_textures(
        &mut self,
        guids: Vec<AssetGuid>,
        view: &mut dyn View,
    ) -> Result<u32, String> {
        let slot = self.textures.unload(&guids)?;
        view.release_texture(slot);
        self.apply_texture_slots();
        Ok(slot)
    }

    /// Replace the project audio index from a JSON list of `{guid, path}`
    /// rows (tool surface, driven by the asset pipeline). A malformed row is
    /// reported and skipped; the call never throws.
    pub fn set_audio_index(&mut self, entries_json: &str) -> String {
        self.audio.set_index(entries_json)
    }

    /// Admit one audio asset's encoded bytes (tool surface). The bytes are
    /// accepted synchronously and decoded off the frame path; a finished
    /// decode joins the clip registry through [`Runtime::frame`]. An
    /// unknown GUID is an English error; the pipeline calls this once per new
    /// or changed file, and a re-decode replaces the clip's buffer.
    pub fn load_audio(&mut self, guid: &str, bytes: &[u8]) -> Result<(), String> {
        let clip = self
            .audio
            .clip_for_guid(guid)
            .ok_or_else(|| format!("audio: guid \"{guid}\" is not in the audio index"))?;
        // The project-wide encoded-bytes cap: an overflowing file is skipped
        // with one line and never reaches the decoder.
        if let Err(reason) = self.audio.reserve_encoded(clip, bytes.len()) {
            self.services
                .error(&format!("[audio] clip {guid} skipped: {reason}"));
            return Ok(());
        }
        // Always decode: the pipeline calls this only for new or changed
        // files, and a changed file must replace the clip's buffer.
        if self.audio_sink.load(clip, bytes) {
            self.audio.note_decode_started(clip);
        } else {
            // No context: keep the clip's timing nominal so scripts still
            // run; the report names the silent context.
            let _ = self.audio.register_decoded(clip, 1.0);
        }
        Ok(())
    }

    /// The audio report as JSON: sink context state, the session policy's
    /// counters and queues, ready clips, pending decodes and failures. Never
    /// throws.
    pub fn audio_report(&self) -> String {
        self.audio.report(self.audio_sink.as_ref())
    }

    /// Texture states for host UI and the gates, shaped
    /// `{textures:[{guid,state,slot,regions,error}]}`; failures are rows, not
    /// throws.
    pub fn asset_report(&self) -> TextureReport<'_> {
        TextureReport {
            textures: self
                .textures
                .entries()
                .map(|(guid, state, slot, regions, error)| TextureReportRow {
                    guid: guid.to_string(),
                    state: state.as_str(),
                    slot,
                    regions: u32::try_from(regions).unwrap_or(u32::MAX),
                    error,
                })
                .collect(),
        }
    }

    /// Pixel width and height of one region of a ready texture, as `[w, h]`.
    /// A texture loaded without an atlas grid is one whole-image region,
    /// index 0. An unknown GUID, a texture that is not ready and a region
    /// index outside the bake throw English text; never a panic.
    pub fn asset_region_size(&self, guid: AssetGuid, region: u32) -> Result<[u32; 2], String> {
        let (width, height) = self.textures.region_size(guid, region)?;
        Ok([width, height])
    }

    /// Admit one font file's bytes and return the face number labels name.
    /// Fonts are project data: bytes arrive from the host and are never
    /// compiled in. Unreadable bytes are an English error and leave the face
    /// table as it was.
    pub fn load_font(&mut self, bytes: &[u8]) -> Result<u32, String> {
        self.text.load_font(bytes)
    }

    /// Add one text label (`px` = pixels per world unit) and return its id.
    /// A label is host display data: it survives scene switches and play
    /// sessions, and no world, snapshot or journal ever sees it.
    pub fn add_label(
        &mut self,
        face: u32,
        text: String,
        x: f32,
        y: f32,
        px: f32,
    ) -> Result<u32, String> {
        self.text.add_label(face, text, x, y, px)
    }

    pub fn set_label_text(&mut self, id: u32, text: String) -> Result<(), String> {
        self.text.set_label_text(id, text)
    }

    pub fn set_label_position(&mut self, id: u32, x: f32, y: f32) -> Result<(), String> {
        self.text.set_label_position(id, x, y)
    }

    pub fn set_label_size(&mut self, id: u32, px: f32) -> Result<(), String> {
        self.text.set_label_size(id, px)
    }

    /// Linear RGBA tint multiplied into the glyph coverage.
    pub fn set_label_tint(
        &mut self,
        id: u32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> Result<(), String> {
        self.text.set_label_tint(id, [r, g, b, a])
    }

    /// Remove one label; `false` when the id names none.
    pub fn remove_label(&mut self, id: u32) -> bool {
        self.text.remove_label(id)
    }

    pub fn clear_labels(&mut self) {
        self.text.clear_labels();
    }

    /// Text display state for host UI and the gates, shaped
    /// `{faces,labels,quads,glyphs,skipped,missing,pages,atlas:{width,height}|null,errors}`.
    pub fn text_report(&self) -> TextReport {
        let counts = self.text.counts();
        TextReport {
            faces: counts.faces,
            labels: counts.labels,
            quads: counts.quads,
            glyphs: counts.glyphs,
            skipped: counts.skipped,
            missing: counts.missing,
            pages: counts.pages,
            atlas: counts
                .atlas
                .map(|(width, height)| TextAtlasReport { width, height }),
            errors: counts.errors,
        }
    }

    /// Physical pixels per logical pixel for the panel layer (0.25..=4). A
    /// host pushes its device pixel ratio with every resize; a value outside
    /// the range is ignored and the last valid one stays.
    pub fn set_ui_scale(&mut self, scale: f64) {
        self.ui.set_scale(scale);
    }

    /// The panel layer's state for host UI and the gates, as JSON text:
    /// `{"nodes":n,"panels":n,"labels":n,"images":n,"depth":n,"quads":n,
    /// "glyphs":n,"commands":n,"refused":n,"hover":id|null,"pressed":id|null,
    /// "hoverBg":[r,g,b,a]|null,"events":n,"eventDrops":n,"scale":s,
    /// "visible":bool,"frameMs":f,"errors":[…]}`. The counts describe the
    /// last frame; `commands` and `refused` count since the running script
    /// context started; `hover` and `pressed` are the pointer targets;
    /// `hoverBg` is the hovered node's effective linear RGBA background after
    /// its hover/active patches; `events` and `eventDrops` are the queued
    /// pointer actions; `visible` says whether the frame draws the layer (a
    /// play session does, authoring does not); `errors` keeps the newest
    /// reasons a command or a frame failed. In a play session those are the
    /// running tree's; in the authoring view they are the last sandbox
    /// validation's, since the document world has no script-built tree.
    pub fn ui_report(&self) -> String {
        let counts = self.ui.counts();
        let (commands, refused) = self.ui.commands();
        let (events, event_drops) = self.sim.ui_event_counts();
        let errors = if self.parked.is_some() {
            self.ui.errors()
        } else {
            self.script_check.ui_errors.clone()
        };
        serde_json::json!({
            "nodes": counts.nodes,
            "panels": counts.panels,
            "labels": counts.labels,
            "images": counts.images,
            "depth": counts.depth,
            "quads": counts.quads,
            "glyphs": counts.glyphs,
            "commands": commands,
            "refused": refused,
            "hover": self.ui.hover_node(),
            "pressed": self.ui.pressed_node(),
            "hoverBg": self.ui.hover_bg(),
            "events": events,
            "eventDrops": event_drops,
            "scale": self.ui.scale(),
            "visible": self.parked.is_some(),
            "frameMs": self.ui_frame_ms,
            "errors": errors,
        })
        .to_string()
    }

    /// Where the panel layer's last layout put a node: `[x, y, width, height]`
    /// in logical pixels from the viewport's top-left, ancestor scroll offsets
    /// included; `null` for the root, a hidden node or an id nothing answers
    /// for.
    pub fn ui_rect(&self, id: u32) -> Option<[f32; 4]> {
        self.ui.rect(id)
    }

    /// Move the UI pointer (logical px from the canvas' top-left). The hover
    /// follows on the next frame.
    pub fn ui_pointer_move(&mut self, x: f64, y: f64) {
        self.ui.pointer_move(x as f32, y as f32);
    }

    /// The UI pointer left the canvas.
    pub fn ui_pointer_leave(&mut self) {
        self.ui.pointer_leave();
        self.push_hover_change();
    }

    /// A left press at a logical point. `true` when the panel layer took it —
    /// the host must then not pick the world.
    pub fn ui_pointer_down(&mut self, x: f64, y: f64) -> bool {
        let Some(hit) = self.ui.pointer_down(x as f32, y as f32) else {
            return false;
        };
        self.push_hover_change();
        self.sim.push_ui_pointer(
            UiPointerKind::Down,
            hit.node.0,
            hit.path.iter().map(|node| node.0).collect(),
            x as f32,
            y as f32,
            0,
        );
        true
    }

    /// A left release at a logical point. `true` when the panel layer held
    /// the press (the release belongs to it even if it lands elsewhere).
    pub fn ui_pointer_up(&mut self, x: f64, y: f64) -> bool {
        let Some(up) = self.ui.pointer_up(x as f32, y as f32) else {
            return false;
        };
        self.push_hover_change();
        let (node, path) = match &up.released {
            Some(hit) => (
                hit.node.0,
                hit.path.iter().map(|node| node.0).collect::<Vec<_>>(),
            ),
            None => (0, Vec::new()),
        };
        self.sim
            .push_ui_pointer(UiPointerKind::Up, node, path, x as f32, y as f32, 0);
        if up.click {
            if let Some(hit) = &up.released {
                self.sim.push_ui_pointer(
                    UiPointerKind::Click,
                    hit.node.0,
                    hit.path.iter().map(|node| node.0).collect(),
                    x as f32,
                    y as f32,
                    0,
                );
            }
        }
        true
    }

    /// A cancelled pointer: the press is dropped without a click.
    pub fn ui_pointer_cancel(&mut self) {
        self.ui.pointer_cancel();
    }

    /// One wheel step over a logical point. `true` when a scroll container
    /// took it — the host must then not zoom the camera.
    pub fn ui_wheel(&mut self, x: f64, y: f64, dy: f64) -> bool {
        let Some(outcome) = self.ui.wheel(x as f32, y as f32, dy as f32) else {
            return false;
        };
        self.sim.set_ui_scroll(UiScroll {
            node: outcome.node.0,
            path: outcome.path.iter().map(|node| node.0).collect(),
            x: x as f32,
            y: y as f32,
            offset: outcome.offset,
            wheel: [0.0, dy as f32],
        });
        true
    }

    /// Press or release one physical key (`KeyboardEvent.code` shape) for the
    /// running script. Host data: never hashed or saved; an empty or
    /// over-long code is ignored.
    pub fn set_key(&mut self, code: &str, down: bool) {
        self.sim.engine.borrow_mut().set_key(code, down);
    }

    /// Release every key (window blur, play entry / exit).
    pub fn clear_keys(&mut self) {
        self.sim.engine.borrow_mut().clear_keys();
    }

    /// Set the pointer from a surface pixel through the last valid camera:
    /// the world point under it and its screen position in the design
    /// viewport are installed together. A non-finite point, a letterbox bar
    /// or a point outside the cover frame clears both.
    pub fn set_pointer(&mut self, x: f32, y: f32, surface_width: f32, surface_height: f32) {
        let point = Vec2::new(x, y);
        let surface = Vec2::new(surface_width, surface_height);
        let world = self.camera.screen_to_world(point, surface);
        let screen = self
            .camera
            .current()
            .and_then(|(camera, fit)| camera.screen_to_viewport(point, surface, fit));
        match (world, screen) {
            (Some(world), Some(screen)) if world.is_finite() && screen.is_finite() => {
                self.sim
                    .engine
                    .borrow_mut()
                    .set_pointer(world.x, world.y, screen.x, screen.y);
            }
            _ => self.clear_pointer(),
        }
    }

    /// The pointer left the drawn world (canvas edge, letterbox bar, cover
    /// crop); the world and screen positions are cleared together.
    pub fn clear_pointer(&mut self) {
        self.sim.engine.borrow_mut().clear_pointer();
    }

    /// Set the visibility-layer mask. Slots whose bit is clear are neither
    /// drawn nor pickable, and their selection ring is not drawn; the viewport
    /// repaints at once, even while the simulation is paused. A slot number
    /// outside the fixed slot range is always visible.
    pub fn set_layer_mask(&mut self, mask: u32) {
        self.sim.engine.borrow_mut().set_layer_mask(mask);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use colina_asset::TextureFilterSetting;
    use colina_audio::SilentSink;
    use colina_engine::{
        Camera2d, Fit, GpuCounts, OverlayQuad, ParticleCols, ScaleCols, SpriteCols, TextCols,
        UiCols,
    };

    use super::*;

    struct RecordingView {
        log: Rc<RefCell<Vec<&'static str>>>,
        draw_runs: u32,
        render_clock: Option<(Rc<Cell<f64>>, f64)>,
    }

    impl View for RecordingView {
        fn size(&self) -> (u32, u32) {
            self.log.borrow_mut().push("size");
            (1280, 720)
        }

        fn visible_sprites(&self) -> u32 {
            self.log.borrow_mut().push("visible_sprites");
            0
        }

        fn draw_runs(&self) -> u32 {
            self.draw_runs
        }

        fn gpu_counts(&self) -> GpuCounts {
            self.log.borrow_mut().push("gpu_counts");
            GpuCounts::default()
        }

        fn upload_texture(
            &mut self,
            _slot: u32,
            _width: u32,
            _height: u32,
            _rgba: &[u8],
            _filter: TextureFilterSetting,
        ) -> Result<(), String> {
            self.log.borrow_mut().push("upload_texture");
            Ok(())
        }

        fn release_texture(&mut self, _slot: u32) {
            self.log.borrow_mut().push("release_texture");
        }

        fn upload_text_atlas(
            &mut self,
            _page: u32,
            _width: u32,
            _height: u32,
            _rgba: &[u8],
        ) -> Result<(), String> {
            self.log.borrow_mut().push("upload_text_atlas");
            Ok(())
        }

        fn set_camera(&mut self, _camera: Camera2d, _fit: Fit) {
            self.log.borrow_mut().push("set_camera");
        }

        fn render(
            &mut self,
            _cols: SpriteCols<'_>,
            _overlay: Option<OverlayQuad>,
            _particles: Option<ParticleCols<'_>>,
            _text: Option<TextCols<'_>>,
            _ui: Option<UiCols<'_>>,
            _scale: Option<ScaleCols<'_>>,
        ) -> Result<(), String> {
            self.log.borrow_mut().push("render");
            if let Some((clock, delta)) = &self.render_clock {
                clock.set(clock.get() + delta);
            }
            Ok(())
        }
    }

    struct RecordingServices {
        now: Rc<Cell<f64>>,
        errors: RefCell<Vec<String>>,
    }

    impl RecordingServices {
        fn new(now: f64) -> Self {
            Self {
                now: Rc::new(Cell::new(now)),
                errors: RefCell::new(Vec::new()),
            }
        }

        fn shared(now: f64) -> (Self, Rc<Cell<f64>>) {
            let clock = Rc::new(Cell::new(now));
            (
                Self {
                    now: Rc::clone(&clock),
                    errors: RefCell::new(Vec::new()),
                },
                clock,
            )
        }
    }

    impl Services for RecordingServices {
        fn now_ms(&self) -> f64 {
            self.now.get()
        }

        fn sim_clock(&self) -> Box<dyn FnMut() -> f64> {
            let now = Rc::clone(&self.now);
            Box::new(move || now.get())
        }

        fn error(&self, line: &str) {
            self.errors.borrow_mut().push(line.to_owned());
        }
    }

    #[test]
    fn a_frame_runs_display_steps_in_order() {
        let log: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
        let mut view = RecordingView {
            log: Rc::clone(&log),
            draw_runs: 0,
            render_clock: None,
        };
        let services = RecordingServices::new(1_000.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| {
                        log.borrow_mut().push("overlay");
                        None
                    },
                },
            )
            .expect("the boot frame renders");

        let calls = log.borrow();
        let overlay_count = calls.iter().filter(|name| **name == "overlay").count();
        assert_eq!(
            overlay_count, 1,
            "the overlay hook runs exactly once per frame"
        );
        let overlay = calls
            .iter()
            .position(|name| *name == "overlay")
            .expect("the overlay hook ran");
        let size = calls
            .iter()
            .position(|name| *name == "size")
            .expect("the view measured the surface");
        let render = calls
            .iter()
            .position(|name| *name == "render")
            .expect("the frame rendered");
        assert!(
            overlay < size,
            "the overlay hook runs before the surface is measured"
        );
        assert!(
            size < render,
            "the surface is measured before the frame renders"
        );
        assert!(
            !calls
                .iter()
                .any(|name| matches!(*name, "set_camera" | "upload_texture" | "release_texture")),
            "a boot frame with no script camera or texture touches neither"
        );
    }

    #[test]
    fn the_script_camera_follows_the_frame_switch() {
        let log: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
        let mut view = RecordingView {
            log: Rc::clone(&log),
            draw_runs: 0,
            render_clock: None,
        };
        let services = RecordingServices::new(1_000.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime.set_camera(640.0, 360.0, 1.0, 0.0, 1280.0, 720.0, 0, &mut view);
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the boot session starts: {}", failure.error));
        runtime
            .eval("engine.camera.set(100, 50, 2)")
            .expect("the session script sets a camera");
        log.borrow_mut().clear();

        runtime
            .frame(
                0.05,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| {
                        log.borrow_mut().push("overlay");
                        None
                    },
                },
            )
            .expect("the scene-view frame renders");
        assert!(
            !log.borrow().contains(&"set_camera"),
            "the scene view does not apply the script camera"
        );
        assert!(
            runtime.session_camera_target().is_some(),
            "the frame still records the script camera target"
        );

        log.borrow_mut().clear();
        runtime
            .frame(
                0.05,
                &mut view,
                FrameHooks {
                    follow_script_camera: true,
                    overlay: &mut |_, _| {
                        log.borrow_mut().push("overlay");
                        None
                    },
                },
            )
            .expect("the game-view frame renders");
        let calls = log.borrow();
        let cameras: Vec<usize> = calls
            .iter()
            .enumerate()
            .filter(|(_, name)| **name == "set_camera")
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            cameras.len(),
            1,
            "the game view applies the script camera once"
        );
        let overlay = calls
            .iter()
            .position(|name| *name == "overlay")
            .expect("the overlay hook ran");
        let size = calls
            .iter()
            .position(|name| *name == "size")
            .expect("the view measured the surface");
        let render = calls
            .iter()
            .position(|name| *name == "render")
            .expect("the frame rendered");
        assert!(
            cameras[0] < overlay,
            "the script camera applies before the overlay hook"
        );
        assert!(
            overlay < size,
            "the overlay hook runs before the surface is measured"
        );
        assert!(
            size < render,
            "the surface is measured before the frame renders"
        );
    }

    #[test]
    fn stats_report_render_ms_draw_runs_and_authoring_zero_meters() {
        let (services, clock) = RecordingServices::shared(500.0);
        let mut view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 4,
            render_clock: Some((Rc::clone(&clock), 2.5)),
        };
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the boot frame renders");
        let stats = runtime.stats(&view);
        assert_eq!(stats.render_ms, 2.5, "render_ms wraps the render call");
        assert_eq!(stats.draw_runs, 4.0, "draw_runs comes from the view");
        assert!(!stats.playing);
        assert_eq!(stats.sprite_rows, 0.0);
        assert_eq!(stats.sprite_sorts, 0.0);
        assert_eq!(stats.sprite_structural, 0.0);
        assert_eq!(stats.tile_chunks, 0.0);
        assert_eq!(stats.tile_dirty, 0.0);
        assert_eq!(stats.swarm_rebuilds, 0.0);
        assert_eq!(stats.swarm_rows, 0.0);
        assert_eq!(stats.swarm_phase_rows, 0.0);
    }

    #[test]
    fn stats_render_ms_is_zero_when_the_clock_does_not_advance() {
        let mut view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 2,
            render_clock: None,
        };
        let services = RecordingServices::new(750.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the boot frame renders");
        let stats = runtime.stats(&view);
        assert_eq!(stats.render_ms, 0.0);
        assert_eq!(stats.draw_runs, 2.0);
    }

    const SLOT_LISTING_SCRIPT: &str = "\
const S = engine.state.declare({ listed: -1 });
function init() {
    S.listed = engine.save.list().length;
}";

    fn init_slot_listing(runtime: &mut Runtime, view: &RecordingView) -> f64 {
        runtime
            .set_script(SLOT_LISTING_SCRIPT)
            .expect("the session script validates");
        runtime
            .start_session(false, view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        runtime.call_script("init");
        let report: serde_json::Value =
            serde_json::from_str(&runtime.script_report()).expect("the report is JSON");
        let listed = report["state"]["fields"]
            .as_array()
            .expect("the state fields are an array")
            .iter()
            .find(|field| field["name"] == "listed")
            .and_then(|field| field["value"].as_f64())
            .expect("init wrote the declared state field");
        runtime.drain_logs();
        listed
    }

    #[test]
    fn start_session_installs_the_host_save_slots_for_init() {
        let view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        };
        let services = RecordingServices::new(1_000.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime.set_save_slots(vec![
            SaveSlotInfo {
                slot: 2,
                label: "two".to_owned(),
            },
            SaveSlotInfo {
                slot: 1,
                label: "one".to_owned(),
            },
        ]);
        assert_eq!(
            init_slot_listing(&mut runtime, &view),
            2.0,
            "init() reads both rows the host cached before the session started"
        );
    }

    #[test]
    fn start_session_without_host_save_slots_lists_none_for_init() {
        let view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        };
        let services = RecordingServices::new(1_000.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        assert_eq!(
            init_slot_listing(&mut runtime, &view),
            0.0,
            "a host that never pushed slots starts the session with an empty table"
        );
    }

    const TABLE_ROW_SCRIPT: &str = r#"
const demo = engine.data.table("data/demo.asset");
engine.log("rows " + (demo === null ? -1 : demo.rows.length)); // libm-exempt: a script call, not a math call
function update(dt) {}
"#;

    const TABLE_TWO_ROWS: &str = r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"cost","type":"number"}],"rows":[{"id":"arrow","cost":50},{"id":"cannon","cost":120}]}"#;
    const TABLE_THREE_ROWS: &str = r#"{"format":"colina","kind":"table","version":1,"columns":[{"name":"cost","type":"number"}],"rows":[{"id":"arrow","cost":50},{"id":"cannon","cost":120},{"id":"ice","cost":200}]}"#;

    fn table_payload(rows: &[(&str, &str)]) -> String {
        serde_json::json!(rows
            .iter()
            .map(|(path, text)| serde_json::json!({ "path": path, "text": text }))
            .collect::<Vec<_>>())
        .to_string()
    }

    #[test]
    fn start_session_installs_the_host_table_snapshot_for_the_top_level() {
        let view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        };
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(
            &runtime.load_tables(&table_payload(&[("data/demo.asset", TABLE_TWO_ROWS)])),
        )
        .expect("the load report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        assert_eq!(report["tables"][0]["ok"], serde_json::json!(true));
        assert_eq!(report["tables"][0]["rows"], serde_json::json!(2));
        runtime
            .set_script(TABLE_ROW_SCRIPT)
            .expect("the sandbox reads the table snapshot");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        let logs = runtime.drain_logs();
        assert_eq!(
            logs,
            vec!["rows 2".to_owned()],
            "the top-level read hits the snapshot: {logs:?}"
        );
        assert_eq!(runtime.sim().script_error_count(), 0);
    }

    #[test]
    fn load_tables_keeps_the_old_library_on_bad_payload_and_leaves_a_live_session_alone() {
        let mut view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        };
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(
            &runtime.load_tables(&table_payload(&[("data/demo.asset", TABLE_TWO_ROWS)])),
        )
        .expect("the load report is JSON");
        assert_eq!(report["tables"][0]["rows"], serde_json::json!(2));
        runtime
            .set_script(TABLE_ROW_SCRIPT)
            .expect("the script validates");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert_eq!(runtime.drain_logs(), vec!["rows 2".to_owned()]);

        for bad in [
            "not json".to_owned(),
            "{}".to_owned(),
            r#"{"path":"data/demo.asset","text":"x"}"#.to_owned(),
            r#"[{"path":"data/demo.asset"}]"#.to_owned(),
            r#"[{"path":7,"text":"x"}]"#.to_owned(),
            r#"[{"path":"data/demo.asset","text":7}]"#.to_owned(),
            r#"[42]"#.to_owned(),
        ] {
            assert_eq!(
                runtime.load_tables(&bad),
                r#"{"tables":[],"errors":["load_tables: invalid entries payload"]}"#,
                "{bad}"
            );
        }
        runtime
            .eval(r#"engine.log("live " + engine.data.table("data/demo.asset").rows.length); /* libm-exempt: a script call, not a math call */"#)
            .expect("the session evaluates");
        assert_eq!(
            runtime.drain_logs(),
            vec!["live 2".to_owned()],
            "a bad payload leaves the live session alone"
        );

        // The bad payloads left the host library as it was: a fresh session
        // still starts on the two-row table.
        runtime
            .end_session(&mut view)
            .unwrap_or_else(|failure| panic!("the session ends: {}", failure.error));
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert_eq!(runtime.drain_logs(), vec!["rows 2".to_owned()]);

        // A valid load replaces the host library, not the live session's
        // snapshot; the next session reads the new library.
        let report: serde_json::Value = serde_json::from_str(
            &runtime.load_tables(&table_payload(&[("data/demo.asset", TABLE_THREE_ROWS)])),
        )
        .expect("the load report is JSON");
        assert_eq!(report["tables"][0]["rows"], serde_json::json!(3));
        runtime
            .eval(r#"engine.log("live " + engine.data.table("data/demo.asset").rows.length); /* libm-exempt: a script call, not a math call */"#)
            .expect("the session evaluates");
        assert_eq!(
            runtime.drain_logs(),
            vec!["live 2".to_owned()],
            "load_tables never touches the live session"
        );
        runtime
            .end_session(&mut view)
            .unwrap_or_else(|failure| panic!("the session ends: {}", failure.error));
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert_eq!(
            runtime.drain_logs(),
            vec!["rows 3".to_owned()],
            "the next session reads the new library"
        );
    }

    const TILESET_GUID_TEXT: &str = "0193c0de-0000-7000-8000-000000000001";
    const TILESET_SOLID_TEXT: &str = r#"{"format":"colina","version":1,"kind":"tileset","tile_size":[16,16],"sources":[{"texture":"0193c0de-0000-7000-8000-000000000002","solid":[[4,0]]}],"terrains":[]}"#;

    fn tileset_payload(rows: &[(&str, &str, &str)]) -> String {
        serde_json::json!(rows
            .iter()
            .map(
                |(path, guid, text)| serde_json::json!({ "path": path, "guid": guid, "text": text })
            )
            .collect::<Vec<_>>())
        .to_string()
    }

    fn tilemap_scene_text() -> String {
        serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 3,
            "nodes": [
                {
                    "id": 1,
                    "parent": null,
                    "order": 0,
                    "name": "Map",
                    "components": {
                        "Transform": { "translation": [0, 0] },
                        "Tilemap": { "width": 4, "height": 2, "tile_size": 16 }
                    }
                },
                {
                    "id": 2,
                    "parent": 1,
                    "order": 0,
                    "name": "Ground",
                    "cells": "3x5;0;4x2",
                    "components": {
                        "Transform": { "translation": [0, 0] },
                        "TileLayer": { "tileset": TILESET_GUID_TEXT, "collision": true }
                    }
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn load_tilesets_reports_rows_and_keeps_the_old_store_on_bad_payload() {
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::is_empty),
            Some(true),
            "author init installs an empty tile set store"
        );
        let report: serde_json::Value =
            serde_json::from_str(&runtime.load_tilesets(&tileset_payload(&[(
                "tilesets/demo.tileset",
                TILESET_GUID_TEXT,
                TILESET_SOLID_TEXT,
            )])))
            .expect("the report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        assert_eq!(report["tilesets"][0]["ok"], serde_json::json!(true));
        assert_eq!(
            report["tilesets"][0]["guid"],
            serde_json::json!(TILESET_GUID_TEXT)
        );
        assert_eq!(runtime.tilesets.len(), 1);
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .and_then(|store| store.lookup_text(TILESET_GUID_TEXT))
                .map(|entry| entry.tile_size),
            Some([16, 16]),
            "the open authoring world sees the loaded tile set at once"
        );

        for bad in [
            "not json".to_owned(),
            "{}".to_owned(),
            r#"{"path":"tilesets/demo.tileset","guid":"x"}"#.to_owned(),
            r#"[{"path":"tilesets/demo.tileset","guid":"x"}]"#.to_owned(),
            r#"[{"path":7,"guid":"x","text":"x"}]"#.to_owned(),
            r#"[{"path":"tilesets/demo.tileset","guid":"x","text":7}]"#.to_owned(),
        ] {
            assert_eq!(
                runtime.load_tilesets(&bad),
                r#"{"tilesets":[],"errors":["load_tilesets: invalid entries payload"]}"#,
                "{bad}"
            );
        }
        assert_eq!(
            runtime.tilesets.len(),
            1,
            "a bad outer payload leaves the store as it was"
        );
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::len),
            Some(1),
            "a bad outer payload leaves the world's tile set store as it was"
        );

        let report: serde_json::Value =
            serde_json::from_str(&runtime.load_tilesets(&tileset_payload(&[
                ("tilesets/bad.tileset", TILESET_GUID_TEXT, "not a tileset"),
                (
                    "tilesets/demo.tileset",
                    TILESET_GUID_TEXT,
                    TILESET_SOLID_TEXT,
                ),
            ])))
            .expect("the report is JSON");
        assert_eq!(
            report["errors"].as_array().map(Vec::len),
            Some(1),
            "{report}"
        );
        assert_eq!(report["tilesets"][0]["ok"], serde_json::json!(false));
        assert_eq!(report["tilesets"][1]["ok"], serde_json::json!(true));
        assert_eq!(
            runtime.tilesets.len(),
            1,
            "a refused row is skipped and the valid row still enters"
        );
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::len),
            Some(1),
            "the rebuilt store lands in the open authoring world"
        );
    }

    #[test]
    fn load_tilesets_maps_parsed_terrains_into_the_engine_entry() {
        let mut tiles = vec![serde_json::Value::Null];
        for code in 1..16 {
            tiles.push(serde_json::json!({
                "source": 0,
                "col": code % 4,
                "row": code / 4,
            }));
        }
        let text = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "tileset",
            "tile_size": [16, 16],
            "sources": [{
                "texture": "0193c0de-0000-7000-8000-000000000002",
                "solid": []
            }],
            "terrains": [{
                "id": 2,
                "name": "Water",
                "level": 0,
                "blocking": true,
                "tiles": tiles
            }]
        })
        .to_string();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(&runtime.load_tilesets(
            &tileset_payload(&[("tilesets/terrain.tileset", TILESET_GUID_TEXT, &text)]),
        ))
        .expect("the report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        let engine = runtime.sim().engine.borrow();
        let entry = engine
            .world()
            .get_resource::<TileSetStore>()
            .and_then(|store| store.lookup_text(TILESET_GUID_TEXT))
            .expect("the authoring world has the loaded tile set");
        assert_eq!(entry.terrains.len(), 1);
        let terrain = &entry.terrains[0];
        assert_eq!(terrain.id, 2);
        assert_eq!(terrain.name, "Water");
        assert_eq!(terrain.level, 0);
        assert!(terrain.blocking);
        assert_eq!(
            terrain.tiles[1].map(|tile| tile.tile_key()),
            Some(2),
            "tile slot 1 resolves through the packed tile key"
        );
    }

    #[test]
    fn load_tilesets_leaves_a_running_session_store_alone() {
        const OTHER_GUID: &str = "0193c0de-0000-7000-8000-000000000003";
        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        runtime.load_tilesets(&tileset_payload(&[(
            "tilesets/demo.tileset",
            TILESET_GUID_TEXT,
            TILESET_SOLID_TEXT,
        )]));
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert!(runtime.in_session());
        let report: serde_json::Value =
            serde_json::from_str(&runtime.load_tilesets(&tileset_payload(&[
                (
                    "tilesets/demo.tileset",
                    TILESET_GUID_TEXT,
                    TILESET_SOLID_TEXT,
                ),
                ("tilesets/other.tileset", OTHER_GUID, TILESET_SOLID_TEXT),
            ])))
            .expect("the report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        assert_eq!(
            runtime.tilesets.len(),
            2,
            "the host store takes the new tile sets during a session"
        );
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(|store| (store.len(), store.lookup_text(OTHER_GUID).is_some())),
            Some((1, false)),
            "the running session keeps the snapshot it entered with"
        );
        runtime
            .end_session(&mut view)
            .unwrap_or_else(|failure| panic!("the session ends: {}", failure.error));
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::len),
            Some(2),
            "the next session takes the new host snapshot"
        );
    }

    #[test]
    fn load_tilesets_refuses_over_cap_rows_in_isolation_and_quickly() {
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let bomb = " ".repeat(300 * 1024);
        let report: serde_json::Value =
            serde_json::from_str(&runtime.load_tilesets(&tileset_payload(&[
                ("tilesets/ok.tileset", TILESET_GUID_TEXT, TILESET_SOLID_TEXT),
                (
                    "tilesets/huge.tileset",
                    "0193c0de-0000-7000-8000-000000000002",
                    &bomb,
                ),
            ])))
            .expect("the report is JSON");
        assert_eq!(report["tilesets"][0]["ok"], serde_json::json!(false));
        assert_eq!(report["tilesets"][1]["ok"], serde_json::json!(true));
        assert_eq!(report["errors"].as_array().map(Vec::len), Some(1));
        assert_eq!(
            runtime.tilesets.len(),
            1,
            "the refused row is skipped and the valid row enters"
        );

        let started = std::time::Instant::now();
        let huge = format!(
            "{}{}",
            r#"{"format":"colina","version":1,"#,
            " ".repeat(512 * 1024)
        );
        let report: serde_json::Value = serde_json::from_str(&runtime.load_tilesets(
            &tileset_payload(&[("tilesets/huge.tileset", TILESET_GUID_TEXT, &huge)]),
        ))
        .expect("the report is JSON");
        let elapsed = started.elapsed();
        assert_eq!(report["tilesets"][0]["ok"], serde_json::json!(false));
        assert_eq!(
            runtime.tilesets.len(),
            0,
            "the refused row leaves the rebuilt store empty"
        );
        assert!(
            elapsed.as_secs() < 10,
            "an over-cap row is refused on the cap, took {elapsed:?}"
        );
    }

    #[test]
    fn authoring_stats_report_the_live_tile_plane_meters() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut view = RecordingView {
            log: Rc::clone(&log),
            draw_runs: 0,
            render_clock: None,
        };
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        runtime
            .load_scene(&tilemap_scene_text())
            .expect("the tilemap scene loads");
        let texture_guid = colina_engine::AssetGuid::parse("0193c0de-0000-7000-8000-000000000002")
            .expect("texture guid");
        {
            let mut engine = runtime.sim().engine.borrow_mut();
            let world = engine.world_mut();
            let entry = colina_engine::TileSetEntry {
                tile_size: [16, 16],
                solid: BTreeSet::new(),
                sources: vec![colina_engine::TileSetSourceEntry {
                    texture: texture_guid,
                    columns: 5,
                    rows: 1,
                }],
                terrains: Vec::new(),
            };
            let mut entries = BTreeMap::new();
            entries.insert(
                colina_engine::AssetGuid::parse(TILESET_GUID_TEXT).expect("tileset guid"),
                Arc::new(entry),
            );
            world.insert_resource(TileSetStore::new(entries));
            let mut slots = TextureSlots::new();
            let uvs: Vec<[f32; 4]> = (0..5)
                .map(|index| [index as f32 / 5.0, 0.0, (index + 1) as f32 / 5.0, 1.0])
                .collect();
            slots.set_binding(texture_guid, TextureBinding::with_regions(1, uvs));
            world.insert_resource(slots);
        }
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the authoring frame renders");
        let stats = runtime.stats(&view);
        assert!(!stats.playing);
        assert_eq!(stats.tile_chunks, 1.0, "authoring reports the baked chunks");
        assert_eq!(
            stats.tile_dirty, 1.0,
            "authoring reports the chunks the refresh rebuilt"
        );
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the second authoring frame renders");
        let stats = runtime.stats(&view);
        assert_eq!(stats.tile_chunks, 1.0);
        assert_eq!(stats.tile_dirty, 0.0, "a settled plane rebuilds nothing");
    }

    #[test]
    fn a_tilemap_scene_reads_the_host_tile_set_store_in_validation_and_play() {
        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        runtime.load_tilesets(&tileset_payload(&[(
            "tilesets/demo.tileset",
            TILESET_GUID_TEXT,
            TILESET_SOLID_TEXT,
        )]));
        let report = runtime
            .load_scene(&tilemap_scene_text())
            .expect("the scene loads");
        assert!(report.contains(r#""ok":true"#), "{report}");
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::len),
            Some(1),
            "load_scene installs the host tile set snapshot"
        );
        let script = r#"
const map = engine.find("Map");
const size = engine.tile.size(map);
const S = engine.state.declare({ w: 0, h: 0, blocked: 0 });
S.w = size === null ? -1 : size[0];
S.h = size === null ? -1 : size[1];
S.blocked = engine.tile.blocked(map, 0, 0) ? 1 : 0;
globalThis.S = S;
function update(dt) {}
"#;
        runtime
            .set_script(script)
            .expect("the sandbox reads the tile set snapshot");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        assert_eq!(runtime.sim().script_error_count(), 0);
        runtime
            .eval(
                r#"engine.log("tile " + globalThis.S.w + "x" + globalThis.S.h + " " + globalThis.S.blocked); /* libm-exempt: a script call, not a math call */"#,
            )
            .expect("the session evaluates");
        assert_eq!(
            runtime.drain_logs(),
            vec!["tile 4x2 1".to_owned()],
            "the session top level sees the installed tile set store"
        );

        runtime
            .end_session(&mut view)
            .unwrap_or_else(|failure| panic!("the session ends: {}", failure.error));
        runtime.reset_scene().expect("reset loads the boot scene");
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<TileSetStore>()
                .map(TileSetStore::len),
            Some(1),
            "reset_scene installs the host tile set snapshot too"
        );
    }

    #[test]
    fn a_frame_writes_the_ui_viewport_from_the_surface_and_scale() {
        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let script = r#"
const S = engine.state.declare({ w: 0, h: 0 });
globalThis.S = S;
function update(dt) {
    const v = engine.ui.viewport();
    S.w = v.w;
    S.h = v.h;
}
"#;
        runtime.set_script(script).expect("the script validates");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        let mut overlay = |_: &EngineWorld, _: f32| None;
        let read = |runtime: &mut Runtime| {
            runtime
                .eval(r#"engine.log(globalThis.S.w + "x" + globalThis.S.h); /* libm-exempt: a script call, not a math call */"#)
                .expect("the session evaluates");
            runtime.drain_logs().pop().expect("one viewport log line")
        };
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut overlay,
                },
            )
            .expect("the first frame draws");
        assert_eq!(
            read(&mut runtime),
            "0x0",
            "the first step sees the default viewport before any frame measured the surface"
        );
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut overlay,
                },
            )
            .expect("the second frame draws");
        assert_eq!(read(&mut runtime), "1280x720");
        runtime.set_ui_scale(2.0);
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut overlay,
                },
            )
            .expect("the third frame draws");
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut overlay,
                },
            )
            .expect("the fourth frame draws");
        assert_eq!(
            read(&mut runtime),
            "640x360",
            "the host divides the surface by the UI scale"
        );
    }

    const PREFAB_RUNTIME_GUID: &str = "0189a000-0000-7000-8000-000000000031";
    const MISSING_PREFAB_GUID: &str = "0189a000-0000-7000-8000-000000000032";

    fn prefab_text(name: &str, root_x: f32) -> String {
        serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "prefab",
            "next_local_id": 2,
            "nodes": [{
                "id": 1,
                "parent": null,
                "order": 0,
                "name": name,
                "components": { "Transform": { "translation": [root_x, 0.0] } }
            }]
        })
        .to_string()
    }

    fn prefab_payload(rows: &[(&str, &str, String)]) -> String {
        serde_json::json!(rows
            .iter()
            .map(|(path, guid, text)| serde_json::json!({
                "path": path,
                "guid": guid,
                "text": text
            }))
            .collect::<Vec<_>>())
        .to_string()
    }

    fn instance_scene_json(guid: &str) -> String {
        serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [{
                "id": 1,
                "parent": null,
                "order": 0,
                "name": "Instance",
                "components": {},
                "prefab": { "guid": guid, "overrides": [] }
            }]
        })
        .to_string()
    }

    fn prefab_text_with_child(root_x: f32, child_x: f32) -> String {
        serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "prefab",
            "next_local_id": 3,
            "nodes": [
                {
                    "id": 1,
                    "parent": null,
                    "order": 0,
                    "name": "Turret",
                    "components": { "Transform": { "translation": [root_x, 0.0] } }
                },
                {
                    "id": 2,
                    "parent": 1,
                    "order": 0,
                    "name": "Barrel",
                    "components": { "Transform": { "translation": [child_x, 0.0] } }
                }
            ]
        })
        .to_string()
    }

    fn prefab_runtime() -> Runtime {
        Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        )
    }

    fn author_store(runtime: &Runtime) -> (usize, usize) {
        runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .map(|store| (store.library.len(), store.paths.len()))
            .expect("the authoring world has a store")
    }

    fn author_library_files(runtime: &Runtime) -> BTreeMap<String, String> {
        runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .map(|store| {
                store
                    .paths
                    .iter()
                    .map(|(path, guid)| {
                        (
                            path.clone(),
                            store
                                .library
                                .get(*guid)
                                .map(|file| file.to_json_string_pretty().unwrap_or_default())
                                .unwrap_or_default(),
                        )
                    })
                    .collect()
            })
            .expect("the authoring world has a store")
    }

    fn author_hashes(runtime: &Runtime) -> std::collections::HashMap<String, String> {
        let engine = runtime.sim().engine.borrow();
        colina_engine::entity_hashes(engine.world())
            .expect("world hashes")
            .into_iter()
            .map(|row: EntityHash| (row.handle, row.hash))
            .collect()
    }

    fn runtime_test_view() -> RecordingView {
        RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        }
    }

    #[test]
    fn load_prefabs_validates_rows_and_keeps_the_old_library_on_bad_payloads() {
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let guid = AssetGuid::parse(PREFAB_RUNTIME_GUID).expect("guid parses");
        let report: serde_json::Value = serde_json::from_str(&runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        ))
        .expect("report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        assert_eq!(report["prefabs"][0]["ok"], serde_json::json!(true));
        assert_eq!(
            report["prefabs"][0]["guid"],
            serde_json::json!(PREFAB_RUNTIME_GUID)
        );
        assert!(runtime.prefab_library_snapshot().get(guid).is_some());
        assert_eq!(
            runtime.prefab_paths.get("prefabs/turret.prefab"),
            Some(&guid)
        );
        let live_store_after_load = runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .map(|store| (store.library.len(), store.paths.len()));
        assert_eq!(
            live_store_after_load,
            Some((1, 1)),
            "the merged authoring store receives the new library and paths"
        );

        for bad in [
            "not json".to_owned(),
            "{}".to_owned(),
            r#"[{"path":"prefabs/turret.prefab","guid":"x"}]"#.to_owned(),
            r#"[{"path":"prefabs/turret.prefab","text":"x"}]"#.to_owned(),
            r#"[{"guid":"x","text":"x"}]"#.to_owned(),
            r#"[{"path":7,"guid":"x","text":"x"}]"#.to_owned(),
            r#"[{"path":"p","guid":7,"text":"x"}]"#.to_owned(),
            r#"[{"path":"p","guid":"x","text":7}]"#.to_owned(),
            r#"[42]"#.to_owned(),
        ] {
            assert_eq!(
                runtime.load_prefabs(&bad, true),
                r#"{"prefabs":[],"errors":["load_prefabs: invalid entries payload"]}"#,
                "{bad}"
            );
            assert!(
                runtime.prefab_library_snapshot().get(guid).is_some(),
                "the old library stays after {bad}"
            );
        }
        assert_eq!(
            runtime
                .sim()
                .engine
                .borrow()
                .world()
                .get_resource::<PrefabStore>()
                .map(|store| (store.library.len(), store.paths.len())),
            live_store_after_load,
            "a refused payload leaves the live world's store unchanged"
        );

        let report: serde_json::Value = serde_json::from_str(&runtime.load_prefabs(
            &prefab_payload(&[
                (
                    "prefabs/zz.prefab",
                    PREFAB_RUNTIME_GUID,
                    prefab_text("Turret", 4.0),
                ),
                ("prefabs/bad.prefab", "not-a-guid", "{ not json".to_owned()),
            ]),
            true,
        ))
        .expect("report is JSON");
        let rows = report["prefabs"].as_array().expect("prefab rows");
        assert_eq!(rows.len(), 2, "{report}");
        assert_eq!(rows[0]["path"], serde_json::json!("prefabs/bad.prefab"));
        assert_eq!(rows[0]["ok"], serde_json::json!(false));
        assert_eq!(
            rows[0]["guid"],
            serde_json::json!(AssetGuid::nil().to_string())
        );
        assert!(
            rows[0]["error"]
                .as_str()
                .expect("error")
                .starts_with("invalid GUID not-a-guid:"),
            "{report}"
        );
        assert_eq!(rows[1]["path"], serde_json::json!("prefabs/zz.prefab"));
        assert_eq!(rows[1]["ok"], serde_json::json!(true));
        assert_eq!(report["errors"].as_array().map(Vec::len), Some(1));
        assert!(!runtime.prefab_paths.contains_key("prefabs/bad.prefab"));
        assert_eq!(runtime.prefab_paths.get("prefabs/zz.prefab"), Some(&guid));
        let translation_x = runtime
            .prefab_library_snapshot()
            .get(guid)
            .and_then(|file| file.nodes.first())
            .and_then(|node| node.components.get("Transform"))
            .and_then(|transform| transform.get("translation"))
            .and_then(|translation| translation.get(0))
            .and_then(serde_json::Value::as_f64);
        assert_eq!(translation_x, Some(4.0), "the new default replaced the old");
        let live_translation_x = runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .and_then(|store| store.library.get(guid))
            .and_then(|file| file.nodes.first())
            .and_then(|node| node.components.get("Transform"))
            .and_then(|transform| transform.get("translation"))
            .and_then(|translation| translation.get(0))
            .and_then(serde_json::Value::as_f64);
        assert_eq!(
            live_translation_x,
            Some(4.0),
            "the authoring world's store follows the new library"
        );
    }

    #[test]
    fn load_prefabs_merges_the_open_author_world_and_keeps_running_sessions_stable() {
        use colina_engine::pick::resolve_handle_in;
        use colina_engine::{EntityHandle, LocalTransform};

        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        );
        let report: serde_json::Value = serde_json::from_str(
            &runtime
                .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
                .expect("scene loads"),
        )
        .expect("report is JSON");
        assert_eq!(report["ok"], serde_json::json!(true), "{report}");
        assert_eq!(report["warnings"], serde_json::json!([]));
        // A definition change merges into the open authoring world in place.
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 5.0),
            )]),
            true,
        );
        {
            let engine = runtime.sim().engine.borrow();
            let root = resolve_handle_in(engine.world(), AssetGuid::nil(), EntityHandle::Local(1))
                .expect("author root");
            assert_eq!(
                engine
                    .world()
                    .get::<LocalTransform>(root)
                    .expect("author local")
                    .translation
                    .x,
                5.0,
                "the authoring world follows the new default in place"
            );
            assert_eq!(
                engine
                    .world()
                    .get_resource::<PrefabStore>()
                    .expect("authoring store")
                    .library
                    .get(guid_from_text(PREFAB_RUNTIME_GUID))
                    .and_then(|file| file.nodes.first())
                    .and_then(|node| node.components.get("Transform"))
                    .and_then(|transform| transform.get("translation"))
                    .and_then(|translation| translation.get(0))
                    .and_then(serde_json::Value::as_f64),
                Some(5.0),
                "the authoring store holds the new library"
            );
        }

        let (enter, _readings) = runtime
            .start_session(false, &view, None)
            .map_err(|failure| failure.error)
            .expect("session starts");
        assert!(enter.warnings.is_empty(), "{:?}", enter.warnings);
        let session_root_x = {
            let engine = runtime.sim().engine.borrow();
            let root = resolve_handle_in(engine.world(), AssetGuid::nil(), EntityHandle::Local(1))
                .expect("session root");
            engine
                .world()
                .get::<LocalTransform>(root)
                .expect("session local")
                .translation
                .x
        };
        assert_eq!(
            session_root_x, 5.0,
            "the session starts from the merged world"
        );
        let session_hash = runtime.state_hash().expect("the session hashes");

        // A mid-session load_prefabs never reaches the running session's
        // world; the parked authoring world takes the change for after Stop.
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 9.0),
            )]),
            true,
        );
        assert_eq!(
            runtime.state_hash().expect("the session hashes"),
            session_hash,
            "a running session's hash does not move on load_prefabs"
        );
        {
            let mut engine = runtime.sim().engine.borrow_mut();
            let spawn = engine.api_prefab_spawn("prefabs/turret.prefab", 0.0, 0.0);
            let _ = engine.drain_script_log();
            let root = resolve_handle_in(engine.world(), AssetGuid::nil(), EntityHandle::Local(1))
                .expect("session root");
            let root_x = engine
                .world()
                .get::<LocalTransform>(root)
                .expect("session local")
                .translation
                .x;
            assert_ne!(spawn.0, 0, "the session keeps its path table");
            assert_eq!(
                root_x, 5.0,
                "load_prefabs never edits the live session store"
            );
        }

        runtime
            .end_session(&mut view)
            .map_err(|failure| failure.error)
            .expect("session ends");
        {
            let engine = runtime.sim().engine.borrow();
            let root = resolve_handle_in(engine.world(), AssetGuid::nil(), EntityHandle::Local(1))
                .expect("author root");
            assert_eq!(
                engine
                    .world()
                    .get::<LocalTransform>(root)
                    .expect("author local")
                    .translation
                    .x,
                9.0,
                "the parked authoring world followed the merge for after Stop"
            );
        }

        let (enter, _readings) = runtime
            .start_session(false, &view, None)
            .map_err(|failure| failure.error)
            .expect("the next session starts");
        assert!(enter.warnings.is_empty(), "{:?}", enter.warnings);
        let next_root_x = {
            let engine = runtime.sim().engine.borrow();
            let root = resolve_handle_in(engine.world(), AssetGuid::nil(), EntityHandle::Local(1))
                .expect("next session root");
            engine
                .world()
                .get::<LocalTransform>(root)
                .expect("next session local")
                .translation
                .x
        };
        assert_eq!(
            next_root_x, 9.0,
            "the next session reads the merged authoring world"
        );
    }

    #[test]
    fn load_prefabs_refuses_hostile_payloads_whole_and_leaves_the_authoring_world_untouched() {
        let mut runtime = prefab_runtime();
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        );
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");
        let store_before = author_store(&runtime);
        let library_before = author_library_files(&runtime);
        let hash_before = author_hashes(&runtime);

        let deep_nesting = format!("{}1{}", "[".repeat(200), "]".repeat(200));
        let truncated = prefab_payload(&[(
            "prefabs/turret.prefab",
            PREFAB_RUNTIME_GUID,
            prefab_text("Turret", 5.0),
        )]);
        let truncated = &truncated[..truncated.len() / 2];
        for payload in [
            "not json",
            "{}",
            "null",
            "[42]",
            r#"[{"path":1,"guid":2,"text":3}]"#,
            r#"[{"path":"a","guid":"0189a000-0000-7000-8000-0000000000aa"}]"#,
            truncated,
            deep_nesting.as_str(),
        ] {
            let report = runtime.load_prefabs(payload, true);
            assert!(
                report.contains("\"errors\":[") && !report.contains("\"errors\":[]"),
                "payload {payload:?} was accepted whole: {report}"
            );
            assert_eq!(
                author_store(&runtime),
                store_before,
                "store moved on {payload:?}"
            );
            assert_eq!(
                author_library_files(&runtime),
                library_before,
                "authoring library moved on {payload:?}"
            );
            assert_eq!(
                author_hashes(&runtime),
                hash_before,
                "world moved on {payload:?}"
            );
        }
    }

    #[test]
    fn load_prefabs_refuses_broken_prefab_text_and_merges_nothing() {
        let mut runtime = prefab_runtime();
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        );
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");
        let library_before = author_library_files(&runtime);
        let hash_before = author_hashes(&runtime);

        let cyclic = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "prefab",
            "next_local_id": 3,
            "nodes": [
                { "id": 1, "parent": 2, "order": 0, "name": "A", "components": {} },
                { "id": 2, "parent": 1, "order": 0, "name": "B", "components": {} }
            ]
        })
        .to_string();
        let orphan_parent = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "prefab",
            "next_local_id": 3,
            "nodes": [
                { "id": 1, "parent": 99, "order": 0, "name": "A", "components": {} }
            ]
        })
        .to_string();
        let wrong_kind = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [
                { "id": 1, "parent": null, "order": 0, "name": "NotAPrefab", "components": {} }
            ]
        })
        .to_string();
        let report_text = runtime.load_prefabs(
            &prefab_payload(&[
                (
                    "prefabs/turret.prefab",
                    PREFAB_RUNTIME_GUID,
                    prefab_text("Turret", 0.0),
                ),
                (
                    "prefabs/cyclic.prefab",
                    "0189a000-0000-7000-8000-000000000032",
                    cyclic,
                ),
                (
                    "prefabs/orphan.prefab",
                    "0189a000-0000-7000-8000-000000000033",
                    orphan_parent,
                ),
                (
                    "prefabs/scene.prefab",
                    "0189a000-0000-7000-8000-000000000034",
                    wrong_kind,
                ),
            ]),
            true,
        );
        let report: serde_json::Value = serde_json::from_str(&report_text).expect("report is JSON");
        let errors = report["errors"].as_array().expect("error list");
        assert!(
            errors.iter().any(|line| line.to_string().contains("cycle")),
            "the cyclic file was not refused with a cycle reason: {report}"
        );
        assert!(
            errors
                .iter()
                .any(|line| line.to_string().contains("parent")),
            "the orphan-parent file was not refused: {report}"
        );
        assert!(
            errors
                .iter()
                .any(|line| line.to_string().contains("prefab")),
            "a scene-kind file was not refused: {report}"
        );
        assert_eq!(
            author_library_files(&runtime),
            library_before,
            "a broken file replaced a library entry"
        );
        assert_eq!(author_hashes(&runtime), hash_before, "the world moved");
    }

    #[test]
    fn load_prefabs_refuses_duplicate_rows_per_row_and_first_entry_wins() {
        let mut runtime = prefab_runtime();
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");
        let report_text = runtime.load_prefabs(
            &prefab_payload(&[
                (
                    "prefabs/turret.prefab",
                    PREFAB_RUNTIME_GUID,
                    prefab_text("Second", 2.0),
                ),
                (
                    "prefabs/turret.prefab",
                    "0189a000-0000-7000-8000-000000000033",
                    prefab_text("First", 1.0),
                ),
                (
                    "prefabs/other.prefab",
                    PREFAB_RUNTIME_GUID,
                    prefab_text("Third", 3.0),
                ),
            ]),
            true,
        );
        let report: serde_json::Value = serde_json::from_str(&report_text).expect("report is JSON");
        let rows = report["prefabs"].as_array().expect("prefab rows");
        assert_eq!(rows.len(), 3, "{report}");
        assert_eq!(rows[0]["path"], serde_json::json!("prefabs/other.prefab"));
        assert_eq!(rows[1]["path"], serde_json::json!("prefabs/turret.prefab"));
        assert_eq!(rows[2]["path"], serde_json::json!("prefabs/turret.prefab"));
        assert_eq!(rows[0]["ok"], serde_json::json!(true), "{report}");
        // `prefabs/other.prefab` sorts first and owns the GUID, so the first
        // turret row is the duplicate that is refused.
        assert_eq!(rows[1]["ok"], serde_json::json!(false), "{report}");
        assert_eq!(rows[2]["ok"], serde_json::json!(true), "{report}");
        assert_eq!(author_store(&runtime), (2, 2), "{report}");
        let x = runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .and_then(|store| {
                store
                    .library
                    .get(guid_from_text("0189a000-0000-7000-8000-000000000033"))
            })
            .and_then(|file| file.nodes.first())
            .and_then(|node| node.components.get("Transform"))
            .and_then(|transform| transform.get("translation"))
            .and_then(|translation| translation.get(0))
            .and_then(serde_json::Value::as_f64);
        assert_eq!(x, Some(1.0), "the later duplicate row replaced the first");
    }

    #[test]
    fn load_prefabs_keeps_a_running_session_hash_when_a_mixed_payload_merges() {
        let mut runtime = prefab_runtime();
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text_with_child(0.0, 10.0),
            )]),
            true,
        );
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");
        let mut view = runtime_test_view();
        let (enter, _readings) = runtime
            .start_session(false, &view, None)
            .map_err(|failure| failure.error)
            .expect("session starts");
        assert!(enter.warnings.is_empty(), "{:?}", enter.warnings);
        let session_hash = runtime.state_hash().expect("the session hashes");

        let report_text = runtime.load_prefabs(
            &prefab_payload(&[
                (
                    "prefabs/turret.prefab",
                    PREFAB_RUNTIME_GUID,
                    prefab_text_with_child(9.0, 10.0),
                ),
                ("prefabs/bad.prefab", "not-a-guid", "{ not json".to_owned()),
            ]),
            true,
        );
        let report: serde_json::Value = serde_json::from_str(&report_text).expect("report is JSON");
        assert_eq!(
            report["errors"].as_array().expect("errors").len(),
            1,
            "{report}"
        );
        assert_eq!(
            runtime.state_hash().expect("the session hashes"),
            session_hash,
            "the running session moved on a merged payload"
        );

        runtime
            .end_session(&mut view)
            .map_err(|failure| failure.error)
            .expect("session ends");
        let engine = runtime.sim().engine.borrow();
        let root = colina_engine::pick::resolve_handle(
            engine.world(),
            colina_engine::EntityHandle::Local(1),
        )
        .expect("author root");
        let x = engine
            .world()
            .get::<colina_engine::LocalTransform>(root)
            .expect("author local")
            .translation
            .x;
        assert_eq!(x, 9.0, "the parked authoring world missed the merge");
    }

    #[test]
    fn load_prefabs_repeated_identical_loads_are_idempotent_on_the_authoring_world() {
        let mut runtime = prefab_runtime();
        let payload = prefab_payload(&[(
            "prefabs/turret.prefab",
            PREFAB_RUNTIME_GUID,
            prefab_text_with_child(3.0, 10.0),
        )]);
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");
        let first = runtime.load_prefabs(&payload, true);
        let hash_after_first = author_hashes(&runtime);
        let second = runtime.load_prefabs(&payload, true);
        assert_eq!(first, second, "the reports diverged for equal payloads");
        assert_eq!(
            author_hashes(&runtime),
            hash_after_first,
            "a repeated identical load moved the authoring world"
        );
    }

    #[test]
    fn load_prefabs_rebuilds_instances_when_a_guid_returns_to_the_payload() {
        let mut runtime = prefab_runtime();
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        );
        runtime
            .load_scene(&instance_scene_json(PREFAB_RUNTIME_GUID))
            .expect("scene loads");

        // The payload drops the turret (file deleted): the library loses it.
        let report_text = runtime.load_prefabs(&prefab_payload(&[]), true);
        let report: serde_json::Value = serde_json::from_str(&report_text).expect("report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]), "{report}");
        assert_eq!(author_store(&runtime), (0, 0), "{report}");

        // The file comes back with a changed default (file restored with edits).
        runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 5.0),
            )]),
            true,
        );
        let engine = runtime.sim().engine.borrow();
        let root = colina_engine::pick::resolve_handle(
            engine.world(),
            colina_engine::EntityHandle::Local(1),
        )
        .expect("author root");
        let x = engine
            .world()
            .get::<colina_engine::LocalTransform>(root)
            .expect("author local")
            .translation
            .x;
        drop(engine);
        let store_x = runtime
            .sim()
            .engine
            .borrow()
            .world()
            .get_resource::<PrefabStore>()
            .and_then(|store| store.library.get(guid_from_text(PREFAB_RUNTIME_GUID)))
            .and_then(|file| file.nodes.first())
            .and_then(|node| node.components.get("Transform"))
            .and_then(|transform| transform.get("translation"))
            .and_then(|translation| translation.get(0))
            .and_then(serde_json::Value::as_f64);
        assert_eq!(
            x, 5.0,
            "the live instance stayed at {x:?} while the re-added store says {store_x:?}"
        );
    }

    #[test]
    fn load_prefabs_merges_live_on_a_fresh_runtime() {
        let mut runtime = prefab_runtime();
        let report_text = runtime.load_prefabs(
            &prefab_payload(&[(
                "prefabs/turret.prefab",
                PREFAB_RUNTIME_GUID,
                prefab_text("Turret", 0.0),
            )]),
            true,
        );
        let report: serde_json::Value = serde_json::from_str(&report_text).expect("report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]), "{report}");
        assert_eq!(author_store(&runtime), (1, 1));
    }

    fn guid_from_text(text: &str) -> AssetGuid {
        AssetGuid::parse(text).expect("fixed guid literal parses")
    }

    #[test]
    fn start_session_merges_export_and_resolve_warnings_into_play_enter() {
        let view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(
            &runtime
                .load_scene(&instance_scene_json(MISSING_PREFAB_GUID))
                .expect("scene loads with a placeholder"),
        )
        .expect("report is JSON");
        assert_eq!(report["ok"], serde_json::json!(true), "{report}");
        let (enter, _readings) = runtime
            .start_session(false, &view, None)
            .map_err(|failure| failure.error)
            .expect("session starts");
        assert!(
            enter
                .warnings
                .iter()
                .any(|line| line.contains("is missing") && line.contains(MISSING_PREFAB_GUID)),
            "the resolve warning reaches PlayEnter: {:?}",
            enter.warnings
        );
        assert!(
            enter.warnings.iter().any(|line| {
                line.contains("not loaded in the scene library")
                    && line.contains(MISSING_PREFAB_GUID)
            }),
            "the export warning reaches PlayEnter: {:?}",
            enter.warnings
        );
    }

    fn scene_payload(rows: &[(&str, &str)]) -> String {
        serde_json::json!(rows
            .iter()
            .map(|(path, text)| serde_json::json!({ "path": path, "text": text }))
            .collect::<Vec<_>>())
        .to_string()
    }

    fn minimal_scene(name: &str) -> String {
        serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [{
                "id": 1,
                "parent": null,
                "order": 0,
                "name": name,
                "components": {}
            }]
        })
        .to_string()
    }

    #[test]
    fn frame_resets_the_panel_layer_after_a_scripted_scene_switch() {
        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(&runtime.load_scenes(&scene_payload(
            &[("scenes/b.scene", &minimal_scene("Beta"))],
        )))
        .expect("the load report is JSON");
        assert_eq!(report["errors"], serde_json::json!([]));
        let script = r#"
const S = engine.state.declare({ switched: 0 });
globalThis.S = S;
if (S.switched === 0) engine.ui.panel(0, {});
function update(dt) {
    if (S.switched === 0) {
        S.switched = 1;
        engine.scene.load("scenes/b.scene");
    }
}
"#;
        runtime.set_script(script).expect("the script validates");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the first frame draws");
        let first: serde_json::Value =
            serde_json::from_str(&runtime.ui_report()).expect("the report is JSON");
        assert_eq!(first["nodes"], serde_json::json!(1), "{first}");
        runtime
            .frame(
                1.0 / 60.0,
                &mut view,
                FrameHooks {
                    follow_script_camera: false,
                    overlay: &mut |_, _| None,
                },
            )
            .expect("the switch frame draws");
        let second: serde_json::Value =
            serde_json::from_str(&runtime.ui_report()).expect("the report is JSON");
        assert_eq!(
            second["nodes"],
            serde_json::json!(0),
            "the context swap reset the panel layer and the new top level built none: {second}"
        );
        assert_eq!(
            runtime.drain_logs(),
            vec!["scene loaded scenes/b.scene".to_owned()]
        );
    }

    #[test]
    fn start_session_registers_the_live_export_under_the_boot_scene_path() {
        let mut view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report = runtime.load_scenes(&scene_payload(&[
            ("map1.scene", &minimal_scene("DiskMap1")),
            ("other.scene", &minimal_scene("Other")),
        ]));
        assert!(report.contains(r#""ok":true"#), "{report}");
        let script = r#"
const S = engine.state.declare({ step: 0, count: 0 });
globalThis.S = S;
S.count = engine.count("all");
engine.log("top " + S.count); // libm-exempt: a script call, not a math call
function update(dt) {
    S.step += 1;
    if (S.step === 1) engine.scene.load("other.scene");
    else if (S.step === 2) engine.scene.load("map1.scene");
}
"#;
        runtime.set_script(script).expect("the script validates");
        runtime
            .start_session(false, &view, Some("map1.scene"))
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        let session_entities = runtime.sim().engine.borrow().entity_count();
        for _ in 0..3 {
            runtime
                .frame(
                    1.0 / 60.0,
                    &mut view,
                    FrameHooks {
                        follow_script_camera: false,
                        overlay: &mut |_, _| None,
                    },
                )
                .expect("the frame draws");
        }
        assert_eq!(runtime.sim().script_error_count(), 0);
        let logs = runtime.drain_logs();
        let tops: Vec<&str> = logs
            .iter()
            .filter(|line| line.starts_with("top "))
            .map(String::as_str)
            .collect();
        assert_eq!(tops.len(), 3, "{logs:?}");
        assert_ne!(tops[1], tops[0], "the other scene is a different world");
        assert_eq!(
            tops[2], tops[0],
            "switching back to map1.scene returns the live export, not the disk file"
        );
        assert_eq!(
            runtime.sim().engine.borrow().entity_count(),
            session_entities,
            "the boot scene path round-trips to the session's live document"
        );
        assert!(
            logs.contains(&"scene loaded map1.scene".to_owned()),
            "{logs:?}"
        );
    }

    #[test]
    fn load_scenes_rebuilds_the_library_and_reports_bad_rows() {
        let view = runtime_test_view();
        let mut runtime = Runtime::new(
            Box::new(RecordingServices::new(1_000.0)),
            Box::new(SilentSink::new()),
        );
        let report: serde_json::Value = serde_json::from_str(&runtime.load_scenes(&scene_payload(
            &[("scenes/b.scene", &minimal_scene("Beta"))],
        )))
        .expect("the load report is JSON");
        assert_eq!(report["scenes"][0]["ok"], serde_json::json!(true));
        assert_eq!(report["scenes"][0]["nodes"], serde_json::json!(1));
        assert_eq!(report["errors"], serde_json::json!([]));
        assert!(runtime.scenes.get("scenes/b.scene").is_some());

        runtime
            .set_script("function update(dt) {}")
            .expect("script validates");
        runtime
            .start_session(false, &view, None)
            .map(|_| ())
            .unwrap_or_else(|failure| panic!("the session starts: {}", failure.error));
        for bad in [
            "not json".to_owned(),
            "{}".to_owned(),
            r#"{"path":"scenes/b.scene","text":"x"}"#.to_owned(),
            r#"[{"path":"scenes/b.scene"}]"#.to_owned(),
            r#"[{"path":7,"text":"x"}]"#.to_owned(),
            r#"[{"path":"scenes/b.scene","text":7}]"#.to_owned(),
            r#"[42]"#.to_owned(),
        ] {
            assert_eq!(
                runtime.load_scenes(&bad),
                r#"{"scenes":[],"errors":["load_scenes: invalid entries payload"]}"#,
                "{bad}"
            );
            assert!(
                runtime.scenes.get("scenes/b.scene").is_some(),
                "the old library stays after {bad}"
            );
        }

        let prefab_text = prefab_text("Turret", 0.0);
        let report: serde_json::Value =
            serde_json::from_str(&runtime.load_scenes(&scene_payload(&[
                ("scenes/good.scene", &minimal_scene("Good")),
                ("scenes/dup.scene", &minimal_scene("First")),
                ("scenes/dup.scene", &minimal_scene("Second")),
                ("scenes/notscene.scene", &prefab_text),
                ("../escape.scene", &minimal_scene("Escape")),
            ])))
            .expect("the load report is JSON");
        let rows = report["scenes"].as_array().expect("scene rows");
        assert_eq!(rows.len(), 5, "{report}");
        let paths: Vec<&str> = rows
            .iter()
            .map(|row| row["path"].as_str().expect("path"))
            .collect();
        assert_eq!(
            paths,
            vec![
                "../escape.scene",
                "scenes/dup.scene",
                "scenes/dup.scene",
                "scenes/good.scene",
                "scenes/notscene.scene",
            ],
            "the report lists every row in path order"
        );
        assert_eq!(rows[0]["ok"], serde_json::json!(false));
        assert_eq!(rows[1]["ok"], serde_json::json!(true));
        assert_eq!(rows[2]["ok"], serde_json::json!(false));
        assert!(
            rows[2]["error"]
                .as_str()
                .expect("duplicate error")
                .contains("duplicate scene path"),
            "{report}"
        );
        assert_eq!(rows[3]["ok"], serde_json::json!(true));
        assert_eq!(rows[4]["ok"], serde_json::json!(false));
        assert!(
            rows[4]["error"]
                .as_str()
                .expect("kind error")
                .contains("is not a scene file"),
            "{report}"
        );
        let errors = report["errors"].as_array().expect("errors");
        assert_eq!(errors.len(), 3, "{report}");
        assert!(runtime.scenes.get("scenes/dup.scene").is_some());
        assert_eq!(
            runtime
                .scenes
                .get("scenes/dup.scene")
                .and_then(|file| file.nodes.first().map(|node| node.name.clone())),
            Some("First".to_owned()),
            "the first duplicate participates"
        );
        assert!(runtime.scenes.get("scenes/good.scene").is_some());
        assert!(runtime.scenes.get("scenes/notscene.scene").is_none());
        assert!(runtime.scenes.get("../escape.scene").is_none());
        assert!(
            runtime.scenes.get("scenes/b.scene").is_none(),
            "the library is rebuilt from exactly this list"
        );
        {
            let engine = runtime.sim().engine.borrow();
            let live = engine
                .world()
                .get_resource::<SceneStore>()
                .expect("the session keeps its scene store");
            assert!(
                live.get("scenes/b.scene").is_some(),
                "load_scenes never touches the running session's store"
            );
            assert!(live.get("scenes/good.scene").is_none());
        }
    }

    #[test]
    fn set_pointer_installs_both_points_and_clears_in_the_letterbox() {
        let mut view = RecordingView {
            log: Rc::new(RefCell::new(Vec::new())),
            draw_runs: 0,
            render_clock: None,
        };
        let services = RecordingServices::new(1_000.0);
        let mut runtime = Runtime::new(Box::new(services), Box::new(SilentSink::new()));
        runtime.set_camera(100.0, 200.0, 2.0, 0.0, 1280.0, 720.0, 0, &mut view);
        // 1000x1000 is taller than the 16:9 view: the drawn rect is
        // letterboxed at the top and bottom.
        runtime.set_pointer(750.0, 500.0, 1000.0, 1000.0);
        {
            let engine = runtime.sim().engine.borrow();
            let input = engine.world().resource::<colina_engine::InputState>();
            assert_eq!(input.pointer(), Some(Vec2::new(260.0, 200.0)));
            assert_eq!(input.screen_pointer(), Some(Vec2::new(960.0, 360.0)));
        }
        runtime.set_pointer(500.0, 100.0, 1000.0, 1000.0);
        {
            let engine = runtime.sim().engine.borrow();
            let input = engine.world().resource::<colina_engine::InputState>();
            assert_eq!(input.pointer(), None);
            assert_eq!(input.screen_pointer(), None);
        }
    }
}
