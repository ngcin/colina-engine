//! JS-facing engine host.
//!
//! A host application owns every pixel of chrome; this type owns the
//! simulation and the viewport. One instance per host session:
//!
//! ```js
//! import init, { create_host } from './wasm/colina_engine_wasm.js';
//! await init();
//! const host = await create_host(canvas, canvas.width, canvas.height);
//! const loop = (t) => { host.frame(dt); requestAnimationFrame(loop); };
//! ```
//!
//! Payload structs (`SnapshotPayload`, `StatsPayload`) cross as JS objects:
//! the Rust struct is the single source of both the object and the host's
//! generated type declarations. Reports that pair a success and a failure
//! shape cross as JSON text, like the scene load report.

use std::collections::VecDeque;

use bevy_ecs::entity::Entity;
use colina_asset::{
    bake_pack_from, bake_texture, new_guid, write_meta, AssetMeta, BakedTexture, PackMemberInput,
    TextureFilterSetting, TextureLibrary,
};
use colina_engine::component::ComponentRegistry;
use colina_engine::components::Team;
use colina_engine::identity::{EntityHandle, EntityId};
use colina_engine::inspect;
use colina_engine::play::{
    enter_warnings, play_enter_json, play_exit_json, play_failure_json, reconcile_play_exit,
    PlayEnter, PlayFailure,
};
use colina_engine::scene::PrefabLibrary;
use colina_engine::{
    engine_10k, engine_anim, entity_hashes, AssetGuid, Camera2d, CameraTarget, EditError,
    EngineWorld, EntityHash, EntitySnapshot, Fit, GpuCounts, NewNode, OverlayQuad, SceneFile,
    ScriptApi, ScriptEvent, SnapshotPayload, SpriteFlashTable, SpriteTexture, StatsPayload,
    StructureRev, SwarmMeters, TextureBinding, TextureSlots, UiHover, UiPointerKind, UiScroll,
    DEFAULT_SEED,
};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use colina_binding::app::{
    valid_prefs_key, PrefValue, PrefWrite, SaveRequest, SaveSlotInfo, MAX_PREFS_ENTRIES,
    MAX_PREFS_VALUE_BYTES,
};
use colina_binding::{script_boot, AppSim, ScriptMetrics, BOOT_JS};
use colina_engine::layers::LAYER_MASK_ALL;
use colina_render::TextureFilter;
use colina_ui::{UiImage, UiImageRef};

use crate::audio_state::AudioState;
use crate::camera_state::{fit_from_code, CameraState};
use crate::clip_state::ClipState;
use crate::field_value::{to_field_value, to_user_value, LeafInput};
use crate::fx_state::FxState;
use crate::limits;
use crate::play_shift::shift_for_uploads;
use crate::renderer::{BackendChoice, CanvasRenderer};
use crate::scale_state::ScaleState;
use crate::session::{self, ScriptCheck};
use crate::text_state::TextState;
use crate::ui_state::UiState;
use crate::web_audio::{HostAudioSink, WebAudioSink};

/// `team` value the renderer paints as the selection ring.
const SELECTION_TEAM: u8 = 2;
/// The probe runs synchronously on the page's main thread, so the caller-supplied
/// tick count must be bounded.
const MAX_PROBE_TICKS: u32 = 4_096;
/// Host-side ring of events drained from the engine after each frame. The UI
/// batch will consume them here; today they are a tooling/report witness.
const SCRIPT_EVENT_RING: usize = 64;
/// A panel-layer image whose asset is not ready yet draws the white texture:
/// the node shows where the image will be, and the image replaces it.
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
/// How payload structs become JS objects: the JSON-compatible shape (an
/// absent optional reads `null`, as the generated declarations say) with
/// 64-bit integers as `bigint` — the one that crosses is a runtime entity id,
/// which a `number` could not carry past 2^53.
fn to_js<T: Serialize>(value: &T) -> Option<JsValue> {
    value
        .serialize(
            &serde_wasm_bindgen::Serializer::json_compatible()
                .serialize_large_number_types_as_bigints(true),
        )
        .ok()
}

/// A save body as a JS `Uint8Array`: the default serializer copies bytes into
/// one instead of the JSON-compatible array of numbers, which a 32 MiB body
/// would make a slow, memory-hungry round trip.
struct SaveBytes<'a>(&'a [u8]);

impl Serialize for SaveBytes<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

/// One script save request as the editor's mirror receives it:
/// `{type:"store",slot,label,bytes}` (bytes a `Uint8Array`) or
/// `{type:"load",slot}`.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum SaveRequestJs<'a> {
    Store {
        slot: u32,
        label: &'a str,
        bytes: SaveBytes<'a>,
    },
    Load {
        slot: u32,
    },
}

/// One row of the editor-pushed slot table: `{slot,label}`.
#[derive(Deserialize)]
struct SaveSlotJs {
    slot: u32,
    label: String,
}

/// One prefs row as the host side receives it: `{key,value}` with `value` a
/// boolean, a number or a string (an untagged enum, so the three kinds stay
/// apart on the way out).
#[derive(Serialize)]
struct PrefWriteJs<'a> {
    key: &'a str,
    value: PrefValueJs<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum PrefValueJs<'a> {
    Bool(bool),
    Number(f64),
    Text(&'a str),
}

/// One row of the host-pushed prefs table. A value that is none of the three
/// kinds fails this parse and the whole table is refused.
#[derive(Deserialize)]
struct PrefWriteIn {
    key: String,
    value: PrefValueIn,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PrefValueIn {
    Bool(bool),
    Number(f64),
    Text(String),
}

/// One prefs row as the host's JS side receives it; `null` when it cannot be
/// serialized (an unrepresentable row reads as no row, never a throw).
fn pref_write_to_js(write: &PrefWrite) -> JsValue {
    let payload = PrefWriteJs {
        key: &write.key,
        value: match &write.value {
            PrefValue::Bool(flag) => PrefValueJs::Bool(*flag),
            PrefValue::Number(number) => PrefValueJs::Number(*number),
            PrefValue::Text(text) => PrefValueJs::Text(text),
        },
    };
    payload
        .serialize(&serde_wasm_bindgen::Serializer::new())
        .unwrap_or(JsValue::NULL)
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

/// Refuse `sync_prefs` with one English line naming the call.
fn sync_prefs_refusal(reason: &str) -> JsValue {
    JsValue::from_str(&format!("sync_prefs: {reason}"))
}

/// One save request in the editor's payload shape; `null` when it cannot be
/// serialized (an unrepresentable request reads as no request, never a throw).
fn save_request_to_js(request: &SaveRequest) -> JsValue {
    let payload = match request {
        SaveRequest::Store { slot, label, bytes } => SaveRequestJs::Store {
            slot: *slot,
            label,
            bytes: SaveBytes(bytes),
        },
        SaveRequest::Load { slot } => SaveRequestJs::Load { slot: *slot },
    };
    payload
        .serialize(&serde_wasm_bindgen::Serializer::new())
        .unwrap_or(JsValue::NULL)
}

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
    fn src(&self) -> &str {
        match self {
            Self::Boot => BOOT_JS,
            Self::None => "",
            Self::Project(source) => source,
        }
    }
}

/// The authoring simulation while a play session runs, parked with everything
/// the exit reconciles against.
struct Parked {
    sim: AppSim,
    /// Per-entity digests of the authoring world as the session started.
    entry: Vec<EntityHash>,
    /// GPU objects the renderer owned as the session started.
    gpu: GpuCounts,
    /// Texture assets that held a renderer slot as the session started.
    textures: u32,
    /// Whether the renderer already held a glyph page as the session started.
    text_atlas: bool,
    /// The camera the host showed as the session started: a script camera is
    /// session display state, so Stop puts this one back and pushes it to the
    /// renderer.
    camera: Option<(Camera2d, Fit)>,
}

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
pub struct EngineHost {
    sim: AppSim,
    /// Script the current simulation runs; see [`ScriptSource`].
    script: ScriptSource,
    /// Result of the latest sandbox validation. The authoring world has no
    /// VM, so every authoring script reading — availability, errors, fuse,
    /// declared state, panel-layer reasons — comes from here.
    script_check: ScriptCheck,
    /// `Some` exactly while a play session runs: `sim` is then the session.
    parked: Option<Parked>,
    /// Which camera the viewport shows while a play session runs: `true` is
    /// the session (Game) view, where the running script owns the camera;
    /// `false` is the Scene view, where the host sets it. Always `true`
    /// outside a session.
    play_view: bool,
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
    view: CanvasRenderer,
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
    audio_sink: HostAudioSink,
    paused: bool,
    frames: u64,
    last_error: Option<String>,
    selected: Option<Entity>,
    /// Draw the engine's selection ring under the selected sprite. On by
    /// default for plain hosts; the editor turns it off and paints its own
    /// selection chrome. Display state, never part of a world.
    selection_ring: bool,
    /// Last frame's sim+render time (ms, Date clock — for host UI and smoke assertions).
    last_frame_ms: f64,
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
}

/// The host's wall clock for script metering. `std::time::Instant` panics on
/// wasm32-unknown-unknown; `performance.now` has sub-millisecond resolution.
fn performance_clock() -> Box<dyn FnMut() -> f64> {
    let performance = web_sys::window().and_then(|window| window.performance());
    Box::new(move || {
        performance
            .as_ref()
            .map_or(0.0, |performance| performance.now())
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

/// Build the host + viewport. Async because wgpu's adapter/device request is.
/// This is the default backend selection (`auto`): WebGPU first, WebGL2 when
/// no WebGPU adapter can be obtained.
#[wasm_bindgen]
pub async fn create_host(
    canvas: web_sys::HtmlCanvasElement,
    width: u32,
    height: u32,
) -> Result<EngineHost, JsValue> {
    create_host_on(canvas, width, height, BackendChoice::Auto).await
}

/// Build the host + viewport on an explicit backend: `auto`, `webgpu` or
/// `webgl2`. An explicit backend never falls back; if it cannot be acquired
/// the call fails with an English error.
#[wasm_bindgen]
pub async fn create_host_with_backend(
    canvas: web_sys::HtmlCanvasElement,
    width: u32,
    height: u32,
    backend: &str,
) -> Result<EngineHost, JsValue> {
    let choice = BackendChoice::parse(backend).map_err(|error| JsValue::from_str(&error))?;
    create_host_on(canvas, width, height, choice).await
}

async fn create_host_on(
    canvas: web_sys::HtmlCanvasElement,
    width: u32,
    height: u32,
    backend: BackendChoice,
) -> Result<EngineHost, JsValue> {
    let view = CanvasRenderer::with_backend(canvas, width, height, backend)
        .await
        .map_err(|e| JsValue::from_str(&e))?;
    // The authoring world is the boot document with no script context. The
    // boot script is validated in a sandbox like a project script; the host
    // never evaluates it on the world it shows.
    let (engine, _report) =
        EngineWorld::from_scene_document(session::boot_document(), DEFAULT_SEED, LAYER_MASK_ALL)
            .expect("the built-in boot scene loads");
    let mut host = EngineHost {
        sim: AppSim::without_script(engine),
        script: ScriptSource::Boot,
        script_check: ScriptCheck::default(),
        parked: None,
        play_view: true,
        ui_preview: false,
        last_play_camera: None,
        registry: ComponentRegistry::with_builtins(),
        view,
        camera: CameraState::new(),
        textures: TextureLibrary::new(),
        clips: ClipState::default(),
        text: TextState::new(),
        ui: UiState::new(),
        flashes: SpriteFlashTable::default(),
        fx: None,
        scale: None,
        audio: AudioState::new(),
        audio_sink: match WebAudioSink::new() {
            Ok(sink) => {
                sink.install_listeners();
                HostAudioSink::Web(sink)
            }
            Err(_) => HostAudioSink::Silent(colina_audio::SilentSink::new()),
        },
        paused: false,
        frames: 0,
        last_error: None,
        selected: None,
        selection_ring: true,
        last_frame_ms: 0.0,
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
    };
    host.script_check = host.validate_script(BOOT_JS);
    host.script_error = host.script_check.error.clone();
    Ok(host)
}

/// One entity's details as a JS object; `null` when it cannot be serialized
/// (reads as "nothing selected" — never a throw).
fn snapshot_to_js(snap: &EntitySnapshot) -> JsValue {
    to_js(&SnapshotPayload::from(snap)).unwrap_or(JsValue::NULL)
}

/// The handle named by a host call: exactly one of the two slots, and a
/// runtime id whose bit pattern is a legal entity id. Anything else is `None`.
fn handle_from_args(local_id: Option<u32>, entity_id: Option<u64>) -> Option<EntityHandle> {
    match (local_id, entity_id) {
        (Some(id), None) => Some(EntityHandle::Local(id)),
        (None, Some(bits)) => EntityId::from_bits(bits).map(EntityHandle::Runtime),
        _ => None,
    }
}

/// Handle argument of an authoring call: the same two-slot rule as the read
/// surface, with an English red-text error instead of an absent answer.
fn required_handle(local_id: Option<u32>, entity_id: Option<u64>) -> Result<EntityHandle, JsValue> {
    handle_from_args(local_id, entity_id).ok_or_else(|| {
        JsValue::from_str("name the entity with exactly one of local_id and entity_id")
    })
}

/// One texture row of [`EngineHost::asset_report`].
#[derive(Serialize)]
struct TextureReportRow<'a> {
    guid: String,
    state: &'static str,
    slot: Option<u32>,
    /// Region count of the last good bake; 0 = the whole image. `u32` on
    /// purpose: a `usize` would cross the JS boundary as a bigint.
    regions: u32,
    error: Option<&'a str>,
}

#[derive(Serialize)]
struct TextureReport<'a> {
    textures: Vec<TextureReportRow<'a>>,
}

/// The glyph page size in a [`TextReport`].
#[derive(Serialize)]
struct TextAtlasReport {
    width: u32,
    height: u32,
}

/// Text display state for host UI and the gates.
#[derive(Serialize)]
struct TextReport {
    faces: u32,
    labels: u32,
    quads: u32,
    glyphs: u32,
    skipped: u32,
    missing: Vec<u32>,
    pages: u32,
    atlas: Option<TextAtlasReport>,
    errors: Vec<String>,
}

/// Parse a GUID string from the JS side with English error text.
fn parse_guid(text: &str) -> Result<AssetGuid, JsValue> {
    AssetGuid::parse(text)
        .map_err(|error| JsValue::from_str(&format!("invalid asset GUID {text:?}: {error}")))
}

/// Parse a whole JS list of GUID strings before any loader state changes.
fn parse_guids(guids: &[String]) -> Result<Vec<AssetGuid>, JsValue> {
    guids.iter().map(|guid| parse_guid(guid)).collect()
}

/// Upload one decoded bake into the slot its loader entry assigned. The
/// single-texture and pack finish calls share this closure body.
fn upload_bake(view: &mut CanvasRenderer, texture: &BakedTexture, slot: u32) -> Result<(), String> {
    view.upload_texture(
        slot,
        texture.width,
        texture.height,
        &texture.rgba,
        match texture.filter {
            TextureFilterSetting::Nearest => TextureFilter::Nearest,
            TextureFilterSetting::Linear => TextureFilter::Linear,
        },
    )
}

/// Reduce a JS value to the shapes a field write can carry; every other JS
/// value keeps a short label so the rejection text names what arrived.
fn leaf_input(value: &JsValue) -> LeafInput {
    if let Some(number) = value.as_f64() {
        return LeafInput::Number(number);
    }
    if let Some(boolean) = value.as_bool() {
        return LeafInput::Bool(boolean);
    }
    if let Some(text) = value.as_string() {
        return LeafInput::String(text);
    }
    if value.is_null() {
        return LeafInput::Other("null");
    }
    let label = match value.js_typeof().as_string().as_deref() {
        Some("undefined") => "undefined",
        Some("object") => "an object",
        Some("function") => "a function",
        Some("symbol") => "a symbol",
        Some("bigint") => "a bigint",
        _ => "an unsupported value",
    };
    LeafInput::Other(label)
}

#[wasm_bindgen]
impl EngineHost {
    /// Advance the sim (unless paused) and draw one frame. The panel layer
    /// goes with it whether or not the sim advances: what the script queued
    /// is applied, laid out and drawn after the world text.
    pub fn frame(&mut self, dt: f32) -> Result<(), JsValue> {
        let t0 = js_sys::Date::now();
        // The host hands one clamped delta to the sim and the particle pool:
        // both advance by the same frame time.
        let step_dt = dt.clamp(0.0, 0.1);
        if !self.sim.has_clock() {
            self.sim.set_clock(performance_clock());
        }
        if !self.paused {
            // A delivered save applies at the tick boundary and replaces the
            // whole script context: the new `engine.ui.*` ids restart at 1,
            // so the old panel tree and its pointer state must go with it.
            // Comparing the counter before and after the step (instead of
            // keeping a baseline) leaves Play entry/exit alone: those swap
            // the sim and the ui together, so neither side sees a load.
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
                self.audio.reload_session(&mut self.audio_sink, loaded_tick);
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
            audio.frame(&mut engine, audio_sink);
        }

        // The world can change with no tick to publish it (a scene switch or a
        // script callback that spawns after its tick's refresh); bring the
        // columns up to date so this frame draws the world as it is now.
        self.sim.refresh_columns();
        // White flashes are display data too: advance the host timers (frozen
        // while paused) and publish their amounts for this frame's draw.
        self.update_sprite_flash(dt);
        // A script camera target is display data too: apply the last one the
        // step queued before anything reads the camera or draws.
        self.apply_script_camera();
        // Host events are display data: take them after the sim step, before
        // the draw, so a future UI consumer sees one batch per frame.
        self.absorb_script_events();
        self.absorb_save_requests();

        let sel = self.selected;
        let selection_ring = self.selection_ring;
        let (overlay, selection_gone) = match sel {
            None => (None, false),
            Some(entity) => {
                let engine = self.sim.engine.borrow();
                match engine.snapshot(entity) {
                    // Drawn below every sprite: the bigger quad gets covered, leaving a ring.
                    // The ring is placed by the sprite's own global transform, so a rotated
                    // or scaled sprite gets a rotated or scaled ring. A hidden visibility-layer
                    // slot hides the ring too; the selection itself stays.
                    Some(snap)
                        if selection_ring
                            && snap.width > 0.0
                            && snap.height > 0.0
                            && engine.entity_layer_visible(entity) =>
                    {
                        // The snapshot is the current tick's pose while the
                        // sprite draws interpolated: a ring left at the tick
                        // pose would shiver against its own sprite. Place it
                        // on the same previous -> current window as the
                        // sprite columns, by the one sprite share.
                        let sprites = engine.sprites();
                        let (x, y) = match sprites.row_of(entity) {
                            Some(row) => {
                                let row = row as usize;
                                let alpha = self.sim.draw_alpha();
                                let blend = |now: f32, prev: Option<&f64>| match prev {
                                    Some(prev) => *prev as f32 + (now - *prev as f32) * alpha,
                                    None => now,
                                };
                                (
                                    blend(snap.x, sprites.prev_x().get(row)),
                                    blend(snap.y, sprites.prev_y().get(row)),
                                )
                            }
                            // Not a sprite row: the tick pose is all there is.
                            None => (snap.x, snap.y),
                        };
                        (
                            Some(OverlayQuad {
                                x,
                                y,
                                linear: engine.global_linear(entity).unwrap_or_default(),
                                size: Vec2::new(snap.width * 1.9, snap.height * 1.9),
                                team: SELECTION_TEAM,
                            }),
                            false,
                        )
                    }
                    // A node without a sprite has no ring to draw but stays selected.
                    Some(_) => (None, false),
                    None => (None, true),
                }
            }
        };
        if selection_gone {
            self.selected = None;
        }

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
                view,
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
            ui.apply(
                commands,
                dropped,
                (width as f32 / scale, height as f32 / scale),
            );
            let started = js_sys::Date::now();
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
            self.ui_frame_ms = js_sys::Date::now() - started;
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
            view,
            fx,
            text,
            ui,
            scale,
            last_frame_ms,
            script_metrics,
            swarm_metrics,
            ..
        } = self;
        // The session's particles draw between the sprites and the world
        // text; authoring has no pool and passes none.
        let particle_cols = fx.as_mut().map(|fx| fx.cols());
        let text_cols = text.cols();
        let ui_cols = if in_play { ui.cols() } else { None };
        let rendered = sim.with_sprite_columns(|cols| {
            let scale_cols = scale.as_mut().map(|scale| {
                scale.pack(&cols);
                scale.cols()
            });
            view.render(cols, overlay, particle_cols, text_cols, ui_cols, scale_cols)
        });
        *last_frame_ms = js_sys::Date::now() - t0;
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
                    return Err(JsValue::from_str(&err));
                }
                Ok(())
            }
        }
    }

    /// Hit-test a world-space point and make the result the current selection.
    /// Returns the selection snapshot, or `null` when nothing is under the cursor.
    pub fn pick_at(&mut self, x: f32, y: f32) -> JsValue {
        let (hit, snap) = {
            let mut engine = self.sim.engine.borrow_mut();
            let hit = engine.pick(x, y);
            let snap = hit.and_then(|entity| engine.snapshot(entity));
            (hit, snap)
        };
        self.selected = hit;
        snap.map(|s| snapshot_to_js(&s)).unwrap_or(JsValue::NULL)
    }

    pub fn clear_selection(&mut self) {
        self.selected = None;
    }

    /// Turn the engine's selection ring on or off. Display state for hosts
    /// that paint their own selection chrome; the selection itself stays.
    pub fn set_selection_ring(&mut self, enabled: bool) {
        self.selection_ring = enabled;
    }

    /// Live snapshot of the current selection (position changes every tick).
    pub fn selection(&self) -> JsValue {
        let Some(entity) = self.selected else {
            return JsValue::NULL;
        };
        let engine = self.sim.engine.borrow();
        engine
            .snapshot(entity)
            .map(|s| snapshot_to_js(&s))
            .unwrap_or(JsValue::NULL)
    }

    /// Component values of one live entity in registry display order, as JSON
    /// text (`[{"id":"Transform","fields":{"translation.x":100.0,…}},…]`).
    /// `None` when the arguments name no handle or no live entity.
    pub fn entity_components(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Option<String> {
        let handle = handle_from_args(local_id, entity_id)?;
        let engine = self.sim.engine.borrow();
        inspect::entity_components_json(engine.world(), &self.registry, handle)
    }

    /// User components of one live entity as JSON text for the Inspector:
    /// `[{"schema":"hero","fields":{"score":{"kind":"number","value":700.0}}}]`,
    /// schema and field order straight from the component's byte order.
    /// `None` when the arguments name no handle or no live entity; an entity
    /// without user components reads `[]`.
    pub fn entity_user_fields(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Option<String> {
        let handle = handle_from_args(local_id, entity_id)?;
        let engine = self.sim.engine.borrow();
        engine.user_fields(handle).map(inspect::user_fields_json)
    }

    /// Make the entity behind a handle the current selection, without a hit
    /// test (a hierarchy row click, or a host restoring a saved selection).
    /// Exactly one of the two slots names the handle; returns the selection
    /// snapshot, or `null` when the arguments name no handle or no live
    /// entity — the selection is then cleared.
    pub fn select_entity(&mut self, local_id: Option<u32>, entity_id: Option<u64>) -> JsValue {
        let Some(handle) = handle_from_args(local_id, entity_id) else {
            self.selected = None;
            return JsValue::NULL;
        };
        let found = {
            let engine = self.sim.engine.borrow();
            colina_engine::pick::resolve_handle(engine.world(), handle)
                .and_then(|entity| engine.snapshot(entity).map(|snap| (entity, snap)))
        };
        match found {
            Some((entity, snap)) => {
                self.selected = Some(entity);
                snapshot_to_js(&snap)
            }
            None => {
                self.selected = None;
                JsValue::NULL
            }
        }
    }

    /// Write one writable leaf of a component on the entity behind a handle.
    /// The JS value must match the registry's leaf kind; every other shape is
    /// rejected with English text. A rejected call leaves the world and the
    /// display columns untouched. Refused while a play session runs.
    pub fn set_component_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        self.require_authoring("set_component_field")?;
        self.write_component_field(local_id, entity_id, component, field, value)
    }

    /// Write one field of a user component on the entity behind a handle. The
    /// JS value's shape picks the kind (number / boolean / string); the name,
    /// value and count bounds are the engine data plane's, so a refused write
    /// changes nothing and reads as English text. Refused while a play session
    /// runs, like every authoring edit.
    pub fn set_user_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        schema: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        self.require_authoring("set_user_field")?;
        let handle = required_handle(local_id, entity_id)?;
        let value =
            to_user_value(leaf_input(value)).map_err(|message| JsValue::from_str(&message))?;
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .set_user_field(handle, schema, field, value)
            .map_err(EditError::Write);
        self.after_edit(outcome)
    }

    /// Replace (or create) one user-component block on the entity behind a
    /// handle. `json` is the block's field map (`field -> number | boolean |
    /// string`); every name, count, string length and value is validated
    /// before the component changes, so a refused block leaves the world
    /// untouched and reads as English text. Refused while a play session runs.
    pub fn set_user_block(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        schema: &str,
        json: &str,
    ) -> Result<(), JsValue> {
        self.require_authoring("set_user_block")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let mut engine = self.sim.engine.borrow_mut();
            crate::user_block::set_user_block(&mut engine, handle, schema, json)
        };
        self.after_edit(outcome)
    }

    /// Remove one user-component block from the entity behind a handle; a
    /// missing entity or block is an English error and changes nothing.
    /// Removing the last block removes the `UserFields` component with it.
    /// Refused while a play session runs.
    pub fn remove_user_block(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        schema: &str,
    ) -> Result<(), JsValue> {
        self.require_authoring("remove_user_block")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let mut engine = self.sim.engine.borrow_mut();
            crate::user_block::remove_user_block(&mut engine, handle, schema)
        };
        self.after_edit(outcome)
    }

    /// Write one writable leaf of a component on an entity of the running
    /// play world. The handle, kind and value rules are the same as
    /// `set_component_field`; refused when no play session runs.
    pub fn set_runtime_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        self.require_play("set_runtime_field")?;
        self.write_component_field(local_id, entity_id, component, field, value)
    }

    /// Move the entity behind a handle so its world translation becomes
    /// `(x, y)`. The engine computes the parent chain's inverse; a parent with
    /// zero scale (or a missing entity) answers English text and leaves the
    /// world untouched. Refused while a play session runs.
    pub fn set_world_position(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        x: f32,
        y: f32,
    ) -> Result<(), JsValue> {
        self.require_authoring("set_world_position")?;
        self.write_world_position(local_id, entity_id, x, y)
    }

    /// Move the entity behind a handle so its world translation becomes
    /// `(x, y)` in the running play world. The handle and engine rules are the
    /// same as `set_world_position`; refused when no play session runs.
    pub fn set_runtime_world_position(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        x: f32,
        y: f32,
    ) -> Result<(), JsValue> {
        self.require_play("set_runtime_world_position")?;
        self.write_world_position(local_id, entity_id, x, y)
    }

    /// Resolve the handle, write the active world and re-read the columns.
    /// Both world-position entry points share this: the only difference
    /// between them is which session state they require first.
    fn write_world_position(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        x: f32,
        y: f32,
    ) -> Result<(), JsValue> {
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .set_world_position(handle, x, y);
        self.after_edit(outcome)
    }

    /// Add one attachable component, built from its registry default.
    pub fn add_component(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
    ) -> Result<(), JsValue> {
        self.require_authoring("add_component")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .add_component(&self.registry, handle, component);
        self.after_edit(outcome)
    }

    /// Remove one attachable component the entity carries.
    pub fn remove_component(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
    ) -> Result<(), JsValue> {
        self.require_authoring("remove_component")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome =
            self.sim
                .engine
                .borrow_mut()
                .remove_component(&self.registry, handle, component);
        self.after_edit(outcome)
    }

    /// Spawn one generated root node; the handle is its `local:<id>` id and a
    /// prefab expands against an empty library, same as a scene load.
    pub fn spawn_node(&mut self, id: u32, name: &str) -> Result<(), JsValue> {
        self.require_authoring("spawn_node")?;
        let node = NewNode {
            id,
            name: name.to_owned(),
            prefab: None,
        };
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .spawn_node(node, &PrefabLibrary::new())
            .map(|_| ());
        self.after_edit(outcome)
    }

    /// Despawn one live node; its descendants go with it. A selected entity
    /// that disappears is cleared by the next frame's selection-gone check.
    pub fn despawn_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<(), JsValue> {
        self.require_authoring("despawn_node")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self.sim.engine.borrow_mut().despawn_node(handle);
        self.after_edit(outcome)
    }

    /// Duplicate one live node subtree under the same parent. `root_id` is the
    /// first `local:` id of the copy; the editor takes it from `next_node_id`
    /// once and records it in the journal, so undo/redo reproduces the ids.
    pub fn duplicate_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        root_id: u32,
    ) -> Result<(), JsValue> {
        self.require_authoring("duplicate_node")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .duplicate_node(&self.registry, handle, root_id)
            .map(|_| ());
        self.after_edit(outcome)
    }

    /// Re-spawn one authoring node the document deleted, from the export base.
    /// The id must still exist in the source document.
    pub fn restore_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<(), JsValue> {
        self.require_authoring("restore_node")?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self
            .sim
            .engine
            .borrow_mut()
            .restore_node(handle, &PrefabLibrary::new())
            .map(|_| ());
        self.after_edit(outcome)
    }

    /// Next generated node id; a spawn's `local:` handle comes from here.
    pub fn next_node_id(&self) -> u32 {
        self.sim.engine.borrow().next_node_id()
    }

    /// A play session runs its own world, assembled from the document:
    /// nothing may edit the document, replace the world or export it until
    /// the session ends. The call is refused with English text and the worlds
    /// stay as they are.
    fn require_authoring(&self, call: &str) -> Result<(), JsValue> {
        if self.parked.is_some() {
            return Err(JsValue::from_str(&format!(
                "{call} is unavailable while a play session runs; stop Play first"
            )));
        }
        Ok(())
    }

    /// A runtime write needs the play session's world: outside one there is
    /// nothing to write and the call is refused with English text.
    fn require_play(&self, call: &str) -> Result<(), JsValue> {
        if self.parked.is_none() {
            return Err(JsValue::from_str(&format!(
                "{call} is only available while a play session runs"
            )));
        }
        Ok(())
    }

    /// Resolve the handle, check the leaf kind and value shape, then write the
    /// active world. Both field entry points share this: the only difference
    /// between them is which session state they require first. This module
    /// exists only on wasm32 and `EngineHost` needs a canvas and an `AppSim`, so
    /// no native test can reach these lines; the value decision table they
    /// call is pinned natively in `field_value`.
    fn write_component_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        let handle = required_handle(local_id, entity_id)?;
        let kind = self
            .registry
            .leaf_kind(component, field)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        let value = to_field_value(kind, leaf_input(value))
            .map_err(|message| JsValue::from_str(&message))?;
        let outcome =
            self.sim
                .engine
                .borrow_mut()
                .set_field(&self.registry, handle, component, field, value);
        self.after_edit(outcome)
    }

    /// Finish one authoring call: a success resyncs the display columns; a
    /// failure returns the edit's English text and leaves everything as it was.
    fn after_edit(&mut self, outcome: Result<(), EditError>) -> Result<(), JsValue> {
        match outcome {
            Ok(()) => {
                self.sim.sync_after_edit();
                Ok(())
            }
            Err(error) => Err(JsValue::from_str(&error.to_string())),
        }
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

    /// A fresh asset identity (UUID v7) for a new `.meta` sidecar.
    pub fn new_asset_guid(&self) -> String {
        colina_asset::new_guid().to_string()
    }

    /// A fresh texture `.meta` text: format/version, a new UUID v7, the
    /// `texture` kind and default importer settings. The editor writes it
    /// beside a source image that has no sidecar yet.
    pub fn new_texture_meta(&self) -> String {
        write_meta(&AssetMeta::texture(
            new_guid(),
            TextureFilterSetting::Nearest,
        ))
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

    /// A fresh clip `.meta` text: format/version, a new UUID v7 and the
    /// `clip` kind. The editor writes it beside a `.clip` that has no sidecar.
    pub fn new_clip_meta(&self) -> String {
        write_meta(&AssetMeta::clip(new_guid()))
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

    /// A fresh `.ani` sidecar text: format/version, a new UUID v7 and the
    /// `ani` kind. The editor writes it beside a `.ani` that has no sidecar.
    pub fn new_set_meta(&self) -> String {
        write_meta(&AssetMeta::ani(new_guid()))
    }

    /// A fresh audio `.meta` text: format/version, a new UUID v7 and the
    /// `audio` kind (identity only; audio is never baked).
    pub fn new_audio_meta(&self) -> String {
        write_meta(&AssetMeta::audio(new_guid()))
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

    /// Import one PNG into baked bytes (the body of a `.baked` file). `filter`
    /// is `nearest` or `linear`; `columns`/`rows` slice the image into a
    /// row-major atlas grid (both absent = the whole image). A bad image, an
    /// unknown filter or a grid that does not divide the image is an English
    /// error, never a panic and never a killed host.
    pub fn import_texture(
        &self,
        png: &[u8],
        filter: &str,
        columns: Option<u32>,
        rows: Option<u32>,
    ) -> Result<Vec<u8>, JsValue> {
        bake_texture(png, filter, columns, rows).map_err(|error| JsValue::from_str(&error))
    }

    /// Import several source PNGs into one baked atlas (the body of a
    /// `<pack>.baked` file). `settings_json` is a JSON array of
    /// `{guid, filter, columns?, rows?}` rows in the same order as `pngs`;
    /// every source must agree on the filter, and `columns`/`rows` come both
    /// or neither. A length mismatch, a bad setting, a PNG that does not
    /// decode or a pack over the atlas budget is an English error, never a
    /// panic.
    pub fn import_texture_pack(
        &self,
        pngs: Vec<js_sys::Uint8Array>,
        settings_json: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let settings: Vec<PackMemberInput> =
            serde_json::from_str(settings_json).map_err(|error| {
                JsValue::from_str(&format!(
                    "texture pack settings are not valid JSON: {error}"
                ))
            })?;
        let bytes: Vec<Vec<u8>> = pngs.iter().map(js_sys::Uint8Array::to_vec).collect();
        bake_pack_from(&settings, &bytes).map_err(|error| JsValue::from_str(&error))
    }

    /// Mark one asset as loading. The host application owns the IO: it calls
    /// this before it starts reading the `.baked` bytes.
    pub fn begin_texture_load(&mut self, guid: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.textures
            .begin(guid)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Mark a bound texture for refresh (hot reload). The slot and the
    /// previous pixels stay until `finish_texture_load` succeeds; a failed
    /// refresh keeps them and records the reason in the asset report.
    pub fn reload_texture_load(&mut self, guid: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.textures
            .reload(guid)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Hand over the baked bytes a pending request produced: decode, upload
    /// into its texture slot (an existing slot on a reload, a fresh one on the
    /// first load), bind the GUID and redraw. A corrupt bake or a rejected
    /// upload lands in the failed list and throws the reason; on a reload the
    /// previous pixels stay bound.
    pub fn finish_texture_load(&mut self, guid: &str, baked: &[u8]) -> Result<u32, JsValue> {
        let guid = parse_guid(guid)?;
        let Self { textures, view, .. } = self;
        let outcome = textures.finish(guid, baked, |texture, slot| {
            upload_bake(view, texture, slot)
        });
        match outcome {
            Ok(slot) => {
                self.apply_texture_slots();
                Ok(slot)
            }
            Err(reason) => Err(JsValue::from_str(&reason)),
        }
    }

    /// Report a read that will produce no bytes (missing file, denied access).
    pub fn fail_texture_load(&mut self, guid: &str, reason: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.textures.fail(guid, reason);
        Ok(())
    }

    /// Mark every source of one pack as loading (the first load). The host
    /// application owns the IO and calls this before reading the `.baked`.
    pub fn begin_texture_pack_load(&mut self, guids: Vec<String>) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.textures
            .begin_pack(&guids)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Mark a bound packed atlas for refresh (hot reload). The shared slot and
    /// the previous pixels stay until `finish_texture_pack_load` succeeds; a
    /// failed refresh keeps them and records the reason in the asset report.
    pub fn reload_texture_pack_load(&mut self, guids: Vec<String>) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.textures
            .reload_pack(&guids)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Hand over the baked atlas a pending pack request produced: decode,
    /// check that the parts match the named sources, upload once into the
    /// shared slot and bind every GUID. A corrupt or mismatched bake throws
    /// its reason; a failed first load lands every member in the failed list.
    pub fn finish_texture_pack_load(
        &mut self,
        guids: Vec<String>,
        baked: &[u8],
    ) -> Result<u32, JsValue> {
        let guids = parse_guids(&guids)?;
        let Self { textures, view, .. } = self;
        let outcome = textures.finish_pack(&guids, baked, |texture, slot| {
            upload_bake(view, texture, slot)
        });
        match outcome {
            Ok(slot) => {
                self.apply_texture_slots();
                Ok(slot)
            }
            Err(reason) => Err(JsValue::from_str(&reason)),
        }
    }

    /// Report a read that will produce no bytes for a packed atlas.
    pub fn fail_texture_pack_load(
        &mut self,
        guids: Vec<String>,
        reason: &str,
    ) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.textures.fail_pack(&guids, reason);
        Ok(())
    }

    /// Unload one rendered texture or a whole packed atlas: the loader drops
    /// every named GUID from its shared slot, the renderer releases that slot
    /// and the remaining table is rebound. A partial list, a member that is
    /// not ready or a foreign asset on the slot throws, leaving the loader
    /// and the renderer untouched.
    pub fn unload_textures(&mut self, guids: Vec<String>) -> Result<u32, JsValue> {
        let guids = parse_guids(&guids)?;
        let slot = self
            .textures
            .unload(&guids)
            .map_err(|error| JsValue::from_str(&error))?;
        self.view.release_texture(slot);
        self.apply_texture_slots();
        Ok(slot)
    }

    /// Bind a texture asset (GUID + optional atlas region, default 0) to one
    /// sprite; null or an empty GUID clears the binding. An unmapped GUID
    /// draws the white default, an unknown region the whole image.
    pub fn set_sprite_texture(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        guid: Option<String>,
        region: Option<u32>,
    ) -> Result<(), JsValue> {
        self.require_authoring("set_sprite_texture")?;
        let handle = required_handle(local_id, entity_id)?;
        let binding = match guid.as_deref() {
            None | Some("") => None,
            Some(text) => Some((parse_guid(text)?, region.unwrap_or(0))),
        };
        let entity = {
            let engine = self.sim.engine.borrow();
            colina_engine::pick::resolve_handle(engine.world(), handle)
        };
        let entity = entity.ok_or_else(|| {
            JsValue::from_str(&format!(
                "no live entity for handle \"{}\"",
                handle.to_text()
            ))
        })?;
        {
            let mut engine = self.sim.engine.borrow_mut();
            let world = engine.world_mut();
            // Team marks a sprite: binding a texture to a plain node brings it
            // into the columns with the default side. The columns do not watch
            // Team, so this path bumps the structure itself.
            let adds_team = binding.is_some() && world.get::<Team>(entity).is_none();
            {
                let mut entity_mut = world.entity_mut(entity);
                match binding {
                    Some((guid, region)) => {
                        entity_mut.insert(SpriteTexture { guid, region });
                        if adds_team {
                            entity_mut.insert(Team::default());
                        }
                    }
                    None => {
                        entity_mut.remove::<SpriteTexture>();
                    }
                }
            }
            if adds_team {
                if let Some(mut revision) = world.get_resource_mut::<StructureRev>() {
                    revision.0 += 1;
                }
            }
        }
        self.sim.sync_after_edit();
        Ok(())
    }

    /// Replace the project audio index from a JSON list of `{guid, path}`
    /// rows (tool surface, driven by the asset pipeline). A malformed row is
    /// reported and skipped; the call never throws.
    pub fn set_audio_index(&mut self, entries_json: &str) -> String {
        self.audio.set_index(entries_json)
    }

    /// Admit one audio asset's encoded bytes (tool surface). The bytes are
    /// accepted synchronously and decoded off the frame path; a finished
    /// decode joins the clip registry through [`EngineHost::frame`]. An
    /// unknown GUID is an English error; the pipeline calls this once per new
    /// or changed file, and a re-decode replaces the clip's buffer.
    pub fn load_audio(&mut self, guid: &str, bytes: &[u8]) -> Result<(), JsValue> {
        let clip = self.audio.clip_for_guid(guid).ok_or_else(|| {
            JsValue::from_str(&format!("audio: guid \"{guid}\" is not in the audio index"))
        })?;
        // The project-wide encoded-bytes cap: an overflowing file is skipped
        // with one line and never reaches the decoder.
        if let Err(reason) = self.audio.reserve_encoded(clip, bytes.len()) {
            web_sys::console::error_1(&format!("[audio] clip {guid} skipped: {reason}").into());
            return Ok(());
        }
        // Always decode: the pipeline calls this only for new or changed
        // files, and a changed file must replace the clip's buffer.
        match &mut self.audio_sink {
            HostAudioSink::Web(sink) => {
                self.audio.note_decode_started(clip);
                sink.load(clip, bytes);
            }
            // No context: keep the clip's timing nominal so scripts still
            // run; the report names the silent context.
            HostAudioSink::Silent(_) => {
                let _ = self.audio.register_decoded(clip, 1.0);
            }
        }
        Ok(())
    }

    /// The audio report as JSON: sink context state, the session policy's
    /// counters and queues, ready clips, pending decodes and failures. Never
    /// throws.
    pub fn audio_report(&self) -> String {
        self.audio.report(&self.audio_sink)
    }

    /// Texture states for host UI and the gates, shaped
    /// `{textures:[{guid,state,slot,regions,error}]}`; failures are rows, not
    /// throws.
    pub fn asset_report(&self) -> JsValue {
        let report = TextureReport {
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
        };
        to_js(&report).unwrap_or(JsValue::NULL)
    }

    /// Pixel width and height of one region of a ready texture, as `[w, h]`.
    /// A texture loaded without an atlas grid is one whole-image region,
    /// index 0. An unknown GUID, a texture that is not ready and a region
    /// index outside the bake throw English text; never a panic.
    pub fn asset_region_size(&self, guid: &str, region: u32) -> Result<JsValue, JsValue> {
        let guid = parse_guid(guid)?;
        let (width, height) = self
            .textures
            .region_size(guid, region)
            .map_err(|error| JsValue::from_str(&error))?;
        to_js(&[width, height])
            .ok_or_else(|| JsValue::from_str("asset region size did not serialize"))
    }

    /// Admit one font file's bytes and return the face number labels name.
    /// Fonts are project data: bytes arrive from the host and are never
    /// compiled in. Unreadable bytes are an English error and leave the face
    /// table as it was.
    pub fn load_font(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        self.text
            .load_font(bytes)
            .map_err(|error| JsValue::from_str(&error))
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
    ) -> Result<u32, JsValue> {
        self.text
            .add_label(face, text, x, y, px)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_text(&mut self, id: u32, text: String) -> Result<(), JsValue> {
        self.text
            .set_label_text(id, text)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_position(&mut self, id: u32, x: f32, y: f32) -> Result<(), JsValue> {
        self.text
            .set_label_position(id, x, y)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_size(&mut self, id: u32, px: f32) -> Result<(), JsValue> {
        self.text
            .set_label_size(id, px)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Linear RGBA tint multiplied into the glyph coverage.
    pub fn set_label_tint(
        &mut self,
        id: u32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> Result<(), JsValue> {
        self.text
            .set_label_tint(id, [r, g, b, a])
            .map_err(|error| JsValue::from_str(&error))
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
    pub fn text_report(&self) -> JsValue {
        let counts = self.text.counts();
        let report = TextReport {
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
        };
        to_js(&report).unwrap_or(JsValue::NULL)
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
    pub fn ui_rect(&self, id: u32) -> JsValue {
        self.ui
            .rect(id)
            .and_then(|rect| to_js(&rect))
            .unwrap_or(JsValue::NULL)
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

    /// Set the pointer's world position for the running script; a non-finite
    /// point is ignored.
    pub fn set_pointer_world(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        self.sim
            .engine
            .borrow_mut()
            .set_pointer_world(x as f32, y as f32);
    }

    /// The pointer left the drawn world (canvas edge, letterbox bar).
    pub fn clear_pointer(&mut self) {
        self.sim.engine.borrow_mut().clear_pointer();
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

    /// Component registry export for host property panels: every component
    /// with its category, version and display field table, as JSON text.
    pub fn component_info(&self) -> String {
        inspect::component_info_json(&self.registry)
    }

    /// The flat node table with the structure revision it was read at, as
    /// JSON text (`{"revision":<n>,"nodes":[…]}`).
    pub fn scene_nodes(&self) -> String {
        let engine = self.sim.engine.borrow();
        inspect::node_table_json(engine.world())
    }

    /// Named visibility-layer slots in ascending slot order as JSON text
    /// (`[{"slot":0,"name":"default"}]`): bit `i` of the mask covers slot `i`,
    /// LSB first. Serialization failures degrade to `[]`, never throw.
    pub fn layer_info(&self) -> String {
        inspect::layer_info_json()
    }

    /// Set the visibility-layer mask. Slots whose bit is clear are neither
    /// drawn nor pickable, and their selection ring is not drawn; the viewport
    /// repaints at once, even while the simulation is paused. A slot number
    /// outside the fixed slot range is always visible.
    pub fn set_layer_mask(&mut self, mask: u32) {
        self.sim.engine.borrow_mut().set_layer_mask(mask);
    }

    /// Keep the newest script camera target the tick loop latched and — in
    /// the Game view — show the blended one. The sim blends between the last
    /// two tick targets by the sprite interpolation share, so the camera and
    /// the sprites always span the same two ticks: a target applied at its
    /// own tick runs one tick ahead of the drawn world, and a target taken
    /// once per frame drops the middle of a frame that ran several ticks.
    /// The Scene view only records the target: the host owns the camera there.
    fn apply_script_camera(&mut self) {
        if let Some(latest) = self.sim.latest_script_camera() {
            self.last_play_camera = Some(latest);
        }
        if !self.play_view {
            return;
        }
        let Some(drawn) = self.sim.draw_script_camera() else {
            return;
        };
        if let Some((camera, fit)) = self.camera.retarget(drawn.center, drawn.zoom) {
            self.view.set_camera(camera, fit);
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

    /// Replace the authoring world with the nodes of one scene file (prefabs
    /// resolve against an empty library, so a prefab node loads as an empty
    /// node with a warning). The new world is built first and swapped in only
    /// when the file loads; on failure the current world is untouched. The
    /// visibility mask carries over to the new world.
    ///
    /// The new world is a document: no script is evaluated on it. An open
    /// project script stays the current source and is re-validated in a
    /// sandbox against the new document; a failure leaves the scene loaded
    /// and reports a soft warning.
    /// Returns `{"ok":true,"nodes":<n>,"warnings":[…]}` or
    /// `{"ok":false,"error":"…"}` — never throws.
    pub fn load_scene(&mut self, json: &str) -> String {
        if let Err(err) = self.require_authoring("load_scene") {
            return play_failure_json(&PlayFailure {
                ok: false,
                error: err.as_string().unwrap_or_default(),
            });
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
            Err(err) => return inspect::load_error_json(&err),
        };
        let (engine, mut report) = match EngineWorld::from_scene_document(file, seed, mask) {
            Ok(assembled) => assembled,
            Err(err) => return inspect::load_error_json(&err),
        };
        // The load succeeded: the old document is gone, and the new one never
        // runs a script.
        self.sim = AppSim::without_script(engine);
        self.ui.reset();
        self.reset_ui_input();
        self.selected = None;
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
        inspect::load_report_json(&report)
    }

    /// Replace the authoring world with the built-in boot world (the boot
    /// scene document, no script context); the visibility mask carries over.
    /// The boot script is validated in a sandbox like a project script.
    /// Refused while a play session runs.
    pub fn reset_scene(&mut self) -> Result<(), JsValue> {
        self.require_authoring("reset_scene")?;
        let mask = self.sim.engine.borrow().layer_mask();
        let (engine, _report) =
            EngineWorld::from_scene_document(session::boot_document(), DEFAULT_SEED, mask)
                .map_err(|error| {
                    JsValue::from_str(&format!("the boot scene does not load: {error}"))
                })?;
        self.sim = AppSim::without_script(engine);
        self.script = ScriptSource::Boot;
        self.ui.reset();
        self.reset_ui_input();
        self.selected = None;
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
    pub fn set_script(&mut self, src: &str) -> Result<(), JsValue> {
        self.require_authoring("set_script")?;
        if let Err(error) = limits::check_script_source(src) {
            self.script_error = Some(error.clone());
            return Err(JsValue::from_str(&error));
        }
        // The record follows the source the host holds: a refused source
        // leaves it describing the held one, and only its text is the red line.
        let (check, error) = session::adopt(self.validate_script(src), &self.script_check);
        self.script_error = error.clone();
        match error {
            Some(error) => Err(JsValue::from_str(&error)),
            None => {
                self.script_check = check;
                self.script = ScriptSource::Project(src.to_owned());
                self.script_applies += 1;
                Ok(())
            }
        }
    }

    /// Validate `src` against the document the authoring world exports, in a
    /// throwaway sandbox world (see [`crate::session`]). The authoring world
    /// is only read; the sandbox and its VM are dropped before this returns.
    fn validate_script(&self, src: &str) -> ScriptCheck {
        let engine = self.sim.engine.borrow();
        session::check_world(&engine, &self.registry, src)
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
        let results = match &mut self.audio_sink {
            HostAudioSink::Web(sink) => sink.take_decodes(),
            HostAudioSink::Silent(_) => Vec::new(),
        };
        for result in results {
            match result.error {
                None => {
                    if let Err(reason) = self.audio.register_decoded(result.clip, result.seconds) {
                        web_sys::console::error_1(
                            &format!("[audio] clip {} discarded: {reason}", result.clip.0).into(),
                        );
                    }
                }
                Some(error) => {
                    self.audio.decode_failed(result.clip);
                    web_sys::console::error_1(
                        &format!("[audio] clip {} failed to decode: {error}", result.clip.0).into(),
                    );
                }
            }
        }
    }

    /// Start a play session. The authoring document is exported and a fresh
    /// session world is assembled from it at the authoring seed and visibility
    /// mask; the host then runs that world in a fresh script context that
    /// evaluates the same script source without calling `init` (the document
    /// already composed the world). Per-entity digests of the authoring world,
    /// the renderer's GPU counts and the number of texture assets holding a
    /// slot are taken now, for `exit_play` to reconcile against.
    /// Nothing is journaled here: a session is the host's transient state. The
    /// host selection is cleared (it named an entity of the parked world).
    ///
    /// Every session is assembled from the current authoring document: a
    /// session that exited before leaves nothing behind to resume, and
    /// entities the authoring world generated at runtime have no document row
    /// and never enter a session.
    ///
    /// `preview` makes it a UI preview session: the same world and callbacks
    /// with the save surface refusing (`engine.save.store` / `load` answer
    /// `false`, `list` an empty table, each counted; see
    /// [`EngineHost::script_report`]). Nothing else forks — the frame, the
    /// drains and the slot re-push are the Play ones.
    ///
    /// The host's prefs table (the last one [`EngineHost::sync_prefs`]
    /// installed) is put in place before the session script's top level runs.
    ///
    /// Returns `{"ok":true,"entities":<n>,"warnings":[…]}` — the session
    /// world's audited entity count and the ten-thousand-entity warning — or
    /// `{"ok":false,"error":"…"}` when a session already runs or the authoring
    /// document cannot be hashed, exported or assembled. A refusal leaves the
    /// world untouched. Never throws.
    pub fn enter_play(&mut self, preview: bool) -> String {
        if self.parked.is_some() {
            return play_failure_json(&PlayFailure {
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
                    return play_failure_json(&PlayFailure {
                        ok: false,
                        error: format!("the authoring world does not hash: {error}"),
                    })
                }
            }
        };
        // The session world is assembled from the exported document, not
        // copied from the authoring world: only document nodes enter, and its
        // script top level runs on a world that was never edited in place.
        let world = match session::session_world(
            &self.sim.engine.borrow(),
            &self.registry,
            self.clips.sprite_keys(),
        ) {
            Ok(world) => world,
            Err(error) => {
                return play_failure_json(&PlayFailure { ok: false, error });
            }
        };
        // The audited count describes the world the session runs, the same
        // metric the entry digests use; an entity the authoring world
        // generated at runtime has no document row and is not in it.
        let entities = entity_hashes(world.world()).map_or(entry.len(), |hashes| hashes.len());
        let swarm_members = world.swarm_member_count();
        let warnings = enter_warnings(entities, swarm_members);
        let gpu = self.view.gpu_counts();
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
            entry,
            gpu,
            textures,
            text_atlas,
            camera,
        });
        // Recorded only once the session stands: a refused entry leaves the
        // host in the authoring state it was in, preview flag included.
        self.ui_preview = preview;
        // Every session starts in the Game view with no recorded target: the
        // authoring camera is restored on exit, never resumed from here.
        self.play_view = true;
        self.last_play_camera = None;
        self.reset_ui_input();
        self.selected = None;
        self.fx = Some(FxState::new(session_seed));
        self.scale = Some(ScaleState::new(session_seed));
        // The audio policy starts from the session seed; every voice is new.
        let session_tick = self.sim.engine.borrow().sim_tick().tick;
        self.audio.begin_session(session_seed, session_tick);
        self.apply_texture_slots();
        self.apply_clip_table();
        play_enter_json(&PlayEnter {
            ok: true,
            entities,
            warnings,
        })
    }

    /// End the play session. The play simulation is dropped and the parked
    /// authoring simulation is swapped back in — whatever the reconciliation
    /// says, the host never keeps showing the session world. Then the
    /// authoring world's per-entity digests and the renderer's GPU counts are
    /// compared with the readings taken on entry.
    ///
    /// A session may upload textures through the host, and those objects are
    /// legitimately new: the entry reading is shifted by the host's net upload
    /// count before the comparison, so one texture, view, sampler and bind
    /// group per new asset reconcile while every other difference still fails.
    ///
    /// The session world is dropped whole and its panel layer with it: the
    /// authoring view starts from an empty tree at the current scale, and the
    /// next session is assembled from the authoring document again, so no
    /// session state outlives Stop. A UI preview session's flag and refusal
    /// counts end with it.
    ///
    /// Returns `{"ok":true,"entities":<n>,"gpu_enter":{…},"gpu_exit":{…}}` —
    /// `gpu_enter` is the shifted entry reading — or `{"ok":false,"error":"…"}`
    /// when no session runs, an entity's state differs from the entry reading,
    /// or a GPU count moved. The host selection is cleared. Never throws.
    pub fn exit_play(&mut self) -> String {
        let Some(parked) = self.parked.take() else {
            return play_failure_json(&PlayFailure {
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
        self.audio.end_session(&mut self.audio_sink);
        self.sim = parked.sim;
        // Keys held in the play session (or before it) do not survive Stop.
        self.sim.engine.borrow_mut().clear_input();
        // The authoring document has no script-built tree: the panel layer is
        // a fresh empty tree, at the scale the host last set.
        self.ui.reset();
        self.reset_ui_input();
        self.selected = None;
        self.apply_texture_slots();
        self.apply_clip_table();
        // The session owned the camera while it ran; the authoring view comes
        // back exactly as it was, renderer included (the editor's doc-camera
        // push cache still holds this value, so it will not re-push). The
        // session's view choice and script target do not outlive it.
        self.play_view = true;
        self.last_play_camera = None;
        self.camera.restore(parked.camera);
        if let Some((camera, fit)) = parked.camera {
            self.view.set_camera(camera, fit);
        }
        // The exit reading is taken once the play simulation is gone.
        let exit_gpu = self.view.gpu_counts();
        // No release path exists yet, so the net can only grow today; the
        // signed difference keeps a future release path from underflowing.
        // A glyph page created inside the session is one more texture-class
        // upload: its texture, view, sampler and bind group are the same
        // objects a finished texture upload creates.
        let atlas_created = i64::from(self.text.has_page() && !parked.text_atlas);
        let net_uploads =
            i64::from(self.textures.bound_count()) - i64::from(parked.textures) + atlas_created;
        let expected_enter = shift_for_uploads(parked.gpu, net_uploads);
        let reconciled = entity_hashes(self.sim.engine.borrow().world())
            .map_err(|error| PlayFailure {
                ok: false,
                error: format!("the authoring world does not hash after the play session: {error}"),
            })
            .and_then(|after| reconcile_play_exit(&parked.entry, &after, expected_enter, exit_gpu));
        match reconciled {
            Ok(exit) => play_exit_json(&exit),
            Err(failure) => play_failure_json(&failure),
        }
    }

    /// The current world as scene-file text (pretty JSON plus a trailing
    /// newline): the document it was loaded from with every authoring edit
    /// written back, or an empty document for a world that never loaded one.
    /// The export is pure; the editor commits it through `commit_scene_save`
    /// only after the file write succeeds. A failure is its English text;
    /// document content never throws. Refused while a play session runs (the
    /// session world is not the document).
    pub fn save_scene(&self) -> Result<String, JsValue> {
        self.require_authoring("save_scene")?;
        self.sim
            .engine
            .borrow()
            .export_scene_text(&self.registry)
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Commit one exported document as the new export base. The editor calls
    /// this after the file write succeeds, so a failed write leaves the undo
    /// history intact. A malformed text is its English error; content never
    /// throws.
    pub fn commit_scene_save(&mut self, text: &str) -> Result<(), JsValue> {
        self.require_authoring("commit_scene_save")?;
        self.sim
            .engine
            .borrow_mut()
            .commit_scene_text(text)
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.view.resize(width, height);
    }

    /// Set the world rectangle the viewport shows and the surface-pixel rectangle
    /// it is drawn into (letterbox), in the same pixel space as `resize`.
    // Eight flat numbers on purpose: this is the wasm-bindgen surface the host
    // application calls (one world rectangle, one letterbox rectangle).
    #[allow(clippy::too_many_arguments)]
    pub fn set_view(
        &mut self,
        world_left: f32,
        world_top: f32,
        world_width: f32,
        world_height: f32,
        surface_x: f32,
        surface_y: f32,
        surface_width: f32,
        surface_height: f32,
    ) {
        self.view.set_view(
            world_left,
            world_top,
            world_width,
            world_height,
            surface_x,
            surface_y,
            surface_width,
            surface_height,
        );
    }

    /// Choose which camera the viewport shows while a play session runs:
    /// `true` is the session (Game) view, where the running script owns the
    /// camera, and `false` is the Scene view, where the host sets it through
    /// [`EngineHost::set_camera`]. Outside a play session the call is a no-op:
    /// the authoring view has one camera. Switching to Game re-applies the
    /// last target the session script queued, when it recorded one.
    pub fn set_play_view(&mut self, game: bool) {
        if self.parked.is_none() {
            return;
        }
        self.play_view = game;
        if !game {
            return;
        }
        let drawn = self.sim.draw_script_camera().or(self.last_play_camera);
        let Some(drawn) = drawn else {
            return;
        };
        if let Some((camera, fit)) = self.camera.retarget(drawn.center, drawn.zoom) {
            self.view.set_camera(camera, fit);
        }
    }

    /// Draw through a camera: centre, zoom, rotation (radians), the logical
    /// design viewport and the fit mode (`0` contain, `1` cover). A
    /// non-finite or non-positive value, or an unknown fit, is ignored: the
    /// last valid camera stays (a bad host value must not blank the viewport).
    /// While a session runs in the Game view the script owns the camera, so
    /// this call is ignored; the authoring and Scene views keep it.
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
    ) {
        if self.parked.is_some() && self.play_view {
            return;
        }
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
            self.view.set_camera(camera, fit);
        }
    }

    /// Convert a surface pixel to a world point through the last valid
    /// camera, in the same pixel space as `resize`. Returns `[x, y]`, or
    /// `null` without a camera, for an invalid surface, or outside the frame
    /// (a letterbox bar, or beyond a cover crop).
    pub fn screen_to_world(
        &self,
        x: f32,
        y: f32,
        surface_width: f32,
        surface_height: f32,
    ) -> JsValue {
        match self
            .camera
            .screen_to_world(Vec2::new(x, y), Vec2::new(surface_width, surface_height))
        {
            Some(point) => to_js(&[point.x, point.y]).unwrap_or(JsValue::NULL),
            None => JsValue::NULL,
        }
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        // The policy's pause gate and the loop suspensions follow the
        // document; the sink applies the suspend/resume ops at once.
        self.audio.set_paused(paused, &mut self.audio_sink);
    }

    pub fn paused(&self) -> bool {
        self.paused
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

    /// Determinism probe for the smoke test: runs `scenario` on a private
    /// simulation and returns `{ scenario, seed, ticks, checkpoints: [{ tick, hash }] }`.
    /// `scenario` 0 = `engine_10k`, 1 = `script_boot` (a single checkpoint at
    /// `ticks`), 2 = `engine_anim` (a checkpoint at each of its pinned ticks).
    /// Bad arguments are rejected with a descriptive error, never saturate.
    pub fn det_probe(&self, scenario: u32, seed: f64, ticks: f64) -> Result<JsValue, JsValue> {
        if !(seed.is_finite()
            && seed >= 0.0
            && seed.fract() == 0.0
            && seed <= 9_007_199_254_740_992.0)
        {
            return Err(JsValue::from_str(&format!(
                "det_probe: seed must be a non-negative integer <= 2^53, got {seed}"
            )));
        }
        if !(ticks.fract() == 0.0 && ticks >= 1.0 && ticks <= f64::from(MAX_PROBE_TICKS)) {
            return Err(JsValue::from_str(&format!(
                "det_probe: ticks must be an integer in 1..={MAX_PROBE_TICKS}, got {ticks}"
            )));
        }
        match scenario {
            0..=2 => {}
            other => {
                return Err(JsValue::from_str(&format!(
                    "det_probe: unknown scenario {other}"
                )))
            }
        }

        // The ranges above are validated, so these conversions are exact.
        let seed = seed as u64;
        let ticks = ticks as u32;
        let hash_failed = |e: colina_engine::StateHashError| {
            JsValue::from_str(&format!("det_probe: state hash failed: {e}"))
        };
        let checkpoints: Vec<(u32, String)> = if scenario == 0 {
            engine_10k(seed, ticks)
                .map_err(hash_failed)?
                .into_iter()
                .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
                .collect()
        } else if scenario == 1 {
            // Scenario 1 boots a second private AppSim — another QuickJS
            // runtime — inside this wasm instance. That is deliberate: the
            // probe must not disturb the host session that is already running.
            let digest = script_boot(seed, ticks).map_err(hash_failed)?;
            vec![(ticks, digest.to_hex())]
        } else {
            engine_anim(seed, ticks)
                .map_err(hash_failed)?
                .into_iter()
                .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
                .collect()
        };

        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
        };
        set("scenario", JsValue::from_f64(f64::from(scenario)));
        set("seed", JsValue::from_f64(seed as f64));
        set("ticks", JsValue::from_f64(f64::from(ticks)));
        let list = js_sys::Array::new();
        for (tick, hash) in checkpoints {
            let checkpoint = js_sys::Object::new();
            let set = |k: &str, v: JsValue| {
                let _ = js_sys::Reflect::set(&checkpoint, &JsValue::from_str(k), &v);
            };
            set("tick", JsValue::from_f64(f64::from(tick)));
            set("hash", JsValue::from_str(&hash));
            list.push(&checkpoint);
        }
        set("checkpoints", list.into());
        Ok(obj.into())
    }

    /// Evaluate a snippet in the running session's QuickJS context
    /// (`engine.*` available). Only a play session has a script context: in
    /// the authoring view the call is refused with one line of English.
    /// Tooling surface: errors surface to the caller but do not count toward
    /// the script fuse; success resets it (hot-swap recovery). A source over
    /// the `set_script` cap is refused and leaves the context untouched.
    pub fn eval(&mut self, src: &str) -> Result<(), JsValue> {
        if self.parked.is_none() {
            return Err(JsValue::from_str(
                "eval: enter Play first; the authoring document has no script context",
            ));
        }
        limits::eval_script(&mut self.sim, src).map_err(|msg: String| JsValue::from_str(&msg))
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

    /// Bulk column-store snapshot (dual-channel data path): copy whole columns out in one
    /// call — `{gen, count, x: Float64Array, y: Float64Array, width: Float32Array,
    /// height: Float32Array, team: Uint8Array, texture: Uint32Array, uv: Float32Array
    /// (4 per row)}` — for the host scene views/charts and the asset gates; on
    /// demand, not per frame (in-frame render uses the wasm-internal path).
    pub fn soa_snapshot(&mut self) -> JsValue {
        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
        };
        let sim = &mut self.sim;
        sim.with_sprite_columns(|cols| {
            let n = cols.width.len();
            set("count", JsValue::from_f64(n as f64));
            set("gen", JsValue::from_f64(cols.generation as f64));
            // view (zero-copy) + set (one memcpy in the JS engine) = stable snapshot, no per-element traffic
            // unsafe-reason: typed-array view dangling guard — window protocol: cols slices live inside
            // the closure, no wasm memory growth in the window (JS-side allocs only), set copies at once
            let (x, y, width, height, team, texture) = unsafe {
                let xv = js_sys::Float64Array::view(cols.x);
                let x = js_sys::Float64Array::new_with_length(n as u32);
                x.set(&xv, 0);
                let yv = js_sys::Float64Array::view(cols.y);
                let y = js_sys::Float64Array::new_with_length(n as u32);
                y.set(&yv, 0);
                let wv = js_sys::Float32Array::view(cols.width);
                let width = js_sys::Float32Array::new_with_length(n as u32);
                width.set(&wv, 0);
                let hv = js_sys::Float32Array::view(cols.height);
                let height = js_sys::Float32Array::new_with_length(n as u32);
                height.set(&hv, 0);
                let tv = js_sys::Uint8Array::view(cols.team);
                let team = js_sys::Uint8Array::new_with_length(n as u32);
                team.set(&tv, 0);
                let tlen = cols.texture.len().min(n);
                let uv = js_sys::Uint32Array::view(&cols.texture[..tlen]);
                let texture = js_sys::Uint32Array::new_with_length(tlen as u32);
                texture.set(&uv, 0);
                (x, y, width, height, team, texture)
            };
            let mut uv = vec![0f32; n * 4];
            for (row, rect) in cols.uv.iter().take(n).enumerate() {
                uv[row * 4..row * 4 + 4].copy_from_slice(rect);
            }
            set("x", x.into());
            set("y", y.into());
            set("width", width.into());
            set("height", height.into());
            set("team", team.into());
            set("texture", texture.into());
            set("uv", js_sys::Float32Array::from(uv.as_slice()).into());
        });
        obj.into()
    }

    /// Take the script's save requests since the last call, oldest first:
    /// `[{type:"store",slot,label,bytes:Uint8Array} | {type:"load",slot}]`.
    /// The editor writes a store through the main process and fetches a load's
    /// bytes the same way; the host never touches the disk.
    pub fn drain_save_requests(&mut self) -> JsValue {
        self.absorb_save_requests();
        let requests: Vec<SaveRequest> = std::mem::take(&mut self.save_requests);
        let array = js_sys::Array::new();
        for request in &requests {
            array.push(&save_request_to_js(request));
        }
        array.into()
    }

    /// Hand the bytes the editor read for `slot` to the simulation. The
    /// binding decodes the container and checks the script digest; only a
    /// clean pair is applied at the next tick boundary, and every failure is
    /// red text with the world untouched. `false` = refused (already logged).
    pub fn deliver_save_bytes(&mut self, slot: u32, bytes: Vec<u8>) -> bool {
        self.sim.deliver_save_bytes(slot, &bytes)
    }

    /// Replace the host's save slot table (the display cache behind
    /// `engine.save.list`): `[{slot,label}]`, as the main process confirmed
    /// write acks. Malformed input is an English throw and leaves the table.
    pub fn sync_save_slots(&mut self, slots: JsValue) -> Result<(), JsValue> {
        let rows: Vec<SaveSlotJs> = serde_wasm_bindgen::from_value(slots)
            .map_err(|error| JsValue::from_str(&format!("sync_save_slots: {error}")))?;
        let mut table: Vec<SaveSlotInfo> = rows
            .into_iter()
            .map(|row| SaveSlotInfo {
                slot: row.slot,
                label: row.label,
            })
            .collect();
        table.sort_by_key(|entry| entry.slot);
        self.sim.set_save_slots(&table);
        self.save_slots = table;
        Ok(())
    }

    /// Take the prefs writes the script queued since the last call, oldest
    /// first: `[{key,value}]` with `value` a boolean, a number or a string.
    /// The rows are also merged into the host's cached table as they leave
    /// (key ascending, the last write per key winning); a play session
    /// installs that table at entry. The host persists each row, then hands
    /// the confirmed table back with [`EngineHost::sync_prefs`].
    pub fn drain_prefs_requests(&mut self) -> JsValue {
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
        let array = js_sys::Array::new();
        for request in &requests {
            array.push(&pref_write_to_js(request));
        }
        array.into()
    }

    /// Replace the host's prefs table: `[{key,value}]` with `value` a boolean,
    /// a number or a string. The host re-checks every row against the
    /// binding's limits (row count, key shape, finite numbers, text length);
    /// a malformed table is an English throw that leaves the cached table and,
    /// while a session runs, the session's table untouched. A valid table
    /// replaces the cache, and a running session's table with it.
    pub fn sync_prefs(&mut self, table: JsValue) -> Result<(), JsValue> {
        let rows: Vec<PrefWriteIn> = serde_wasm_bindgen::from_value(table)
            .map_err(|error| sync_prefs_refusal(&error.to_string()))?;
        if rows.len() > MAX_PREFS_ENTRIES {
            return Err(sync_prefs_refusal(&format!(
                "the table holds {} rows (limit {MAX_PREFS_ENTRIES})",
                rows.len()
            )));
        }
        let mut merged: Vec<PrefWrite> = Vec::with_capacity(rows.len());
        for row in rows {
            let write = checked_pref_write(row).map_err(|reason| sync_prefs_refusal(&reason))?;
            match merged.iter_mut().find(|entry| entry.key == write.key) {
                Some(entry) => entry.value = write.value,
                None => merged.push(write),
            }
        }
        merged.sort_by(|a, b| a.key.cmp(&b.key));
        self.prefs_table = merged;
        if self.parked.is_some() {
            self.sim.set_prefs_table(&self.prefs_table);
        }
        Ok(())
    }

    /// Take the `engine.log` lines the script wrote since the last call,
    /// oldest first. Hosts without a stdout show them from here.
    pub fn drain_logs(&mut self) -> Vec<String> {
        self.sim.drain_script_log()
    }

    /// Take the `engine.warn` lines the script wrote since the last call,
    /// oldest first. They never count toward the script fuse and stay out of
    /// the log queue.
    pub fn drain_warnings(&mut self) -> Vec<String> {
        self.sim.drain_script_warnings()
    }

    /// Snapshot for host statistics displays, as a JS object shaped like
    /// `StatsPayload`: counters, script state, the time controls, whether a
    /// play session runs, and the renderer's live GPU objects. Never throws;
    /// a payload that cannot be serialized degrades to an empty object.
    ///
    /// The script readings follow the active context: a play session reads
    /// its live VM; the authoring view reads the last sandbox validation,
    /// because the document world runs no script. The per-frame meters are
    /// zero while authoring.
    pub fn stats(&self) -> JsValue {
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
        let payload = StatsPayload {
            entities: engine.entity_count() as f64,
            monsters: engine.count_monsters() as f64,
            players: engine.count_players() as f64,
            sprites: engine.sprites().len() as f64,
            visible: self.view.visible_sprites() as f64,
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
            gpu: self.view.gpu_counts(),
        };
        to_js(&payload).unwrap_or_else(|| js_sys::Object::new().into())
    }
}
