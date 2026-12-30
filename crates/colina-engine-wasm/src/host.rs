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

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::World;
use colina_asset::{
    bake_pack_from, bake_texture, new_guid, write_meta, AssetMeta, PackMemberInput,
    TextureFilterSetting,
};
use colina_engine::components::Team;
use colina_engine::identity::{EntityHandle, EntityId};
use colina_engine::inspect;
use colina_engine::pick::resolve_handle;
use colina_engine::play::{
    play_enter_json, play_exit_json, play_failure_json, reconcile_play_exit, PlayFailure,
};
use colina_engine::scene::{PrefabLibrary, PrefabStore};
use colina_engine::transform::propagate_transforms;
use colina_engine::{
    apply_overrides_to_prefab, engine_10k, engine_anim, ensure_prefab_entry, entity_hashes,
    is_prefab_component_locked, is_prefab_internal, prefab_text, variant_prefab_text, ApplyLeaf,
    AssetGuid, EditError, EngineWorld, EntitySnapshot, LocalTransform, NewNode, OverlayQuad,
    SceneAsset, SceneNodeMeta, ScriptApi, SnapshotPayload, SpriteTexture, StructureRev,
};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use colina_binding::app::{PrefValue, PrefWrite, SaveRequest, SaveSlotInfo};
use colina_binding::script_boot;

use crate::field_value::{to_field_value, to_user_value, LeafInput};
use crate::renderer::{BackendChoice, CanvasRenderer};
use crate::web_audio::{HostAudioSink, WebAudioSink};
use colina_host::{shift_for_uploads, FrameHooks, PrefWriteIn, Runtime, Services, SessionReadings};

/// `team` value the renderer paints as the selection ring.
const SELECTION_TEAM: u8 = 2;
/// The probe runs synchronously on the page's main thread, so the caller-supplied
/// tick count must be bounded.
const MAX_PROBE_TICKS: u32 = 4_096;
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

/// One entity handle in the two-slot shape the host's method arguments take:
/// exactly one of `local_id` / `entity_id` is set.
#[derive(Serialize)]
struct HandleSlots {
    local_id: Option<u32>,
    entity_id: Option<EntityId>,
}

impl HandleSlots {
    fn new(handle: EntityHandle) -> Self {
        match handle {
            EntityHandle::Local(id) => Self {
                local_id: Some(id),
                entity_id: None,
            },
            EntityHandle::Runtime(id) => Self {
                local_id: None,
                entity_id: Some(id),
            },
        }
    }
}

/// One layer as JS reads it: the owning Tilemap's handle, layer kind
/// (`"tile"`, `"terrain"` or `"collision"`), map dimensions, canonical RLE
/// cells (`null` when the engine dropped them), the display tiles now baked
/// for the layer and the Tilemap's cell-space transform matrix (`null` when
/// non-finite or singular).
#[derive(Serialize)]
struct TileLayerPayload<'a> {
    map: HandleSlots,
    kind: &'a str,
    width: u32,
    height: u32,
    tile_size: u32,
    cells: Option<&'a str>,
    derived: u32,
    matrix: Option<[f32; 6]>,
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

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
pub struct EngineHost {
    runtime: Runtime,
    view: CanvasRenderer,
    selected: Option<Entity>,
    /// Draw the engine's selection ring under the selected sprite. On by
    /// default for plain hosts; the editor turns it off and paints its own
    /// selection chrome. Display state, never part of a world.
    selection_ring: bool,
    /// Which camera the viewport shows while a play session runs: `true` is
    /// the session (Game) view, where the running script owns the camera;
    /// `false` is the Scene view, where the host sets it. Always `true`
    /// outside a session.
    play_view: bool,
    /// The readings the running session started from; exit reconciles against them.
    session: Option<SessionReadings>,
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

/// The browser's platform services for the shared runtime.
struct WebServices;

impl Services for WebServices {
    fn now_ms(&self) -> f64 {
        js_sys::Date::now()
    }

    fn sim_clock(&self) -> Box<dyn FnMut() -> f64> {
        performance_clock()
    }

    fn error(&self, line: &str) {
        web_sys::console::error_1(&line.into());
    }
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
    let runtime = Runtime::new(
        Box::new(WebServices),
        match WebAudioSink::new() {
            Ok(sink) => {
                sink.install_listeners();
                Box::new(HostAudioSink::Web(sink))
            }
            Err(_) => Box::new(HostAudioSink::Silent(colina_audio::SilentSink::new())),
        },
    );
    Ok(EngineHost {
        runtime,
        view,
        selected: None,
        selection_ring: true,
        play_view: true,
        session: None,
    })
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

/// Optional handle argument: both slots `None` is a root (`Ok(None)`), exactly
/// one slot names the handle, and setting both slots is refused.
fn optional_handle(
    local_id: Option<u32>,
    entity_id: Option<u64>,
) -> Result<Option<EntityHandle>, JsValue> {
    match (local_id, entity_id) {
        (None, None) => Ok(None),
        _ => required_handle(local_id, entity_id).map(Some),
    }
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

/// Refusal shared by every authoring call that would change prefab-owned
/// structure or components in the open scene.
const PREFAB_STRUCTURE_READ_ONLY: &str =
    "prefab node structure is read-only; open the prefab asset";

fn prefab_refusal() -> JsValue {
    JsValue::from_str(PREFAB_STRUCTURE_READ_ONLY)
}

/// Whether `handle` resolves to a live prefab-internal node in `world`.
fn handle_is_prefab_internal(world: &World, handle: EntityHandle) -> bool {
    resolve_handle(world, handle).is_some_and(|entity| is_prefab_internal(world, entity))
}

/// Whether `handle` resolves to a live entity whose component set the prefab
/// owns (an internal node or an instance root).
fn handle_is_prefab_component_locked(world: &World, handle: EntityHandle) -> bool {
    resolve_handle(world, handle).is_some_and(|entity| is_prefab_component_locked(world, entity))
}

/// The prefab node behind `entity`: the prefab root for an instance row or
/// the declaring node for a prefab-internal node.
fn prefab_baseline_components(
    world: &World,
    entity: Entity,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let meta = world.get::<SceneNodeMeta>(entity)?;
    let store = world.get_resource::<PrefabStore>()?;
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    let node = if meta.source_asset == scene_asset {
        let guid = meta.instance_of?;
        store
            .library
            .get(guid)?
            .nodes
            .iter()
            .find(|node| node.parent.is_none())?
    } else {
        store
            .library
            .get(meta.source_asset)?
            .nodes
            .iter()
            .find(|node| node.id == meta.source_id)?
    };
    Some(node.components.clone())
}

/// Whether the node's prefab baseline already declares `schema.field` in a
/// well-formed `UserFields` block; only existing leaves may be written on an
/// instance.
fn prefab_baseline_allows_user_field(
    world: &World,
    entity: Entity,
    schema: &str,
    field: &str,
) -> bool {
    use colina_engine::user::{
        MAX_ENTITY_SCHEMAS, MAX_USER_FIELDS, MAX_USER_NAME_BYTES, MAX_USER_STRING_BYTES,
    };

    let Some(components) = prefab_baseline_components(world, entity) else {
        return false;
    };
    let Some(schemas) = components
        .get("UserFields")
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    if schemas.len() > MAX_ENTITY_SCHEMAS {
        return false;
    }
    let valid_name = |name: &str| !name.is_empty() && name.len() <= MAX_USER_NAME_BYTES;
    let mut found = false;
    for (schema_key, fields) in schemas {
        if !valid_name(schema_key) {
            return false;
        }
        let Some(fields) = fields.as_object() else {
            return false;
        };
        if fields.len() > MAX_USER_FIELDS {
            return false;
        }
        for (field_key, value) in fields {
            if !valid_name(field_key) {
                return false;
            }
            let valid_value = match value {
                serde_json::Value::Bool(_) => true,
                serde_json::Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
                serde_json::Value::String(text) => text.len() <= MAX_USER_STRING_BYTES,
                _ => false,
            };
            if !valid_value {
                return false;
            }
            if schema_key == schema && field_key == field {
                found = true;
            }
        }
    }
    found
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
        let Self {
            runtime,
            view,
            selected,
            selection_ring,
            play_view,
            session: _,
        } = self;
        let selection_ring = *selection_ring;
        let mut overlay = |engine: &EngineWorld, alpha: f32| -> Option<OverlayQuad> {
            let entity = (*selected)?;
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
                    Some(OverlayQuad {
                        x,
                        y,
                        linear: engine.global_linear(entity).unwrap_or_default(),
                        size: Vec2::new(snap.width * 1.9, snap.height * 1.9),
                        team: SELECTION_TEAM,
                    })
                }
                // A node without a sprite has no ring to draw but stays selected.
                Some(_) => None,
                None => {
                    *selected = None;
                    None
                }
            }
        };
        runtime
            .frame(
                dt,
                view,
                FrameHooks {
                    follow_script_camera: *play_view,
                    overlay: &mut overlay,
                },
            )
            .map_err(|err| JsValue::from_str(&err))
    }

    /// Hit-test a world-space point and make the result the current selection.
    /// Returns the selection snapshot, or `null` when nothing is under the cursor.
    pub fn pick_at(&mut self, x: f32, y: f32) -> JsValue {
        let (hit, snap) = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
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
        let engine = self.runtime.sim().engine.borrow();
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
        let engine = self.runtime.sim().engine.borrow();
        inspect::entity_components_json(engine.world(), self.runtime.registry(), handle)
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
        let engine = self.runtime.sim().engine.borrow();
        engine.user_fields(handle).map(inspect::user_fields_json)
    }

    /// Prefab ownership and override state of the entity behind a handle, as
    /// JSON text (`EntityPrefabState`). The authoring world's own store is the
    /// one library after a live prefab merge. Refused while a play session
    /// runs; an unresolved handle is English error text.
    pub fn entity_prefab_state(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<String, JsValue> {
        self.runtime
            .require_authoring("entity_prefab_state")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let engine = self.runtime.sim().engine.borrow();
        let state = engine
            .entity_prefab_state(self.runtime.registry(), handle)
            .map_err(|error| JsValue::from_str(&error))?;
        serde_json::to_string(&state).map_err(|error| {
            JsValue::from_str(&format!(
                "entity_prefab_state: cannot serialize state: {error}"
            ))
        })
    }

    /// Apply one set of property overrides to `.prefab` document text and
    /// return the rewritten text. Pure: reads no file and leaves the world
    /// untouched. The host's current prefab library snapshot is passed so a
    /// nested prefab row can be verified and written. `guid` names the prefab
    /// document being rewritten; `leaves_json` is an array of apply leaves
    /// (an extra `handle` field from the Inspector rows is ignored). A
    /// malformed document or payload, a non-prefab document, an unknown node,
    /// a stale baseline or a bad leaf value is English error text.
    pub fn apply_prefab_text(
        &self,
        base_text: &str,
        guid: &str,
        leaves_json: &str,
    ) -> Result<String, JsValue> {
        let prefab_guid = parse_guid(guid)?;
        let leaves: Vec<ApplyLeaf> = serde_json::from_str(leaves_json).map_err(|error| {
            JsValue::from_str(&format!(
                "apply_prefab_text: invalid overrides payload: {error}"
            ))
        })?;
        let library = self.runtime.prefab_library_snapshot();
        apply_overrides_to_prefab(base_text, prefab_guid, &leaves, Some(&library))
            .map_err(|error| JsValue::from_str(&error.to_string()))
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
            let engine = self.runtime.sim().engine.borrow();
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
    /// display columns untouched. Refused while a play session runs. A prefab
    /// leaf the scene export would not carry (a locked source-row component, a
    /// degraded baseline component, a nested or placeholder node) is refused
    /// after the existing `SceneNode` internal-node check; `SceneNode` row
    /// attributes stay writable on instance roots and placeholders.
    pub fn set_component_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("set_component_field")
            .map_err(|error| JsValue::from_str(&error))?;
        if component == "SceneNode" {
            let blocked = {
                let engine = self.runtime.sim().engine.borrow();
                handle_from_args(local_id, entity_id)
                    .is_some_and(|handle| handle_is_prefab_internal(engine.world(), handle))
            };
            if blocked {
                return Err(prefab_refusal());
            }
        } else {
            let locked = {
                let engine = self.runtime.sim().engine.borrow();
                let registry = self.runtime.registry();
                handle_from_args(local_id, entity_id).is_some_and(|handle| {
                    resolve_handle(engine.world(), handle).is_some_and(|entity| {
                        engine.prefab_field_locked(registry, entity, component, field)
                    })
                })
            };
            if locked {
                return Err(prefab_refusal());
            }
        }
        self.write_component_field(local_id, entity_id, component, field, value)
    }

    /// Write one field of a user component on the entity behind a handle. The
    /// JS value's shape picks the kind (number / boolean / string); the name,
    /// value and count bounds are the engine data plane's, so a refused write
    /// changes nothing and reads as English text. Refused while a play session
    /// runs, like every authoring edit. Prefab-locked user leaves are refused
    /// like component fields.
    pub fn set_user_field(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        schema: &str,
        field: &str,
        value: &JsValue,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("set_user_field")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let user_leaf = format!("{schema}.{field}");
        let blocked = {
            let engine = self.runtime.sim().engine.borrow();
            let registry = self.runtime.registry();
            let world = engine.world();
            resolve_handle(world, handle).is_some_and(|entity| {
                (is_prefab_component_locked(world, entity)
                    && !prefab_baseline_allows_user_field(world, entity, schema, field))
                    || engine.prefab_field_locked(registry, entity, "UserFields", &user_leaf)
            })
        };
        if blocked {
            return Err(prefab_refusal());
        }
        let value =
            to_user_value(leaf_input(value)).map_err(|message| JsValue::from_str(&message))?;
        let outcome = self
            .runtime
            .sim()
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
        self.runtime
            .require_authoring("set_user_block")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        {
            let engine = self.runtime.sim().engine.borrow();
            if handle_is_prefab_component_locked(engine.world(), handle) {
                return Err(prefab_refusal());
            }
        }
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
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
        self.runtime
            .require_authoring("remove_user_block")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        {
            let engine = self.runtime.sim().engine.borrow();
            if handle_is_prefab_component_locked(engine.world(), handle) {
                return Err(prefab_refusal());
            }
        }
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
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
        self.runtime
            .require_play("set_runtime_field")
            .map_err(|error| JsValue::from_str(&error))?;
        self.write_component_field(local_id, entity_id, component, field, value)
    }

    /// Move the entity behind a handle so its world translation becomes
    /// `(x, y)`. The engine computes the parent chain's inverse; a parent with
    /// zero scale (or a missing entity) answers English text and leaves the
    /// world untouched. Refused while a play session runs, and refused for a
    /// prefab leaf whose translation the scene export would drop.
    pub fn set_world_position(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        x: f32,
        y: f32,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("set_world_position")
            .map_err(|error| JsValue::from_str(&error))?;
        let locked = {
            let engine = self.runtime.sim().engine.borrow();
            let registry = self.runtime.registry();
            handle_from_args(local_id, entity_id).is_some_and(|handle| {
                resolve_handle(engine.world(), handle)
                    .is_some_and(|entity| engine.prefab_translation_locked(registry, entity))
            })
        };
        if locked {
            return Err(prefab_refusal());
        }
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
        self.runtime
            .require_play("set_runtime_world_position")
            .map_err(|error| JsValue::from_str(&error))?;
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
            .runtime
            .sim()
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
        self.runtime
            .require_authoring("add_component")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let (sim, registry) = self.runtime.parts_mut();
            sim.engine
                .borrow_mut()
                .add_component(registry, handle, component)
        };
        self.after_edit(outcome)
    }

    /// Remove one attachable component the entity carries.
    pub fn remove_component(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("remove_component")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let (sim, registry) = self.runtime.parts_mut();
            sim.engine
                .borrow_mut()
                .remove_component(registry, handle, component)
        };
        self.after_edit(outcome)
    }

    /// Spawn one generated root node; the handle is its `local:<id>` id and a
    /// prefab expands against the authoring world's library (the host library
    /// when the world has no `PrefabStore`), same as a scene load.
    pub fn spawn_node(&mut self, id: u32, name: &str) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("spawn_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let node = NewNode {
            id,
            name: name.to_owned(),
            prefab: None,
        };
        let library = self.authoring_prefab_library();
        let outcome = self
            .runtime
            .sim()
            .engine
            .borrow_mut()
            .spawn_node(node, &library)
            .map(|_| ());
        self.after_edit(outcome)
    }

    /// Spawn one prefab instance as a new scene row: `local_id` is the new
    /// row's id and `name` its hierarchy name; the instance expands from the
    /// authoring world's library and its root lands at local `(x, y)`. A
    /// `local_id` already in use is refused; idempotency is the journal
    /// reconciler's job before it calls this.
    pub fn spawn_prefab_node(
        &mut self,
        local_id: u32,
        name: &str,
        guid: &str,
        x: f32,
        y: f32,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("spawn_prefab_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let prefab_guid = parse_guid(guid)?;
        if !x.is_finite() || !y.is_finite() {
            return Err(JsValue::from_str(
                "spawn_prefab_node: position must be finite",
            ));
        }
        if local_id == 0 {
            return Err(JsValue::from_str(
                "spawn_prefab_node: node id must be non-zero",
            ));
        }
        let library = self.authoring_prefab_library();
        if library.get(prefab_guid).is_none() {
            return Err(JsValue::from_str(
                "prefab is not loaded in this scene's library; reopen the scene",
            ));
        }
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            let outcome = engine
                .spawn_node(
                    NewNode {
                        id: local_id,
                        name: name.to_owned(),
                        prefab: Some(prefab_guid),
                    },
                    &library,
                )
                .map(|_| ());
            match outcome {
                Ok(()) => {
                    let handle = EntityHandle::Local(local_id);
                    let placed = resolve_handle(engine.world(), handle)
                        .ok_or_else(|| {
                            EditError::Write(
                                "spawn_prefab_node: the spawned root is missing".to_owned(),
                            )
                        })
                        .and_then(|entity| {
                            let mut local = engine
                                .world_mut()
                                .get_mut::<LocalTransform>(entity)
                                .ok_or_else(|| {
                                    EditError::Write(
                                        "spawn_prefab_node: the spawned root has no transform"
                                            .to_owned(),
                                    )
                                })?;
                            local.translation = Vec2::new(x, y);
                            propagate_transforms(engine.world_mut());
                            Ok(())
                        });
                    placed
                }
                Err(error) => Err(error),
            }
        };
        self.after_edit(outcome)
    }

    /// Despawn one live node; its descendants go with it. A selected entity
    /// that disappears is cleared by the next frame's selection-gone check.
    /// Prefab-internal nodes are refused: the prefab asset owns their
    /// structure.
    pub fn despawn_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("despawn_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            if handle_is_prefab_internal(engine.world(), handle) {
                Err(EditError::Write(PREFAB_STRUCTURE_READ_ONLY.to_owned()))
            } else {
                engine.despawn_node(handle)
            }
        };
        self.after_edit(outcome)
    }

    /// Duplicate one live node subtree under the same parent. `root_id` is the
    /// first `local:` id of the copy; the editor takes it from `next_node_id`
    /// once and records it in the journal, so undo/redo reproduces the ids.
    /// The copy expands through the authoring world's prefab library.
    pub fn duplicate_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        root_id: u32,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("duplicate_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let (sim, registry) = self.runtime.parts_mut();
            sim.engine
                .borrow_mut()
                .duplicate_node(registry, handle, root_id)
                .map(|_| ())
        };
        self.after_edit(outcome)
    }

    /// Export one live authoring node subtree as single-root scene-file text
    /// (compact JSON, starting with `{"format":"colina"`). Refused while a
    /// play session runs, for a dead handle and for prefab-internal nodes.
    pub fn export_subtree(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<String, JsValue> {
        self.runtime
            .require_authoring("export_subtree")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let engine = self.runtime.sim().engine.borrow();
        if handle_is_prefab_internal(engine.world(), handle) {
            return Err(prefab_refusal());
        }
        let file = engine
            .export_subtree(self.runtime.registry(), handle)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        file.to_json_string()
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Export one live authoring node subtree as canonical single-root prefab
    /// text (pretty JSON, trailing newline) under `guid`. Pure: reads the
    /// world and never changes it. Refused while a play session runs, for a
    /// dead handle, for prefab-internal nodes and for a bad GUID.
    pub fn export_prefab_text(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        guid: &str,
    ) -> Result<String, JsValue> {
        self.runtime
            .require_authoring("export_prefab_text")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let engine = self.runtime.sim().engine.borrow();
        if handle_is_prefab_internal(engine.world(), handle) {
            return Err(prefab_refusal());
        }
        let file = engine
            .export_subtree(self.runtime.registry(), handle)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        prefab_text(file, parse_guid(guid)?).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Canonical single-root prefab text for a new variant of `base_guid`
    /// (pretty JSON, trailing newline) under its own `guid`: one root node
    /// named `name` that instances the base prefab with no overrides. Pure:
    /// reads no world and writes no file. A bad or nil GUID, an empty name and
    /// a file the prefab gate refuses are English error text.
    pub fn variant_prefab_text(
        &self,
        base_guid: &str,
        name: &str,
        guid: &str,
    ) -> Result<String, JsValue> {
        let base = parse_guid(base_guid)?;
        let own = parse_guid(guid)?;
        variant_prefab_text(base, name, own).map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Add one prefab entry to the authoring scene's [`PrefabStore`] without
    /// replacing an entry already present for the GUID. Returns `true` when
    /// the library gained the entry and `false` when it was already there.
    /// Refused while a play session runs, for a bad GUID, for a scene with no
    /// prefab library, for a bad path or document and for a scene with
    /// placeholder instances of the GUID; a refused call leaves the world
    /// untouched. No entity changes, so nothing is resynced.
    pub fn ensure_authoring_prefab(
        &mut self,
        path: &str,
        guid: &str,
        text: &str,
    ) -> Result<bool, JsValue> {
        self.runtime
            .require_authoring("ensure_authoring_prefab")
            .map_err(|error| JsValue::from_str(&error))?;
        let prefab_guid = parse_guid(guid)?;
        let outcome = {
            let engine = self.runtime.sim().engine.borrow();
            let world = engine.world();
            let Some(store) = world.get_resource::<PrefabStore>() else {
                return Err(JsValue::from_str(
                    "the authoring scene has no prefab library",
                ));
            };
            ensure_prefab_entry(world, store, path, prefab_guid, text)
        };
        let (store, added) = outcome.map_err(|error| JsValue::from_str(&error))?;
        if added {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            engine.world_mut().insert_resource(store);
        }
        Ok(added)
    }

    /// Paste one single-root scene-file document under `parent` (`None` is a
    /// root) at `index`, giving its rows the ids `root_id..root_id + n - 1`.
    /// Prefab instance rows expand through the authoring world's library.
    /// Refused while a play session runs and for a prefab-internal parent;
    /// every refusal is English text, never a panic.
    pub fn paste_nodes(
        &mut self,
        document: &str,
        parent_local_id: Option<u32>,
        parent_entity_id: Option<u64>,
        index: u32,
        root_id: u32,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("paste_nodes")
            .map_err(|error| JsValue::from_str(&error))?;
        let parent = optional_handle(parent_local_id, parent_entity_id)?;
        let outcome = {
            let (sim, registry) = self.runtime.parts_mut();
            let mut engine = sim.engine.borrow_mut();
            engine
                .paste_nodes(registry, document, parent, index, root_id)
                .map(|_| ())
        };
        self.after_edit(outcome)
    }

    /// Read one layer: `{ map, kind, width, height, tile_size, cells,
    /// derived, matrix }`. `map` is the owning Tilemap's two-slot handle,
    /// `kind` is `"tile"`, `"terrain"` or `"collision"`, `cells` is the
    /// canonical RLE text (`null` when the engine dropped the layer's cells),
    /// `derived` is the number of display tiles currently baked for the layer
    /// and `matrix` is `[a, b, c, d, tx, ty]` of the Tilemap transform (`null`
    /// when any component is non-finite or the determinant is below 1e-9). A
    /// non-layer or a dead handle reads `null`. Refused while a play session
    /// runs.
    pub fn tile_layer(
        &self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<JsValue, JsValue> {
        self.runtime
            .require_authoring("tile_layer")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let engine = self.runtime.sim().engine.borrow();
        let Some(info) = colina_engine::edit::tile_layer_info(engine.world(), handle) else {
            return Ok(JsValue::NULL);
        };
        let payload = TileLayerPayload {
            map: HandleSlots::new(info.map),
            kind: info.kind,
            width: info.width,
            height: info.height,
            tile_size: info.tile_size,
            cells: info.cells.as_deref(),
            derived: info.derived,
            matrix: info.matrix,
        };
        to_js(&payload).ok_or_else(|| JsValue::from_str("tile_layer: layer did not serialize"))
    }

    /// Replace one layer's whole cell plane from RLE text. A collision layer
    /// takes only 0 and 1; a tile layer's non-zero keys must resolve to a
    /// source and atlas cell of its bound tile set. Any refusal leaves the
    /// world untouched and throws English text. Refused while a play session
    /// runs.
    pub fn set_cells(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        rle: &str,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("set_cells")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            colina_engine::edit::set_layer_cells(engine.world_mut(), handle, rle)
        };
        self.after_edit(outcome)
    }

    /// Move one authored node under `parent` (`None` is a root) at `index`
    /// among its new siblings, keeping its world transform. Refused while a
    /// play session runs and for a prefab-internal node: the prefab asset owns
    /// that structure. A prefab-internal parent is allowed; the node becomes an
    /// added node of the owning instance.
    pub fn move_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        parent_local_id: Option<u32>,
        parent_entity_id: Option<u64>,
        index: u32,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("move_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let parent = optional_handle(parent_local_id, parent_entity_id)?;
        let outcome = {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            if handle_is_prefab_internal(engine.world(), handle) {
                Err(EditError::Write(PREFAB_STRUCTURE_READ_ONLY.to_owned()))
            } else {
                engine.move_node(handle, parent, index)
            }
        };
        self.after_edit(outcome)
    }

    /// Re-spawn one authoring node the document deleted, from the export base.
    /// The id must still exist in the source document; a deleted instance row
    /// expands again from the authoring world's prefab library (the host
    /// library when the world has no `PrefabStore`).
    pub fn restore_node(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
    ) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("restore_node")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let library = self.authoring_prefab_library();
        let outcome = self
            .runtime
            .sim()
            .engine
            .borrow_mut()
            .restore_node(handle, &library)
            .map(|_| ());
        self.after_edit(outcome)
    }

    /// The prefab library the authoring world resolves against: its
    /// [`PrefabStore`] snapshot, falling back to the host's loaded library
    /// when the world has no store resource.
    fn authoring_prefab_library(&self) -> std::sync::Arc<PrefabLibrary> {
        let from_world = {
            let engine = self.runtime.sim().engine.borrow();
            engine
                .world()
                .get_resource::<PrefabStore>()
                .map(|store| std::sync::Arc::clone(&store.library))
        };
        from_world.unwrap_or_else(|| self.runtime.prefab_library_snapshot())
    }

    /// Next generated node id; a spawn's `local:` handle comes from here.
    pub fn next_node_id(&self) -> u32 {
        self.runtime.sim().engine.borrow().next_node_id()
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
            .runtime
            .registry()
            .leaf_kind(component, field)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        let value = to_field_value(kind, leaf_input(value))
            .map_err(|message| JsValue::from_str(&message))?;
        let outcome = {
            let (sim, registry) = self.runtime.parts_mut();
            sim.engine
                .borrow_mut()
                .set_field(registry, handle, component, field, value)
        };
        self.after_edit(outcome)
    }

    /// Finish one authoring call: a success resyncs the display columns; a
    /// failure returns the edit's English text and leaves everything as it was.
    fn after_edit(&mut self, outcome: Result<(), EditError>) -> Result<(), JsValue> {
        match outcome {
            Ok(()) => {
                self.runtime.sync_after_edit();
                Ok(())
            }
            Err(error) => Err(JsValue::from_str(&error.to_string())),
        }
    }

    /// A fresh asset identity (UUID v7) for a new `.meta` sidecar.
    pub fn new_asset_guid(&self) -> String {
        colina_asset::new_guid().to_string()
    }

    /// A fresh prefab `.meta` text: format/version, a new UUID v7 and the
    /// `prefab` kind (identity only). The editor writes it beside a `.prefab`
    /// that has no sidecar.
    pub fn new_prefab_meta(&self) -> String {
        write_meta(&AssetMeta::prefab(new_guid()))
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

    pub fn rebuild_asset_index(&mut self, entries_json: &str) -> String {
        self.runtime.rebuild_asset_index(entries_json)
    }

    /// A fresh clip `.meta` text: format/version, a new UUID v7 and the
    /// `clip` kind. The editor writes it beside a `.clip` that has no sidecar.
    pub fn new_clip_meta(&self) -> String {
        write_meta(&AssetMeta::clip(new_guid()))
    }

    pub fn load_clips(&mut self, entries_json: &str) -> String {
        self.runtime.load_clips(entries_json)
    }

    pub fn clip_report(&self) -> String {
        self.runtime.clip_report()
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

    pub fn load_sets(&mut self, entries_json: &str) -> String {
        self.runtime.load_sets(entries_json)
    }

    /// A fresh table `.meta` text: format/version, a new UUID v7 and the
    /// `table` kind (identity only). The editor writes it beside a `.asset`
    /// that has no sidecar.
    pub fn new_table_meta(&self) -> String {
        write_meta(&AssetMeta::table(new_guid()))
    }

    pub fn load_tables(&mut self, entries_json: &str) -> String {
        self.runtime.load_tables(entries_json)
    }

    /// Load every tile set of the project at once: a JSON array of
    /// `{path, guid, text}` rows. Returns the host's report JSON text; a
    /// malformed payload is one English error line and keeps the previous
    /// store, never a throw.
    pub fn load_tilesets(&mut self, entries_json: &str) -> String {
        self.runtime.load_tilesets(entries_json)
    }

    pub fn load_prefabs(&mut self, entries_json: &str, merge_live: bool) -> String {
        self.runtime.load_prefabs(entries_json, merge_live)
    }

    pub fn load_scenes(&mut self, entries_json: &str) -> String {
        self.runtime.load_scenes(entries_json)
    }

    pub fn set_report(&self) -> String {
        self.runtime.set_report()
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

    pub fn begin_texture_load(&mut self, guid: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.runtime
            .begin_texture_load(guid)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn reload_texture_load(&mut self, guid: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.runtime
            .reload_texture_load(guid)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn finish_texture_load(&mut self, guid: &str, baked: &[u8]) -> Result<u32, JsValue> {
        let guid = parse_guid(guid)?;
        let Self { runtime, view, .. } = self;
        runtime
            .finish_texture_load(guid, baked, view)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn fail_texture_load(&mut self, guid: &str, reason: &str) -> Result<(), JsValue> {
        let guid = parse_guid(guid)?;
        self.runtime
            .fail_texture_load(guid, reason)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn begin_texture_pack_load(&mut self, guids: Vec<String>) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.runtime
            .begin_texture_pack_load(guids)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn reload_texture_pack_load(&mut self, guids: Vec<String>) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.runtime
            .reload_texture_pack_load(guids)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn finish_texture_pack_load(
        &mut self,
        guids: Vec<String>,
        baked: &[u8],
    ) -> Result<u32, JsValue> {
        let guids = parse_guids(&guids)?;
        let Self { runtime, view, .. } = self;
        runtime
            .finish_texture_pack_load(guids, baked, view)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn fail_texture_pack_load(
        &mut self,
        guids: Vec<String>,
        reason: &str,
    ) -> Result<(), JsValue> {
        let guids = parse_guids(&guids)?;
        self.runtime
            .fail_texture_pack_load(guids, reason)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn unload_textures(&mut self, guids: Vec<String>) -> Result<u32, JsValue> {
        let guids = parse_guids(&guids)?;
        let Self { runtime, view, .. } = self;
        runtime
            .unload_textures(guids, view)
            .map_err(|error| JsValue::from_str(&error))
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
        self.runtime
            .require_authoring("set_sprite_texture")
            .map_err(|error| JsValue::from_str(&error))?;
        let handle = required_handle(local_id, entity_id)?;
        let binding = match guid.as_deref() {
            None | Some("") => None,
            Some(text) => Some((parse_guid(text)?, region.unwrap_or(0))),
        };
        let entity = {
            let engine = self.runtime.sim().engine.borrow();
            colina_engine::pick::resolve_handle(engine.world(), handle)
        };
        let entity = entity.ok_or_else(|| {
            JsValue::from_str(&format!(
                "no live entity for handle \"{}\"",
                handle.to_text()
            ))
        })?;
        {
            let mut engine = self.runtime.sim().engine.borrow_mut();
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
        self.runtime.sync_after_edit();
        Ok(())
    }

    pub fn set_audio_index(&mut self, entries_json: &str) -> String {
        self.runtime.set_audio_index(entries_json)
    }

    pub fn load_audio(&mut self, guid: &str, bytes: &[u8]) -> Result<(), JsValue> {
        self.runtime
            .load_audio(guid, bytes)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn audio_report(&self) -> String {
        self.runtime.audio_report()
    }

    pub fn asset_report(&self) -> JsValue {
        to_js(&self.runtime.asset_report()).unwrap_or(JsValue::NULL)
    }

    pub fn asset_region_size(&self, guid: &str, region: u32) -> Result<JsValue, JsValue> {
        let guid = parse_guid(guid)?;
        let [width, height] = self
            .runtime
            .asset_region_size(guid, region)
            .map_err(|error| JsValue::from_str(&error))?;
        to_js(&[width, height])
            .ok_or_else(|| JsValue::from_str("asset region size did not serialize"))
    }

    pub fn load_font(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        self.runtime
            .load_font(bytes)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn add_label(
        &mut self,
        face: u32,
        text: String,
        x: f32,
        y: f32,
        px: f32,
    ) -> Result<u32, JsValue> {
        self.runtime
            .add_label(face, text, x, y, px)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_text(&mut self, id: u32, text: String) -> Result<(), JsValue> {
        self.runtime
            .set_label_text(id, text)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_position(&mut self, id: u32, x: f32, y: f32) -> Result<(), JsValue> {
        self.runtime
            .set_label_position(id, x, y)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_size(&mut self, id: u32, px: f32) -> Result<(), JsValue> {
        self.runtime
            .set_label_size(id, px)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn set_label_tint(
        &mut self,
        id: u32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> Result<(), JsValue> {
        self.runtime
            .set_label_tint(id, r, g, b, a)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn remove_label(&mut self, id: u32) -> bool {
        self.runtime.remove_label(id)
    }

    pub fn clear_labels(&mut self) {
        self.runtime.clear_labels();
    }

    pub fn text_report(&self) -> JsValue {
        to_js(&self.runtime.text_report()).unwrap_or(JsValue::NULL)
    }

    pub fn set_ui_scale(&mut self, scale: f64) {
        self.runtime.set_ui_scale(scale);
    }

    pub fn ui_report(&self) -> String {
        self.runtime.ui_report()
    }

    pub fn ui_rect(&self, id: u32) -> JsValue {
        self.runtime
            .ui_rect(id)
            .and_then(|rect| to_js(&rect))
            .unwrap_or(JsValue::NULL)
    }

    pub fn ui_pointer_move(&mut self, x: f64, y: f64) {
        self.runtime.ui_pointer_move(x, y);
    }

    pub fn ui_pointer_leave(&mut self) {
        self.runtime.ui_pointer_leave();
    }

    pub fn ui_pointer_down(&mut self, x: f64, y: f64) -> bool {
        self.runtime.ui_pointer_down(x, y)
    }

    pub fn ui_pointer_up(&mut self, x: f64, y: f64) -> bool {
        self.runtime.ui_pointer_up(x, y)
    }

    pub fn ui_pointer_cancel(&mut self) {
        self.runtime.ui_pointer_cancel();
    }

    pub fn ui_wheel(&mut self, x: f64, y: f64, dy: f64) -> bool {
        self.runtime.ui_wheel(x, y, dy)
    }

    pub fn set_key(&mut self, code: &str, down: bool) {
        self.runtime.set_key(code, down);
    }

    pub fn clear_keys(&mut self) {
        self.runtime.clear_keys();
    }

    pub fn set_pointer(&mut self, x: f64, y: f64, surface_width: f64, surface_height: f64) {
        self.runtime.set_pointer(
            x as f32,
            y as f32,
            surface_width as f32,
            surface_height as f32,
        );
    }

    pub fn clear_pointer(&mut self) {
        self.runtime.clear_pointer();
    }

    /// Component registry export for host property panels: every component
    /// with its category, version and display field table, as JSON text.
    pub fn component_info(&self) -> String {
        inspect::component_info_json(self.runtime.registry())
    }

    /// The flat node table with the structure revision it was read at, as
    /// JSON text (`{"revision":<n>,"nodes":[…]}`).
    pub fn scene_nodes(&self) -> String {
        let engine = self.runtime.sim().engine.borrow();
        inspect::node_table_json(engine.world())
    }

    /// Named visibility-layer slots in ascending slot order as JSON text
    /// (`[{"slot":0,"name":"default"}]`): bit `i` of the mask covers slot `i`,
    /// LSB first. Serialization failures degrade to `[]`, never throw.
    pub fn layer_info(&self) -> String {
        inspect::layer_info_json()
    }

    pub fn set_layer_mask(&mut self, mask: u32) {
        self.runtime.set_layer_mask(mask);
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
        match self.runtime.load_scene(json) {
            Ok(report) => {
                self.selected = None;
                report
            }
            Err(failure) => failure,
        }
    }

    /// Replace the authoring world with the built-in boot world (the boot
    /// scene document, no script context); the visibility mask carries over.
    /// The boot script is validated in a sandbox like a project script.
    /// Refused while a play session runs.
    pub fn reset_scene(&mut self) -> Result<(), JsValue> {
        self.runtime
            .reset_scene()
            .map_err(|error| JsValue::from_str(&error))?;
        self.selected = None;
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
        self.runtime
            .set_script(src)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Script state for the shell and the smoke gate, as JSON text:
    /// `{"source":"boot|none|project","bytes":n,"applies":n,"playing":bool,
    /// "events":n,"dropped":n,"reload_error":string|null,"ui_preview":bool,
    /// "save_refused":{"store":n,"load":n,"list":n},"prefs_refused":{"set":n}}`.
    /// `ui_preview` names the running session (always `false` outside one),
    /// `save_refused` counts the save calls it refused, per call, and
    /// `prefs_refused` the `engine.prefs.set` calls.
    pub fn script_report(&self) -> String {
        self.runtime.script_report()
    }

    /// Take the host events `engine.emit` queued, oldest first, plus the drops
    /// since the last call, as JSON text:
    /// `{"events":[{"name":…,"payload":…}],"dropped":n}`. Payloads are JSON
    /// text (the VM wrapper stringifies them); the host owns their schema.
    pub fn drain_script_events(&mut self) -> String {
        self.runtime.drain_script_events()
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
    /// `boot_scene_path` is the project-relative path of the scene this
    /// session starts from; when it names a valid `.scene` path, the session
    /// scene store holds the live exported document under it, so a later
    /// `engine.scene.load` back to it returns the live scene. `null` (or an
    /// invalid path) leaves the disk scenes as loaded.
    ///
    /// Returns `{"ok":true,"entities":<n>,"warnings":[…]}` — the session
    /// world's audited entity count and the ten-thousand-entity warning — or
    /// `{"ok":false,"error":"…"}` when a session already runs or the authoring
    /// document cannot be hashed, exported or assembled. A refusal leaves the
    /// world untouched. Never throws.
    pub fn enter_play(&mut self, preview: bool, boot_scene_path: Option<String>) -> String {
        match self
            .runtime
            .start_session(preview, &self.view, boot_scene_path.as_deref())
        {
            Ok((enter, readings)) => {
                self.session = Some(readings);
                self.play_view = true;
                self.selected = None;
                play_enter_json(&enter)
            }
            Err(failure) => play_failure_json(&failure),
        }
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
        let ended = self.runtime.end_session(&mut self.view);
        let readings = self.session.take();
        match (ended, readings) {
            (Ok(()), Some(readings)) => {
                self.play_view = true;
                self.selected = None;
                // The exit reading is taken once the play simulation is gone.
                let exit_gpu = self.view.gpu_counts();
                // No release path exists yet, so the net can only grow today; the
                // signed difference keeps a future release path from underflowing.
                // A glyph page created inside the session is one more texture-class
                // upload: its texture, view, sampler and bind group are the same
                // objects a finished texture upload creates.
                let atlas_created = i64::from(self.runtime.has_text_page() && !readings.text_atlas);
                let net_uploads = i64::from(self.runtime.bound_texture_count())
                    - i64::from(readings.textures)
                    + atlas_created;
                let expected_enter = shift_for_uploads(readings.gpu, net_uploads);
                let reconciled = entity_hashes(self.runtime.sim().engine.borrow().world())
                    .map_err(|error| PlayFailure {
                        ok: false,
                        error: format!(
                            "the authoring world does not hash after the play session: {error}"
                        ),
                    })
                    .and_then(|after| {
                        reconcile_play_exit(&readings.entry, &after, expected_enter, exit_gpu)
                    });
                match reconciled {
                    Ok(exit) => play_exit_json(&exit),
                    Err(failure) => play_failure_json(&failure),
                }
            }
            (Err(failure), _) => play_failure_json(&failure),
            (Ok(()), None) => play_failure_json(&PlayFailure {
                ok: false,
                error: "no play session is running".to_owned(),
            }),
        }
    }

    /// The current world as scene-file text (pretty JSON plus a trailing
    /// newline): the document it was loaded from with every authoring edit
    /// written back, or an empty document for a world that never loaded one.
    /// Export warnings (an instance whose prefab is not in the scene library)
    /// go to the script log one line each. The export is pure; the editor
    /// commits it through `commit_scene_save` only after the file write
    /// succeeds. A failure is its English text; document content never
    /// throws. Refused while a play session runs (the session world is not
    /// the document).
    pub fn save_scene(&self) -> Result<String, JsValue> {
        self.runtime
            .require_authoring("save_scene")
            .map_err(|error| JsValue::from_str(&error))?;
        let (text, warnings) = self
            .runtime
            .sim()
            .engine
            .borrow()
            .export_scene_text_with_warnings(self.runtime.registry())
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        if !warnings.is_empty() {
            let mut engine = self.runtime.sim().engine.borrow_mut();
            for warning in &warnings {
                engine.api_log(warning);
            }
        }
        Ok(text)
    }

    /// Commit one exported document as the new export base. The editor calls
    /// this after the file write succeeds, so a failed write leaves the undo
    /// history intact. A malformed text is its English error; content never
    /// throws.
    pub fn commit_scene_save(&mut self, text: &str) -> Result<(), JsValue> {
        self.runtime
            .require_authoring("commit_scene_save")
            .map_err(|error| JsValue::from_str(&error))?;
        self.runtime
            .sim()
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
        if !self.runtime.in_session() {
            return;
        }
        self.play_view = game;
        if !game {
            return;
        }
        let Some(drawn) = self.runtime.session_camera_target() else {
            return;
        };
        self.runtime
            .retarget_camera(drawn.center, drawn.zoom, &mut self.view);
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
        if self.runtime.in_session() && self.play_view {
            return;
        }
        self.runtime.set_camera(
            center_x,
            center_y,
            zoom,
            rotation,
            viewport_width,
            viewport_height,
            fit,
            &mut self.view,
        );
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
            .runtime
            .screen_to_world(x, y, surface_width, surface_height)
        {
            Some(point) => to_js(&[point.x, point.y]).unwrap_or(JsValue::NULL),
            None => JsValue::NULL,
        }
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.runtime.set_paused(paused);
    }

    pub fn paused(&self) -> bool {
        self.runtime.paused()
    }

    /// Settle one host-measured suspend gap in a single script `settle(seconds)`
    /// callback (the same path for the authoring world and a Play session). A
    /// paused host refuses: the document stands still, so the gap is not
    /// offline time. Returns true when the gap was accepted.
    pub fn settle_suspended(&mut self, seconds: f64) -> bool {
        self.runtime.settle_suspended(seconds)
    }

    /// Spawn `n` monsters on a deterministic lattice (host stress test).
    /// `n` is clamped to [`colina_engine::PLAY_ENTITY_SOFT_LIMIT`] (10_000):
    /// this is a host debugging helper, not the simulation surface.
    pub fn spawn_burst(&mut self, n: u32) {
        self.runtime.spawn_burst(n);
    }

    pub fn clear_monsters(&mut self) {
        self.runtime.clear_monsters();
    }

    /// Deterministic stepping for tests / step-debugging. `n` is clamped to
    /// 100_000 frames: this is a host debugging helper, not the simulation
    /// surface.
    pub fn tick_n(&mut self, n: u32) {
        self.runtime.tick_n(n);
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
        self.runtime
            .eval(src)
            .map_err(|error| JsValue::from_str(&error))
    }

    /// Call a script function defined in the running session's context (e.g.
    /// "report"). Game callback: counts toward the script fuse. Outside a play
    /// session nothing runs; one English line goes to the script log (the same
    /// channel `engine.log` uses).
    pub fn call_script(&mut self, name: &str) {
        self.runtime.call_script(name);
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
        let sim = self.runtime.sim_mut();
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
        let requests = self.runtime.take_save_requests();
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
        self.runtime.deliver_save_bytes(slot, bytes)
    }

    /// Replace the host's save slot table (the display cache behind
    /// `engine.save.list`): `[{slot,label}]`, as the main process confirmed
    /// write acks. Malformed input is an English throw and leaves the table.
    pub fn sync_save_slots(&mut self, slots: JsValue) -> Result<(), JsValue> {
        let rows: Vec<SaveSlotJs> = serde_wasm_bindgen::from_value(slots)
            .map_err(|error| JsValue::from_str(&format!("sync_save_slots: {error}")))?;
        let table: Vec<SaveSlotInfo> = rows
            .into_iter()
            .map(|row| SaveSlotInfo {
                slot: row.slot,
                label: row.label,
            })
            .collect();
        self.runtime.set_save_slots(table);
        Ok(())
    }

    /// Take the prefs writes the script queued since the last call, oldest
    /// first: `[{key,value}]` with `value` a boolean, a number or a string.
    /// The rows are also merged into the host's cached table as they leave
    /// (key ascending, the last write per key winning); a play session
    /// installs that table at entry. The host persists each row, then hands
    /// the confirmed table back with [`EngineHost::sync_prefs`].
    pub fn drain_prefs_requests(&mut self) -> JsValue {
        let requests = self.runtime.take_prefs_requests();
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
        self.runtime
            .set_prefs_table(rows)
            .map_err(|reason| sync_prefs_refusal(&reason))
    }

    /// Take the `engine.log` lines the script wrote since the last call,
    /// oldest first. Hosts without a stdout show them from here.
    pub fn drain_logs(&mut self) -> Vec<String> {
        self.runtime.drain_logs()
    }

    /// Take the `engine.warn` lines the script wrote since the last call,
    /// oldest first. They never count toward the script fuse and stay out of
    /// the log queue.
    pub fn drain_warnings(&mut self) -> Vec<String> {
        self.runtime.drain_warnings()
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
        to_js(&self.runtime.stats(&self.view)).unwrap_or_else(|| js_sys::Object::new().into())
    }
}
