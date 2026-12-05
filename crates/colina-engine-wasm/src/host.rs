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

use bevy_ecs::entity::Entity;
use colina_engine::component::ComponentRegistry;
use colina_engine::identity::{EntityHandle, EntityId};
use colina_engine::inspect;
use colina_engine::scene::PrefabLibrary;
use colina_engine::{
    engine_10k, AssetGuid, EditError, EntitySnapshot, NewNode, OverlayQuad, DEFAULT_SEED,
};
use wasm_bindgen::prelude::*;

use colina_binding::{script_boot, AppSim};

use crate::field_value::{to_field_value, LeafInput};
use crate::renderer::CanvasRenderer;

const ARENA_W: f32 = 1280.0;
const ARENA_H: f32 = 720.0;
/// `team` value the renderer paints as the selection ring.
const SELECTION_TEAM: u8 = 2;
/// The probe runs synchronously on the page's main thread, so the caller-supplied
/// tick count must be bounded.
const MAX_PROBE_TICKS: u32 = 4_096;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
pub struct EngineHost {
    sim: AppSim,
    /// Component registry shared by the component-info export and per-entity reads.
    registry: ComponentRegistry,
    view: CanvasRenderer,
    paused: bool,
    frames: u64,
    last_error: Option<String>,
    selected: Option<Entity>,
    /// Last frame's sim+render time (ms, Date clock — for host UI and smoke assertions).
    last_frame_ms: f64,
}

/// Build the host + viewport. Async because wgpu's adapter/device request is.
#[wasm_bindgen]
pub async fn create_host(
    canvas: web_sys::HtmlCanvasElement,
    width: u32,
    height: u32,
) -> Result<EngineHost, JsValue> {
    let view = CanvasRenderer::new(canvas, width, height)
        .await
        .map_err(|e| JsValue::from_str(&e))?;
    Ok(EngineHost {
        sim: AppSim::new(),
        registry: ComponentRegistry::with_builtins(),
        view,
        paused: false,
        frames: 0,
        last_error: None,
        selected: None,
        last_frame_ms: 0.0,
    })
}

fn snapshot_to_js(snap: &EntitySnapshot) -> JsValue {
    let obj = js_sys::Object::new();
    let set = |k: &str, v: JsValue| {
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
    };
    let (handle_kind, local_id, entity_id) = match snap.handle {
        EntityHandle::Local(id) => ("local", JsValue::from_f64(f64::from(id)), JsValue::NULL),
        // A u64 id does not survive an f64 hop; the BigInt keeps every bit.
        EntityHandle::Runtime(id) => (
            "entity",
            JsValue::NULL,
            js_sys::BigInt::from(id.bits()).into(),
        ),
    };
    set("handle_kind", JsValue::from_str(handle_kind));
    set("local_id", local_id);
    set("entity_id", entity_id);
    set("kind", JsValue::from_str(snap.kind));
    set("x", JsValue::from_f64(snap.x as f64));
    set("y", JsValue::from_f64(snap.y as f64));
    set("size", JsValue::from_f64(snap.size as f64));
    set("team", JsValue::from_f64(snap.team as f64));
    set("hp", JsValue::from_f64(snap.hp as f64));
    set("hp_max", JsValue::from_f64(snap.hp_max as f64));
    set("children", JsValue::from_f64(snap.children as f64));
    set(
        "name",
        match &snap.name {
            Some(name) => JsValue::from_str(name),
            None => JsValue::NULL,
        },
    );
    obj.into()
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
    /// Advance the sim (unless paused) and draw one frame.
    pub fn frame(&mut self, dt: f32) -> Result<(), JsValue> {
        let t0 = js_sys::Date::now();
        if !self.paused {
            self.sim.advance(dt.clamp(0.0, 0.1));
            self.frames += 1;
        }

        // The world can change with no tick to publish it (a scene switch or a
        // script callback that spawns after its tick's refresh); bring the
        // columns up to date so this frame draws the world as it is now.
        self.sim.refresh_columns();

        let sel = self.selected;
        let (overlay, selection_gone) = match sel {
            None => (None, false),
            Some(entity) => {
                let engine = self.sim.engine.borrow();
                match engine.snapshot(entity) {
                    // Drawn below every sprite: the bigger quad gets covered, leaving a ring.
                    // A hidden visibility-layer slot hides the ring too; the selection itself stays.
                    Some(snap) if snap.size > 0.0 && engine.entity_layer_visible(entity) => (
                        Some(OverlayQuad {
                            x: snap.x,
                            y: snap.y,
                            size: snap.size * 1.9,
                            team: SELECTION_TEAM,
                        }),
                        false,
                    ),
                    // A node without a sprite has no ring to draw but stays selected.
                    Some(_) => (None, false),
                    None => (None, true),
                }
            }
        };
        if selection_gone {
            self.selected = None;
        }

        let Self {
            sim,
            view,
            last_frame_ms,
            ..
        } = self;
        let rendered = sim.with_sprite_columns(|cols| view.render(cols, overlay));
        *last_frame_ms = js_sys::Date::now() - t0;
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
    /// display columns untouched.
    pub fn set_component_field(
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

    /// Add one attachable component, built from its registry default.
    pub fn add_component(
        &mut self,
        local_id: Option<u32>,
        entity_id: Option<u64>,
        component: &str,
    ) -> Result<(), JsValue> {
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
        let handle = required_handle(local_id, entity_id)?;
        let outcome = self.sim.engine.borrow_mut().despawn_node(handle);
        self.after_edit(outcome)
    }

    /// Next generated node id; a spawn's `local:` handle comes from here.
    pub fn next_node_id(&self) -> u32 {
        self.sim.engine.borrow().next_node_id()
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

    /// Replace the running world with the nodes of one scene file (prefabs
    /// resolve against an empty library, so a prefab node loads as an empty
    /// node with a warning). The new world is built first and swapped in only
    /// when the file loads; on failure the current world is untouched. The
    /// visibility mask carries over to the new world.
    /// Returns `{"ok":true,"nodes":<n>,"warnings":[…]}` or
    /// `{"ok":false,"error":"…"}` — never throws.
    pub fn load_scene(&mut self, json: &str) -> String {
        let mask = self.sim.engine.borrow().layer_mask();
        let sim = AppSim::boot_with_seed("", DEFAULT_SEED);
        let loaded =
            sim.engine
                .borrow_mut()
                .spawn_scene_file(json, AssetGuid::nil(), &PrefabLibrary::new());
        match loaded {
            Ok(report) => {
                sim.engine.borrow_mut().set_layer_mask(mask);
                self.sim = sim;
                self.selected = None;
                self.sim.refresh_columns();
                inspect::load_report_json(&report)
            }
            Err(err) => inspect::load_error_json(&err),
        }
    }

    /// Replace the running world with the built-in boot world; the visibility
    /// mask carries over.
    pub fn reset_scene(&mut self) {
        let mask = self.sim.engine.borrow().layer_mask();
        self.sim = AppSim::new();
        self.sim.engine.borrow_mut().set_layer_mask(mask);
        self.selected = None;
        self.sim.refresh_columns();
    }

    /// The current world as scene-file text (pretty JSON plus a trailing
    /// newline): the document it was loaded from with every authoring edit
    /// written back, or an empty document for a world that never loaded one.
    /// A failure is its English text; document content never throws.
    pub fn save_scene(&self) -> Result<String, JsValue> {
        self.sim
            .engine
            .borrow()
            .export_scene_text(&self.registry)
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

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Spawn `n` monsters on a deterministic lattice (host stress test).
    pub fn spawn_burst(&mut self, n: u32) {
        {
            let mut engine = self.sim.engine.borrow_mut();
            for i in 0..n {
                let x = ((i.wrapping_mul(71)) % 1280) as f32;
                let y = ((i.wrapping_mul(113)) % 720) as f32;
                engine.spawn_monster(x, y);
            }
        }
        // the columns follow now, not only on the next tick
        self.sim.refresh_columns();
    }

    pub fn clear_monsters(&mut self) {
        self.sim.engine.borrow_mut().clear_monsters();
        self.sim.refresh_columns();
    }

    /// Deterministic stepping for tests / step-debugging.
    pub fn tick_n(&mut self, n: u32) {
        for _ in 0..n {
            self.sim.tick(1.0 / 60.0);
            self.frames += 1;
        }
    }

    /// Determinism probe for the smoke test: runs `scenario` on a private
    /// simulation and returns `{ scenario, seed, ticks, checkpoints: [{ tick, hash }] }`.
    /// `scenario` 0 = `engine_10k`, 1 = `script_boot` (a single checkpoint at `ticks`).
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
            0 | 1 => {}
            other => {
                return Err(JsValue::from_str(&format!(
                    "det_probe: unknown scenario {other}"
                )))
            }
        }

        // The ranges above are validated, so these conversions are exact.
        let seed = seed as u64;
        let ticks = ticks as u32;
        let checkpoints: Vec<(u32, String)> = if scenario == 0 {
            engine_10k(seed, ticks)
                .map_err(|e| JsValue::from_str(&format!("det_probe: state hash failed: {e}")))?
                .into_iter()
                .map(|checkpoint| (checkpoint.tick, checkpoint.digest.to_hex()))
                .collect()
        } else {
            // Scenario 1 boots a second private AppSim — another QuickJS runtime —
            // inside this wasm instance. That is deliberate: the probe must not
            // disturb the host session that is already running.
            let digest = script_boot(seed, ticks)
                .map_err(|e| JsValue::from_str(&format!("det_probe: state hash failed: {e}")))?;
            vec![(ticks, digest.to_hex())]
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

    /// Evaluate a snippet in the running QuickJS context (`engine.*` available).
    /// Tooling surface: errors surface to the caller but do not count toward
    /// the script fuse; success resets it (hot-swap recovery).
    pub fn eval(&mut self, src: &str) -> Result<(), JsValue> {
        self.sim
            .eval_script(src)
            .map_err(|msg: String| JsValue::from_str(&msg))
    }

    /// Call a script function defined in the running context (e.g. "report").
    /// Game callback: counts toward the script fuse.
    pub fn call_script(&mut self, name: &str) {
        self.sim.call_script(name);
    }

    /// Bulk column-store snapshot (dual-channel data path): copy whole columns out in one
    /// call — `{gen, count, x: Float64Array, y: Float64Array, team: Uint8Array}` — for the
    /// host scene views/charts; on demand, not per frame (in-frame render uses the wasm-internal path).
    pub fn soa_snapshot(&mut self) -> JsValue {
        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
        };
        let sim = &mut self.sim;
        sim.with_sprite_columns(|cols| {
            let n = cols.size.len();
            set("count", JsValue::from_f64(n as f64));
            set("gen", JsValue::from_f64(cols.generation as f64));
            // view (zero-copy) + set (one memcpy in the JS engine) = stable snapshot, no per-element traffic
            // unsafe-reason: typed-array view dangling guard — window protocol: cols slices live inside
            // the closure, no wasm memory growth in the window (JS-side allocs only), set copies at once
            let (x, y, team) = unsafe {
                let xv = js_sys::Float64Array::view(cols.x);
                let x = js_sys::Float64Array::new_with_length(n as u32);
                x.set(&xv, 0);
                let yv = js_sys::Float64Array::view(cols.y);
                let y = js_sys::Float64Array::new_with_length(n as u32);
                y.set(&yv, 0);
                let tv = js_sys::Uint8Array::view(cols.team);
                let team = js_sys::Uint8Array::new_with_length(n as u32);
                team.set(&tv, 0);
                (x, y, team)
            };
            set("x", x.into());
            set("y", y.into());
            set("team", team.into());
        });
        obj.into()
    }

    /// Take the `engine.log` lines the script wrote since the last call,
    /// oldest first. Hosts without a stdout show them from here.
    pub fn drain_logs(&mut self) -> Vec<String> {
        self.sim.drain_script_log()
    }

    /// Snapshot for host statistics displays.
    pub fn stats(&self) -> JsValue {
        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
        };
        set("entities", JsValue::from_f64(self.sim.entities() as f64));
        set("monsters", JsValue::from_f64(self.sim.monsters() as f64));
        set("players", JsValue::from_f64(self.sim.players() as f64));
        set("sprites", JsValue::from_f64(self.sim.sprite_count() as f64));
        set(
            "structure",
            JsValue::from_f64(self.sim.engine.borrow().structure_rev() as f64),
        );
        set(
            "script_available",
            JsValue::from_bool(self.sim.script_available()),
        );
        set("elapsed", JsValue::from_f64(self.sim.elapsed() as f64));
        set("frames", JsValue::from_f64(self.frames as f64));
        set("paused", JsValue::from_bool(self.paused));
        set("arena_w", JsValue::from_f64(ARENA_W as f64));
        set("arena_h", JsValue::from_f64(ARENA_H as f64));
        // fail-soft state: the host UI shows red text and fuse state from this.
        set("frame_ms", JsValue::from_f64(self.last_frame_ms));
        set(
            "script_errors",
            JsValue::from_f64(self.sim.script_error_count() as f64),
        );
        set("fuse_tripped", JsValue::from_bool(self.sim.fuse_tripped()));
        set(
            "script_error",
            match self.sim.last_script_error() {
                Some(err) => JsValue::from_str(err),
                None => JsValue::NULL,
            },
        );
        obj.into()
    }
}
