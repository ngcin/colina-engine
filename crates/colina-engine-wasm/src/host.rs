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
use colina_engine::{engine_10k, EntitySnapshot, OverlayQuad};
use wasm_bindgen::prelude::*;

use colina_binding::{script_boot, AppSim};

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
    set("index", JsValue::from_f64(snap.index as f64));
    set("kind", JsValue::from_str(snap.kind));
    set("x", JsValue::from_f64(snap.x as f64));
    set("y", JsValue::from_f64(snap.y as f64));
    set("size", JsValue::from_f64(snap.size as f64));
    set("team", JsValue::from_f64(snap.team as f64));
    set("hp", JsValue::from_f64(snap.hp as f64));
    set("hp_max", JsValue::from_f64(snap.hp_max as f64));
    set("children", JsValue::from_f64(snap.children as f64));
    obj.into()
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
        let (overlay, selection_gone) = {
            let engine = self.sim.engine.borrow();
            match sel.and_then(|entity| engine.snapshot(entity)) {
                // Drawn below every sprite: the bigger quad gets covered, leaving a ring.
                Some(snap) => (
                    Some(OverlayQuad {
                        x: snap.x,
                        y: snap.y,
                        size: snap.size * 1.9,
                        team: SELECTION_TEAM,
                    }),
                    false,
                ),
                None => (None, sel.is_some()),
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

    /// Make the entity carrying a snapshot `index` the current selection,
    /// without a hit test (a host restoring a saved selection). Returns the
    /// selection snapshot, or `null` when no live entity has that index — the
    /// selection is then cleared.
    pub fn select_entity(&mut self, index: u32) -> JsValue {
        let found = {
            let engine = self.sim.engine.borrow();
            engine
                .entity_at_index(index)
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
