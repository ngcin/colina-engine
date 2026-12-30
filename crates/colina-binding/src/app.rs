//! Shared simulation wiring: engine world + script VM + fixed-step loop.
//! Used by the runtime binary and by downstream hosts.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use colina_engine::{
    empty_table_digest, script_digest, state_hash, unpack_save, AnimSetTable, CameraTarget,
    ClipTable, EngineWorld, PrefabLibrary, PrefabStore, Refresh, SceneStore, ScriptApi,
    ScriptState, SpriteCols, SpriteKeyTable, StateDigest, StateHashError, TableStore, TextureSlots,
    TileCols, TileSetStore, UiCommand, UiEdit, UiHover, UiOp, UiPointerKind, UiScroll,
    DEFAULT_SEED,
};

use crate::quickjs::{QuickJsVm, ScriptCounters, ScriptError};

/// Most save requests one host drain may have to carry. A script that stores
/// on every tick fills this in four ticks; past it a request is refused with
/// red text instead of growing host memory without bound.
pub const MAX_SAVE_REQUESTS: usize = 4;
/// Longest save label in bytes (a display name, never a timestamp).
pub const MAX_SAVE_LABEL_BYTES: usize = 64;
/// Longest prefs key in bytes; a key is 1..=64 bytes of `[A-Za-z0-9_.-]`.
pub const MAX_PREFS_KEY_BYTES: usize = 64;
/// Longest prefs text value in bytes (UTF-8).
pub const MAX_PREFS_VALUE_BYTES: usize = 256;
/// Most keys one prefs table may hold, confirmed and pending together.
pub const MAX_PREFS_ENTRIES: usize = 64;

/// One script save request for the host: write these bytes to a slot, or
/// read a slot's bytes back. The slot range is 1..=8 on the script surface;
/// the host keeps its own table (a display cache, not script state).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveRequest {
    Store {
        slot: u32,
        label: String,
        bytes: Vec<u8>,
    },
    Load {
        slot: u32,
    },
}

/// One row of the host-pushed save slot table: `label` is the name the script
/// gave the slot when it stored; the host confirms the write before listing it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveSlotInfo {
    pub slot: u32,
    pub label: String,
}

/// One preference value as the script surface carries it: a boolean, a finite
/// number, or a text of at most [`MAX_PREFS_VALUE_BYTES`] UTF-8 bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum PrefValue {
    Bool(bool),
    Number(f64),
    Text(String),
}

/// One prefs key/value row: a script `set` on its way to the host, or a row
/// of the host's confirmed table.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefWrite {
    pub key: String,
    pub value: PrefValue,
}

/// Whether `key` is a well-formed prefs key: 1..=64 bytes of
/// `[A-Za-z0-9_.-]`. The allowed set is ASCII, so byte and character counts
/// agree. The script natives and every host that hands a table in share this
/// one rule.
pub fn valid_prefs_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_PREFS_KEY_BYTES
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
}

/// The prefs channel of one script context: the table the host last
/// confirmed, the writes this context queued and the host has not confirmed
/// yet (one row per key, oldest first), and the preview bookkeeping. Host
/// state like [`SaveState`]: it enters no world, state hash or save body.
#[derive(Default)]
pub(crate) struct PrefsState {
    pub(crate) confirmed: BTreeMap<String, PrefValue>,
    pub(crate) pending: Vec<PrefWrite>,
    /// The same flag the save channel took: a preview session does not write
    /// prefs, but it still reads and lists them.
    pub(crate) ui_preview: bool,
    /// `set` calls the preview flag refused, one count per call.
    pub(crate) set_refusals: u64,
}

/// Save calls a UI preview session refused, one count per call. Host-facing
/// channel state: it enters no world, state hash or save body, and a session
/// that never previews reports zeros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveRefusals {
    pub store: u64,
    pub load: u64,
    pub list: u64,
}

/// The save channel shared by `AppSim` and its VM natives: the running script
/// source (digest gate), the host-bound request queue, the delivered world
/// waiting for the next tick, and the host's slot table. A `resume` builds a
/// fresh one along with the fresh VM (the four caches deliberately start
/// empty; the host re-pushes the slot table).
#[derive(Default)]
pub(crate) struct SaveState {
    pub(crate) script_src: Option<Arc<str>>,
    pub(crate) requests: Vec<SaveRequest>,
    pub(crate) pending_deliver: Option<(u32, Vec<u8>)>,
    pub(crate) slots: Vec<SaveSlotInfo>,
    /// Engine tick the last accepted `store` ran on: a second store in the
    /// same tick is refused (one `save_body` + zstd is a real frame stall).
    pub(crate) last_store_tick: Option<u32>,
    /// A UI preview session refuses the whole save surface. Set before the
    /// script's top level runs, because a sample script lists saves there.
    pub(crate) ui_preview: bool,
    /// Refusals the preview flag caused, per call (see [`SaveRefusals`]).
    pub(crate) refusals: SaveRefusals,
}

pub const BOOT_JS: &str = include_str!("../../../assets/scripts/boot.js");
pub const STEP: f32 = 1.0 / colina_engine::TICK_HZ as f32;

/// Frame times within this share of [`STEP`] count as a 60 Hz frame: the
/// leftover is pulled to half a step so jitter runs one tick per frame.
const STEP_BAND: f32 = 0.125;

/// Fraction of the leftover's distance from half a step kept by the lock:
/// high enough to hold the phase, low enough that drift still moves the ticks.
const STEP_PULL: f32 = 0.95;

/// Longest suspend gap settled in one `settle(seconds)` callback. A host can
/// measure a machine asleep for days; the script gets one day at most.
pub const MAX_SETTLE_SECONDS: f64 = 86_400.0;

/// Script fuse threshold: user callbacks throwing this many times stop script callbacks while the
/// engine keeps running (one update error per frame ≈ 0.27s). Pinned by the fail-soft shell port.
pub const SCRIPT_FUSE_THRESHOLD: u32 = 16;

/// Script fuse (fail-soft shell): a user-script throw must never kill the engine — errors count,
/// at the threshold only script callbacks stop (sim/render continue); success resets (hot swap).
#[derive(Default)]
pub struct ScriptFuse {
    errors: u32,
    last_error: Option<String>,
}

impl ScriptFuse {
    fn record(&mut self, err: String) {
        self.errors += 1;
        self.last_error = Some(err);
    }

    /// Count a failed script entry under `line`. A throw adds one strike; a
    /// watchdog cut trips the fuse at once — the runaway script would burn the
    /// whole step budget again on every call, so there is nothing to wait for.
    fn record_failure(&mut self, err: &ScriptError, line: String) {
        if err.watchdog {
            self.errors = SCRIPT_FUSE_THRESHOLD;
        } else {
            self.errors += 1;
        }
        self.last_error = Some(line);
    }

    fn reset(&mut self) {
        self.errors = 0;
        self.last_error = None;
    }

    pub fn error_count(&self) -> u32 {
        self.errors
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn tripped(&self) -> bool {
        self.errors >= SCRIPT_FUSE_THRESHOLD
    }
}

/// One host frame's script and engine work meters. The host takes this once
/// per frame; taking resets the window, so the counters describe the frame
/// that just ran (latest row counts survive a take).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScriptMetrics {
    /// Native `engine.*` calls addressed at one entity (`spawn`, `kill`, and
    /// the per-entity facade when it lands).
    pub entity_calls: u64,
    /// Wall time inside user callbacks (init/update/report) in milliseconds;
    /// zero when the host installed no clock.
    pub frame_ms: f64,
    /// QuickJS allocator calls (malloc/calloc/realloc) in the window.
    pub allocs: u64,
    /// Accepted `engine.overlaps*` calls in the window.
    pub collision_queries: u64,
    /// Narrow-phase collision tests the queries ran (deterministic count).
    pub collision_pair_tests: u64,
    /// Host-measured wall time inside the collision queries, in milliseconds;
    /// zero when the host installed no clock.
    pub collision_ms: f64,
    /// Sprite column-store rows after the latest refresh (latest reading).
    pub sprite_rows: u32,
    /// Column-store `sort_render_index` calls in the window.
    pub sprite_sorts: u64,
    /// Structural column-store refreshes in the window.
    pub sprite_structural: u64,
    /// Tile chunk rows after the latest refresh (latest reading).
    pub tile_chunks: u32,
    /// Dirty tile chunks rebuilt by the latest refresh (latest reading).
    pub tile_dirty: u32,
    /// Swarm tick rebuilds in the window.
    pub swarm_rebuilds: u64,
    /// Row count of the latest swarm rebuild (latest reading).
    pub swarm_rows: u32,
    /// Swarm rows processed by the phase pass in the window.
    pub swarm_phase_rows: u64,
}

/// The UI node links drained `engine.ui` commands have shown, and the ids a
/// remove took out since the last kit dispatch. Node ids are never reused
/// inside one script context, so a link that outlives its node can only name a
/// dead id.
#[derive(Default)]
struct UiRemovals {
    parents: HashMap<u32, u32>,
    children: HashMap<u32, HashSet<u32>>,
    removed: Vec<u32>,
}

impl UiRemovals {
    /// Record one node's link. A parent id the queue never validated may name
    /// a node the script has not allocated yet.
    fn add(&mut self, id: u32, parent: u32) {
        self.parents.insert(id, parent);
        self.children.entry(parent).or_default().insert(id);
    }

    /// Drop one node and every descendant from the link table, recording the
    /// whole subtree for the kit. The node leaves its parent's child set first,
    /// so both tables follow live nodes only. The walk follows child links, so
    /// its cost is linear in the removed subtree. A node enters the pending
    /// list when its parent link can be removed; each node has one parent, so a
    /// self-parented node or a cycle terminates. The queue does not validate
    /// parents when it adds, and a script can build either.
    fn remove(&mut self, id: u32) {
        if let Some(parent) = self.parents.remove(&id) {
            if let Some(siblings) = self.children.get_mut(&parent) {
                siblings.remove(&id);
                if siblings.is_empty() {
                    self.children.remove(&parent);
                }
            }
        }
        let mut pending = vec![id];
        while let Some(node) = pending.pop() {
            self.removed.push(node);
            if let Some(children) = self.children.remove(&node) {
                for child in children {
                    // A visited child's link is already gone, so self-parented
                    // nodes and cycles end here.
                    if self.parents.remove(&child).is_some() {
                        pending.push(child);
                    }
                }
            }
        }
    }

    /// The ids removed since the last dispatch as a JSON array, or `None` when
    /// there were none.
    fn removed_json(&self) -> Option<String> {
        if self.removed.is_empty() {
            return None;
        }
        let mut out = String::from("[");
        for (index, id) in self.removed.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str(&id.to_string());
        }
        out.push(']');
        Some(out)
    }
}

pub struct AppSim {
    pub engine: Rc<RefCell<EngineWorld>>,
    /// `None` = the QuickJS runtime failed to be created (pure-engine degraded mode); a boot
    /// failure keeps `Some` (recoverable by fixing the script through the REPL and hot-swapping).
    vm: Option<QuickJsVm>,
    fuse: ScriptFuse,
    accumulator: f32,
    /// Draw the current tick instead of interpolating from the previous one.
    /// An authoring edit and a paused host both mean "show the world as it is";
    /// the next real tick resumes interpolation.
    draw_current: bool,
    pub frames: u64,
    /// Delivered saves applied as a whole-world swap, counted here only:
    /// never in the world, the state hash or a save body. A host compares it
    /// across a step to learn that the running context was replaced.
    loads: u64,
    counters: Rc<ScriptCounters>,
    script_ms: f64,
    /// Save channel shared with the VM natives (see [`SaveState`]).
    save: Rc<RefCell<SaveState>>,
    /// Prefs channel shared with the VM natives (see [`PrefsState`]).
    prefs: Rc<RefCell<PrefsState>>,
    /// Writes the script handed to the host and nobody took yet, one per key
    /// (a later `set` replaces the value and keeps the position). Shared with
    /// the VM natives; it belongs to the host, so a load carries it into the
    /// new context instead of starting empty.
    prefs_outbox: Rc<RefCell<Vec<PrefWrite>>>,
    /// The script camera target of the previous tick; `None` until the
    /// second latched tick (or after [`AppSim::clear_script_camera`]).
    camera_from: Option<CameraTarget>,
    /// UI node parents seen in drained commands, so a remove can name the
    /// whole subtree, plus the ids removed since the last kit dispatch.
    ui_removals: UiRemovals,
    /// The script camera target of the current (latest) tick, latched at the
    /// tick boundary. The frame draws the camera between the two by
    /// [`AppSim::draw_alpha`], the same window the sprite columns draw
    /// across: taking the newest target per *frame* instead would lose the
    /// middle of a frame that ran several ticks, and the camera would swing
    /// across two ticks while the sprites swing across one.
    camera_to: Option<CameraTarget>,
}

impl Default for AppSim {
    fn default() -> Self {
        Self::new()
    }
}

impl AppSim {
    /// Default construction (boot.js). Fail-soft: every failure degrades, never aborts.
    pub fn new() -> Self {
        Self::boot(BOOT_JS)
    }

    /// Construct with the given boot source; every failure is red-text logged and degraded, never panics.
    pub fn boot(src: &str) -> Self {
        Self::boot_with_seed(src, DEFAULT_SEED)
    }

    /// Like [`AppSim::boot`], with an explicit simulation seed.
    pub fn boot_with_seed(src: &str, seed: u64) -> Self {
        let mut sim = Self::with_context(
            Rc::new(RefCell::new(EngineWorld::with_seed(seed))),
            src,
            &[],
            false,
        );
        sim.call_callback("init", 0.0);
        // Boot work is not a game frame; start the first host frame clean.
        let _ = sim.take_script_metrics();
        sim
    }

    /// Run a simulation on an existing world in a fresh script context: a
    /// host's play session starts from a copy of its authoring world.
    ///
    /// `src` is evaluated like a boot script (a failure counts toward the
    /// fuse), but `init` is NOT called — the world was already composed, and
    /// the construction hook would compose it a second time. Script state
    /// starts clean: globals, closures and counters are those of the new
    /// context. The world's columns must not be lent to another context; a
    /// lent store degrades to empty frames until its next structural rebuild.
    pub fn resume(engine: EngineWorld, src: &str) -> Self {
        Self::resume_with(engine, src, false)
    }

    /// Like [`resume`](Self::resume), for a UI preview session: the save
    /// surface (`engine.save.store` / `load` / `list`) refuses every call
    /// without throwing (see [`crate::quickjs`]). The flag is part of the
    /// channel and is set *before* `src`'s top level runs, so a sample script
    /// that lists saves there is refused like a later call. It never enters
    /// the world, the state hash or a save body.
    pub fn resume_preview(engine: EngineWorld, src: &str) -> Self {
        Self::resume_with(engine, src, true)
    }

    /// Like [`resume`](Self::resume), with the host's confirmed prefs table
    /// installed before the script's top level runs: a boot-time
    /// `engine.prefs.get` already answers. `ui_preview` is the same flag the
    /// save and prefs channels take.
    pub fn resume_with_prefs(
        engine: EngineWorld,
        src: &str,
        table: &[PrefWrite],
        ui_preview: bool,
    ) -> Self {
        let mut sim = Self::with_context(Rc::new(RefCell::new(engine)), src, table, ui_preview);
        // Evaluation builds the context's globals; the first frame should not
        // inherit boot-cost allocations in its meter.
        let _ = sim.take_script_metrics();
        sim
    }

    fn resume_with(engine: EngineWorld, src: &str, ui_preview: bool) -> Self {
        Self::resume_with_prefs(engine, src, &[], ui_preview)
    }

    /// A resume around an existing prefs channel: a delivered save swaps the
    /// world but not the host's prefs table, pending rows or outbox, so the
    /// loaded script's first top level already reads them.
    fn resume_with_channel(
        engine: EngineWorld,
        src: &str,
        prefs: Rc<RefCell<PrefsState>>,
        prefs_outbox: Rc<RefCell<Vec<PrefWrite>>>,
        save: Rc<RefCell<SaveState>>,
    ) -> Self {
        let mut sim = Self::with_channel(
            Rc::new(RefCell::new(engine)),
            src,
            prefs,
            prefs_outbox,
            save,
        );
        let _ = sim.take_script_metrics();
        sim
    }

    /// A simulation on `engine` with **no script context at all**: the
    /// document world. Every script-backed facility stays in its degraded
    /// form — no callbacks, no REPL, no saved state — while the ECS world
    /// still steps and its columns still drive the viewport. This is the
    /// authoring side of a host: game scripts run only in a play session,
    /// built by [`resume`](Self::resume).
    pub fn without_script(engine: EngineWorld) -> Self {
        let mut sim = Self {
            engine: Rc::new(RefCell::new(engine)),
            vm: None,
            fuse: ScriptFuse::default(),
            accumulator: 0.0,
            draw_current: false,
            frames: 0,
            loads: 0,
            counters: Rc::new(ScriptCounters::default()),
            script_ms: 0.0,
            save: Rc::new(RefCell::new(SaveState::default())),
            prefs: Rc::new(RefCell::new(PrefsState::default())),
            prefs_outbox: Rc::new(RefCell::new(Vec::new())),
            ui_removals: UiRemovals::default(),
            camera_from: None,
            camera_to: None,
        };
        if let Some(violation) = sim.engine.borrow().sim_order_violation() {
            let line =
                format!("[colina] sim schedule audit failed, simulation disabled: {violation}");
            sim.fuse.record(line);
        }
        sim
    }

    /// The shared construction: a fresh QuickJS context bound to `engine`,
    /// with `src` evaluated and no callback called yet. `table` is the host's
    /// confirmed prefs table, installed before evaluation so the script's top
    /// level already reads it. `ui_preview` is carried by the save and prefs
    /// channels from their first borrow, so the script's top level already
    /// sees it.
    fn with_context(
        engine: Rc<RefCell<EngineWorld>>,
        src: &str,
        table: &[PrefWrite],
        ui_preview: bool,
    ) -> Self {
        let prefs = Rc::new(RefCell::new(PrefsState {
            confirmed: table
                .iter()
                .map(|write| (write.key.clone(), write.value.clone()))
                .collect(),
            ui_preview,
            ..PrefsState::default()
        }));
        let prefs_outbox = Rc::new(RefCell::new(Vec::new()));
        let save = Rc::new(RefCell::new(SaveState::default()));
        Self::with_channel(engine, src, prefs, prefs_outbox, save)
    }

    /// The context construction around existing host channels: every new
    /// script session builds them, and a swapped world keeps the old ones
    /// (prefs, outbox and save state are host state, not world state).
    fn with_channel(
        engine: Rc<RefCell<EngineWorld>>,
        src: &str,
        prefs: Rc<RefCell<PrefsState>>,
        prefs_outbox: Rc<RefCell<Vec<PrefWrite>>>,
        save: Rc<RefCell<SaveState>>,
    ) -> Self {
        let counters = Rc::new(ScriptCounters::default());
        {
            let mut state = save.borrow_mut();
            state.script_src = Some(Arc::from(src));
            state.ui_preview = prefs.borrow().ui_preview;
        }
        let mut sim = Self {
            engine,
            vm: None,
            fuse: ScriptFuse::default(),
            accumulator: 0.0,
            draw_current: false,
            frames: 0,
            loads: 0,
            counters: Rc::clone(&counters),
            script_ms: 0.0,
            save: Rc::clone(&save),
            prefs: Rc::clone(&prefs),
            prefs_outbox: Rc::clone(&prefs_outbox),
            ui_removals: UiRemovals::default(),
            camera_from: None,
            camera_to: None,
        };
        if let Some(violation) = sim.engine.borrow().sim_order_violation() {
            let line =
                format!("[colina] sim schedule audit failed, simulation disabled: {violation}");
            sim.fuse.record(line);
        }
        let vm = match QuickJsVm::new(counters) {
            Ok(vm) => vm,
            Err(err) => {
                sim.fuse
                    .record(format!("[colina] QuickJS runtime creation failed: {err:?}"));
                return sim;
            }
        };
        if let Err(err) = vm.bind_api(Rc::clone(&sim.engine)) {
            // Bind failure keeps the VM (REPL still works); callbacks then trip the fuse for lack of the engine table.
            sim.fuse
                .record(format!("[colina] engine.* bind failed: {err:?}"));
        }
        if let Err(err) = vm.bind_save(&sim.engine, Rc::clone(&save)) {
            sim.fuse
                .record(format!("[colina] engine.save bind failed: {err:?}"));
        }
        if let Err(err) =
            vm.bind_prefs(&sim.engine, Rc::clone(&prefs), Rc::clone(&sim.prefs_outbox))
        {
            sim.fuse
                .record(format!("[colina] engine.prefs bind failed: {err:?}"));
        }
        if let Err(err) = vm.bind_positions(&sim.engine) {
            sim.fuse
                .record(format!("[colina] engine.positions bind failed: {err:?}"));
        }
        sim.vm = Some(vm);
        if let Err(err) = sim.eval_boot(src) {
            log::error!("[colina] boot evaluation failed: {err}");
        }
        sim
    }

    /// Boot evaluation (game side): failures count toward the fuse.
    fn eval_boot(&mut self, src: &str) -> Result<(), String> {
        let Some(vm) = &self.vm else {
            return Err("[colina] script engine unavailable (degraded mode)".into());
        };
        match vm.eval(src) {
            Ok(()) => Ok(()),
            Err(err) => {
                let line = err.message.clone();
                self.fuse.record_failure(&err, line);
                Err(err.message)
            }
        }
    }

    /// REPL / tooling evaluation: errors return verbatim for display, **not** counted toward
    /// the game fuse (16 typos must not kill the script); success resets the fuse (hot swap).
    pub fn eval_script(&mut self, src: &str) -> Result<(), String> {
        let Some(vm) = &self.vm else {
            return Err("[colina] script engine unavailable (degraded mode)".into());
        };
        match vm.eval(src) {
            Ok(()) => {
                self.fuse.reset();
                Ok(())
            }
            Err(err) => Err(err.message),
        }
    }

    /// Replace the running script on the same engine world (authoring hot
    /// reload). The new VM is built and evaluated first; a failure keeps the
    /// old VM and the old script and does **not** count toward the fuse. On
    /// success the old VM's lent columns (if any) are detached, the column
    /// store is rebuilt from the ECS, and the new VM takes over with a cleared
    /// fuse. `init` is not called: the world already exists, the same rule as
    /// [`resume`](Self::resume).
    pub fn reload_script(&mut self, src: &str) -> Result<(), String> {
        let outcome = self.reload_script_inner(src);
        // A reload is authoring work, not a game frame.
        let _ = self.take_script_metrics();
        outcome
    }

    fn reload_script_inner(&mut self, src: &str) -> Result<(), String> {
        let was_lent = self.engine.borrow().sprites().lent();
        // The digest gate follows the script the VM runs: publish the new
        // source while the new VM evaluates it, and put the old one back (with
        // the old queue) when the reload is refused.
        let previous_src = self.save.borrow().script_src.clone();
        let queued = self.save.borrow().requests.len();
        // A new script's top level can `set` prefs while it evaluates; a
        // refused reload must take those writes back, like the save queue.
        let previous_pending = self.prefs.borrow().pending.clone();
        let previous_outbox = self.prefs_outbox.borrow().clone();
        self.save.borrow_mut().script_src = Some(Arc::from(src));
        let new_vm = match Self::build_script_vm(
            &self.engine,
            src,
            was_lent,
            &self.counters,
            &self.save,
            &self.prefs,
            &self.prefs_outbox,
        ) {
            Ok(vm) => vm,
            Err(err) => {
                let mut save = self.save.borrow_mut();
                save.script_src = previous_src;
                save.requests.truncate(queued);
                self.prefs.borrow_mut().pending = previous_pending;
                *self.prefs_outbox.borrow_mut() = previous_outbox;
                return Err(err);
            }
        };
        if was_lent {
            self.detach_lent_columns();
        }
        // A world accepted against the old script belongs to it; the new
        // script must not apply it at the next tick (it is dropped here
        // instead of surfacing as a digest-mismatch red line a tick later).
        self.save.borrow_mut().pending_deliver = None;
        self.vm = Some(new_vm);
        self.fuse.reset();
        Ok(())
    }

    /// Build a fresh VM on `engine` and evaluate `src`; the old VM is not
    /// touched. A new script that lends the columns and then throws is cleaned
    /// up here (detach + rebuild) so the engine never keeps a lend owned by a
    /// dropped VM.
    fn build_script_vm(
        engine: &Rc<RefCell<EngineWorld>>,
        src: &str,
        was_lent: bool,
        counters: &Rc<ScriptCounters>,
        save: &Rc<RefCell<SaveState>>,
        prefs: &Rc<RefCell<PrefsState>>,
        prefs_outbox: &Rc<RefCell<Vec<PrefWrite>>>,
    ) -> Result<QuickJsVm, String> {
        let vm = QuickJsVm::new(Rc::clone(counters))
            .map_err(|err| format!("[colina] QuickJS runtime creation failed: {err:?}"))?;
        vm.bind_api(Rc::clone(engine))
            .map_err(|err| format!("[colina] engine.* bind failed: {err:?}"))?;
        vm.bind_save(engine, Rc::clone(save))
            .map_err(|err| format!("[colina] engine.save bind failed: {err:?}"))?;
        vm.bind_prefs(engine, Rc::clone(prefs), Rc::clone(prefs_outbox))
            .map_err(|err| format!("[colina] engine.prefs bind failed: {err:?}"))?;
        vm.bind_positions(engine)
            .map_err(|err| format!("[colina] engine.positions bind failed: {err:?}"))?;
        match vm.eval(src) {
            Ok(()) => Ok(vm),
            Err(err) => {
                // Top-level code may have lent the columns before throwing.
                // The old VM could not lend while it still owned them, so this
                // is only the new VM's lend.
                if !was_lent && engine.borrow().sprites().lent() {
                    let generation = engine.borrow().sprites().generation();
                    if let Err(msg) = vm.with_ctx(|js| crate::soa::detach_lent(js, generation)) {
                        log::error!("[colina] SoA detach after a failed reload failed: {msg}");
                    }
                    let _ = engine.borrow_mut().sprites_rebuild();
                }
                Err(err.message)
            }
        }
    }

    /// Detach the old VM's lent columns and rebuild the store from the ECS
    /// before the old VM is dropped.
    fn detach_lent_columns(&mut self) {
        let generation = self.engine.borrow().sprites().generation();
        if let Some(vm) = &self.vm {
            if let Err(msg) = vm.with_ctx(|js| crate::soa::detach_lent(js, generation)) {
                log::error!("[colina] SoA detach on script reload failed: {msg}");
            }
        }
        let _ = self.engine.borrow_mut().sprites_rebuild();
    }

    /// Take the host events `engine.emit` queued since the last call, oldest
    /// first, plus the number dropped since then.
    pub fn drain_script_events(&mut self) -> (Vec<colina_engine::ScriptEvent>, u64) {
        self.engine.borrow_mut().drain_script_events()
    }

    /// Take the script's save requests since the last drain, oldest first.
    /// The host writes each `Store` and fetches bytes for each `Load`.
    pub fn take_save_requests(&mut self) -> Vec<SaveRequest> {
        std::mem::take(&mut self.save.borrow_mut().requests)
    }

    /// Take the prefs writes the script queued for the host since the last
    /// call, oldest first. One row per key: a later `set` replaced the value
    /// and kept the position. The host persists each row, then pushes the
    /// confirmed table back with [`AppSim::set_prefs_table`].
    pub fn take_prefs_requests(&mut self) -> Vec<PrefWrite> {
        std::mem::take(&mut self.prefs_outbox.borrow_mut())
    }

    /// Replace the host-confirmed prefs table and drop the writes still
    /// waiting for confirmation. The host is the authority: it pushes the
    /// table after the requests it drained were persisted.
    pub fn set_prefs_table(&mut self, table: &[PrefWrite]) {
        let confirmed = table
            .iter()
            .map(|write| (write.key.clone(), write.value.clone()))
            .collect();
        let mut prefs = self.prefs.borrow_mut();
        prefs.confirmed = confirmed;
        prefs.pending.clear();
    }

    /// `engine.prefs.set` calls this session refused under
    /// [`AppSim::resume_preview`], one count per call. Host-facing channel
    /// state like the save refusals: it enters no world, the state hash or a
    /// save body, and a non-preview session reports zero.
    pub fn prefs_refusals(&self) -> u64 {
        self.prefs.borrow().set_refusals
    }

    /// Save calls this session refused under [`AppSim::resume_preview`],
    /// counted per call. Host-facing channel state: it enters no world, the
    /// state hash or a save body, and a non-preview session reports zeros.
    pub fn save_refusals(&self) -> SaveRefusals {
        self.save.borrow().refusals
    }

    /// Hand the host's bytes for `slot` to the binding: decode the container
    /// and compare its script digest with the running script source, then its
    /// table digest with the world's loaded table snapshot. Only a clean pair
    /// is parked for the next tick; anything else is red text and leaves the
    /// world exactly as it is. A second delivery while one already waits is
    /// refused (`false`), never silently replaced. A UI preview session
    /// refuses every delivery before unpacking: its context must not be
    /// swapped for one without the preview flag. That refusal is a host call,
    /// so it does not count toward [`AppSim::save_refusals`].
    pub fn deliver_save_bytes(&mut self, slot: u32, bytes: &[u8]) -> bool {
        if self.save.borrow().ui_preview {
            self.log_save("save load failed: a UI preview session does not load saves");
            return false;
        }
        if self.save.borrow().pending_deliver.is_some() {
            self.log_save("save load failed: a saved world is already pending");
            return false;
        }
        if !(1..=8).contains(&slot) {
            self.log_save("save load failed: slot must be 1..8");
            return false;
        }
        let Some(src) = self.save.borrow().script_src.clone() else {
            self.log_save("save load failed: no script source");
            return false;
        };
        let container = match unpack_save(bytes) {
            Ok(container) => container,
            Err(err) => {
                self.log_save(&format!("save load failed: {err}"));
                return false;
            }
        };
        if container.script != script_digest(&src) {
            self.log_save("save load failed: script digest mismatch");
            return false;
        }
        let current = self
            .engine
            .borrow()
            .table_snapshot_digest()
            .unwrap_or_else(empty_table_digest);
        if container.tables.unwrap_or_else(empty_table_digest) != current {
            self.log_save("save load failed: table digest mismatch");
            return false;
        }
        self.save.borrow_mut().pending_deliver = Some((slot, bytes.to_vec()));
        true
    }

    /// Refresh the host-pushed slot table (a display cache; it enters no
    /// script state and no save). Rows are sorted by slot so `save.list()`
    /// always answers ascending.
    pub fn set_save_slots(&mut self, slots: &[SaveSlotInfo]) {
        let mut next = slots.to_vec();
        next.sort_by_key(|entry| entry.slot);
        self.save.borrow_mut().slots = next;
    }

    /// Write one red-text save line: `engine.save` and delivery failures are
    /// visible in the engine's ScriptLog (and a native shell's stdout).
    fn log_save(&mut self, line: &str) {
        self.engine.borrow_mut().api_log(line);
    }

    /// Apply a delivered save at the tick boundary, before the engine steps.
    /// Any failure before the swap is red text and drops the pending world.
    fn apply_pending_load(&mut self) {
        let Some((_slot, bytes)) = self.save.borrow_mut().pending_deliver.take() else {
            return;
        };
        if self.save.borrow().script_src.is_none() {
            self.log_save("save load failed: no script source");
            return;
        }
        let container = match unpack_save(&bytes) {
            Ok(container) => container,
            Err(err) => {
                self.log_save(&format!("save load failed: {err}"));
                return;
            }
        };
        let loaded = match EngineWorld::load_body(container.version, &container.body) {
            Ok(loaded) => loaded,
            Err(err) => {
                self.log_save(&format!("save load failed: {err}"));
                return;
            }
        };
        self.swap_world(loaded, "save loaded");
    }

    /// Apply a queued scene switch at the tick boundary, before the engine
    /// steps. The target document is resolved in a fresh world built at the
    /// old seed and layer mask with the session's prefab library and the old
    /// declared script state; any failure is one log line and the old scene
    /// keeps running.
    fn apply_pending_scene(&mut self, path: &str) {
        let file = {
            let old = self.engine.borrow();
            old.world()
                .get_resource::<SceneStore>()
                .and_then(|store| store.get(path))
        };
        let Some(file) = file else {
            self.engine
                .borrow_mut()
                .api_log(&format!("scene load failed: {path}: scene is not loaded"));
            return;
        };
        let (seed, mask, library, state) = {
            let old = self.engine.borrow();
            let world = old.world();
            let library = world
                .get_resource::<PrefabStore>()
                .map(|store| Arc::clone(&store.library))
                .unwrap_or_else(|| Arc::new(PrefabLibrary::new()));
            let state = world
                .get_resource::<ScriptState>()
                .cloned()
                .unwrap_or_default();
            (old.seed(), old.layer_mask(), library, state)
        };
        let (mut loaded, report) =
            match EngineWorld::from_scene_document((*file).clone(), seed, mask, &library) {
                Ok(assembled) => assembled,
                Err(error) => {
                    self.engine
                        .borrow_mut()
                        .api_log(&format!("scene load failed: {path}: {error}"));
                    return;
                }
            };
        loaded.world_mut().insert_resource(state);
        self.swap_world(loaded, &format!("scene loaded {path}"));
        for warning in &report.warnings {
            self.engine.borrow_mut().push_script_warning(warning);
        }
    }

    /// Swap in a world assembled before the tick (a loaded save or a scene
    /// switch): carry the session resources, move the replaced context's
    /// untaken log lines ahead of the new top level, resume the script source
    /// in a fresh context with the same host channels and re-install the
    /// world's display tables. `line` is the swap's own log line.
    fn swap_world(&mut self, loaded: EngineWorld, line: &str) {
        let Some(src) = self.save.borrow().script_src.clone() else {
            self.log_save("world swap failed: no script source");
            return;
        };
        let (keys, textures, clips, sets, tables, tilesets, prefabs, scenes) = {
            let old = self.engine.borrow();
            let world = old.world();
            (
                world.get_resource::<SpriteKeyTable>().cloned(),
                world.get_resource::<TextureSlots>().cloned(),
                world.get_resource::<ClipTable>().cloned(),
                world.get_resource::<AnimSetTable>().cloned(),
                world.get_resource::<TableStore>().cloned(),
                world.get_resource::<TileSetStore>().cloned(),
                world.get_resource::<PrefabStore>().cloned(),
                world.get_resource::<SceneStore>().cloned(),
            )
        };
        let pending_logs = self.engine.borrow_mut().drain_script_log();
        let pending_warnings = self.engine.borrow_mut().drain_script_warnings();
        let mut loaded = loaded;
        // The loaded world reads the table and tile set snapshots this session
        // ran with, resolves prefabs and scenes from the same snapshots, and
        // keeps one red line per missing table path across the swap; all are
        // installed before the loaded top level runs.
        if let Some(tables) = tables {
            loaded.world_mut().insert_resource(tables);
        }
        if let Some(tilesets) = tilesets {
            loaded.world_mut().insert_resource(tilesets);
        }
        if let Some(prefabs) = prefabs {
            loaded.world_mut().insert_resource(prefabs);
        }
        if let Some(scenes) = scenes {
            loaded.world_mut().insert_resource(scenes);
        }
        loaded.copy_table_miss_log_from(&self.engine.borrow());
        if let Some(keys) = keys {
            loaded.world_mut().insert_resource(keys);
        }
        // The replaced context's untaken lines go ahead of the new top level;
        // they already printed when written, so they only re-enter the queue.
        for line in &pending_logs {
            loaded.push_script_log(line);
        }
        for line in &pending_warnings {
            loaded.push_script_warning(line);
        }
        // A world swap keeps the prefs and save channels: the new script's
        // first top level runs before the host could re-push anything, so the
        // confirmed rows, pending writes, outbox, slot table and untaken save
        // requests all travel into the new context.
        let save = Rc::clone(&self.save);
        save.borrow_mut().last_store_tick = None;
        let mut resumed = AppSim::resume_with_channel(
            loaded,
            &src,
            Rc::clone(&self.prefs),
            Rc::clone(&self.prefs_outbox),
            save,
        );
        {
            let mut engine = resumed.engine.borrow_mut();
            let world = engine.world_mut();
            if let Some(textures) = textures {
                world.insert_resource(textures);
            }
            if let Some(clips) = clips {
                world.insert_resource(clips);
            }
            if let Some(sets) = sets {
                world.insert_resource(sets);
            }
        }
        // A world swap is a discontinuity: refresh the columns and draw the
        // loaded tick exactly, like the host's texture-slot reinstall.
        resumed.sync_after_edit();
        resumed.loads = self.loads + 1;
        resumed.engine.borrow_mut().api_log(line);
        *self = resumed;
    }

    /// Successful tick-boundary world swaps so far: one per delivered save
    /// that was applied or queued scene switch that completed. A refused
    /// delivery or failed switch never counts, and the counter is host-facing
    /// state only (it enters no world, hash or save).
    pub fn load_count(&self) -> u64 {
        self.loads
    }

    /// Take the `engine.ui.*` commands queued since the last call, oldest
    /// first, plus the number dropped since then. The batch also updates the
    /// node links a remove needs to name the whole subtree a button or number
    /// sits in.
    pub fn drain_ui_commands(&mut self) -> (Vec<UiCommand>, u64) {
        let (commands, dropped) = self.engine.borrow_mut().drain_ui_commands();
        for command in &commands {
            match command.op {
                UiOp::Add { id, parent } => self.ui_removals.add(id, parent),
                UiOp::Edit {
                    edit: UiEdit::Remove,
                    id,
                } => self.ui_removals.remove(id),
                _ => {}
            }
        }
        (commands, dropped)
    }

    /// Queue one discrete pointer action for the running script.
    pub fn push_ui_pointer(
        &mut self,
        kind: UiPointerKind,
        node: u32,
        path: Vec<u32>,
        x: f32,
        y: f32,
        button: u8,
    ) {
        self.engine
            .borrow_mut()
            .push_ui_pointer(kind, node, path, x, y, button);
    }

    /// Replace the hover state the running script diffs against.
    pub fn set_ui_hover(&mut self, hover: Option<UiHover>) {
        self.engine.borrow_mut().set_ui_hover(hover);
    }

    /// Record one scroll container's net offset.
    pub fn set_ui_scroll(&mut self, scroll: UiScroll) {
        self.engine.borrow_mut().set_ui_scroll(scroll);
    }

    /// Forget queued actions and both sides of the state diff, plus a batch
    /// the tick preserved for the script.
    pub fn clear_ui_events(&mut self) {
        self.engine.borrow_mut().clear_ui_events();
        if let Some(vm) = &self.vm {
            vm.clear_ui_events();
        }
    }

    /// Queued actions and drops since the last clear.
    pub fn ui_event_counts(&self) -> (usize, u64) {
        self.engine.borrow().ui_event_counts()
    }

    /// Evaluate an expression to f64 (test/diagnostic use; does not count toward the fuse).
    pub fn eval_script_f64(&mut self, src: &str) -> Result<f64, String> {
        let Some(vm) = &self.vm else {
            return Err("[colina] script engine unavailable (degraded mode)".into());
        };
        vm.eval_f64(src)
    }

    /// Step budget for one entry into script code (see
    /// [`crate::DEFAULT_STEP_BUDGET`]). A smaller budget makes a runaway
    /// script cost less per cut; a host that runs heavy scripts may raise it.
    pub fn set_script_step_budget(&mut self, steps: u64) {
        if let Some(vm) = &self.vm {
            vm.set_step_budget(steps);
        }
    }

    /// Call a user callback (init/update/exports/settle): throw -> red text + count; no calls once fused.
    fn call_callback(&mut self, name: &str, seconds: f64) {
        if self.fuse.tripped() {
            return;
        }
        if self.vm.is_none() {
            return;
        }
        let started = self.now_ms();
        let result = self
            .vm
            .as_ref()
            .map(|vm| vm.call(name, seconds))
            .unwrap_or(Ok(()));
        if let (Some(started), Some(ended)) = (started, self.now_ms()) {
            self.script_ms += (ended - started).max(0.0);
        }
        if let Err(err) = result {
            let kind = if err.watchdog { "watchdog" } else { "throw" };
            let line = format!("[colina] script '{name}' {kind}: {}", err.message);
            log::error!("{line}");
            self.fuse.record_failure(&err, line);
        }
    }

    /// Wall-clock milliseconds from the host clock; `None` when no clock is
    /// installed. Binding code never reads the wall clock itself (the
    /// deterministic simulation redline); each host installs its own clock.
    fn now_ms(&mut self) -> Option<f64> {
        self.counters.now_ms()
    }

    /// UI kit pass after `update`: click callbacks from the tick's batch, then
    /// the number refresh. A throw is a script callback failure (red text plus
    /// a fuse strike); the kit already ran the rest of the batch. With no
    /// registration the pass is skipped without entering the VM.
    fn dispatch_ui_kit(&mut self, batch: &str) {
        if self.fuse.tripped() {
            return;
        }
        if self.vm.as_ref().is_none_or(|vm| !vm.ui_kit_active()) {
            // Nothing is registered: the ids name dead nodes, and holding them
            // for a later context would only grow without end.
            self.ui_removals.removed.clear();
            return;
        }
        let removed = match self.ui_removals.removed_json() {
            Some(json) => json,
            None => "[]".to_owned(),
        };
        let started = self.now_ms();
        let result = self
            .vm
            .as_ref()
            .map(|vm| vm.dispatch_ui_kit(batch, &removed))
            .unwrap_or(Ok(()));
        self.ui_removals.removed.clear();
        if let (Some(started), Some(ended)) = (started, self.now_ms()) {
            self.script_ms += (ended - started).max(0.0);
        }
        if let Err(err) = result {
            let kind = if err.watchdog { "watchdog" } else { "throw" };
            let line = format!("[colina] script 'ui kit' {kind}: {}", err.message);
            log::error!("{line}");
            self.fuse.record_failure(&err, line);
        }
    }

    /// Install the host's wall clock for `script_frame_ms` and the collision
    /// meters. The wasm host passes `performance.now`; a native shell passes
    /// `Instant`.
    pub fn set_clock(&mut self, clock: Box<dyn FnMut() -> f64>) {
        self.counters.set_clock(clock);
    }

    pub fn has_clock(&self) -> bool {
        self.counters.has_clock()
    }

    /// Take the script and engine work meters since the last take and reset
    /// the window. A host calls this once per frame, after advancing the
    /// simulation.
    pub fn take_script_metrics(&mut self) -> ScriptMetrics {
        let (entity_calls, allocs) = self.counters.take();
        let meters = self.engine.borrow_mut().take_collision_meters();
        let sprite = self.engine.borrow_mut().sprites_mut().take_meters();
        let swarm = self.engine.borrow_mut().take_swarm_work_meters();
        let tile = self.engine.borrow().tile_meters();
        ScriptMetrics {
            entity_calls,
            frame_ms: std::mem::take(&mut self.script_ms),
            allocs,
            collision_queries: meters.queries,
            collision_pair_tests: meters.pair_tests,
            collision_ms: meters.query_ms,
            sprite_rows: sprite.rows,
            sprite_sorts: sprite.sorts,
            sprite_structural: sprite.structural,
            tile_chunks: tile.chunks,
            tile_dirty: tile.dirty,
            swarm_rebuilds: swarm.rebuilds,
            swarm_rows: swarm.rows,
            swarm_phase_rows: swarm.phase_rows,
        }
    }

    /// Call a script function by name (e.g. "report"). The fuse counter applies.
    pub fn call_script(&mut self, name: &str) {
        self.call_callback(name, 0.0);
    }

    /// Settle one host-measured suspend gap (window hidden, occluded tab,
    /// system sleep) in a single script `settle(seconds)` callback. The gap is
    /// not simulated tick by tick and the fixed-step ledger does not move:
    /// no tick runs, so the accumulator, `SimTime` and `frames` stay put. A
    /// non-finite or non-positive gap is refused; a longer one is clamped to
    /// [`MAX_SETTLE_SECONDS`]. Returns true when the gap was accepted (a
    /// script without `settle` is a no-op, and one whose callback throws still
    /// returns true: the throw is the fuse's business).
    pub fn settle_suspended(&mut self, seconds: f64) -> bool {
        if !seconds.is_finite() || seconds <= 0.0 {
            return false;
        }
        self.call_callback("settle", seconds.min(MAX_SETTLE_SECONDS));
        true
    }

    /// Advance wall-clock `dt`, stepping the engine at a fixed 60 Hz. A
    /// non-finite or non-positive `dt` is refused before it reaches the
    /// accumulator: a host-side `f32::clamp(0.0, 0.1)` passes NaN through, so
    /// the guard is sealed here, at the single entry, and a poisoned `dt` can
    /// never freeze the fixed-step loop for good. A frame within an eighth of
    /// a step pulls the leftover toward half a step: the phase lock keeps a
    /// jittering 60 Hz host at one tick per frame instead of 0 and 2.
    pub fn advance(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.accumulator += dt;
        while self.accumulator >= STEP {
            self.step_fixed(STEP);
        }
        if (dt - STEP).abs() < STEP * STEP_BAND {
            self.accumulator = STEP * 0.5 + (self.accumulator - STEP * 0.5) * STEP_PULL;
        }
    }

    /// One fixed simulation step: the document world (no script context) runs
    /// animation only, while a play session runs the full simulation and its
    /// `update` callback. Shared by the host frame loop and the tooling
    /// single-step entry point.
    pub fn step_fixed(&mut self, dt: f32) {
        if self.vm.is_none() {
            self.advance_authoring(dt);
        } else {
            self.tick(dt);
        }
    }

    /// One authoring tick: only animation advances; no script callback runs.
    /// The fixed-step ledger (`accumulator`, `frames`, `elapsed`) moves the
    /// same way as a play tick.
    fn advance_authoring(&mut self, dt: f32) {
        self.draw_current = false;
        let outcome = self.engine.borrow_mut().tick_anim(dt);
        self.follow_lent(outcome);
        self.accumulator = (self.accumulator - dt).max(0.0);
        self.frames += 1;
    }

    /// One deterministic engine tick + one script `update(dt)` callback.
    pub fn tick(&mut self, dt: f32) {
        // A queued scene switch or a save delivered by the host swaps the
        // whole world here, before the step: the tick that follows runs on the
        // new world. Both queued in one tick apply load first, scene second.
        let scene = self.engine.borrow_mut().take_pending_scene();
        self.apply_pending_load();
        if let Some(path) = scene {
            self.apply_pending_scene(&path);
        }
        // A real tick opens a fresh interpolation window; an edit that lands
        // inside the tick's script callback sets the flag again below.
        self.draw_current = false;
        let outcome = self.engine.borrow_mut().tick(dt);
        self.follow_lent(outcome);
        // One UI batch per tick, taken before `update`: a script calling
        // `engine.ui.events()` inside its update gets the preserved batch, and
        // the kit dispatches the same batch after it. With no VM nothing can
        // ever ask, so the queue keeps its old accounting instead.
        let batch = if self.vm.is_some() {
            self.engine.borrow_mut().api_ui_events()
        } else {
            String::new()
        };
        if !batch.is_empty() {
            if let Some(vm) = &self.vm {
                vm.preserve_ui_events(batch.clone());
            }
        }
        self.call_callback("update", f64::from(dt));
        self.dispatch_ui_kit(if batch.is_empty() { "[]" } else { &batch });
        // Latch the tick's script camera target: the frame blends between
        // this tick and the previous one by the sprite share, so the camera
        // and the sprites always span the same two ticks (a per-frame take
        // would drop every target but the last on a frame that ran several).
        let target = self.engine.borrow_mut().take_camera_target();
        self.camera_from = self.camera_to;
        if target.is_some() {
            self.camera_to = target;
        }
        // A script may rebind sprites after its tick's column refresh
        // (`engine.anim.play`); one more read shows the frame this tick.
        if self.engine.borrow().bindings_dirty() {
            self.sync_after_edit();
        }
        self.accumulator = (self.accumulator - dt).max(0.0);
        self.frames += 1;
    }

    /// Lent-state follow-up after a column refresh (column-store lending channel): structural
    /// change -> detach + tombstone + engine rebuild; steady state -> the no-JS window writes
    /// ECS values into the same JS memory.
    fn follow_lent(&mut self, outcome: Refresh) {
        if !self.engine.borrow().sprites().lent() {
            return;
        }
        match outcome {
            Refresh::Structural(new_gen) => self.reconcile_structural(new_gen),
            Refresh::Steady(_) => {
                let Self { vm, engine, .. } = self;
                if let Some(vm) = vm.as_ref() {
                    if let Err(msg) = vm.with_ctx(|js| crate::soa::write_lent_xy(js, engine)) {
                        log::error!("[colina] SoA write window failed: {msg}");
                    }
                }
            }
        }
    }

    /// Bring the column store to the current ECS state after an authoring edit
    /// outside [`tick`](Self::tick). Unlike [`refresh_columns`](Self::refresh_columns)
    /// this re-reads unconditionally: a field write leaves the structure
    /// revision alone, so a staleness check would miss it. The refresh is
    /// followed by the same lending step a tick runs. The simulation does not
    /// advance: `frames`, the accumulator and `elapsed` stay put, and the next
    /// `frame()` draws the edited world.
    pub fn sync_after_edit(&mut self) {
        let outcome = self.engine.borrow_mut().refresh_sprites();
        self.follow_lent(outcome);
        // An edit is a discontinuity, not motion: draw it exactly rather than
        // interpolating from the pre-edit tick (which would leave the sprite
        // one edit behind the selection frame until the next tick).
        self.draw_current = true;
    }

    /// Force the column view's alpha to 1 (the current tick) or resume the
    /// accumulator share. The paused host sets this every frame so a still
    /// document never draws the previous tick's pose.
    pub fn set_draw_current(&mut self, current: bool) {
        self.draw_current = current;
    }

    /// Bring the column store up to date after the ECS changed outside
    /// [`tick`](Self::tick) — a host spawning or clearing while its simulation
    /// stands still. Does nothing when the columns are current; a lent store
    /// goes through the same detach-and-rebuild as a structural tick. Rendering
    /// and the bulk snapshot read the columns, so without this the edit shows
    /// up only on the next tick.
    pub fn refresh_columns(&mut self) {
        if !self.engine.borrow().columns_stale() {
            return;
        }
        let outcome = self.engine.borrow_mut().refresh_sprites();
        if self.engine.borrow().sprites().lent() {
            if let Refresh::Structural(new_gen) = outcome {
                self.reconcile_structural(new_gen);
            }
        }
    }

    /// Lending follow-up of a structural refresh: the borrower detaches the old
    /// x/y buffers (tombstoning the script's views) and rebuilds the rows.
    fn reconcile_structural(&mut self, new_gen: u64) {
        let Self { vm, engine, .. } = self;
        if let Some(vm) = vm.as_ref() {
            if let Err(msg) = vm.with_ctx(|js| crate::soa::detach_lent(js, new_gen)) {
                log::error!("[colina] SoA detach failed: {msg}");
            }
        }
        let _ = engine.borrow_mut().sprites_rebuild();
    }

    pub fn script_error_count(&self) -> u32 {
        self.fuse.error_count()
    }

    pub fn last_script_error(&self) -> Option<&str> {
        self.fuse.last_error()
    }

    pub fn fuse_tripped(&self) -> bool {
        self.fuse.tripped()
    }

    pub fn entities(&self) -> usize {
        self.engine.borrow().entity_count()
    }

    pub fn monsters(&self) -> u64 {
        self.engine.borrow().count_monsters()
    }

    pub fn players(&self) -> u64 {
        self.engine.borrow().count_players()
    }

    pub fn elapsed(&self) -> f32 {
        self.engine.borrow().elapsed()
    }

    /// The QuickJS runtime exists: script callbacks and the REPL can run (a
    /// missing runtime is the pure-engine degraded mode).
    pub fn script_available(&self) -> bool {
        self.vm.is_some()
    }

    /// Sprites in the column store — what the renderer draws and the bulk
    /// snapshot copies (the entity count also sees non-sprite entities).
    pub fn sprite_count(&self) -> usize {
        self.engine.borrow().sprites().len()
    }

    /// `engine.log` lines since the last call, oldest first.
    pub fn drain_script_log(&mut self) -> Vec<String> {
        self.engine.borrow_mut().drain_script_log()
    }

    /// `engine.warn` lines since the last call, oldest first.
    pub fn drain_script_warnings(&mut self) -> Vec<String> {
        self.engine.borrow_mut().drain_script_warnings()
    }

    /// The share this frame draws between the previous tick and the current
    /// one: the fixed-step accumulator's leftover fraction, or exactly `1`
    /// when the host asked for the current pose (paused / after an edit).
    /// Every per-frame display value that follows tick-quantized state — the
    /// sprite columns, a script camera — must use this one number, or the
    /// two parts of the picture drift apart within a tick.
    pub fn draw_alpha(&self) -> f32 {
        if self.draw_current {
            1.0
        } else {
            (self.accumulator / STEP).clamp(0.0, 1.0)
        }
    }

    /// The script camera this frame draws with: the last two tick targets
    /// blended by [`AppSim::draw_alpha`], the same window the sprite columns
    /// draw across. The first latched target (no previous tick) reads exactly,
    /// and a tick without a target holds the camera still.
    pub fn draw_script_camera(&self) -> Option<CameraTarget> {
        let target = self.camera_to?;
        let Some(previous) = self.camera_from else {
            return Some(target);
        };
        let alpha = self.draw_alpha();
        Some(CameraTarget {
            center: previous.center + (target.center - previous.center) * alpha,
            zoom: target.zoom,
        })
    }

    /// The newest latched script camera target, unblended: what a host keeps
    /// as "where the session camera last aimed".
    pub fn latest_script_camera(&self) -> Option<CameraTarget> {
        self.camera_to
    }

    /// Forget both latched script camera targets. A host parking this
    /// simulation clears them so a resumed authoring world never replays a
    /// target from before the session.
    pub fn clear_script_camera(&mut self) {
        self.camera_from = None;
        self.camera_to = None;
    }

    /// The only channel for rendering and host UI to consume the column store (column-store dual-channel
    /// rule: one bulk call, no per-entity traffic).
    ///
    /// Lent state: x/y ownership is in the JS GC — the no-JS window recovers the same memory
    /// and assembles all four columns (zero JS inside; length mismatch = empty columns +
    /// red text, never a panic — the old code returned `cols()` directly, empty lent x/y
    /// panicked render out of bounds and wedged the wasm-bindgen object; found in review).
    pub fn with_sprite_columns<R>(&mut self, f: impl FnOnce(SpriteCols<'_>) -> R) -> R {
        self.with_columns(|cols, _tiles| f(cols))
    }

    /// The sprite columns and the tile chunk plane in one borrow: the tile
    /// plane carries the merged draw index, so the renderer draws both planes
    /// in one sorted pass. Lent state follows the same no-JS window as
    /// [`Self::with_sprite_columns`].
    pub fn with_sprite_and_tile_columns<R>(
        &mut self,
        f: impl FnOnce(SpriteCols<'_>, Option<TileCols<'_>>) -> R,
    ) -> R {
        self.with_columns(f)
    }

    fn with_columns<R>(&mut self, f: impl FnOnce(SpriteCols<'_>, Option<TileCols<'_>>) -> R) -> R {
        // Render interpolation rides on the fixed-step accumulator: the frame
        // draws between the previous tick and the current one by this share.
        // An edit / paused host draws the current tick exactly instead.
        let alpha = self.draw_alpha();
        if self.vm.is_none() {
            let engine = self.engine.borrow();
            let soa = engine.sprites();
            if !soa.lent() {
                // A scriptless world owns its columns: hand them out whole, or
                // the authoring viewport would draw nothing.
                return engine.with_render_columns(alpha, None, f);
            }
            // A lent store belongs to a VM that is gone. The lending channel
            // cannot recover x/y without a context, so this frame degrades to
            // empty columns instead of reading a store nobody owns.
            let cols = soa.cols();
            return f(
                SpriteCols {
                    x: &[],
                    y: &[],
                    prev_x: &[],
                    prev_y: &[],
                    linear: &[],
                    width: cols.width,
                    height: cols.height,
                    team: cols.team,
                    texture: cols.texture,
                    uv: cols.uv,
                    anchor: &[],
                    tint: cols.tint,
                    flash: cols.flash,
                    render_index: cols.render_index,
                    generation: cols.generation,
                    alpha,
                },
                None,
            );
        }
        let (generation, lent, width_len) = {
            let engine = self.engine.borrow();
            let soa = engine.sprites();
            (soa.generation(), soa.lent(), soa.len())
        };
        if !lent {
            let engine = self.engine.borrow();
            return engine.with_render_columns(alpha, None, f);
        }
        let Self { vm, engine, .. } = self;
        let Some(vm) = vm.as_ref() else {
            unreachable!("vm presence checked above");
        };
        vm.with_ctx(|js| -> R {
            let mut ab_x = match crate::soa::lent_ab(js, "x") {
                Ok(ab) => ab,
                Err(msg) => return degrade_frame(f, msg, generation, alpha),
            };
            let mut ab_y = match crate::soa::lent_ab(js, "y") {
                Ok(ab) => ab,
                Err(msg) => return degrade_frame(f, msg, generation, alpha),
            };
            // unsafe-reason: no-JS window protocol — no JS runs inside, the buffers are held by the
            // registry, same basis as soa::write_lent_xy (the length reconcile below guards desync)
            let x = unsafe { crate::soa::f64_mut(&mut ab_x) };
            let y = unsafe { crate::soa::f64_mut(&mut ab_y) };
            match (x, y) {
                (Ok(x), Ok(y)) if x.len() == width_len && y.len() == width_len => {
                    let engine = engine.borrow();
                    engine.with_render_columns(alpha, Some((&*x, &*y)), f)
                }
                _ => degrade_frame(
                    f,
                    "lent column length/shape does not match the engine columns (structural desync?)"
                        .into(),
                    generation,
                    alpha,
                ),
            }
        })
    }
}

/// Deterministic probe of the script path: a real QuickJS binding running the
/// shipped `boot.js`. Steps `ticks` fixed frames and returns the simulation
/// state digest (the native golden anchor for the script channel).
pub fn script_boot(seed: u64, ticks: u32) -> Result<StateDigest, StateHashError> {
    let mut sim = AppSim::boot_with_seed(BOOT_JS, seed);
    for _ in 0..ticks {
        sim.tick(STEP);
    }
    let world = sim.engine.borrow();
    state_hash(world.world())
}

/// Degraded frame when the lent-column window fails (red text + empty columns, never a panic).
fn degrade_frame<R>(
    f: impl FnOnce(SpriteCols<'_>, Option<TileCols<'_>>) -> R,
    msg: String,
    generation: u64,
    alpha: f32,
) -> R {
    log::error!("[colina] lent-column render window failed (degraded to an empty frame): {msg}");
    f(
        SpriteCols {
            x: &[],
            y: &[],
            prev_x: &[],
            prev_y: &[],
            linear: &[],
            width: &[],
            height: &[],
            team: &[],
            texture: &[],
            uv: &[],
            anchor: &[],
            tint: &[],
            flash: &[],
            render_index: &[],
            generation,
            alpha,
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTLE_JS: &str =
        "globalThis.got = 0; function settle(seconds) { globalThis.got = seconds; }";

    #[test]
    fn take_script_metrics_carries_column_store_and_swarm_work_meters() {
        let mut world = EngineWorld::new();
        world.spawn_monster(10.0, 20.0);
        let mut sim = AppSim::without_script(world);
        sim.tick(STEP);
        let metrics = sim.take_script_metrics();
        assert_eq!(metrics.sprite_rows, 1);
        assert_eq!(metrics.sprite_sorts, 1);
        assert_eq!(metrics.sprite_structural, 1);
        assert_eq!(metrics.swarm_rebuilds, 1);
        assert_eq!(metrics.swarm_rows, 0);
        assert_eq!(metrics.swarm_phase_rows, 0);
        let again = sim.take_script_metrics();
        assert_eq!(again.sprite_rows, 1, "latest row counts survive a take");
        assert_eq!(again.sprite_sorts, 0);
        assert_eq!(again.sprite_structural, 0);
        assert_eq!(again.swarm_rebuilds, 0);
        assert_eq!(again.swarm_rows, 0);
        assert_eq!(again.swarm_phase_rows, 0);
    }

    #[test]
    fn settle_clamps_at_the_ceiling_and_leaves_the_fixed_step_ledger_alone() {
        let mut sim = AppSim::boot(SETTLE_JS);
        assert!(sim.settle_suspended(MAX_SETTLE_SECONDS + 1.0));
        assert_eq!(
            sim.eval_script_f64("got").expect("the callback ran"),
            MAX_SETTLE_SECONDS
        );
        assert_eq!(sim.frames, 0, "settle must not count a frame");
        assert_eq!(sim.accumulator, 0.0, "settle must not feed the accumulator");
        assert_eq!(sim.elapsed(), 0.0, "settle must not advance SimTime");
    }

    #[test]
    fn settle_refuses_non_finite_and_non_positive_gaps() {
        let mut sim = AppSim::boot(SETTLE_JS);
        for seconds in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!sim.settle_suspended(seconds), "{seconds} must be refused");
        }
        assert_eq!(
            sim.eval_script_f64("got").expect("the callback never ran"),
            0.0
        );
    }

    #[test]
    fn settle_passes_the_gap_as_f64_without_ticking() {
        let mut sim = AppSim::boot(SETTLE_JS);
        assert!(sim.settle_suspended(12.5));
        assert_eq!(
            sim.eval_script_f64("got")
                .expect("the callback ran")
                .to_bits(),
            12.5f64.to_bits()
        );
        assert_eq!(sim.frames, 0);
    }

    const UPDATE_JS: &str = "globalThis.ticks = 0; function update(dt) { globalThis.ticks += 1; }";

    #[test]
    fn a_scriptless_sim_hands_out_its_whole_columns() {
        let mut world = EngineWorld::new();
        world.spawn_monster(10.0, 20.0);
        world.spawn_monster(30.0, 40.0);
        let mut sim = AppSim::without_script(world);
        assert!(!sim.script_available(), "the document world has no VM");
        sim.refresh_columns();
        sim.with_sprite_columns(|cols| {
            assert_eq!(cols.x.len(), 2, "the authoring viewport must see rows");
            assert_eq!(cols.y.len(), 2);
            assert_eq!(cols.width.len(), 2);
            assert_eq!(cols.height.len(), 2);
            assert_eq!(cols.team.len(), 2);
            assert_eq!(cols.texture.len(), 2);
            assert_eq!(cols.uv.len(), 2);
            assert_eq!(cols.tint.len(), 2);
        });
        // A scriptless sim still steps its ECS world; only callbacks are gone.
        sim.tick(STEP);
        assert_eq!(sim.engine.borrow().elapsed(), STEP);
    }

    #[test]
    fn a_scriptless_advance_steps_animation_without_moving_entities() {
        use colina_engine::{
            Animator, AssetGuid, ClipDef, LocalTransform, LoopMode, SpriteTexture,
        };

        let clip_guid = AssetGuid::from_u128(7);
        let sheet = AssetGuid::from_u128(9);
        let mut world = EngineWorld::new();
        world.world_mut().resource_mut::<ClipTable>().insert(
            clip_guid,
            "anims/walk.clip",
            ClipDef {
                sheet,
                frames: vec![0, 1, 2],
                fps: 60,
                r#loop: LoopMode::Loop,
            },
        );
        let entity = world.spawn_monster(10.0, 20.0);
        world
            .world_mut()
            .entity_mut(entity)
            .insert((Animator::start(clip_guid), SpriteTexture::new(sheet)));
        let before = {
            let transform = world.world().get::<LocalTransform>(entity).unwrap();
            (transform.translation.x, transform.translation.y)
        };
        let mut sim = AppSim::without_script(world);
        sim.advance(STEP);
        assert_eq!(sim.frames, 1, "one authoring frame lands");
        assert_eq!(sim.elapsed(), STEP, "the animation tick advances SimTime");
        let engine = sim.engine.borrow();
        let transform = engine.world().get::<LocalTransform>(entity).unwrap();
        assert_eq!(
            (transform.translation.x, transform.translation.y),
            before,
            "velocity must not move the authoring entity"
        );
        let animator = engine.world().get::<Animator>(entity).unwrap();
        assert_eq!(animator.phase, 100, "one tick of normal-speed animation");
        let texture = engine.world().get::<SpriteTexture>(entity).unwrap();
        assert_eq!(texture.region, 1, "the animation frame advanced");
    }

    #[test]
    fn a_scriptless_sim_runs_no_callback_and_starts_with_empty_state() {
        let mut world = EngineWorld::new();
        world.spawn_monster(0.0, 0.0);
        let mut sim = AppSim::without_script(world);
        let before = sim.entities();
        sim.tick(STEP);
        assert_eq!(sim.script_error_count(), 0);
        assert_eq!(sim.last_script_error(), None);
        assert!(!sim.fuse_tripped());
        assert!(sim
            .engine
            .borrow()
            .script_state()
            .is_none_or(|state| state.is_empty()));
        assert_eq!(sim.entities(), before, "the tick runs no script spawn");
    }

    #[test]
    fn a_jittered_60_hz_frame_runs_one_tick_not_zero_and_two() {
        let mut sim = AppSim::boot(UPDATE_JS);
        let jitter = 0.000_9_f32;
        for frame in 0..500 {
            let dt = if frame % 2 == 0 {
                STEP - jitter
            } else {
                STEP + jitter
            };
            let before = sim.frames;
            sim.advance(dt);
            if frame == 0 {
                // The first frame is shorter than a step on an empty
                // accumulator, so there is no whole tick to land yet.
                assert_eq!(sim.frames, before, "the short first frame cannot tick");
                continue;
            }
            assert_eq!(
                sim.frames,
                before + 1,
                "frame {frame} at {dt} must run one tick, not alternate 0 and 2"
            );
        }
    }

    #[test]
    fn an_out_of_band_frame_leaves_the_leftover_alone() {
        let mut sim = AppSim::boot(UPDATE_JS);
        let dt = STEP * 1.2;
        sim.advance(dt);
        // `dt - STEP` is 0.2 steps; `STEP * 0.2` rounds one ulp lower in f32.
        let leftover = dt - STEP;
        assert!(
            (sim.accumulator - leftover).abs() <= leftover * 1e-9,
            "a 1.2-step frame keeps 0.2 steps of leftover: {}",
            sim.accumulator
        );

        let mut sim = AppSim::boot(UPDATE_JS);
        let dt = STEP * 1.1;
        sim.advance(dt);
        let expected = STEP * 0.5 + ((dt - STEP) - STEP * 0.5) * STEP_PULL;
        assert!(
            (sim.accumulator - expected).abs() <= expected * 1e-6,
            "a 1.1-step frame pulls the leftover toward half a step: {}",
            sim.accumulator
        );
    }

    #[test]
    fn a_59_94_hz_host_holds_the_fixed_rate_over_a_long_run() {
        let mut sim = AppSim::boot(UPDATE_JS);
        // 1000.0 / 59.94 ms per frame, in seconds.
        let dt = 1.0_f32 / 59.94;
        for _ in 0..6000 {
            sim.advance(dt);
        }
        let drift = (sim.frames as i64 - 6000).abs();
        assert!(
            drift <= 8,
            "6000 frames at 59.94 Hz stay within 8 ticks of 60 Hz: {}",
            sim.frames
        );
    }

    #[test]
    fn advance_refuses_non_finite_and_non_positive_dt() {
        let mut sim = AppSim::boot(UPDATE_JS);
        let mut locked = 0.0_f32;
        for dt in [f32::NAN, f32::INFINITY, -1e9] {
            let before = sim.frames;
            let before_acc = sim.accumulator;
            sim.advance(dt);
            assert_eq!(sim.frames, before, "{dt} must not step the simulation");
            assert_eq!(
                sim.accumulator, before_acc,
                "{dt} must not poison the accumulator"
            );
            sim.advance(STEP);
            assert_eq!(sim.frames, before + 1, "a valid step after {dt} must land");
            locked = STEP * 0.5 + (locked - STEP * 0.5) * STEP_PULL;
            assert!(
                (sim.accumulator - locked).abs() <= STEP * 1e-6,
                "a valid step after {dt} locks the leftover toward half a step: {}",
                sim.accumulator
            );
        }
        assert_eq!(
            sim.eval_script_f64("ticks").expect("the callback ran"),
            sim.frames as f64,
            "one script update per accepted tick"
        );
    }

    #[test]
    fn draw_alpha_is_the_accumulator_share_and_one_when_forced() {
        let mut sim = AppSim::boot(UPDATE_JS);
        assert_eq!(
            sim.draw_alpha(),
            0.0,
            "a fresh frame sits at the current tick"
        );
        sim.advance(STEP * 0.75);
        let alpha = sim.draw_alpha();
        assert!(
            (alpha - 0.75).abs() < 1e-5,
            "a 3/4-step frame draws 3/4 of the way: {alpha}"
        );
        sim.advance(STEP * 0.5);
        let alpha = sim.draw_alpha();
        assert_eq!(sim.frames, 1, "the half step landed a tick");
        assert!(
            (alpha - 0.25).abs() < 1e-5,
            "the leftover after the tick is the share: {alpha}"
        );
        sim.set_draw_current(true);
        assert_eq!(sim.draw_alpha(), 1.0, "a forced current pose reads exactly");
    }

    const CAMERA_JS: &str =
        "globalThis.calls = 0; function update(dt) { globalThis.calls += 1; engine.camera.set(globalThis.calls * 100, 0, 7); }";

    #[test]
    fn the_script_camera_blends_across_the_last_two_ticks() {
        let mut sim = AppSim::boot(CAMERA_JS);
        sim.tick(STEP);
        assert_eq!(
            sim.draw_script_camera().map(|target| target.center.x),
            Some(100.0),
            "the first latched target reads exactly (no previous tick)"
        );
        sim.tick(STEP);
        sim.accumulator = 0.0;
        assert_eq!(
            sim.draw_script_camera().map(|target| target.center.x),
            Some(100.0),
            "alpha 0 draws the previous tick's target, like the sprites"
        );
        sim.accumulator = STEP * 0.5;
        let mid = sim.draw_script_camera().expect("a target is latched");
        assert!(
            (mid.center.x - 150.0).abs() < 1e-3,
            "halfway between the two ticks: {}",
            mid.center.x
        );
        assert_eq!(mid.zoom, Some(7.0));
        sim.set_draw_current(true);
        assert_eq!(
            sim.draw_script_camera().map(|target| target.center.x),
            Some(200.0),
            "a forced current pose reads the newest target"
        );
        sim.clear_script_camera();
        assert!(sim.draw_script_camera().is_none());
        assert!(sim.latest_script_camera().is_none());
    }

    #[test]
    fn removal_tables_follow_live_nodes_and_record_the_removed_subtree() {
        let mut links = UiRemovals::default();
        links.add(1, 0);
        links.add(2, 1);
        links.add(3, 1);

        links.remove(2);
        assert_eq!(
            links.children.get(&1),
            Some(&HashSet::from([3u32])),
            "a directly removed child leaves its parent's set"
        );
        links.removed.clear(); // the host delivered this batch

        links.remove(1);
        let mut removed = links.removed.clone();
        removed.sort_unstable();
        assert_eq!(
            removed,
            vec![1, 3],
            "the subtree is 1 and 3; the already removed 2 does not return"
        );
        assert!(links.parents.is_empty(), "no parent links stay behind");
        assert!(links.children.is_empty(), "no child sets stay behind");
    }

    #[test]
    fn a_tick_without_a_camera_target_holds_the_last_one() {
        let mut sim = AppSim::boot(
            "globalThis.calls = 0; function update(dt) { globalThis.calls += 1; if (globalThis.calls === 1) engine.camera.set(100, 0); }",
        );
        sim.tick(STEP);
        sim.tick(STEP);
        sim.accumulator = STEP * 0.5;
        let drawn = sim.draw_script_camera().expect("the first target holds");
        assert_eq!(
            drawn.center.x, 100.0,
            "a tick without a target holds the camera still instead of replaying"
        );
    }

    #[test]
    fn a_table_digest_mismatch_refuses_delivery_and_parks_nothing() {
        use colina_engine::{pack_save, table_entries_digest, TableStore};

        let src = "function update(dt) {}";
        let mut world = EngineWorld::new();
        let mut entries = BTreeMap::new();
        entries.insert("data/demo.asset".to_owned(), Arc::from("{}"));
        let digest_a = table_entries_digest(std::iter::once(("data/demo.asset", "a")));
        world
            .world_mut()
            .insert_resource(TableStore::new(entries, digest_a));
        let body = world.save_body().expect("the world saves");
        let digest_b = table_entries_digest(std::iter::once(("data/demo.asset", "b")));
        let mismatch = pack_save(&body, script_digest(src), Some(digest_b)).expect("packs");
        let before = state_hash(world.world()).expect("the world hashes");
        let mut sim = AppSim::resume(world, src);
        assert!(
            !sim.deliver_save_bytes(1, &mismatch),
            "a table digest mismatch is refused"
        );
        assert!(
            sim.save.borrow().pending_deliver.is_none(),
            "a refused delivery parks nothing"
        );
        assert_eq!(
            state_hash(sim.engine.borrow().world()).expect("the world hashes"),
            before,
            "the refused delivery leaves the world untouched"
        );
        assert_eq!(
            sim.drain_script_log(),
            vec!["save load failed: table digest mismatch".to_owned()]
        );
        let matching = pack_save(&body, script_digest(src), Some(digest_a)).expect("packs");
        assert!(
            sim.deliver_save_bytes(1, &matching),
            "the matching table digest is accepted after the refusal"
        );
    }

    #[test]
    fn a_loaded_save_keeps_the_prefab_store_and_prefab_spawn() {
        use colina_engine::scene::{PrefabLibrary, PrefabStore};
        use colina_engine::{pack_save, AssetGuid, SceneFile, SceneKind};

        let src = r#"
            const id = engine.prefab.spawn("prefabs/turret.prefab", 10, 20);
            engine.log("spawned " + (id !== 0)); // libm-exempt: a script call, not a math call
        "#;
        let guid = AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_0101);
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(
                root,
                "Transform",
                serde_json::json!({ "translation": [0.0, 0.0] }),
            )
            .expect("prefab transform");
        let mut library = PrefabLibrary::new();
        library.insert(guid, prefab).expect("prefab registers");
        let library = Arc::new(library);
        let mut world = EngineWorld::new();
        world.world_mut().insert_resource(PrefabStore {
            library: Arc::clone(&library),
            paths: [("prefabs/turret.prefab".to_owned(), guid)]
                .into_iter()
                .collect(),
        });
        let body = world.save_body().expect("the world saves");
        let saved = pack_save(&body, script_digest(src), None).expect("the save packs");
        let mut sim = AppSim::resume(world, src);
        assert_eq!(
            sim.drain_script_log(),
            vec!["spawned true".to_owned()],
            "the prefab spawn works before the load"
        );
        let pending_before = sim.engine.borrow().entity_count();
        assert!(sim.deliver_save_bytes(1, &saved), "the save delivers");
        sim.tick(STEP);
        let logs = sim.drain_script_log();
        assert!(
            logs.iter().any(|line| line == "spawned true"),
            "prefab.spawn runs on the loaded world: {logs:?}"
        );
        assert_eq!(
            sim.last_script_error(),
            None,
            "the prefab spawn ran cleanly"
        );
        let engine = sim.engine.borrow();
        let store = engine
            .world()
            .get_resource::<PrefabStore>()
            .expect("the loaded world keeps the prefab store");
        assert_eq!(store.library.get(guid), library.get(guid));
        assert_eq!(
            store.paths.get("prefabs/turret.prefab"),
            Some(&guid),
            "the path table survives the load"
        );
        assert!(
            engine.entity_count() > 0,
            "the loaded world spawned the prefab after the swap (before the load: {pending_before})"
        );
    }
}
