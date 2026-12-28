//! The native API surface that scripting VMs bind against.
//!
//! The rule: **one API definition.** Scripts see the same `engine.*` table on
//! the QuickJS runtime VM (all platforms; tooling runs on the host (wasm) side,
//! and game scripts stay on this single VM for fidelity).

use std::collections::{BTreeMap, VecDeque};

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::Resource;
use glam::Vec2;
use serde::Serialize;

use crate::anim::{AnimSetTable, Animator, ClipDef, ClipTable};
use crate::assets::SpriteTexture;
use crate::audio::{AudioBus, AudioCommand, AudioCommands, AudioPlayOptions};
use crate::camera::ScriptCamera;
use crate::components::{SpriteColor, SwarmTally, Team, Tilemap, UserValue};
use crate::data::TableStore;
use crate::fx::{validate_burst, FxBurst, FxBurstOptions, FxCommands, FX_BURST_CAPACITY};
use crate::identity::{AssetGuid, OrderSerial};
use crate::input::InputState;
use crate::rng::RngDomain;
use crate::script_state::{ScriptState, StateValue};
use crate::soa::{BindingsDirty, SpriteSoa};
use crate::swarm::{
    profile_serial_of_id, SwarmEventKind, SwarmFilter, SwarmHeal, SwarmHit, SwarmMeters,
    SwarmProfileLives, SwarmProfileOverrides, SwarmStatusValues, SwarmTeamLive,
};
use crate::transform::GlobalTransform;
use crate::ui::{UiCommands, UiEdit, UiEvents};
use crate::world::{EngineWorld, UiViewport};

/// Bounded sink for `engine.log(msg)`. Hosts without a stdout (the wasm build) <!-- libm-exempt: script API doc line, not a math call -->
/// read the script's lines from here instead; a line is kept as written.
#[derive(Resource, Default)]
pub struct ScriptLog {
    lines: VecDeque<String>,
    /// Lines dropped because `lines` was full; reported once on the next drain.
    dropped: u64,
}

impl ScriptLog {
    /// Lines kept at most; an older one is dropped for every line past this.
    pub const CAPACITY: usize = 256;
    /// Longest line kept, in bytes; the rest of a longer one is cut.
    pub const MAX_LINE_BYTES: usize = 4096;

    pub(crate) fn push(&mut self, line: &str) {
        let (kept, cut) = if line.len() > Self::MAX_LINE_BYTES {
            // never cuts inside a UTF-8 sequence: the boundary only moves back
            let mut end = Self::MAX_LINE_BYTES;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            (&line[..end], true)
        } else {
            (line, false)
        };
        if self.lines.len() == Self::CAPACITY {
            self.lines.pop_front();
            self.dropped += 1;
        }
        self.lines.push_back(if cut {
            format!("{kept}…")
        } else {
            kept.to_owned()
        });
    }

    /// Take every buffered line, oldest first; a batch that lost lines starts
    /// with one line saying how many.
    pub(crate) fn drain(&mut self) -> Vec<String> {
        let mut lines: Vec<String> = self.lines.drain(..).collect();
        if self.dropped > 0 {
            lines.insert(
                0,
                format!(
                    "[colina] {} engine.log line(s) dropped (the log keeps {})",
                    self.dropped,
                    Self::CAPACITY
                ),
            );
            self.dropped = 0;
        }
        lines
    }
}

/// Bounded sink for `engine.warn(msg)`. A warning is host display data: it
/// never counts toward the script fuse and never enters a save, snapshot or
/// the state digest.
#[derive(Resource, Default)]
pub struct ScriptWarnings {
    lines: VecDeque<String>,
    /// Lines dropped because `lines` was full; reported once on the next drain.
    dropped: u64,
}

impl ScriptWarnings {
    /// Lines kept at most; an older one is dropped for every line past this.
    pub const CAPACITY: usize = 256;
    /// Longest line kept, in bytes; the rest of a longer one is cut.
    pub const MAX_LINE_BYTES: usize = 4096;

    pub(crate) fn push(&mut self, line: &str) {
        let (kept, cut) = if line.len() > Self::MAX_LINE_BYTES {
            // never cuts inside a UTF-8 sequence: the boundary only moves back
            let mut end = Self::MAX_LINE_BYTES;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            (&line[..end], true)
        } else {
            (line, false)
        };
        if self.lines.len() == Self::CAPACITY {
            self.lines.pop_front();
            self.dropped += 1;
        }
        self.lines.push_back(if cut {
            format!("{kept}…")
        } else {
            kept.to_owned()
        });
    }

    /// Take every buffered line, oldest first; a batch that lost lines starts
    /// with one line saying how many.
    pub(crate) fn drain(&mut self) -> Vec<String> {
        let mut lines: Vec<String> = self.lines.drain(..).collect();
        if self.dropped > 0 {
            lines.insert(
                0,
                format!(
                    "[colina] {} engine.warn line(s) dropped (the warnings keep {})",
                    self.dropped,
                    Self::CAPACITY
                ),
            );
            self.dropped = 0;
        }
        lines
    }
}

/// One host-directed event a script emitted with `engine.emit`.
///
/// `payload` is JSON text: the VM's JS wrapper stringifies the value, so a host
/// parses it against the schema belonging to `name`. Events are host display
/// data — they never enter ECS, scenes, saves, snapshots or the state digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ScriptEvent {
    pub name: String,
    pub payload: String,
}

/// Bounded sink for `engine.emit`.
///
/// A full queue drops the newest event and counts it: order matters (a host
/// applies commands in order), so dropping the oldest would silently skip a
/// create while keeping later updates addressed to it. The host drains the
/// queue after each tick; a script can see `false` from `engine.emit` and retry
/// on a later frame.
#[derive(Resource, Default)]
pub struct ScriptEvents {
    events: VecDeque<ScriptEvent>,
    /// Events dropped because the queue was full or a field was over its cap.
    dropped: u64,
}

impl ScriptEvents {
    /// Events kept at most.
    pub const CAPACITY: usize = 256;
    /// Longest event name, in bytes.
    pub const MAX_NAME_BYTES: usize = 64;
    /// Longest JSON payload, in bytes.
    pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024;

    fn push(&mut self, name: &str, payload: &str) -> bool {
        if name.is_empty()
            || name.len() > Self::MAX_NAME_BYTES
            || payload.len() > Self::MAX_PAYLOAD_BYTES
            || self.events.len() == Self::CAPACITY
        {
            self.dropped += 1;
            return false;
        }
        self.events.push_back(ScriptEvent {
            name: name.to_owned(),
            payload: payload.to_owned(),
        });
        true
    }

    /// Take every queued event, oldest first, plus the number dropped since
    /// the last drain.
    pub(crate) fn drain(&mut self) -> (Vec<ScriptEvent>, u64) {
        let events = self.events.drain(..).collect();
        (events, std::mem::take(&mut self.dropped))
    }

    /// Queued events and drops since the last drain, without clearing either.
    pub fn counts(&self) -> (usize, u64) {
        (self.events.len(), self.dropped)
    }
}

/// Longest accepted `engine.sprite.flash` duration, in seconds.
pub const MAX_SPRITE_FLASH_SECONDS: f32 = 2.0;

/// `engine.swarm.stats()`: the beat meters plus the latest tick's live counts
/// per team. `live` stays the sum of both teams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmStats {
    pub live: u32,
    pub live_team0: u32,
    pub live_team1: u32,
    pub beats: u64,
    pub unresolved: u32,
    pub candidate_tests: u64,
    pub dropped: u64,
}

/// `engine.swarm.stats(profileId)`: one tracked profile's cumulative counters
/// and latest live readings split by team. Every field is zero for an unknown,
/// dead or untracked profile.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwarmProfileStats {
    pub kills_team0: u64,
    pub deaths_team0: u64,
    pub leaks_team0: u64,
    pub damage_team0: f64,
    pub live_team0: u32,
    pub hp_team0: f64,
    pub kills_team1: u64,
    pub deaths_team1: u64,
    pub leaks_team1: u64,
    pub damage_team1: f64,
    pub live_team1: u32,
    pub hp_team1: f64,
}

impl From<SwarmTally> for SwarmProfileStats {
    fn from(tally: SwarmTally) -> Self {
        Self {
            kills_team0: tally.kills[0],
            deaths_team0: tally.deaths[0],
            leaks_team0: tally.leaks[0],
            damage_team0: tally.damage[0],
            live_team0: 0,
            hp_team0: 0.0,
            kills_team1: tally.kills[1],
            deaths_team1: tally.deaths[1],
            leaks_team1: tally.leaks[1],
            damage_team1: tally.damage[1],
            live_team1: 0,
            hp_team1: 0.0,
        }
    }
}

/// Requests `engine.sprite.flash` queued for the host's own flash timers.
///
/// Display data: never part of the state digest, a save or a snapshot. Bounded
/// so a script loop cannot grow the queue without limit.
#[derive(Resource, Default)]
pub struct SpriteFlashQueue {
    requests: Vec<(Entity, f32)>,
}

impl SpriteFlashQueue {
    /// Requests kept between two host frames.
    pub const CAPACITY: usize = 256;

    fn push(&mut self, entity: Entity, seconds: f32) -> bool {
        if self.requests.len() == Self::CAPACITY {
            return false;
        }
        self.requests.push((entity, seconds));
        true
    }

    fn drain(&mut self) -> Vec<(Entity, f32)> {
        std::mem::take(&mut self.requests)
    }
}

/// One sprite's white flash: seconds left and the duration the script asked
/// for. `remaining / total` is the amount written to the sprite column.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpriteFlash {
    remaining: f32,
    total: f32,
}

/// The host's white-flash timers, keyed by entity bits.
///
/// A script request enters through `engine.sprite.flash`; the host advances the
/// timers by its frame delta (except while paused) and publishes the amounts
/// into the sprite column before drawing. The table tracks the rows it wrote
/// so the next publish can zero them first: a flash that expired must not keep
/// its last brightness. Display state, never part of a world.
#[derive(Clone, Debug, Default)]
pub struct SpriteFlashTable {
    timers: BTreeMap<u64, SpriteFlash>,
    rows: Vec<u32>,
}

impl SpriteFlashTable {
    /// Whether a flash is still running.
    pub fn is_empty(&self) -> bool {
        self.timers.is_empty()
    }

    /// Running flashes.
    pub fn len(&self) -> usize {
        self.timers.len()
    }

    /// Advance every timer by `dt`; a flash that ran out leaves the table.
    fn advance(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for timer in self.timers.values_mut() {
            timer.remaining -= dt;
        }
        self.timers.retain(|_, timer| timer.remaining > 0.0);
    }

    /// Start or restart one entity's flash at full brightness.
    fn start(&mut self, entity_bits: u64, seconds: f32) {
        self.timers.insert(
            entity_bits,
            SpriteFlash {
                remaining: seconds,
                total: seconds,
            },
        );
    }

    /// Zero the rows written last time, then write `remaining / total` for
    /// every timer whose entity still has a sprite row. Rows are stable
    /// between structure rebuilds; a stale row index is harmless because every
    /// live timer is rewritten right after the zero pass.
    fn publish(&mut self, sprites: &mut SpriteSoa) {
        for row in std::mem::take(&mut self.rows) {
            sprites.set_flash(row, 0.0);
        }
        for (bits, timer) in &self.timers {
            let Some(entity) = Entity::try_from_bits(*bits) else {
                continue;
            };
            let Some(row) = sprites.row_of(entity) else {
                continue;
            };
            let amount = if timer.total > 0.0 {
                (timer.remaining / timer.total).clamp(0.0, 1.0)
            } else {
                0.0
            };
            sprites.set_flash(row, amount);
            self.rows.push(row);
        }
    }

    /// One host frame: advance the running timers by `dt` (`None` while the
    /// document is paused freezes them), start the requests this frame queued
    /// at full brightness, then publish every amount into the column.
    pub fn frame(&mut self, sprites: &mut SpriteSoa, dt: Option<f32>, requests: &[(u64, f32)]) {
        if let Some(dt) = dt {
            self.advance(dt);
        }
        for &(entity_bits, seconds) in requests {
            self.start(entity_bits, seconds);
        }
        self.publish(sprites);
    }

    /// Drop every timer and zero the rows already published. Play entry, Stop
    /// and a loaded save each clear the table: a flash belongs to one session.
    pub fn clear(&mut self, sprites: &mut SpriteSoa) {
        for row in std::mem::take(&mut self.rows) {
            sprites.set_flash(row, 0.0);
        }
        self.timers.clear();
    }
}

pub trait ScriptApi {
    /// `engine.spawn(kind, x, y) -> id`
    fn api_spawn(&mut self, kind: &str, x: f32, y: f32) -> i64;
    /// `engine.prefab.spawn(path, x, y) -> id`: spawn a clean runtime instance
    /// of the prefab at the world's `PrefabStore` path entry, at local
    /// `(x, y)`. Refusals answer `0` and log one `engine.prefab.spawn:` line;
    /// the second tuple element is the number of entities spawned.
    fn api_prefab_spawn(&mut self, path: &str, x: f32, y: f32) -> (i64, u32);
    /// `engine.scene.load(path) -> bool`: request a switch to the scene the
    /// world's `SceneStore` holds under `path` at the next tick head. A miss
    /// answers `false` with one `engine.scene.load:` line; a second request
    /// while one waits is refused the same way; a queued request answers
    /// `true`.
    fn api_scene_load(&mut self, path: &str) -> bool;
    /// `engine.spawn_sprite(path, region, x, y) -> id`: generate one static
    /// sprite from a project-relative texture path and a region name. A
    /// refused path, region or position answers `0` and logs one
    /// `engine.spawn_sprite:` line; the entity count does not change.
    fn api_spawn_sprite(&mut self, path: &str, region: &str, x: f32, y: f32) -> i64;
    /// `engine.sprite.color(id) -> [r, g, b, a] | null`: the entity's
    /// authoring color; `null` for an unknown entity or one without the
    /// component.
    fn api_sprite_color(&self, id: i64) -> Option<[u8; 4]>;
    /// `engine.sprite.set_color(id, r, g, b, a) -> bool`: attach or replace
    /// one sprite's color. A channel that is not an integer in `0..=255`, an
    /// unknown entity or an entity without `Team` (not a sprite) answers
    /// `false` with one `engine.sprite:` log line; the component is untouched.
    fn api_sprite_set_color(&mut self, id: i64, r: f64, g: f64, b: f64, a: f64) -> bool;
    /// `engine.sprite.flash(id, seconds) -> bool`: queue a white flash for the
    /// host's own timers; a second call restarts it. `seconds` must be finite,
    /// positive and at most [`MAX_SPRITE_FLASH_SECONDS`]; an unknown entity or
    /// one without `Team` is refused the same way.
    fn api_sprite_flash(&mut self, id: i64, seconds: f32) -> bool;
    /// `engine.fx.burst(x, y, opts?) -> bool`: queue one presentation-domain
    /// particle burst at a world point. Argument types are checked by the
    /// binding (English throws); a value the engine refuses answers `false`
    /// with one `engine.fx.burst:` log line. Display data only — a burst never
    /// enters ECS state, the digest or a save.
    fn api_fx_burst(&mut self, x: f64, y: f64, opts: Option<FxBurstOptions>) -> bool;
    /// `engine.audio.play(path, opts?) -> handle`: queue one one-shot sound.
    /// Argument types are checked by the binding (English throws); a value the
    /// engine refuses answers `0` with one `engine.audio.play:` log line, and a
    /// full queue answers `0` silently. Audio is display data only — a command
    /// never enters ECS state, the digest or a save.
    fn api_audio_play(&mut self, path: &str, opts: Option<AudioPlayOptions>) -> u32;
    /// `engine.audio.bgm(path) -> handle`: queue one looping track on the
    /// `bgm` bus; `0` refused as for [`api_audio_play`](Self::api_audio_play).
    fn api_audio_bgm(&mut self, path: &str) -> u32;
    /// `engine.audio.stop(handle) -> bool`: queue a stop for one handle the
    /// script still holds. `false` for zero, a handle never issued, one
    /// already stopped, or a full queue (silently).
    fn api_audio_stop(&mut self, handle: f64) -> bool;
    /// `engine.audio.bus(bus, volume) -> bool`: queue one bus gain. A bad bus
    /// name or volume answers `false` with one `engine.audio.bus:` log line.
    fn api_audio_bus(&mut self, bus: &str, volume: f64) -> bool;
    /// `engine.kill(id)`
    fn api_kill(&mut self, id: i64);
    /// `engine.count(kind) -> n`
    fn api_count(&self, kind: &str) -> u64;
    /// `engine.log(msg)` <!-- libm-exempt: script API doc line, not a math call -->
    fn api_log(&mut self, msg: &str);
    /// `engine.warn(msg)`: queue one host warning line without counting toward
    /// the script fuse.
    fn api_warn(&mut self, msg: &str);
    /// `engine.rand(domain, key) -> number` in `[0, 1)`; the counter is the
    /// current engine tick. `key` is used as its i64 bit pattern; the script
    /// surface only admits safe integers (see the binding).
    fn api_rand(&self, domain: &str, key: i64) -> f64;
    /// `engine.tick() -> number`: the current simulation tick counter.
    fn api_tick(&self) -> u32;
    /// `engine.emit(name, payloadJson) -> bool`: queue one host event; `false`
    /// when the queue is full or a field is over its cap (the dropped count is
    /// reported on the next drain).
    fn api_emit(&mut self, name: &str, payload: &str) -> bool;
    /// `engine.data.table(path) -> JSON text | "null"`: the pre-serialized
    /// `{path, columns, rows}` snapshot of a loaded table, or `"null"` when
    /// the world has no table under that path. A miss writes one
    /// `engine.data.table: table <path> is not loaded` log line per path per
    /// session.
    fn api_data_table(&mut self, path: &str) -> String;
    /// `engine.tile.blocked(id, x, y) -> bool`: whether the Tilemap at `id`
    /// blocks cell `(x, y)`. An unknown or non-Tilemap entity answers `false`;
    /// a cell outside the map answers `true`; a degraded or unbound layer
    /// contributes nothing.
    fn api_tile_blocked(&self, id: i64, x: i64, y: i64) -> bool;
    /// `engine.tile.blockedAt(id, worldX, worldY) -> bool`: whether the map
    /// cell containing world point `(worldX, worldY)` is blocked through the
    /// Tilemap's `GlobalTransform`. A non-finite point, a missing or
    /// non-invertible transform, and an unknown or non-Tilemap entity answer
    /// `false`.
    fn api_tile_blocked_at(&self, id: i64, world_x: f32, world_y: f32) -> bool;
    /// `engine.tile.size(id) -> [w, h] | null`: the Tilemap's grid width and
    /// height in tiles; `None` for an unknown entity or a non-Tilemap.
    fn api_tile_size(&self, id: i64) -> Option<(u32, u32)>;
    /// `engine.ui.viewport() -> {w, h}`: the panel-layer viewport in UI
    /// pixels. Display-only host data; `(0, 0)` until the first host frame.
    fn api_ui_viewport(&self) -> (f32, f32);
    /// `engine.positions()` column-store lending channel: current column-store generation; empty
    /// scene -> `None` (empty column vs "byteLength==0 invalid" is ambiguous, so the precheck rejects).
    fn api_soa_generation(&self) -> Option<u64>;
    /// Take x/y column ownership (-> zero-copy JS ArrayBuffer handoff; the store enters lent state).
    fn api_soa_take_xy(&mut self) -> Option<(Vec<f64>, Vec<f64>)>;
    /// `engine.ui.<add>(parent, payloadJson) -> id`: queue one node to add
    /// under `parent` (0 is the root). The id is assigned here, so a script
    /// can use it before the host applies the command; 0 when the command was
    /// refused (see [`UiCommands::add`]).
    fn api_ui_add(&mut self, parent: u32, payload: &str) -> u32;
    /// `engine.ui.<edit>(id, payloadJson) -> bool`: queue one edit of a node
    /// the script added; `false` when the command was refused.
    fn api_ui_edit(&mut self, edit: UiEdit, id: u32, payload: Option<&str>) -> bool;
    /// `engine.ui.events() -> JSON text`: the pointer batch since the last
    /// call — hover and scroll state differences for the taking tick, then
    /// the queued down/up/click actions in order; an empty string when there
    /// is nothing to report.
    fn api_ui_events(&mut self) -> String;
    /// `engine.state.declare(defaults)`: replace the declared field schema and
    /// return the current values as a JSON object (`{name: value}`). A field
    /// that survives with the same kind keeps its value. Errors are English
    /// text for the script; the previous schema is left untouched.
    fn api_state_declare(&mut self, json: &str) -> Result<String, String>;
    /// `engine.state.extend(defaults) -> JSON text`: merge new fields into the
    /// declared schema without dropping existing ones and return all current
    /// values as a JSON object (`{name: value}`). An existing field of the
    /// same kind keeps its value; a new field takes its default. A kind change
    /// or a merged table over the limit is refused with English text and
    /// leaves the previous schema and values untouched.
    fn api_state_extend(&mut self, json: &str) -> Result<String, String>;
    /// Read one declared field.
    fn api_state_read(&self, name: &str) -> Result<StateValue, String>;
    /// Write one declared field; the kind must match the declaration.
    fn api_state_write(&mut self, name: &str, value: StateValue) -> Result<(), String>;
    /// `engine.user.declare(name, defaultsJson) -> bool`: register or replace
    /// one user schema from a JSON object of field defaults. A refused
    /// declaration (a kind change, an invalid name or value, a full table)
    /// answers `false` and one `engine.user:` log line; nothing changes.
    fn api_user_declare(&mut self, name: &str, defaults: &str) -> bool;
    /// `engine.user.attach(id, name, values?) -> bool`: attach the declared
    /// schema to a live entity. A new attachment starts from the declared
    /// defaults; an attached one keeps its values and merges only the given
    /// fields. A refusal answers `false` and one log line; nothing changes.
    fn api_user_attach(
        &mut self,
        id: i64,
        name: &str,
        values: Option<&[(Box<str>, UserValue)]>,
    ) -> bool;
    /// `engine.user.detach(id, name) -> bool`: remove one schema from a live
    /// entity; an entity without it is a no-op.
    fn api_user_detach(&mut self, id: i64, name: &str) -> bool;
    /// `engine.user.has(id, name) -> bool`: whether the live entity carries
    /// the schema. Data only: an undeclared schema whose values survived
    /// still answers `true`.
    fn api_user_has(&self, id: i64, name: &str) -> bool;
    /// `engine.user.get(id, name, field) -> value | null`: a declared field
    /// value; anything unreadable answers `None` instead of throwing.
    fn api_user_get(&self, id: i64, name: &str, field: &str) -> Option<UserValue>;
    /// `engine.user.raw(id, schema) -> JSON text | null`: one schema block of
    /// a live entity as a JSON object of its stored fields. Data plane only:
    /// no declaration is consulted, and `None` answers when the id names no
    /// live entity or the entity carries no such block.
    fn api_user_raw(&self, id: i64, schema: &str) -> Option<String>;
    /// `engine.user.find(schema, field, value) -> number[]`: script ids of
    /// live entities carrying the block with that stored field value, ordered
    /// by `(OrderSerial, entity bits)` ascending with serial-less entities last.
    fn api_user_find(&self, schema: &str, field: &str, value: &UserValue) -> Vec<i64>;
    /// `engine.user.set(id, name, field, value) -> bool`: write one declared
    /// field. A value of the wrong kind or outside the value bounds answers
    /// `false` and one log line; the stored value is untouched.
    fn api_user_set(&mut self, id: i64, name: &str, field: &str, value: UserValue) -> bool;
    /// `engine.anim.play(id, key) -> bool`: switch the entity to the clip the
    /// `key` names, from its first frame, playing; the first frame shows at
    /// once. The key names a segment of the entity's bound set first and a
    /// project-relative clip path second. An entity without an animator gets
    /// one, and the clip's first frame becomes the sprite's binding.
    fn api_anim_play(&mut self, id: i64, key: &str) -> bool;
    /// `engine.anim.bind(id, key) -> bool`: bind the animation set the
    /// project-relative `key` names to the entity, so a later play key names
    /// one of its segments first. An entity without an animator gets one; the
    /// clip it plays is left as it is.
    fn api_anim_bind(&mut self, id: i64, key: &str) -> bool;
    /// `engine.anim.pause(id) -> bool`: stand still on the current frame.
    fn api_anim_pause(&mut self, id: i64) -> bool;
    /// `engine.anim.resume(id) -> bool`: walk on from the current frame.
    fn api_anim_resume(&mut self, id: i64) -> bool;
    /// `engine.anim.frame(id) -> number`: the frame the entity shows; `-1`
    /// without an animator or when its clip is not loaded.
    fn api_anim_frame(&self, id: i64) -> i32;
    /// `engine.anim.finished(id) -> bool`: an `once` clip that ran past its
    /// end; always `false` for a clip that loops.
    fn api_anim_finished(&self, id: i64) -> bool;
    /// `engine.input.down(code) -> bool`: whether a physical key is held.
    fn api_input_down(&self, code: &str) -> bool;
    /// `engine.input.pointer() -> [x, y] | null`: the pointer's world point.
    fn api_input_pointer(&self) -> Option<(f32, f32)>;
    /// `engine.input.screenPointer() -> [x, y] | null`: the pointer's screen
    /// position in the design viewport.
    fn api_input_screen_pointer(&self) -> Option<(f32, f32)>;
    /// `engine.find(name) -> id`: the first authored node with that name, `0`
    /// when none is live.
    fn api_find(&mut self, name: &str) -> i64;
    /// `engine.node(id) -> [x, y] | null`: the live entity's world
    /// translation; `None` for an unknown, dead or transform-less entity.
    fn api_node(&self, id: i64) -> Option<(f32, f32)>;
    /// `engine.exists(ids) -> bool[]`: one liveness flag per id, same length
    /// and order as the input; an id that names no live entity answers `false`.
    fn api_exists(&self, ids: &[i64]) -> Vec<bool>;
    /// `engine.velocity(ids, vxs, vys) -> count`: replace or attach `Velocity`
    /// on a validated batch of entities.
    fn api_velocity(&mut self, ids: &[i64], vxs: &[f32], vys: &[f32]) -> Result<u32, String>;
    /// `engine.rotation(ids, angles) -> count`: replace the `LocalTransform`
    /// rotation of a validated batch of entities. Angles are radians, positive
    /// clockwise on screen, 0 facing right; stored as given, not normalized.
    fn api_rotation(&mut self, ids: &[i64], angles: &[f32]) -> Result<u32, String>;
    /// `engine.camera.set(x, y, zoom) -> bool`: queue an explicit camera
    /// centre and (when given) zoom for the host's next frame. Only the
    /// centre and zoom move; rotation, viewport and fit stay the host's. A
    /// non-finite centre or a zoom that is not finite and positive is refused
    /// with one log line; the previous target stays.
    fn api_camera_set(&mut self, x: f32, y: f32, zoom: Option<f32>) -> bool;
    /// `engine.collider(id, shape, a?, b?) -> bool`: attach, resize or remove
    /// one entity's collider. A value the shape cannot take answers `false`
    /// and one `engine.collider:` log line; the component is untouched.
    fn api_collider(&mut self, id: i64, shape: &str, a: Option<f32>, b: Option<f32>) -> bool;
    /// `engine.overlaps() -> number[]`: every overlapping pair as a flat
    /// list of entity ids, two per pair, canonically ordered by `OrderSerial`.
    fn api_overlaps(&mut self) -> Result<Vec<i64>, String>;
    /// `engine.overlaps_with(id) -> number[]`: the entity's partners in
    /// ascending `OrderSerial`; an unknown id answers an empty list.
    fn api_overlaps_with(&mut self, id: i64) -> Result<Vec<i64>, String>;
    /// `engine.swarm.spawn(profileId, team, count, x, y, cols?, gap?) -> bool`:
    /// spawn `count` members of the profile node's unit kind in one formation.
    /// Argument shapes are checked by the binding; a value the engine refuses
    /// answers `false` with one `engine.swarm.spawn:` log line and leaves the
    /// world untouched.
    #[allow(clippy::too_many_arguments)]
    fn api_swarm_spawn(
        &mut self,
        profile: i64,
        team: i64,
        count: u32,
        x: f32,
        y: f32,
        cols: Option<u32>,
        gap: Option<f32>,
    ) -> bool;
    /// `engine.swarm.recycle(team?) -> number`: despawn matching swarm members
    /// in ascending `OrderSerial` order and return how many were removed.
    fn api_swarm_recycle(&mut self, team: Option<u8>) -> usize;
    /// `engine.swarm.track(profileId) -> bool`: start tallying one profile
    /// node (idempotent). A bad value answers `false` with one
    /// `engine.swarm.track:` log line and leaves the world untouched.
    fn api_swarm_track(&mut self, profile: i64) -> bool;
    /// `engine.swarm.variant(baseId, overrides) -> number`: create or reuse a
    /// hidden runtime profile variant derived from `baseId` and answer its
    /// entity id. A refused base or profile answers `0` with one
    /// `engine.swarm.variant:` log line and leaves the world untouched.
    fn api_swarm_variant(&mut self, base: i64, overrides: &SwarmProfileOverrides) -> i64;
    /// `engine.swarm.stats() -> { live, live_team0, live_team1, beats,
    /// unresolved, candidate_tests, dropped }`: copy the swarm beat meters and
    /// per-team live counts without taking them.
    fn api_swarm_stats(&mut self) -> SwarmStats;
    /// `engine.swarm.stats(profileId) -> { kills_team0, deaths_team0,
    /// leaks_team0, damage_team0, live_team0, hp_team0, kills_team1,
    /// deaths_team1, leaks_team1, damage_team1, live_team1, hp_team1 }`: copy
    /// one tracked profile's tally and latest live readings; an unknown, dead
    /// or untracked profile answers all zeros without a log line.
    fn api_swarm_profile_stats(&mut self, profile: i64) -> SwarmProfileStats;
    /// `engine.swarm.state(slot, values) -> bool`: define or replace one
    /// status slot from the JSON status values object. Bad JSON, values or
    /// slot answers `false` with one `engine.swarm.state:` log line.
    fn api_swarm_status(&mut self, slot: i64, values_json: &str) -> bool;
    /// `engine.swarm.apply(filter, slot, ticks) -> number`: apply one status
    /// slot to the filtered members. Refusals answer `0` with one
    /// `engine.swarm.apply:` log line.
    fn api_swarm_apply(&mut self, filter_json: &str, slot: i64, ticks: i64) -> usize;
    /// `engine.swarm.clear(filter, slot?) -> number`: clear one status slot
    /// (or every slot) from the filtered members. Refusals answer `0` with one
    /// `engine.swarm.clear:` log line.
    fn api_swarm_clear(&mut self, filter_json: &str, slot: Option<i64>) -> usize;
    /// `engine.swarm.hit(filter, damage, pct, damageType, by, byTeam) -> number`:
    /// apply one batch hit. `by` and `by_team` use `-1` for absent; refusals
    /// answer `0` with one `engine.swarm.hit:` log line.
    #[allow(clippy::too_many_arguments)]
    fn api_swarm_hit(
        &mut self,
        filter_json: &str,
        damage: f64,
        pct: f64,
        damage_type: i64,
        by: i64,
        by_team: i64,
    ) -> usize;
    /// `engine.swarm.heal(filter, damage, pct) -> number`: apply one batch
    /// heal. Refusals answer `0` with one `engine.swarm.heal:` log line.
    fn api_swarm_heal(&mut self, filter_json: &str, damage: f64, pct: f64) -> usize;
    /// `engine.swarm.query(filter) -> { count, hp, x, y }`: JSON query result;
    /// a refusal answers an all-zero object with one `engine.swarm.query:`
    /// log line.
    fn api_swarm_query(&mut self, filter_json: &str) -> String;
    /// `engine.swarm.densest(team, radius) -> { x, y, count }`: JSON result;
    /// a refusal answers an all-zero object with one `engine.swarm.densest:`
    /// log line.
    fn api_swarm_densest(&mut self, team: i64, radius: f64) -> String;
    /// `engine.swarm.events(cursor, limit?) -> { events, next, dropped }`:
    /// JSON page and its record count. A negative cursor means omitted; a
    /// missing limit asks for the full 1,024-event page and any other limit
    /// clamps into `1..=1,024`.
    fn api_swarm_events(&mut self, cursor: i64, limit: Option<i64>) -> (String, usize);
    /// `engine.swarm.profile(id) -> object | null`: the thirteen profile
    /// fields as JSON, or `"null"` when the id is not a live profile node.
    fn api_swarm_profile(&mut self, id: i64) -> String;
    /// `engine.swarm.lineage(id) -> number[]`: derived variant entity ids in
    /// ascending `OrderSerial` order.
    fn api_swarm_lineage(&mut self, id: i64) -> Vec<i64>;
}

/// The entity a script id names: the bits `engine.spawn` returned. Anything
/// else — zero, a negative number, a pattern that is no entity — is `None`.
pub(crate) fn script_entity(id: i64) -> Option<Entity> {
    Entity::try_from_bits(id as u64)
}

/// Longest caller-supplied path echoed back in one log line, in bytes; a
/// longer one is cut at a UTF-8 character boundary and ends with `...`.
const MAX_ECHOED_PATH_BYTES: usize = 256;

/// One caller-supplied path as a log line may echo it: unchanged up to
/// [`MAX_ECHOED_PATH_BYTES`] bytes, otherwise cut at a UTF-8 character
/// boundary and ended with `...` within the same bound.
fn echoed_path(path: &str) -> std::borrow::Cow<'_, str> {
    if path.len() <= MAX_ECHOED_PATH_BYTES {
        return std::borrow::Cow::Borrowed(path);
    }
    let mut end = MAX_ECHOED_PATH_BYTES - 3;
    while !path.is_char_boundary(end) {
        end -= 1;
    }
    std::borrow::Cow::Owned(format!("{}...", &path[..end]))
}

impl ScriptApi for EngineWorld {
    fn api_spawn(&mut self, kind: &str, x: f32, y: f32) -> i64 {
        if !x.is_finite() || !y.is_finite() {
            self.api_log(&format!(
                "engine.spawn: requires finite x and y, got {x}, {y}"
            ));
            return 0;
        }
        let entity = match kind {
            "player" => self.spawn_player(x, y),
            "monster" => self.spawn_monster(x, y),
            _ => {
                self.api_log(&format!("engine.spawn: unknown kind {kind}"));
                return 0;
            }
        };
        entity.to_bits() as i64
    }

    fn api_prefab_spawn(&mut self, path: &str, x: f32, y: f32) -> (i64, u32) {
        let resolved = self
            .world()
            .get_resource::<crate::scene::PrefabStore>()
            .and_then(|store| {
                let guid = store.paths.get(path).copied()?;
                Some((std::sync::Arc::clone(&store.library), guid))
            });
        let Some((library, guid)) = resolved else {
            self.api_log(&format!(
                "engine.prefab.spawn: prefab {} is not loaded",
                echoed_path(path)
            ));
            return (0, 0);
        };
        let before = self.entity_count();
        match crate::edit::spawn_prefab(self.world_mut(), &library, guid, x, y) {
            Ok(entity) => {
                let spawned = self.entity_count().saturating_sub(before) as u32;
                (entity.to_bits() as i64, spawned)
            }
            Err(reason) => {
                self.api_log(&format!("engine.prefab.spawn: {reason}"));
                (0, 0)
            }
        }
    }

    fn api_scene_load(&mut self, path: &str) -> bool {
        let known = self
            .world()
            .get_resource::<crate::scene::SceneStore>()
            .is_some_and(|store| store.get(path).is_some());
        if !known {
            self.api_log(&format!(
                "engine.scene.load: scene {} is not loaded",
                echoed_path(path)
            ));
            return false;
        }
        if self.pending_scene.is_some() {
            self.api_log("engine.scene.load: a scene switch is already pending");
            return false;
        }
        self.pending_scene = Some(path.to_owned());
        true
    }

    fn api_spawn_sprite(&mut self, path: &str, region: &str, x: f32, y: f32) -> i64 {
        match self.spawn_sprite(path, region, x, y) {
            Ok(entity) => entity.to_bits() as i64,
            Err(reason) => {
                self.api_log(&format!("engine.spawn_sprite: {reason}"));
                0
            }
        }
    }

    fn api_sprite_color(&self, id: i64) -> Option<[u8; 4]> {
        let entity = script_entity(id)?;
        self.world()
            .get::<SpriteColor>(entity)
            .map(|color| [color.r, color.g, color.b, color.a])
    }

    fn api_sprite_set_color(&mut self, id: i64, r: f64, g: f64, b: f64, a: f64) -> bool {
        let entity = match sprite_entity(self.world(), id) {
            Ok(entity) => entity,
            Err(reason) => return sprite_refused(self, &reason),
        };
        let mut channels = [0u8; 4];
        for (slot, (value, name)) in
            channels
                .iter_mut()
                .zip([(r, "r"), (g, "g"), (b, "b"), (a, "a")])
        {
            match sprite_channel(value, name) {
                Ok(channel) => *slot = channel,
                Err(reason) => return sprite_refused(self, &reason),
            }
        }
        self.world_mut().entity_mut(entity).insert(SpriteColor {
            r: channels[0],
            g: channels[1],
            b: channels[2],
            a: channels[3],
        });
        true
    }

    fn api_sprite_flash(&mut self, id: i64, seconds: f32) -> bool {
        let entity = match sprite_entity(self.world(), id) {
            Ok(entity) => entity,
            Err(reason) => return sprite_refused(self, &reason),
        };
        if !seconds.is_finite() || seconds <= 0.0 || seconds > MAX_SPRITE_FLASH_SECONDS {
            return sprite_refused(
                self,
                &format!(
                    "seconds must be a finite number in (0, {MAX_SPRITE_FLASH_SECONDS}], got {seconds}"
                ),
            );
        }
        let pushed = {
            let mut queue = self
                .world_mut()
                .get_resource_or_insert_with(SpriteFlashQueue::default);
            queue.push(entity, seconds)
        };
        if !pushed {
            return sprite_refused(
                self,
                &format!(
                    "flash request queue is full ({})",
                    SpriteFlashQueue::CAPACITY
                ),
            );
        }
        true
    }

    fn api_fx_burst(&mut self, x: f64, y: f64, opts: Option<FxBurstOptions>) -> bool {
        let burst = match validate_burst(x, y, opts) {
            Ok(burst) => burst,
            Err(reason) => {
                self.api_log(&format!("engine.fx.burst: {reason}"));
                return false;
            }
        };
        let pushed = self
            .world_mut()
            .get_resource_or_insert_with(FxCommands::default)
            .push(burst);
        if !pushed {
            self.api_log(&format!(
                "engine.fx.burst: request queue is full ({FX_BURST_CAPACITY})"
            ));
        }
        pushed
    }

    fn api_audio_play(&mut self, path: &str, opts: Option<AudioPlayOptions>) -> u32 {
        let tick = self.sim_tick().tick;
        let queued = {
            let mut commands = self
                .world_mut()
                .get_resource_or_insert_with(AudioCommands::default);
            commands.play(tick, path, opts)
        };
        match queued {
            Ok(handle) => handle,
            Err(reason) => {
                self.api_log(&format!("engine.audio.play: {reason}"));
                0
            }
        }
    }

    fn api_audio_bgm(&mut self, path: &str) -> u32 {
        let tick = self.sim_tick().tick;
        let queued = {
            let mut commands = self
                .world_mut()
                .get_resource_or_insert_with(AudioCommands::default);
            commands.bgm(tick, path)
        };
        match queued {
            Ok(handle) => handle,
            Err(reason) => {
                self.api_log(&format!("engine.audio.bgm: {reason}"));
                0
            }
        }
    }

    fn api_audio_stop(&mut self, handle: f64) -> bool {
        if !handle.is_finite()
            || handle.fract() != 0.0
            || handle <= 0.0
            || handle > f64::from(u32::MAX)
        {
            self.api_log(&format!(
                "engine.audio.stop: handle must be a positive integer, got {handle}"
            ));
            return false;
        }
        let tick = self.sim_tick().tick;
        let mut commands = self
            .world_mut()
            .get_resource_or_insert_with(AudioCommands::default);
        commands.stop(tick, handle as u32)
    }

    fn api_audio_bus(&mut self, bus: &str, volume: f64) -> bool {
        let Some(bus) = AudioBus::from_name(bus) else {
            self.api_log(&format!(
                "engine.audio.bus: bus must be \"bgm\", \"sfx\" or \"ui\", got \"{bus}\""
            ));
            return false;
        };
        let tick = self.sim_tick().tick;
        let queued = {
            let mut commands = self
                .world_mut()
                .get_resource_or_insert_with(AudioCommands::default);
            commands.bus(tick, bus, volume)
        };
        match queued {
            Ok(queued) => queued,
            Err(reason) => {
                self.api_log(&format!("engine.audio.bus: {reason}"));
                false
            }
        }
    }

    fn api_kill(&mut self, id: i64) {
        self.kill(id);
    }

    fn api_count(&self, kind: &str) -> u64 {
        match kind {
            "monster" => self.count_monsters(),
            "player" => self.count_players(),
            _ => self.entity_count() as u64,
        }
    }

    fn api_log(&mut self, msg: &str) {
        println!("[js] {msg}");
        // a host without a stdout drains the same line from the world
        if let Some(mut log) = self.world_mut().get_resource_mut::<ScriptLog>() {
            log.push(msg);
        }
    }

    fn api_warn(&mut self, msg: &str) {
        println!("[js] {msg}");
        // a host without a stdout drains the same line from the world
        if let Some(mut warnings) = self.world_mut().get_resource_mut::<ScriptWarnings>() {
            warnings.push(msg);
        }
    }

    fn api_rand(&self, domain: &str, key: i64) -> f64 {
        self.rand(RngDomain::from_name(domain), key as u64)
    }

    fn api_tick(&self) -> u32 {
        self.sim_tick().tick
    }

    fn api_emit(&mut self, name: &str, payload: &str) -> bool {
        self.world_mut()
            .get_resource_mut::<ScriptEvents>()
            .is_some_and(|mut events| events.push(name, payload))
    }

    fn api_data_table(&mut self, path: &str) -> String {
        let found = self
            .world()
            .get_resource::<TableStore>()
            .and_then(|store| store.lookup_json(path))
            .map(str::to_owned);
        if let Some(text) = found {
            return text;
        }
        if self.table_miss_logged.insert(path.to_owned()) {
            self.api_log(&format!("engine.data.table: table {path} is not loaded"));
        }
        "null".to_owned()
    }

    fn api_tile_blocked(&self, id: i64, x: i64, y: i64) -> bool {
        let Some(entity) = script_entity(id) else {
            return false;
        };
        self.blocked(entity, x, y)
    }

    fn api_tile_blocked_at(&self, id: i64, world_x: f32, world_y: f32) -> bool {
        let Some(entity) = script_entity(id) else {
            return false;
        };
        self.blocked_at(entity, world_x, world_y)
    }

    fn api_tile_size(&self, id: i64) -> Option<(u32, u32)> {
        let entity = script_entity(id)?;
        let entity_ref = self.world().get_entity(entity).ok()?;
        entity_ref
            .get::<Tilemap>()
            .map(|tilemap| (tilemap.width, tilemap.height))
    }

    fn api_soa_generation(&self) -> Option<u64> {
        (!self.sprites().is_empty()).then(|| self.sprites().generation())
    }

    fn api_soa_take_xy(&mut self) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.sprites().is_empty() {
            return None;
        }
        Some(self.sprites_mut().take_xy())
    }

    fn api_ui_add(&mut self, parent: u32, payload: &str) -> u32 {
        self.world_mut()
            .get_resource_mut::<UiCommands>()
            .map_or(0, |mut ui| ui.add(parent, payload))
    }

    fn api_ui_edit(&mut self, edit: UiEdit, id: u32, payload: Option<&str>) -> bool {
        self.world_mut()
            .get_resource_mut::<UiCommands>()
            .is_some_and(|mut ui| ui.edit(edit, id, payload))
    }

    fn api_ui_events(&mut self) -> String {
        let tick = self.ui_tick();
        self.world_mut()
            .get_resource_mut::<UiEvents>()
            .map(|mut events| events.report(tick))
            .unwrap_or_default()
    }

    fn api_ui_viewport(&self) -> (f32, f32) {
        self.world()
            .get_resource::<UiViewport>()
            .map_or((0.0, 0.0), |viewport| (viewport.w, viewport.h))
    }

    fn api_state_declare(&mut self, json: &str) -> Result<String, String> {
        let mut state = self
            .world_mut()
            .get_resource_mut::<ScriptState>()
            .ok_or_else(|| "engine.state: the world has no script state".to_owned())?;
        state
            .declare_from_json(json)
            .map_err(|error| error.to_string())?;
        state_values_json(&state, "declare")
    }

    fn api_state_extend(&mut self, json: &str) -> Result<String, String> {
        let mut state = self
            .world_mut()
            .get_resource_mut::<ScriptState>()
            .ok_or_else(|| "engine.state: the world has no script state".to_owned())?;
        state
            .extend_from_json(json)
            .map_err(|error| error.to_string())?;
        state_values_json(&state, "extend")
    }

    fn api_state_read(&self, name: &str) -> Result<StateValue, String> {
        let state = self
            .world()
            .get_resource::<ScriptState>()
            .ok_or_else(|| "engine.state: the world has no script state".to_owned())?;
        state.read(name).cloned().map_err(|error| error.to_string())
    }

    fn api_state_write(&mut self, name: &str, value: StateValue) -> Result<(), String> {
        let mut state = self
            .world_mut()
            .get_resource_mut::<ScriptState>()
            .ok_or_else(|| "engine.state: the world has no script state".to_owned())?;
        state.write(name, value).map_err(|error| error.to_string())
    }

    fn api_user_declare(&mut self, name: &str, defaults: &str) -> bool {
        match self.set_user_schema(name, defaults) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.user: {reason}"));
                false
            }
        }
    }

    fn api_user_attach(
        &mut self,
        id: i64,
        name: &str,
        values: Option<&[(Box<str>, UserValue)]>,
    ) -> bool {
        match self.user_attach(id, name, values) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.user: {reason}"));
                false
            }
        }
    }

    fn api_user_detach(&mut self, id: i64, name: &str) -> bool {
        match self.user_detach(id, name) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.user: {reason}"));
                false
            }
        }
    }

    fn api_user_has(&self, id: i64, name: &str) -> bool {
        self.user_has(id, name)
    }

    fn api_user_get(&self, id: i64, name: &str, field: &str) -> Option<UserValue> {
        self.user_get(id, name, field)
    }

    fn api_user_raw(&self, id: i64, schema: &str) -> Option<String> {
        self.user_raw(id, schema)
    }

    fn api_user_find(&self, schema: &str, field: &str, value: &UserValue) -> Vec<i64> {
        self.user_find(schema, field, value)
    }

    fn api_user_set(&mut self, id: i64, name: &str, field: &str, value: UserValue) -> bool {
        match self.user_set(id, name, field, value) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.user: {reason}"));
                false
            }
        }
    }

    fn api_anim_play(&mut self, id: i64, key: &str) -> bool {
        let Some(entity) = script_entity(id) else {
            return anim_refused(self, "play", id, "is not an entity id");
        };
        if self.world().get_entity(entity).is_err() {
            return anim_refused(self, "play", id, "is not a live entity");
        }
        // The clip, its sheet and the region of its first frame. The key names
        // a segment of the entity's bound set before it names a clip path; a
        // segment whose clip is not loaded is refused, not resolved further.
        let world = self.world();
        let bound = world
            .get::<Animator>(entity)
            .filter(|animator| animator.set != AssetGuid::nil())
            .and_then(|animator| world.get_resource::<AnimSetTable>()?.get(animator.set))
            .and_then(|set| set.clip_of(key));
        let loaded = world.get_resource::<ClipTable>().and_then(|table| {
            let clip = bound.or_else(|| table.guid_of(key))?;
            let def = table.get(clip)?;
            Some((clip, def.sheet, *def.frames.first()?))
        });
        let Some((clip, sheet, first)) = loaded else {
            return anim_refused(self, "play", id, &format!("names no loaded clip: {key:?}"));
        };
        // The speed stays the entity's own. The clip, the phase and the
        // playing flag are what `play` sets, and the first frame is written
        // at once: the sprite changes on the tick of the call.
        let world = self.world_mut();
        let animator = world.get::<Animator>(entity).map_or_else(
            || Animator::start(clip),
            |animator| Animator {
                clip,
                phase: 0,
                playing: true,
                ..*animator
            },
        );
        world.entity_mut(entity).insert((
            animator,
            SpriteTexture {
                guid: sheet,
                region: first,
            },
        ));
        // The tick's column refresh already ran: ask for one more read so
        // the first frame reaches the columns now and not next tick.
        world.insert_resource(BindingsDirty);
        true
    }

    fn api_anim_bind(&mut self, id: i64, key: &str) -> bool {
        let Some(entity) = script_entity(id) else {
            return anim_refused(self, "bind", id, "is not an entity id");
        };
        if self.world().get_entity(entity).is_err() {
            return anim_refused(self, "bind", id, "is not a live entity");
        }
        let Some(set) = self
            .world()
            .get_resource::<AnimSetTable>()
            .and_then(|table| table.guid_of(key))
        else {
            return anim_refused(self, "bind", id, &format!("names no loaded set: {key:?}"));
        };
        // Only the binding moves: the clip, the phase and the playing flag are
        // the entity's own, so a rebound entity keeps the frame it shows.
        let world = self.world_mut();
        let animator = world.get::<Animator>(entity).map_or_else(
            || Animator {
                set,
                ..Animator::default()
            },
            |animator| Animator { set, ..*animator },
        );
        world.entity_mut(entity).insert(animator);
        true
    }

    fn api_anim_pause(&mut self, id: i64) -> bool {
        self.anim_set_playing(id, false, "pause")
    }

    fn api_anim_resume(&mut self, id: i64) -> bool {
        self.anim_set_playing(id, true, "resume")
    }

    fn api_anim_frame(&self, id: i64) -> i32 {
        script_entity(id)
            .and_then(|entity| self.anim_state(entity))
            .map_or(-1, |(animator, def)| animator.frame(def) as i32)
    }

    fn api_anim_finished(&self, id: i64) -> bool {
        script_entity(id)
            .and_then(|entity| self.anim_state(entity))
            .is_some_and(|(animator, def)| animator.finished(def))
    }

    fn api_input_down(&self, code: &str) -> bool {
        if code.len() > crate::input::MAX_KEY_BYTES {
            return false;
        }
        self.world().resource::<InputState>().is_down(code)
    }

    fn api_input_pointer(&self) -> Option<(f32, f32)> {
        self.world()
            .resource::<InputState>()
            .pointer()
            .map(|p| (p.x, p.y))
    }

    fn api_input_screen_pointer(&self) -> Option<(f32, f32)> {
        self.world()
            .resource::<InputState>()
            .screen_pointer()
            .map(|p| (p.x, p.y))
    }

    fn api_find(&mut self, name: &str) -> i64 {
        self.find_by_name(name)
    }

    fn api_node(&self, id: i64) -> Option<(f32, f32)> {
        self.node_position(id)
    }

    fn api_exists(&self, ids: &[i64]) -> Vec<bool> {
        self.entities_exist(ids)
    }

    fn api_velocity(&mut self, ids: &[i64], vxs: &[f32], vys: &[f32]) -> Result<u32, String> {
        self.set_velocities(ids, vxs, vys)
    }

    fn api_rotation(&mut self, ids: &[i64], angles: &[f32]) -> Result<u32, String> {
        self.set_rotations(ids, angles)
    }

    fn api_camera_set(&mut self, x: f32, y: f32, zoom: Option<f32>) -> bool {
        let accepted = self
            .world_mut()
            .get_resource_mut::<ScriptCamera>()
            .is_some_and(|mut camera| camera.request(Vec2::new(x, y), zoom));
        if !accepted {
            self.api_log("engine.camera.set: requires a finite centre and a positive finite zoom");
        }
        accepted
    }

    fn api_collider(&mut self, id: i64, shape: &str, a: Option<f32>, b: Option<f32>) -> bool {
        match self.set_collider(id, shape, a, b) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.collider: {reason}"));
                false
            }
        }
    }

    fn api_overlaps(&mut self) -> Result<Vec<i64>, String> {
        self.overlaps()
    }

    fn api_overlaps_with(&mut self, id: i64) -> Result<Vec<i64>, String> {
        self.overlaps_with(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn api_swarm_spawn(
        &mut self,
        profile: i64,
        team: i64,
        count: u32,
        x: f32,
        y: f32,
        cols: Option<u32>,
        gap: Option<f32>,
    ) -> bool {
        let Some(entity) = script_entity(profile) else {
            self.api_log(&format!(
                "engine.swarm.spawn: the swarm profile entity {profile} is not live"
            ));
            return false;
        };
        let team = match u8::try_from(team) {
            Ok(team) => team,
            Err(_) => {
                self.api_log(&format!(
                    "engine.swarm.spawn: swarm team must be 0 or 1, got {team}"
                ));
                return false;
            }
        };
        match self.spawn_swarm(entity, team, count, x, y, cols, gap) {
            Ok(_) => true,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.spawn: {reason}"));
                false
            }
        }
    }

    fn api_swarm_recycle(&mut self, team: Option<u8>) -> usize {
        self.recycle_swarm(team)
    }

    fn api_swarm_track(&mut self, profile: i64) -> bool {
        let Some(entity) = script_entity(profile) else {
            self.api_log(&format!(
                "engine.swarm.track: the swarm profile entity {profile} is not live"
            ));
            return false;
        };
        match self.track_swarm_profile(entity) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.track: {reason}"));
                false
            }
        }
    }

    fn api_swarm_variant(&mut self, base: i64, overrides: &SwarmProfileOverrides) -> i64 {
        let Some(entity) = script_entity(base) else {
            self.api_log(&format!(
                "engine.swarm.variant: the swarm profile entity {base} is not live"
            ));
            return 0;
        };
        match self.spawn_swarm_variant(entity, overrides) {
            Ok(variant) => variant.to_bits() as i64,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.variant: {reason}"));
                0
            }
        }
    }

    fn api_swarm_stats(&mut self) -> SwarmStats {
        let meters = self
            .world()
            .get_resource::<SwarmMeters>()
            .copied()
            .unwrap_or_default();
        let team_live = self
            .world()
            .get_resource::<SwarmTeamLive>()
            .copied()
            .unwrap_or_default();
        SwarmStats {
            live: meters.live,
            live_team0: team_live.team0,
            live_team1: team_live.team1,
            beats: meters.beats,
            unresolved: meters.unresolved,
            candidate_tests: meters.candidate_tests,
            dropped: meters.dropped,
        }
    }

    fn api_swarm_profile_stats(&mut self, profile: i64) -> SwarmProfileStats {
        let Some(entity) = script_entity(profile) else {
            return SwarmProfileStats::default();
        };
        let world = self.world();
        let Some(entity_ref) = world.get_entity(entity).ok() else {
            return SwarmProfileStats::default();
        };
        let Some(tally) = entity_ref.get::<SwarmTally>().copied() else {
            return SwarmProfileStats::default();
        };
        let live = entity_ref
            .get::<OrderSerial>()
            .and_then(|serial| {
                world
                    .get_resource::<SwarmProfileLives>()
                    .map(|lives| lives.get(serial.0))
            })
            .unwrap_or_default();
        SwarmProfileStats {
            live_team0: live.live_team0,
            live_team1: live.live_team1,
            hp_team0: live.hp_team0,
            hp_team1: live.hp_team1,
            ..SwarmProfileStats::from(tally)
        }
    }

    fn api_swarm_status(&mut self, slot: i64, values_json: &str) -> bool {
        let values = match SwarmStatusValues::from_json(values_json) {
            Ok(values) => values,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.state: {reason}"));
                return false;
            }
        };
        let slot = match u8::try_from(slot) {
            Ok(slot) if slot != 0 => slot,
            _ => {
                self.api_log(&format!(
                    "engine.swarm.state: swarm status slot must be in 1..=255, got {slot}"
                ));
                return false;
            }
        };
        match self.define_swarm_status(slot, values) {
            Ok(()) => true,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.state: {reason}"));
                false
            }
        }
    }

    fn api_swarm_apply(&mut self, filter_json: &str, slot: i64, ticks: i64) -> usize {
        let filter = match SwarmFilter::from_json(self.world(), filter_json) {
            Ok(filter) => filter,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.apply: {reason}"));
                return 0;
            }
        };
        let slot = match u8::try_from(slot) {
            Ok(slot) if slot != 0 => slot,
            _ => {
                self.api_log(&format!(
                    "engine.swarm.apply: swarm status slot must be in 1..=255, got {slot}"
                ));
                return 0;
            }
        };
        let ticks = match u32::try_from(ticks) {
            Ok(ticks) if ticks > 0 => ticks,
            _ => {
                self.api_log(&format!(
                    "engine.swarm.apply: swarm status ticks must be a positive integer, got {ticks}"
                ));
                return 0;
            }
        };
        match self.apply_swarm_status(&filter, slot, ticks) {
            Ok(count) => count,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.apply: {reason}"));
                0
            }
        }
    }

    fn api_swarm_clear(&mut self, filter_json: &str, slot: Option<i64>) -> usize {
        let filter = match SwarmFilter::from_json(self.world(), filter_json) {
            Ok(filter) => filter,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.clear: {reason}"));
                return 0;
            }
        };
        let slot = match slot {
            None => None,
            Some(slot) => match u8::try_from(slot) {
                Ok(slot) if slot != 0 => Some(slot),
                _ => {
                    self.api_log(&format!(
                        "engine.swarm.clear: swarm status slot must be in 1..=255, got {slot}"
                    ));
                    return 0;
                }
            },
        };
        match self.clear_swarm_status(&filter, slot) {
            Ok(count) => count,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.clear: {reason}"));
                0
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn api_swarm_hit(
        &mut self,
        filter_json: &str,
        damage: f64,
        pct: f64,
        damage_type: i64,
        by: i64,
        by_team: i64,
    ) -> usize {
        let filter = match SwarmFilter::from_json(self.world(), filter_json) {
            Ok(filter) => filter,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.hit: {reason}"));
                return 0;
            }
        };
        let damage_type = match u8::try_from(damage_type) {
            Ok(code) if code <= 3 => code,
            _ => {
                self.api_log(&format!(
                    "engine.swarm.hit: swarm hit damage_type must be an integer in 0..=3, got {damage_type}"
                ));
                return 0;
            }
        };
        let by = match by {
            -1 => None,
            id if id >= 0 => match profile_serial_of_id(self.world(), id) {
                Ok(serial) => Some(serial),
                Err(reason) => {
                    self.api_log(&format!("engine.swarm.hit: {reason}"));
                    return 0;
                }
            },
            other => {
                self.api_log(&format!(
                    "engine.swarm.hit: by must be -1 or an entity id, got {other}"
                ));
                return 0;
            }
        };
        let by_team = match by_team {
            -1 => None,
            0 => Some(0u8),
            1 => Some(1u8),
            other => {
                self.api_log(&format!(
                    "engine.swarm.hit: by_team must be -1, 0 or 1, got {other}"
                ));
                return 0;
            }
        };
        let hit = SwarmHit {
            damage: damage as f32,
            pct: pct as f32,
            damage_type,
            by,
            by_team,
        };
        match self.swarm_hit(&filter, &hit) {
            Ok(count) => count,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.hit: {reason}"));
                0
            }
        }
    }

    fn api_swarm_heal(&mut self, filter_json: &str, damage: f64, pct: f64) -> usize {
        let filter = match SwarmFilter::from_json(self.world(), filter_json) {
            Ok(filter) => filter,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.heal: {reason}"));
                return 0;
            }
        };
        let heal = SwarmHeal {
            damage: damage as f32,
            pct: pct as f32,
        };
        match self.swarm_heal(&filter, &heal) {
            Ok(count) => count,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.heal: {reason}"));
                0
            }
        }
    }

    fn api_swarm_query(&mut self, filter_json: &str) -> String {
        let zero = || {
            serde_json::json!({
                "count": 0,
                "hp": 0.0,
                "x": 0.0,
                "y": 0.0,
            })
            .to_string()
        };
        let filter = match SwarmFilter::from_json(self.world(), filter_json) {
            Ok(filter) => filter,
            Err(reason) => {
                self.api_log(&format!("engine.swarm.query: {reason}"));
                return zero();
            }
        };
        match self.swarm_query(&filter) {
            Ok(query) => serde_json::json!({
                "count": query.count,
                "hp": query.hp,
                "x": query.x,
                "y": query.y,
            })
            .to_string(),
            Err(reason) => {
                self.api_log(&format!("engine.swarm.query: {reason}"));
                zero()
            }
        }
    }

    fn api_swarm_densest(&mut self, team: i64, radius: f64) -> String {
        let zero = || {
            serde_json::json!({
                "x": 0.0,
                "y": 0.0,
                "count": 0,
            })
            .to_string()
        };
        let team = match u8::try_from(team) {
            Ok(team) => team,
            Err(_) => {
                self.api_log(&format!(
                    "engine.swarm.densest: swarm densest team must be 0 or 1, got {team}"
                ));
                return zero();
            }
        };
        match self.swarm_densest(team, radius as f32) {
            Ok(densest) => serde_json::json!({
                "x": densest.x,
                "y": densest.y,
                "count": densest.count,
            })
            .to_string(),
            Err(reason) => {
                self.api_log(&format!("engine.swarm.densest: {reason}"));
                zero()
            }
        }
    }

    fn api_swarm_events(&mut self, cursor: i64, limit: Option<i64>) -> (String, usize) {
        let cursor = u64::try_from(cursor).ok();
        let page = self.swarm_event_page_limited(cursor, limit);
        let events: Vec<serde_json::Value> = page
            .events
            .iter()
            .map(|event| {
                let kind = match event.kind {
                    SwarmEventKind::Damage => "damage",
                    SwarmEventKind::Death => "death",
                    SwarmEventKind::Leak => "leak",
                };
                serde_json::json!({
                    "kind": kind,
                    "x": event.x,
                    "y": event.y,
                    "amount": event.amount,
                    "team": event.team,
                    "profile": event.profile,
                })
            })
            .collect();
        let count = events.len();
        let text = serde_json::json!({
            "events": events,
            "next": page.next,
            "dropped": page.dropped,
        })
        .to_string();
        (text, count)
    }

    fn api_swarm_profile(&mut self, id: i64) -> String {
        match self.swarm_profile_values(id) {
            Some(values) => serde_json::json!({
                "speed": values.speed,
                "health": values.health,
                "damage": values.damage,
                "reach": values.reach,
                "attack_ticks": values.attack_ticks,
                "radius": values.radius,
                "separation": values.separation,
                "sight": values.sight,
                "splash": values.splash,
                "damage_type": values.damage_type,
                "armor": values.armor,
                "leak_damage": values.leak_damage,
                "leak_x": values.leak_x,
            })
            .to_string(),
            None => "null".to_owned(),
        }
    }

    fn api_swarm_lineage(&mut self, id: i64) -> Vec<i64> {
        self.swarm_lineage(id)
    }
}

/// The current script-state table as a JSON object of `{name: value}`, used
/// by both `engine.state.declare` and `engine.state.extend` answers.
fn state_values_json(state: &ScriptState, call: &str) -> Result<String, String> {
    let mut values = serde_json::Map::new();
    for (name, field) in state.fields() {
        let value = serde_json::to_value(&field.value)
            .map_err(|error| format!("engine.state.{call}: cannot serialize '{name}': {error}"))?;
        values.insert(name.to_owned(), value);
    }
    serde_json::to_string(&values).map_err(|error| {
        format!("engine.state.{call}: cannot serialize the current values: {error}")
    })
}

/// Answer a refused `engine.anim` call: `false` and one line in the bounded
/// log. Never a throw — a wrong id or key is a script slip, not a fault.
fn anim_refused(world: &mut EngineWorld, call: &str, id: i64, reason: &str) -> bool {
    world.api_log(&format!("engine.anim.{call}: {id} {reason}"));
    false
}

/// A `engine.sprite` argument the engine refuses: `false` and one
/// `engine.sprite:` log line. Never a throw.
fn sprite_refused(world: &mut EngineWorld, reason: &str) -> bool {
    world.api_log(&format!("engine.sprite: {reason}"));
    false
}

/// The live sprite one script id names: a legal entity id, a live entity and
/// a `Team` (which marks a node as a sprite). Anything else is refused.
fn sprite_entity(world: &bevy_ecs::world::World, id: i64) -> Result<Entity, String> {
    let entity = script_entity(id).ok_or_else(|| format!("{id} is not an entity id"))?;
    if world.get_entity(entity).is_err() {
        return Err(format!("{id} is not a live entity"));
    }
    if world.get::<Team>(entity).is_none() {
        return Err(format!("{id} is not a sprite (no Team)"));
    }
    Ok(entity)
}

/// One channel of `engine.sprite.set_color` as the byte the component takes.
fn sprite_channel(value: f64, name: &str) -> Result<u8, String> {
    if value.is_finite() && value.fract() == 0.0 && (0.0..=255.0).contains(&value) {
        Ok(value as u8)
    } else {
        Err(format!(
            "channel {name} must be an integer in 0..=255, got {value}"
        ))
    }
}

impl EngineWorld {
    /// Take the `engine.audio.*` commands the running script queued since the
    /// last drain, oldest first, plus the number dropped by a full queue.
    /// Display data: never part of the digest, a save or a snapshot.
    pub fn take_audio_commands(&mut self) -> (Vec<AudioCommand>, u64) {
        self.world_mut()
            .get_resource_mut::<AudioCommands>()
            .map(|mut queue| queue.drain())
            .unwrap_or_default()
    }

    /// Take the `engine.fx.burst` requests the running script queued since
    /// the last drain, oldest first, plus the particle count dropped by a full
    /// queue. Display data: never part of the digest, a save or a snapshot.
    pub fn take_fx_bursts(&mut self) -> (Vec<FxBurst>, u64) {
        self.world_mut()
            .get_resource_mut::<FxCommands>()
            .map(|mut queue| queue.drain())
            .unwrap_or_default()
    }

    /// Take the `engine.sprite.flash` requests the running script queued since
    /// the last drain, oldest first. Display data for the host's own timers:
    /// never part of the digest, a save or a snapshot.
    pub fn take_sprite_flash_requests(&mut self) -> Vec<(Entity, f32)> {
        self.world_mut()
            .get_resource_mut::<SpriteFlashQueue>()
            .map(|mut queue| queue.drain())
            .unwrap_or_default()
    }

    /// `engine.node`: the world-space translation of one live entity's
    /// [`GlobalTransform`]. `None` for an id that is not a live entity or one
    /// without a global transform.
    pub fn node_position(&self, id: i64) -> Option<(f32, f32)> {
        let entity = script_entity(id)?;
        if self.world().get_entity(entity).is_err() {
            return None;
        }
        let translation = self.world().get::<GlobalTransform>(entity)?.translation();
        Some((translation.x, translation.y))
    }

    /// `engine.exists`: whether each id in `ids` names a live entity, one flag
    /// per input id in the same order.
    pub fn entities_exist(&self, ids: &[i64]) -> Vec<bool> {
        ids.iter()
            .map(|id| {
                script_entity(*id).is_some_and(|entity| self.world().get_entity(entity).is_ok())
            })
            .collect()
    }

    /// The entity's animator and the clip it plays; `None` without either.
    fn anim_state(&self, entity: Entity) -> Option<(Animator, &ClipDef)> {
        let animator = *self.world().get_entity(entity).ok()?.get::<Animator>()?;
        let def = self
            .world()
            .get_resource::<ClipTable>()?
            .get(animator.clip)?;
        Some((animator, def))
    }

    /// `pause` and `resume`: set the playing flag of a live entity's animator.
    fn anim_set_playing(&mut self, id: i64, playing: bool, call: &str) -> bool {
        let Some(entity) =
            script_entity(id).filter(|entity| self.world().get_entity(*entity).is_ok())
        else {
            return anim_refused(self, call, id, "is not a live entity");
        };
        let set = self
            .world_mut()
            .get_mut::<Animator>(entity)
            .is_some_and(|mut animator| {
                animator.playing = playing;
                true
            });
        set || anim_refused(self, call, id, "has no animator")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_drain_in_order_and_report_drops() {
        let mut events = ScriptEvents::default();
        assert!(events.push("first", "{\"n\":1}"));
        assert!(events.push("second", "{\"n\":2}"));
        assert_eq!(events.counts(), (2, 0));
        let (drained, dropped) = events.drain();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].name, "first");
        assert_eq!(drained[1].payload, "{\"n\":2}");
        assert_eq!(dropped, 0);
        assert_eq!(events.counts(), (0, 0));

        for i in 0..=ScriptEvents::CAPACITY {
            let queued = events.push("overflow", &i.to_string());
            assert_eq!(queued, i < ScriptEvents::CAPACITY);
        }
        let (drained, dropped) = events.drain();
        assert_eq!(drained.len(), ScriptEvents::CAPACITY);
        assert_eq!(dropped, 1);
    }

    #[test]
    fn events_reject_empty_or_oversized_fields() {
        let mut events = ScriptEvents::default();
        assert!(!events.push("", "null"));
        assert!(!events.push(&"n".repeat(ScriptEvents::MAX_NAME_BYTES + 1), "null"));
        assert!(!events.push("ok", &"p".repeat(ScriptEvents::MAX_PAYLOAD_BYTES + 1)));
        assert!(events.push("ok", "null"));
        assert_eq!(events.counts(), (1, 3));
    }

    #[test]
    fn sprite_set_color_reads_back_and_refuses_with_one_log_line() {
        let mut world = EngineWorld::new();
        let sprite = world.spawn_monster(4.0, 4.0);
        let id = sprite.to_bits() as i64;
        assert_eq!(world.api_sprite_color(id), None, "no color before the set");
        assert!(world.api_sprite_set_color(id, 10.0, 20.0, 30.0, 40.0));
        assert_eq!(world.api_sprite_color(id), Some([10, 20, 30, 40]));
        assert!(
            world.api_sprite_set_color(id, 1.0, 2.0, 3.0, 4.0),
            "a second call replaces the color"
        );
        assert_eq!(world.api_sprite_color(id), Some([1, 2, 3, 4]));

        for (channels, needle) in [
            ((256.0, 0.0, 0.0, 0.0), "channel r must be an integer"),
            ((0.0, 1.5, 0.0, 0.0), "channel g must be an integer"),
            ((0.0, 0.0, -1.0, 0.0), "channel b must be an integer"),
            ((0.0, 0.0, 0.0, f64::NAN), "channel a must be an integer"),
        ] {
            assert!(
                !world.api_sprite_set_color(id, channels.0, channels.1, channels.2, channels.3),
                "{channels:?} must be refused"
            );
            let lines = world.drain_script_log();
            assert_eq!(lines.len(), 1, "{channels:?}: one log line, got {lines:?}");
            assert!(
                lines[0].starts_with("engine.sprite: ") && lines[0].contains(needle),
                "{channels:?}: {lines:?}"
            );
        }
        assert_eq!(
            world.api_sprite_color(id),
            Some([1, 2, 3, 4]),
            "a refused set leaves the color untouched"
        );

        let bare = world.spawn_monster(4.0, 4.0);
        world.world_mut().entity_mut(bare).remove::<Team>();
        assert!(!world.api_sprite_set_color(bare.to_bits() as i64, 1.0, 2.0, 3.0, 4.0));
        let lines = world.drain_script_log();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("is not a sprite (no Team)"), "{lines:?}");

        let dead = world.spawn_monster(8.0, 8.0);
        world.world_mut().entity_mut(dead).despawn();
        assert!(!world.api_sprite_set_color(dead.to_bits() as i64, 1.0, 2.0, 3.0, 4.0));
        let lines = world.drain_script_log();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("is not a live entity"), "{lines:?}");
    }

    #[test]
    fn sprite_flash_queues_valid_requests_and_refuses_bad_values() {
        let mut world = EngineWorld::new();
        let sprite = world.spawn_monster(4.0, 4.0);
        let id = sprite.to_bits() as i64;
        assert!(world.api_sprite_flash(id, 0.12));
        assert_eq!(
            world.take_sprite_flash_requests(),
            vec![(sprite, 0.12)],
            "the host drains the request by entity"
        );
        assert!(world.api_sprite_flash(id, MAX_SPRITE_FLASH_SECONDS));
        let _ = world.take_sprite_flash_requests();

        for seconds in [0.0, -0.5, 2.5, f32::NAN, f32::INFINITY] {
            assert!(
                !world.api_sprite_flash(id, seconds),
                "{seconds} seconds must be refused"
            );
            let lines = world.drain_script_log();
            assert_eq!(lines.len(), 1, "{seconds}: one log line, got {lines:?}");
            assert!(
                lines[0].starts_with("engine.sprite: ") && lines[0].contains("seconds must be"),
                "{seconds}: {lines:?}"
            );
        }

        let bare = world.spawn_monster(6.0, 6.0);
        world.world_mut().entity_mut(bare).remove::<Team>();
        assert!(!world.api_sprite_flash(bare.to_bits() as i64, 0.1));
        assert!(world
            .drain_script_log()
            .iter()
            .any(|line| line.contains("is not a sprite (no Team)")));
        assert!(world.take_sprite_flash_requests().is_empty());
    }

    #[test]
    fn sprite_flash_timers_freeze_expire_and_zero_their_rows() {
        let mut world = EngineWorld::new();
        let entity = world.spawn_monster(4.0, 4.0);
        world.refresh_sprites();
        let row = world
            .sprites()
            .row_of(entity)
            .expect("the sprite has a row") as usize;
        let bits = entity.to_bits();
        let mut table = SpriteFlashTable::default();

        table.frame(world.sprites_mut(), Some(0.03), &[(bits, 0.12)]);
        assert_eq!(
            world.sprites().cols().flash[row],
            1.0,
            "a new flash starts full"
        );

        // A paused frame passes `None`: the amount stays exactly where it was.
        table.frame(world.sprites_mut(), None, &[]);
        assert_eq!(
            world.sprites().cols().flash[row],
            1.0,
            "a paused flash is frozen"
        );

        table.frame(world.sprites_mut(), Some(0.03), &[]);
        let three_quarters = world.sprites().cols().flash[row];
        assert!(
            (three_quarters - 0.75).abs() < 1e-6,
            "0.09s of 0.12s is 0.75, got {three_quarters}"
        );
        table.frame(world.sprites_mut(), None, &[]);
        assert_eq!(
            world.sprites().cols().flash[row],
            three_quarters,
            "the paused amount does not move"
        );

        table.frame(world.sprites_mut(), Some(0.09), &[]);
        assert!(table.is_empty(), "the flash ran out");
        assert_eq!(
            world.sprites().cols().flash[row],
            0.0,
            "an expired flash zeroes the row it last wrote"
        );
    }

    #[test]
    fn sprite_flash_restarts_at_full_and_clear_zeroes_the_column() {
        let mut world = EngineWorld::new();
        let entity = world.spawn_monster(4.0, 4.0);
        world.refresh_sprites();
        let row = world
            .sprites()
            .row_of(entity)
            .expect("the sprite has a row") as usize;
        let bits = entity.to_bits();
        let mut table = SpriteFlashTable::default();

        table.frame(world.sprites_mut(), None, &[(bits, 0.5)]);
        table.frame(world.sprites_mut(), Some(0.2), &[]);
        let partial = world.sprites().cols().flash[row];
        assert!((partial - 0.6).abs() < 1e-6, "got {partial}");
        table.frame(world.sprites_mut(), None, &[(bits, 0.5)]);
        assert_eq!(
            world.sprites().cols().flash[row],
            1.0,
            "a second call restarts the timer"
        );

        table.clear(world.sprites_mut());
        assert!(table.is_empty(), "Stop clears every timer");
        assert_eq!(
            world.sprites().cols().flash[row],
            0.0,
            "clearing zeroes the rows the table wrote"
        );
    }

    #[test]
    fn api_data_table_returns_hits_and_logs_a_miss_once_per_path() {
        let mut world = EngineWorld::new();
        let mut entries = BTreeMap::new();
        entries.insert(
            "data/demo.asset".to_owned(),
            std::sync::Arc::from("{\"path\":\"data/demo.asset\",\"columns\":[],\"rows\":[]}"),
        );
        let digest = crate::data::table_entries_digest(std::iter::once(("data/demo.asset", "raw")));
        world
            .world_mut()
            .insert_resource(TableStore::new(entries, digest));

        assert_eq!(
            world.api_data_table("data/demo.asset"),
            "{\"path\":\"data/demo.asset\",\"columns\":[],\"rows\":[]}"
        );
        assert!(world.drain_script_log().is_empty(), "a hit logs nothing");

        assert_eq!(world.api_data_table("data/missing.asset"), "null");
        let lines = world.drain_script_log();
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0],
            "engine.data.table: table data/missing.asset is not loaded"
        );
        assert_eq!(world.api_data_table("data/missing.asset"), "null");
        assert!(
            world.drain_script_log().is_empty(),
            "the same missing path logs once per session"
        );
        assert_eq!(world.api_data_table("data/other.asset"), "null");
        let lines = world.drain_script_log();
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0],
            "engine.data.table: table data/other.asset is not loaded"
        );
    }

    #[test]
    fn api_data_table_without_a_store_answers_null_and_logs_once() {
        let mut world = EngineWorld::new();
        assert_eq!(world.api_data_table("data/demo.asset"), "null");
        let lines = world.drain_script_log();
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0],
            "engine.data.table: table data/demo.asset is not loaded"
        );
        assert_eq!(world.api_data_table("data/demo.asset"), "null");
        assert!(world.drain_script_log().is_empty());
    }
}
