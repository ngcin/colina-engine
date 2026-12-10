//! The native API surface that scripting VMs bind against.
//!
//! The rule: **one API definition.** Scripts see the same `engine.*` table on
//! the QuickJS runtime VM (all platforms; tooling runs on the host (wasm) side,
//! and game scripts stay on this single VM for fidelity).

use std::collections::VecDeque;

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::Resource;
use glam::Vec2;
use serde::Serialize;

use crate::anim::{AnimSetTable, Animator, ClipDef, ClipTable};
use crate::assets::SpriteTexture;
use crate::camera::ScriptCamera;
use crate::components::UserValue;
use crate::identity::AssetGuid;
use crate::input::InputState;
use crate::rng::RngDomain;
use crate::script_state::{ScriptState, StateValue};
use crate::soa::BindingsDirty;
use crate::ui::{UiCommands, UiEdit, UiEvents};
use crate::world::EngineWorld;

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

    fn push(&mut self, line: &str) {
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

pub trait ScriptApi {
    /// `engine.spawn(kind, x, y) -> id`
    fn api_spawn(&mut self, kind: &str, x: f32, y: f32) -> i64;
    /// `engine.spawn_sprite(path, region, x, y) -> id`: generate one static
    /// sprite from a project-relative texture path and a region name. A
    /// refused path, region or position answers `0` and logs one
    /// `engine.spawn_sprite:` line; the entity count does not change.
    fn api_spawn_sprite(&mut self, path: &str, region: &str, x: f32, y: f32) -> i64;
    /// `engine.kill(id)`
    fn api_kill(&mut self, id: i64);
    /// `engine.count(kind) -> n`
    fn api_count(&self, kind: &str) -> u64;
    /// `engine.log(msg)` <!-- libm-exempt: script API doc line, not a math call -->
    fn api_log(&mut self, msg: &str);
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
    /// `engine.find(name) -> id`: the first authored node with that name, `0`
    /// when none is live.
    fn api_find(&mut self, name: &str) -> i64;
    /// `engine.velocity(ids, vxs, vys) -> count`: replace or attach `Velocity`
    /// on a validated batch of entities.
    fn api_velocity(&mut self, ids: &[i64], vxs: &[f32], vys: &[f32]) -> Result<u32, String>;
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
}

/// The entity a script id names: the bits `engine.spawn` returned. Anything
/// else — zero, a negative number, a pattern that is no entity — is `None`.
pub(crate) fn script_entity(id: i64) -> Option<Entity> {
    Entity::try_from_bits(id as u64)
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
            _ => self.spawn_monster(x, y),
        };
        entity.to_bits() as i64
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

    fn api_state_declare(&mut self, json: &str) -> Result<String, String> {
        let mut state = self
            .world_mut()
            .get_resource_mut::<ScriptState>()
            .ok_or_else(|| "engine.state: the world has no script state".to_owned())?;
        state
            .declare_from_json(json)
            .map_err(|error| error.to_string())?;
        let mut values = serde_json::Map::new();
        for (name, field) in state.fields() {
            let value = serde_json::to_value(&field.value).map_err(|error| {
                format!("engine.state.declare: cannot serialize '{name}': {error}")
            })?;
            values.insert(name.to_owned(), value);
        }
        serde_json::to_string(&values).map_err(|error| {
            format!("engine.state.declare: cannot serialize the current values: {error}")
        })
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

    fn api_find(&mut self, name: &str) -> i64 {
        self.find_by_name(name)
    }

    fn api_velocity(&mut self, ids: &[i64], vxs: &[f32], vys: &[f32]) -> Result<u32, String> {
        self.set_velocities(ids, vxs, vys)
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
}

/// Answer a refused `engine.anim` call: `false` and one line in the bounded
/// log. Never a throw — a wrong id or key is a script slip, not a fault.
fn anim_refused(world: &mut EngineWorld, call: &str, id: i64, reason: &str) -> bool {
    world.api_log(&format!("engine.anim.{call}: {id} {reason}"));
    false
}

impl EngineWorld {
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
}
