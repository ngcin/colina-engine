//! Deterministic swarm spawning, recycling and per-phase behaviour.
//!
//! One authoring profile node drives a whole formation: [`EngineWorld::spawn_swarm`]
//! creates `count` members in one deterministic grid around a centre and
//! [`EngineWorld::recycle_swarm`] removes them again in `OrderSerial` order.
//! The audited [`swarm`] system spreads member behaviour over the six fixed
//! ticks of a 10 Hz beat: every tick (`phase = SimTick.tick % 6`) rebuilds the
//! profile table, the canonical member rows and the team sums; small ticks
//! scan the rows directly while larger ticks build a chase grid per team and a
//! coarse separation density grid (or hash grids when the flat grids do not
//! fit). It then processes the rows whose `OrderSerial % 6` matches the phase
//! in ascending `OrderSerial` order. Queries, `Velocity` writes, cooldowns,
//! damage and events settle into components and the bounded [`SwarmEvents`]
//! queue during that phase; phase 5 reaps members whose `hp` reached zero in
//! ascending `OrderSerial` order. No simulation state survives between ticks.
//!
//! Rows stop chasing once their target lies inside reach. Separation removes
//! the push component opposing the chase direction and caps its length before
//! steering, so a push can never reverse a row or scale with a cell's member
//! count. Target scoring penalizes candidates behind the row's current
//! velocity heading. Positions use only `f32` arithmetic on integer indices
//! and the column count uses an integer square root, so the same parameters
//! and serials produce the same entities on native and wasm. Distances use
//! squared values or `libm::sqrtf` only; no `HashMap` key order, wall clock or
//! stateful RNG is read.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::anim::Animator;
use crate::assets::SpriteTexture;
use crate::components::{
    SpriteAnchor, SpriteColor, SpriteRect, SwarmMember, SwarmProfile, SwarmStatus, SwarmStatusSlot,
    SwarmTally, SwarmVariant, Team, Velocity,
};
use crate::identity::{AssetGuid, OrderSerial, OrderSerialAllocator};
use crate::layers::VisibilityLayer;
use crate::ordering::RenderOrder;
use crate::rng::SimTick;
use crate::scene_runtime::SceneNodeMeta;
use crate::transform::{GlobalTransform, LocalTransform};
use crate::world::EngineWorld;

/// Most members one [`EngineWorld::spawn_swarm`] call may create.
pub const MAX_SWARM_SPAWN: u32 = 65_536;
/// Most live runtime profile variant nodes the world keeps.
pub const MAX_SWARM_VARIANTS: usize = 4096;
/// Edge of one spatial-hash cell, in world units.
pub const SWARM_CELL: f32 = 64.0;
/// Most combat events the host queue keeps between two frames.
pub const SWARM_EVENT_CAPACITY: usize = 8_192;
/// Most events one script event page returns.
const SWARM_EVENT_PAGE_SIZE: usize = 1_024;
/// Fixed ticks between two swarm beats (10 Hz on the 60 Hz fixed step).
const BEAT_TICKS: u32 = 6;
/// Cell coordinates clamp here so a finite position far from the origin can be
/// addressed without overflowing `i64` and stays apart from every reachable
/// target.
const CELL_LIMIT: i64 = 1 << 30;
/// Squared lower bounds below `f32::MIN_POSITIVE` can round down to zero in
/// `f32`, so a ring must still be scanned instead of stopped early.
const CHASE_STOP_MIN_LOWER2: f64 = f32::MIN_POSITIVE as f64;
/// Smallest separation grid cell edge: `2^-74`, about the largest radius whose
/// squared distance can underflow to zero in `f32`.
const MIN_SEPARATION_EDGE: f32 = 5.293_956e-23;
/// Smallest coarse separation density cell edge, in world units.
const MIN_COARSE_SEPARATION_CELL: f32 = 32.0;
/// Most live rows for which one tick uses the direct pairwise query path.
const SWARM_DIRECT_LIMIT: usize = 256;
/// Cap on the length of the separation push relative to full speed.
const SEPARATION_STEER_CAP: f32 = 0.5;
/// Score multiplier for candidate targets behind the current heading.
const BEHIND_TARGET_PENALTY: f32 = 1.5;
/// Most secondary targets one splash hit settles.
const MAX_SPLASH_TARGETS: usize = 32;
/// Damage modifier indexed by `[damage_type][armor]`: bite, pierce, acid and
/// crush against unarmored, light, heavy and shield.
const DAMAGE_MODIFIER: [[f32; 4]; 4] = [
    [1.0, 1.0, 1.0, 1.0],
    [1.0, 1.0, 1.25, 0.75],
    [1.0, 1.25, 0.75, 1.0],
    [1.0, 1.0, 1.0, 1.25],
];

/// Most circles one [`SwarmFilter`] may carry.
pub const MAX_SWARM_CIRCLES: usize = 16;
/// Largest radius one filter circle may carry.
const MAX_SWARM_CIRCLE_RADIUS: f32 = 1_000_000.0;
/// Speed ceiling after status multipliers, matching profile validation.
const MAX_STATUS_SPEED: f32 = 2000.0;
/// Damage ceiling after status multipliers, matching profile validation.
const MAX_STATUS_DAMAGE: f32 = 10_000_000.0;
/// Reach ceiling after status multipliers, matching profile validation.
const MAX_STATUS_REACH: f32 = 1024.0;
/// Attack interval ceiling after status multipliers, matching profile validation.
const MAX_STATUS_ATTACK_TICKS: f32 = 65_535.0;

/// Values one [`SwarmStatusDefs`] slot defines: four positive finite
/// multipliers and an armor code (`-1` keeps the profile armor, `0..=3`
/// overrides it). The script defaults are `1` for each multiplier and `-1`
/// for armor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmStatusValues {
    /// Speed multiplier.
    pub speed: f32,
    /// Damage multiplier.
    pub damage: f32,
    /// Attack-rate multiplier (divides the attack interval).
    pub attack_rate: f32,
    /// Reach multiplier.
    pub reach: f32,
    /// Armor override (`-1` keeps the profile armor, `0..=3` replaces it).
    pub armor: i8,
}

impl Default for SwarmStatusValues {
    fn default() -> Self {
        Self {
            speed: 1.0,
            damage: 1.0,
            attack_rate: 1.0,
            reach: 1.0,
            armor: -1,
        }
    }
}

impl SwarmStatusValues {
    /// English reason these values are unusable: a multiplier must be finite
    /// and positive, armor `-1` or in `0..=3`.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("speed", self.speed),
            ("damage", self.damage),
            ("attack_rate", self.attack_rate),
            ("reach", self.reach),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "swarm status {name} must be finite and positive, got {value}"
                ));
            }
        }
        if self.armor != -1 && !(0..=3).contains(&self.armor) {
            return Err(format!(
                "swarm status armor must be -1 or in 0..=3, got {}",
                self.armor
            ));
        }
        Ok(())
    }

    /// Parse the strict JSON object the script binding sends: `speed`,
    /// `damage`, `attackRate` and `reach` default to `1`, `armor` defaults to
    /// `-1`. Malformed JSON, non-objects, unknown keys, wrong types, non-finite
    /// numbers and invalid values answer an English reason.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| format!("swarm status values are not valid JSON: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "swarm status values must be a JSON object".to_owned())?;
        let mut values = Self::default();
        for (key, value) in object {
            match key.as_str() {
                "speed" => values.speed = json_status_multiplier(value, key)?,
                "damage" => values.damage = json_status_multiplier(value, key)?,
                "attackRate" => values.attack_rate = json_status_multiplier(value, key)?,
                "reach" => values.reach = json_status_multiplier(value, key)?,
                "armor" => {
                    let number = value
                        .as_number()
                        .ok_or_else(|| "swarm status armor must be a number".to_owned())?;
                    let code = json_integer_i64(number, "armor")?;
                    values.armor = i8::try_from(code).map_err(|_| {
                        format!("swarm status armor must be -1 or in 0..=3, got {code}")
                    })?;
                }
                other => return Err(format!("unknown swarm status value field \"{other}\"")),
            }
        }
        values.validate()?;
        Ok(values)
    }
}

/// One status multiplier as a finite `f32`; non-numbers and non-finite values
/// are refused.
fn json_status_multiplier(value: &serde_json::Value, key: &str) -> Result<f32, String> {
    let number = value
        .as_number()
        .and_then(|number| number.as_f64())
        .ok_or_else(|| format!("swarm status {key} must be a number"))?;
    let converted = number as f32;
    if !number.is_finite() || !converted.is_finite() {
        return Err(format!(
            "swarm status {key} must be finite and positive, got {number}"
        ));
    }
    Ok(converted)
}

/// One JSON number as a whole `i64`; fractional, out-of-range and non-number
/// values are refused.
fn json_integer_i64(number: &serde_json::Number, name: &str) -> Result<i64, String> {
    if let Some(value) = number.as_i64() {
        return Ok(value);
    }
    if let Some(value) = number.as_u64() {
        return i64::try_from(value)
            .map_err(|_| format!("swarm value {name} must fit i64, got {value}"));
    }
    let float = number
        .as_f64()
        .ok_or_else(|| format!("swarm value {name} must be a number"))?;
    if !float.is_finite() || float.fract() != 0.0 {
        return Err(format!(
            "swarm value {name} must be an integer, got {float}"
        ));
    }
    if !(-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&float) {
        return Err(format!("swarm value {name} is out of range, got {float}"));
    }
    Ok(float as i64)
}

/// Status definition table resource: slot numbers `1..=255` map to their
/// [`SwarmStatusValues`]. Redefining a slot replaces it immediately.
///
/// Runtime data: never hashed or saved; a play snapshot copies it beside
/// `UserSchemas`. The resource also remembers which undeclared slot numbers
/// already produced a log line, so each one is reported once per world.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct SwarmStatusDefs {
    slots: [Option<SwarmStatusValues>; 256],
    reported: [u64; 4],
    pending: Vec<String>,
}

impl Default for SwarmStatusDefs {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl SwarmStatusDefs {
    /// An all-empty table: no declared slots, no reported bits and no
    /// pending log lines.
    const EMPTY: Self = Self {
        slots: [None; 256],
        reported: [0; 4],
        pending: Vec::new(),
    };

    /// Define or replace one status slot. Slot `0` and invalid values are
    /// refused with an English reason and leave the table untouched.
    pub fn define(&mut self, slot: u8, values: SwarmStatusValues) -> Result<(), String> {
        if slot == 0 {
            return Err("swarm status slot must be in 1..=255, got 0".to_owned());
        }
        values
            .validate()
            .map_err(|reason| format!("swarm status slot {slot}: {reason}"))?;
        self.slots[usize::from(slot)] = Some(values);
        Ok(())
    }

    /// Values defined for `slot`, if any.
    pub fn get(&self, slot: u8) -> Option<SwarmStatusValues> {
        if slot == 0 {
            return None;
        }
        self.slots[usize::from(slot)]
    }

    /// Mark an undeclared slot as reported; `true` the first time only.
    fn report_missing(&mut self, slot: u8) -> bool {
        if slot == 0 {
            return false;
        }
        let slot = usize::from(slot);
        let word = slot / 64;
        let bit = 1u64 << (slot % 64);
        if self.reported[word] & bit != 0 {
            return false;
        }
        self.reported[word] |= bit;
        true
    }

    /// Take the log lines queued by the simulation phase for the world to
    /// forward to the script log.
    pub(crate) fn take_pending(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending)
    }
}

/// Filter shared by the swarm status and batch primitives: team, optional
/// profile lineage, union of circles and a result cap.
#[derive(Clone, Debug, PartialEq)]
pub struct SwarmFilter {
    /// Team (`0` or `1`).
    pub team: u8,
    /// `OrderSerial` of a profile node; `None` accepts every profile.
    pub profile: Option<u64>,
    /// Whether the profile filter follows `SwarmVariant.base` descendants.
    pub lineage: bool,
    /// Circle union: `(x, y, radius)` triples; empty means any position.
    pub circles: Vec<(f32, f32, f32)>,
    /// Most candidates to keep after serial sorting; `None` keeps all.
    pub cap: Option<u32>,
}

impl Default for SwarmFilter {
    fn default() -> Self {
        Self {
            team: 0,
            profile: None,
            lineage: true,
            circles: Vec::new(),
            cap: None,
        }
    }
}

impl SwarmFilter {
    /// English reason this filter is unusable: team outside `0` / `1`, more
    /// than [`MAX_SWARM_CIRCLES`] circles, a non-finite center, a radius
    /// outside `(0, 1e6]` or a zero cap.
    pub fn validate(&self) -> Result<(), String> {
        if self.team > 1 {
            return Err(format!(
                "swarm filter team must be 0 or 1, got {}",
                self.team
            ));
        }
        if self.circles.len() > MAX_SWARM_CIRCLES {
            return Err(format!(
                "swarm filter takes at most {MAX_SWARM_CIRCLES} circles, got {}",
                self.circles.len()
            ));
        }
        for &(x, y, radius) in &self.circles {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!(
                    "swarm filter circle center ({x}, {y}) must be finite"
                ));
            }
            if !radius.is_finite() || radius <= 0.0 || radius > MAX_SWARM_CIRCLE_RADIUS {
                return Err(format!(
                    "swarm filter circle radius must be finite in (0, 1e6], got {radius}"
                ));
            }
        }
        if self.cap == Some(0) {
            return Err("swarm filter cap must be a positive integer, got 0".to_owned());
        }
        Ok(())
    }

    /// Parse the strict JSON object the script binding sends: `team` is
    /// required; optional `profile` is an entity id whose live entity must
    /// carry `SwarmProfile` and `OrderSerial` and is stored as that serial;
    /// `lineage` defaults to `true`; optional `circles` is an array of
    /// `[x, y, radius]` triples; optional `cap` is a positive integer.
    /// Malformed JSON, unknown keys, wrong types and non-finite numbers answer
    /// an English reason.
    pub fn from_json(world: &World, json: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| format!("swarm filter is not valid JSON: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "swarm filter must be a JSON object".to_owned())?;
        let mut team = None;
        let mut profile = None;
        let mut lineage = true;
        let mut circles = Vec::new();
        let mut cap = None;
        for (key, value) in object {
            match key.as_str() {
                "team" => {
                    let number = value
                        .as_number()
                        .ok_or_else(|| "swarm filter team must be a number".to_owned())?;
                    let raw = json_integer_i64(number, "team")?;
                    team = Some(
                        u8::try_from(raw)
                            .map_err(|_| format!("swarm filter team must be 0 or 1, got {raw}"))?,
                    );
                }
                "profile" => {
                    let number = value
                        .as_number()
                        .ok_or_else(|| "swarm filter profile must be an entity id".to_owned())?;
                    let id = json_integer_i64(number, "profile")?;
                    profile = Some(profile_serial_of_id(world, id)?);
                }
                "lineage" => {
                    lineage = value
                        .as_bool()
                        .ok_or_else(|| "swarm filter lineage must be a boolean".to_owned())?;
                }
                "circles" => {
                    let entries = value.as_array().ok_or_else(|| {
                        "swarm filter circles must be an array of circles".to_owned()
                    })?;
                    if entries.len() > MAX_SWARM_CIRCLES {
                        return Err(format!(
                            "swarm filter takes at most {MAX_SWARM_CIRCLES} circles, got {}",
                            entries.len()
                        ));
                    }
                    let mut parsed = Vec::with_capacity(entries.len());
                    for (index, entry) in entries.iter().enumerate() {
                        let triple = entry.as_array().ok_or_else(|| {
                            format!("swarm filter circle {index} must be three numbers")
                        })?;
                        if triple.len() != 3 {
                            return Err(format!(
                                "swarm filter circle {index} must be three numbers, got {}",
                                triple.len()
                            ));
                        }
                        parsed.push((
                            json_filter_f32(&triple[0], "circle center x")?,
                            json_filter_f32(&triple[1], "circle center y")?,
                            json_filter_f32(&triple[2], "circle radius")?,
                        ));
                    }
                    circles = parsed;
                }
                "cap" => {
                    let number = value
                        .as_number()
                        .ok_or_else(|| "swarm filter cap must be a positive integer".to_owned())?;
                    let raw = json_integer_i64(number, "cap")?;
                    let raw = u32::try_from(raw).map_err(|_| {
                        format!("swarm filter cap must be a positive integer, got {raw}")
                    })?;
                    cap = Some(raw);
                }
                other => return Err(format!("unknown swarm filter field \"{other}\"")),
            }
        }
        let team = team.ok_or_else(|| "swarm filter is missing \"team\"".to_owned())?;
        let filter = Self {
            team,
            profile,
            lineage,
            circles,
            cap,
        };
        filter.validate()?;
        Ok(filter)
    }
}

/// One JSON filter coordinate or radius as a finite `f32`; non-numbers and
/// numbers that overflow `f32` are refused.
fn json_filter_f32(value: &serde_json::Value, field: &str) -> Result<f32, String> {
    let number = value
        .as_number()
        .and_then(|number| number.as_f64())
        .ok_or_else(|| format!("swarm filter {field} must be a number"))?;
    let converted = number as f32;
    if !number.is_finite() || !converted.is_finite() {
        return Err(format!("swarm filter {field} must be finite, got {number}"));
    }
    Ok(converted)
}

/// Resolve one script entity id to the `OrderSerial` of a live entity
/// carrying `SwarmProfile` and `OrderSerial`.
pub(crate) fn profile_serial_of_id(world: &World, id: i64) -> Result<u64, String> {
    let entity = crate::script::script_entity(id)
        .ok_or_else(|| format!("swarm profile entity {id} is not an entity id"))?;
    let entity_ref = world
        .get_entity(entity)
        .map_err(|_| format!("the swarm profile entity {id} is not live"))?;
    if entity_ref.get::<SwarmProfile>().is_none() {
        return Err(format!(
            "the swarm profile entity {id} has no SwarmProfile component"
        ));
    }
    let Some(serial) = entity_ref.get::<OrderSerial>() else {
        return Err(format!("the swarm profile entity {id} has no OrderSerial"));
    };
    Ok(serial.0)
}

/// One batch hit request applied to every member matching a [`SwarmFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmHit {
    /// Flat damage component.
    pub damage: f32,
    /// Fraction of the victim profile's health added to `damage`.
    pub pct: f32,
    /// Damage type code (`0..=3`).
    pub damage_type: u8,
    /// Caster profile node's `OrderSerial`; `None` records no attacker tally.
    pub by: Option<u64>,
    /// Caster team (`0` or `1`), required when `by` is given.
    pub by_team: Option<u8>,
}

/// One batch heal request applied to every member matching a [`SwarmFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmHeal {
    /// Flat healing component.
    pub damage: f32,
    /// Fraction of the member profile's health added to `damage`.
    pub pct: f32,
}

/// Result of one [`EngineWorld::swarm_query`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmQuery {
    /// Number of selected members.
    pub count: u32,
    /// Sum of remaining health, accumulated in canonical row order.
    pub hp: f64,
    /// X centroid of the selected members, `0` when none.
    pub x: f64,
    /// Y centroid of the selected members, `0` when none.
    pub y: f64,
}

/// Result of one [`EngineWorld::swarm_densest`] call: the centre of the
/// densest 3 x 3 cell neighborhood and how many members it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmDensest {
    /// Center x of the chosen grid cell.
    pub x: f32,
    /// Center y of the chosen grid cell.
    pub y: f32,
    /// Member count across the chosen cell's 3 x 3 neighborhood.
    pub count: u32,
}

/// The thirteen fields of one [`SwarmProfile`], in profile order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmProfileValues {
    pub speed: f32,
    pub health: f32,
    pub damage: f32,
    pub reach: f32,
    pub attack_ticks: i32,
    pub radius: f32,
    pub separation: f32,
    pub sight: f32,
    pub splash: f32,
    pub damage_type: u8,
    pub armor: u8,
    pub leak_damage: f32,
    pub leak_x: f32,
}

impl From<SwarmProfile> for SwarmProfileValues {
    fn from(profile: SwarmProfile) -> Self {
        Self {
            speed: profile.speed,
            health: profile.health,
            damage: profile.damage,
            reach: profile.reach,
            attack_ticks: profile.attack_ticks,
            radius: profile.radius,
            separation: profile.separation,
            sight: profile.sight,
            splash: profile.splash,
            damage_type: profile.damage_type,
            armor: profile.armor,
            leak_damage: profile.leak_damage,
            leak_x: profile.leak_x,
        }
    }
}

/// One filter candidate: its entity, serial and the component values the
/// bulk entry points read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwarmCandidate {
    pub entity: Entity,
    pub serial: u64,
    pub x: f32,
    pub y: f32,
    pub profile: u64,
    pub team: u8,
    pub hp: f32,
}

/// Kind of one [`SwarmEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwarmEventKind {
    /// One attack hit; `amount` is the damage dealt.
    Damage,
    /// The killing blow; `amount` is `0`.
    Death,
    /// One member crossed the leak line; `amount` is the profile's
    /// `leak_damage`.
    Leak,
}

/// One combat event a swarm phase produced for the host's presentation pool.
///
/// `x` and `y` are the victim's world position, `team` its team and `profile`
/// its `SwarmMember.profile` serial. Events are presentation data: they never
/// enter the state digest, a save or a play snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmEvent {
    pub kind: SwarmEventKind,
    pub x: f32,
    pub y: f32,
    pub amount: f32,
    pub team: u8,
    pub profile: u64,
}

/// One script-facing combat event record: the event fields plus its profile
/// node resolved to an entity id (`0` when the node is no longer live).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmEventRecord {
    pub kind: SwarmEventKind,
    pub x: f32,
    pub y: f32,
    pub amount: f32,
    pub team: u8,
    pub profile: i64,
}

/// One page of the script event ring.
#[derive(Clone, Debug, PartialEq)]
pub struct SwarmEventPage {
    /// At most 1,024 events with sequence number `>= cursor`, oldest first.
    pub events: Vec<SwarmEventRecord>,
    /// Cursor for the next page: last returned sequence plus one, or the
    /// request cursor when no new event exists.
    pub next: u64,
    /// Events overwritten between the request cursor and the oldest retained
    /// sequence.
    pub dropped: u64,
}

/// Clamp a script page limit into `1..=SWARM_EVENT_PAGE_SIZE`; `None` asks
/// for the full page.
pub fn clamp_event_limit(limit: Option<i64>) -> usize {
    match limit {
        None => SWARM_EVENT_PAGE_SIZE,
        Some(limit) => limit.clamp(1, SWARM_EVENT_PAGE_SIZE as i64) as usize,
    }
}

/// Script-facing ring of the latest [`SWARM_EVENT_CAPACITY`] swarm events.
///
/// Sequence numbers start at 1 and increase per event; a full ring overwrites
/// its oldest event. Unlike [`SwarmEvents`], reads never consume and a full
/// ring never counts drops. Never hashed, saved or snapshotted.
#[derive(Resource, Debug)]
pub struct SwarmEventLog {
    entries: VecDeque<(u64, SwarmEvent)>,
    next_sequence: u64,
}

impl Default for SwarmEventLog {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            next_sequence: 1,
        }
    }
}

impl SwarmEventLog {
    /// Record one event with the next sequence number, overwriting the oldest
    /// entry when the ring is full.
    fn push(&mut self, event: SwarmEvent) {
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);
        if self.entries.len() == SWARM_EVENT_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back((sequence, event));
    }

    /// One page of retained events and its cursor metadata; reads never
    /// consume. `limit` is clamped into `1..=SWARM_EVENT_PAGE_SIZE` and the
    /// page stops there. Profile serials in the page resolve through one
    /// traversal of the world's live profile nodes.
    fn page(&self, world: &World, cursor: Option<u64>, limit: usize) -> SwarmEventPage {
        let limit = limit.clamp(1, SWARM_EVENT_PAGE_SIZE);
        if self.entries.is_empty() {
            return SwarmEventPage {
                events: Vec::new(),
                next: cursor.unwrap_or(self.next_sequence),
                dropped: 0,
            };
        }
        let oldest = self.entries.front().map_or(1, |(sequence, _)| *sequence);
        let start = cursor.unwrap_or(oldest);
        let dropped = if start < oldest {
            oldest.saturating_sub(start.max(1))
        } else {
            0
        };
        let mut selected: Vec<(u64, SwarmEvent)> = Vec::new();
        let mut last_sequence = None;
        for &(sequence, event) in &self.entries {
            if sequence < start {
                continue;
            }
            selected.push((sequence, event));
            last_sequence = Some(sequence);
            if selected.len() == limit {
                break;
            }
        }
        let next = last_sequence.map_or(start, |sequence| sequence.saturating_add(1));
        let serials: BTreeSet<u64> = selected.iter().map(|(_, event)| event.profile).collect();
        let entities = resolve_profile_entities(world, &serials);
        let events = selected
            .into_iter()
            .map(|(_, event)| SwarmEventRecord {
                kind: event.kind,
                x: event.x,
                y: event.y,
                amount: event.amount,
                team: event.team,
                profile: entities
                    .get(&event.profile)
                    .map_or(0, |entity| entity.to_bits() as i64),
            })
            .collect();
        SwarmEventPage {
            events,
            next,
            dropped,
        }
    }
}

/// Resolve every profile serial in `serials` to the live profile node carrying
/// it in one world traversal; duplicate serials pick the lowest entity bits.
fn resolve_profile_entities(world: &World, serials: &BTreeSet<u64>) -> BTreeMap<u64, Entity> {
    let mut found = BTreeMap::new();
    if serials.is_empty() {
        return found;
    }
    if let Some(query) = QueryState::<(Entity, &OrderSerial, &SwarmProfile)>::try_new(world) {
        for (entity, serial, _profile) in query.iter_manual(world) {
            if !serials.contains(&serial.0) {
                continue;
            }
            let entry = found.entry(serial.0).or_insert(entity);
            if entity.to_bits() < entry.to_bits() {
                *entry = entity;
            }
        }
    }
    found
}

/// Bounded queue of swarm combat events.
///
/// A full queue refuses the newest event and counts it: the host draws the
/// numbers and corpses in the order they happened, so dropping the oldest
/// would silently rewrite the sequence. The host drains the queue with
/// [`EngineWorld::take_swarm_events`]; it is never hashed, saved or
/// snapshotted.
#[derive(Resource, Default)]
pub struct SwarmEvents {
    events: VecDeque<SwarmEvent>,
    /// Events refused because the queue was full, since the last drain.
    dropped: u64,
}

impl SwarmEvents {
    /// Queue one event; `false` when the queue is full (the event is then
    /// counted as dropped).
    pub fn push(&mut self, event: SwarmEvent) -> bool {
        if self.events.len() == SWARM_EVENT_CAPACITY {
            self.dropped += 1;
            return false;
        }
        self.events.push_back(event);
        true
    }

    /// Take every queued event, oldest first, plus the count dropped since the
    /// last drain.
    pub fn drain(&mut self) -> (Vec<SwarmEvent>, u64) {
        let events = self.events.drain(..).collect();
        (events, std::mem::take(&mut self.dropped))
    }

    /// Queued events, without clearing the queue.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether no event is queued.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// Swarm phase counters for the host's stats page.
///
/// `beats`, `candidate_tests` and `dropped` accumulate since the last
/// [`EngineWorld::take_swarm_meters`]; `live` and `unresolved` are the latest
/// tick's readings and survive a take. None of these enter the state digest, a
/// save or a play snapshot.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmMeters {
    /// Beats executed since the last take (incremented on phase 0).
    pub beats: u64,
    /// Live usable members after the latest phase's combat (`hp > 0`).
    pub live: u32,
    /// Members whose profile failed to resolve after the latest phase's combat.
    pub unresolved: u32,
    /// Query tests accumulated since the last take: on the direct path the
    /// squared-distance pairs (live enemy rows for chase, every other row for
    /// separation with a positive radius); on the grid path chase counts
    /// examined entries, separation counts non-empty neighbour cells whose
    /// coarse distance was computed on the flat path and examined entries on
    /// the fallback path.
    pub candidate_tests: u64,
    /// Events refused by `SwarmEvents` since the last take.
    pub dropped: u64,
}

/// Swarm rebuild work meters for the host's statistics page.
///
/// `rebuilds` and `phase_rows` accumulate since the last
/// [`EngineWorld::take_swarm_work_meters`]; `rows` is the latest rebuild's row
/// count and survives a take. Display data only: never part of the state
/// digest, a save or a play snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmWorkMeters {
    /// `rebuild_tick` calls since the last take.
    pub rebuilds: u64,
    /// Row count of the latest rebuild.
    pub rows: u32,
    /// Rows processed by `run_phase` since the last take.
    pub phase_rows: u64,
}

/// Per-team live member counts of the latest tick.
///
/// Display data for the script `engine.swarm.stats()` reading: updated beside
/// [`SwarmMeters::live`] in `update_meters` and never part of the digest, a
/// save or a play snapshot.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmTeamLive {
    /// Live usable members (`hp > 0`) of team 0 after the latest tick.
    pub team0: u32,
    /// Live usable members (`hp > 0`) of team 1 after the latest tick.
    pub team1: u32,
}

/// Live member counts and remaining health of one tracked profile after the
/// latest tick.
///
/// Display data for the script `engine.swarm.stats(profileId)` reading: never
/// part of the digest, a save or a play snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwarmProfileLive {
    /// Live usable members (`hp > 0`) of team 0 after the latest tick.
    pub live_team0: u32,
    /// Live usable members (`hp > 0`) of team 1 after the latest tick.
    pub live_team1: u32,
    /// Remaining life of team 0 members, summed in canonical row order.
    pub hp_team0: f64,
    /// Remaining life of team 1 members, summed in canonical row order.
    pub hp_team1: f64,
}

/// Per-profile live readings of the latest tick, keyed by profile serial and
/// kept in ascending serial order.
///
/// Display data for the script `engine.swarm.stats(profileId)` reading: rebuilt
/// beside [`SwarmTeamLive`] in `update_meters` and never part of the digest, a
/// save or a play snapshot. A script read binary-searches this table; it never
/// scans the world or walks members.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct SwarmProfileLives {
    /// `(profile serial, live reading)` entries in the tick's sorted profile
    /// table order.
    entries: Vec<(u64, SwarmProfileLive)>,
}

impl SwarmProfileLives {
    /// Reading for one profile serial; all zeros when the profile is absent
    /// from the latest tick's table.
    pub fn get(&self, serial: u64) -> SwarmProfileLive {
        self.entries
            .binary_search_by_key(&serial, |(key, _)| *key)
            .ok()
            .map(|index| self.entries[index].1)
            .unwrap_or_default()
    }
}

/// Sentinel profile slot for rows whose profile serial did not resolve.
const UNRESOLVED_PROFILE: u32 = u32::MAX;

/// Overrides applied on top of a base [`SwarmProfile`] when a runtime profile
/// variant is created with [`EngineWorld::spawn_swarm_variant`].
///
/// Every field is optional: an unset field inherits the base value.
/// `attack_ticks` is a whole 10 Hz beat count, never fractional.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwarmProfileOverrides {
    pub speed: Option<f32>,
    pub health: Option<f32>,
    pub damage: Option<f32>,
    pub reach: Option<f32>,
    pub attack_ticks: Option<i32>,
    pub radius: Option<f32>,
    pub separation: Option<f32>,
    pub sight: Option<f32>,
    pub splash: Option<f32>,
    pub damage_type: Option<u8>,
    pub armor: Option<u8>,
    pub leak_damage: Option<f32>,
    pub leak_x: Option<f32>,
}

impl SwarmProfileOverrides {
    /// Resolve the thirteen-field profile `base` becomes once these overrides
    /// are applied.
    pub fn apply(&self, base: SwarmProfile) -> SwarmProfile {
        SwarmProfile {
            speed: self.speed.unwrap_or(base.speed),
            health: self.health.unwrap_or(base.health),
            damage: self.damage.unwrap_or(base.damage),
            reach: self.reach.unwrap_or(base.reach),
            attack_ticks: self.attack_ticks.unwrap_or(base.attack_ticks),
            radius: self.radius.unwrap_or(base.radius),
            separation: self.separation.unwrap_or(base.separation),
            sight: self.sight.unwrap_or(base.sight),
            splash: self.splash.unwrap_or(base.splash),
            damage_type: self.damage_type.unwrap_or(base.damage_type),
            armor: self.armor.unwrap_or(base.armor),
            leak_damage: self.leak_damage.unwrap_or(base.leak_damage),
            leak_x: self.leak_x.unwrap_or(base.leak_x),
        }
    }

    /// Parse the flat JSON object the script binding sends. The shape is
    /// strict external data: malformed JSON, a non-object, an unknown key, a
    /// non-number value or a fractional `attack_ticks` answers an English
    /// error instead of panicking. The two codes `damage_type` and `armor`
    /// accept integer JSON numbers only; range checks happen in `validate`.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| format!("overrides is not valid JSON: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "overrides must be a JSON object".to_owned())?;
        let mut overrides = Self::default();
        for (key, value) in object {
            match key.as_str() {
                "speed" => overrides.speed = Some(json_f32(value, key)?),
                "health" => overrides.health = Some(json_f32(value, key)?),
                "damage" => overrides.damage = Some(json_f32(value, key)?),
                "reach" => overrides.reach = Some(json_f32(value, key)?),
                "radius" => overrides.radius = Some(json_f32(value, key)?),
                "separation" => overrides.separation = Some(json_f32(value, key)?),
                "sight" => overrides.sight = Some(json_f32(value, key)?),
                "splash" => overrides.splash = Some(json_f32(value, key)?),
                "leak_damage" => overrides.leak_damage = Some(json_f32(value, key)?),
                "leak_x" => overrides.leak_x = Some(json_f32(value, key)?),
                "damage_type" => overrides.damage_type = Some(json_code(value, key)?),
                "armor" => overrides.armor = Some(json_code(value, key)?),
                "attack_ticks" => {
                    let number = value
                        .as_number()
                        .ok_or_else(|| "override \"attack_ticks\" must be a number".to_owned())?;
                    overrides.attack_ticks = Some(parse_attack_ticks(number)?);
                }
                other => return Err(format!("unknown override field \"{other}\"")),
            }
        }
        Ok(overrides)
    }
}

/// One JSON override code as a `u8`; a non-number is refused as such and a
/// fractional or out-of-byte integer is refused as not an integer in range.
fn json_code(value: &serde_json::Value, key: &str) -> Result<u8, String> {
    let number = value
        .as_number()
        .ok_or_else(|| format!("override \"{key}\" must be a number"))?;
    if let Some(code) = number.as_i64() {
        return u8::try_from(code)
            .map_err(|_| format!("SwarmProfile.{key} must be an integer in [0, 3], got {code}"));
    }
    if let Some(code) = number.as_u64() {
        return u8::try_from(code)
            .map_err(|_| format!("SwarmProfile.{key} must be an integer in [0, 3], got {code}"));
    }
    Err(format!("SwarmProfile.{key} must be an integer"))
}

/// One JSON override field as an `f32`; a non-number is refused as such.
fn json_f32(value: &serde_json::Value, key: &str) -> Result<f32, String> {
    let number = value
        .as_number()
        .and_then(|number| number.as_f64())
        .ok_or_else(|| format!("override \"{key}\" must be a number"))?;
    Ok(number as f32)
}

/// One JSON number as a whole `i32` beat count: integers keep their exact
/// value, a float is accepted only when whole and inside `i32` range.
fn parse_attack_ticks(number: &serde_json::Number) -> Result<i32, String> {
    if let Some(ticks) = number.as_i64() {
        return i32::try_from(ticks)
            .map_err(|_| format!("SwarmProfile.attack_ticks must be in [1, 65535], got {ticks}"));
    }
    if let Some(ticks) = number.as_u64() {
        return i32::try_from(ticks)
            .map_err(|_| format!("SwarmProfile.attack_ticks must be in [1, 65535], got {ticks}"));
    }
    let float = number
        .as_f64()
        .ok_or_else(|| "SwarmProfile.attack_ticks must be an integer".to_owned())?;
    if !float.is_finite() || float.fract() != 0.0 {
        return Err("SwarmProfile.attack_ticks must be an integer".to_owned());
    }
    if float < f64::from(i32::MIN) || float > f64::from(i32::MAX) {
        return Err(format!(
            "SwarmProfile.attack_ticks must be in [1, 65535], got {float}"
        ));
    }
    Ok(float as i32)
}

/// The presentation components one variant copies from its base profile node.
#[derive(Clone, Copy, Debug)]
struct VariantPresentation {
    sprite_texture: Option<SpriteTexture>,
    sprite_rect: Option<SpriteRect>,
    sprite_anchor: Option<SpriteAnchor>,
    sprite_color: Option<SpriteColor>,
    animator: Option<Animator>,
}

impl VariantPresentation {
    fn matches(
        &self,
        sprite_texture: Option<SpriteTexture>,
        sprite_rect: Option<SpriteRect>,
        sprite_anchor: Option<SpriteAnchor>,
        sprite_color: Option<SpriteColor>,
        animator: Option<Animator>,
    ) -> bool {
        self.sprite_texture == sprite_texture
            && match (self.sprite_rect, sprite_rect) {
                (Some(a), Some(b)) => {
                    a.width.to_bits() == b.width.to_bits()
                        && a.height.to_bits() == b.height.to_bits()
                }
                (None, None) => true,
                _ => false,
            }
            && match (self.sprite_anchor, sprite_anchor) {
                (Some(a), Some(b)) => {
                    a.0.x.to_bits() == b.0.x.to_bits() && a.0.y.to_bits() == b.0.y.to_bits()
                }
                (None, None) => true,
                _ => false,
            }
            && self.sprite_color == sprite_color
            && self.animator == animator
    }
}

/// The variant's scale: the base's scale when both components are finite and
/// non-zero, otherwise `Vec2::ONE`.
fn variant_scale(local: Option<&LocalTransform>) -> Vec2 {
    match local {
        Some(local)
            if local.scale.x.is_finite()
                && local.scale.y.is_finite()
                && local.scale.x != 0.0
                && local.scale.y != 0.0 =>
        {
            local.scale
        }
        _ => Vec2::ONE,
    }
}

/// Whether two resolved profiles agree bit for bit on all thirteen fields.
fn profile_bits_eq(a: &SwarmProfile, b: &SwarmProfile) -> bool {
    a.speed.to_bits() == b.speed.to_bits()
        && a.health.to_bits() == b.health.to_bits()
        && a.damage.to_bits() == b.damage.to_bits()
        && a.reach.to_bits() == b.reach.to_bits()
        && a.attack_ticks == b.attack_ticks
        && a.radius.to_bits() == b.radius.to_bits()
        && a.separation.to_bits() == b.separation.to_bits()
        && a.sight.to_bits() == b.sight.to_bits()
        && a.splash.to_bits() == b.splash.to_bits()
        && a.damage_type == b.damage_type
        && a.armor == b.armor
        && a.leak_damage.to_bits() == b.leak_damage.to_bits()
        && a.leak_x.to_bits() == b.leak_x.to_bits()
}

/// One live usable member of the current tick, in canonical row order.
#[derive(Clone, Copy, Debug)]
struct SwarmRow {
    entity: Entity,
    serial: u64,
    profile_serial: u64,
    x: f32,
    y: f32,
    /// Resolved profile separation radius; `0.0` when unresolved.
    separation: f32,
    hp: f32,
    /// Index into the tick's sorted `profiles` table, or `UNRESOLVED_PROFILE`
    /// when the profile serial did not resolve.
    profile_slot: u32,
    cooldown: u16,
    team: u8,
    /// Non-empty status slots on the member when the row was rebuilt.
    statuses: u8,
}

/// Position sum of one team, accumulated in canonical row order.
#[derive(Clone, Copy, Debug, Default)]
struct TeamSum {
    sum_x: f32,
    sum_y: f32,
    count: u32,
}

/// Per-team cell bounds and row count collected during the grid discovery
/// pass, aligned with the sorted team table.
#[derive(Clone, Copy, Debug, Default)]
struct TeamBox {
    min_x: i64,
    max_x: i64,
    min_y: i64,
    max_y: i64,
    rows: u64,
}

/// Integer hash for cell-key lookups: FxHash-style word folding with a
/// splitmix64 finalizer.
#[derive(Clone, Copy, Debug, Default)]
struct CellHasher {
    hash: u64,
}

impl CellHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    fn fold(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        let mut z = self.hash.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.fold(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.fold(value);
    }

    fn write_i64(&mut self, value: i64) {
        self.fold(value as u64);
    }
}

/// Cell -> bucket entries for one spatial grid, keyed with [`CellHasher`].
type CellMap<T> = HashMap<(i64, i64), Vec<T>, BuildHasherDefault<CellHasher>>;

/// One row stored in a spatial bucket: its position and canonical row index.
#[derive(Clone, Copy, Debug)]
struct BucketEntry {
    x: f32,
    y: f32,
    row: u32,
}

/// Dense row-major spatial grid over one tick's bounding box.
///
/// Cell `(cx, cy)` lives at `(cy - y0) * w + (cx - x0)`; its entries are
/// `entries[starts[cell]..starts[cell + 1]]`. Entries are written in canonical
/// row order, so each cell lists its rows in ascending row-index order.
#[derive(Default)]
struct FlatGrid {
    x0: i64,
    y0: i64,
    w: usize,
    h: usize,
    starts: Vec<u32>,
    cursor: Vec<u32>,
    entries: Vec<BucketEntry>,
}

impl FlatGrid {
    /// Clear the grid's bounds and entries, keeping vector capacities.
    fn clear(&mut self) {
        self.x0 = 0;
        self.y0 = 0;
        self.w = 0;
        self.h = 0;
        self.starts.clear();
        self.cursor.clear();
        self.entries.clear();
    }

    /// Entries of one cell; empty when the cell lies outside the grid.
    #[inline(always)]
    fn cell_entries(&self, cx: i64, cy: i64) -> &[BucketEntry] {
        let dx = cx - self.x0;
        let dy = cy - self.y0;
        if dx < 0 || dy < 0 || dx >= self.w as i64 || dy >= self.h as i64 {
            return &[];
        }
        let cell = dy as usize * self.w + dx as usize;
        let start = self.starts[cell] as usize;
        let end = self.starts[cell + 1] as usize;
        &self.entries[start..end]
    }
}

/// One coarse separation cell: member count, position sum and largest
/// separation radius of the contributing rows accumulated in canonical row
/// order.
#[derive(Clone, Copy, Debug, Default)]
struct DensityCell {
    count: u32,
    sum_x: f32,
    sum_y: f32,
    max_sep: f32,
}

/// Dense coarse separation density grid over one tick's bounding box.
///
/// Cell `(cx, cy)` lives at `(cy - y0) * w + (cx - x0)`. Only rows with a
/// resolved profile and `separation > 0` are accumulated, in canonical row
/// order.
#[derive(Default)]
struct DensityGrid {
    x0: i64,
    y0: i64,
    w: usize,
    h: usize,
    cells: Vec<DensityCell>,
}

impl DensityGrid {
    /// Clear the grid's bounds and cells, keeping the cell capacity.
    fn clear(&mut self) {
        self.x0 = 0;
        self.y0 = 0;
        self.w = 0;
        self.h = 0;
        self.cells.clear();
    }

    /// Record one contributing row: saturating count, position sum and largest
    /// separation radius.
    #[inline(always)]
    fn accumulate(&mut self, cell: usize, x: f32, y: f32, separation: f32) {
        let cell = &mut self.cells[cell];
        cell.count = cell.count.saturating_add(1);
        cell.sum_x += x;
        cell.sum_y += y;
        if separation > cell.max_sep {
            cell.max_sep = separation;
        }
    }

    /// Cell contents; the empty cell when `(cx, cy)` lies outside the grid.
    #[inline(always)]
    fn cell(&self, cx: i64, cy: i64) -> DensityCell {
        let dx = cx - self.x0;
        let dy = cy - self.y0;
        if dx < 0 || dy < 0 || dx >= self.w as i64 || dy >= self.h as i64 {
            return DensityCell::default();
        }
        self.cells[dy as usize * self.w + dx as usize]
    }

    /// Whether the grid holds no cells.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// Chase result accumulated while scanning cells or rows.
struct ChaseState {
    target: Option<u32>,
    best_score: f32,
    tests: u64,
    heading: (f32, f32),
}

/// Score one target candidate at offset `(dx, dy)` with squared distance `d2`:
/// candidates behind the querying row's `heading` take the penalty multiplier.
fn target_score(dx: f32, dy: f32, d2: f32, heading: (f32, f32)) -> f32 {
    let forward = dx * heading.0 + dy * heading.1;
    let penalty = if forward < 0.0 {
        BEHIND_TARGET_PENALTY
    } else {
        1.0
    };
    d2 * penalty
}

impl ChaseState {
    /// Count and score one candidate entry; replace the current target when
    /// the score is lower, or equal with a smaller canonical row index.
    #[inline(always)]
    fn offer(&mut self, row: &SwarmRow, entry_row: u32, x: f32, y: f32, sight2: f32) {
        self.tests += 1;
        let dx = x - row.x;
        let dy = y - row.y;
        let d2 = dx * dx + dy * dy;
        if d2 <= sight2 {
            let score = target_score(dx, dy, d2, self.heading);
            let replace = match self.target {
                None => true,
                Some(current) => {
                    score < self.best_score || (score == self.best_score && entry_row < current)
                }
            };
            if replace {
                self.best_score = score;
                self.target = Some(entry_row);
            }
        }
    }
}

/// Persistent scratch for the swarm system: reusable buffers for the rows,
/// profiles, grids and team sums rebuilt at the start of every fixed tick.
///
/// Derived data only: default empty, never hashed, saved or copied into a play
/// snapshot. Every field is cleared and rebuilt from components on each tick;
/// no simulation state carries from one tick to the next. The grids keep their
/// bucket capacities across ticks and queries never walk `HashMap` key order.
#[derive(Resource, Default)]
pub struct SwarmScratch {
    /// Per-team chase grids, sorted by team value, for the flat path.
    chase: Vec<(u8, FlatGrid)>,
    /// Coarse separation density grid for the flat path.
    separation: DensityGrid,
    /// Per-team chase hash grids, sorted by team value, for the fallback path.
    chase_fallback: Vec<(u8, CellMap<BucketEntry>)>,
    /// Separation hash grid for the fallback path.
    separation_fallback: CellMap<BucketEntry>,
    /// Reusable contributing-neighbour buffer for one fallback separation
    /// query.
    separation_neighbors: Vec<(u32, f32, f32)>,
    /// Live usable members in canonical (`OrderSerial`) order for this tick.
    rows: Vec<SwarmRow>,
    /// `serial -> (SwarmProfile, profile node entity, tracked)` table, sorted
    /// by serial for binary search; `tracked` is whether the profile node
    /// carried a `SwarmTally` when the tick's table was collected.
    profiles: Vec<(u64, SwarmProfile, Entity, bool)>,
    /// Cached chase cell coordinates per canonical row.
    chase_coords: Vec<(i64, i64)>,
    /// Cached coarse separation cell coordinates per canonical row.
    separation_coords: Vec<(i64, i64)>,
    /// Reusable `(serial, index)` buffer for stable row-table ordering.
    order: Vec<(u64, u32)>,
    /// Reusable radix-sort scratch paired with `order` and `dead`.
    sort_buffer: Vec<(u64, u32)>,
    /// Reusable serial-count table for the counting-sort row ordering path.
    serial_counts: Vec<u32>,
    /// Reusable row scatter buffer swapped with `rows` on the counting-sort
    /// path; contents are overwritten before use and kept across ticks.
    row_buffer: Vec<SwarmRow>,
    /// Reusable target-position buffer for in-place row-table cycle swaps.
    row_positions: Vec<u32>,
    /// Reusable `(serial, entity index)` buffer for phase-five reaping.
    dead: Vec<(u64, u32)>,
    /// Entities paired with `dead` by their index.
    dead_entities: Vec<Entity>,
    /// Per-team position sums accumulated in canonical row order, kept sorted
    /// by ascending team value.
    teams: Vec<(u8, TeamSum)>,
    /// Per-team bounding boxes paired with `teams` during grid building.
    team_boxes: Vec<TeamBox>,
    /// `rebuild_tick` calls since the last work-meter take (display only).
    work_rebuilds: u64,
    /// Row count of the latest rebuild (display only; survives a take).
    work_rows: u32,
    /// Rows processed by `run_phase` since the last work-meter take (display only).
    work_phase_rows: u64,
}

impl SwarmScratch {
    /// Clear the per-tick state, keeping the grid buffers and capacities.
    fn begin_tick(&mut self) {
        for (_, grid) in self.chase.iter_mut() {
            grid.clear();
        }
        self.separation.clear();
        for (_, table) in self.chase_fallback.iter_mut() {
            for bucket in table.values_mut() {
                bucket.clear();
            }
        }
        for bucket in self.separation_fallback.values_mut() {
            bucket.clear();
        }
        self.separation_neighbors.clear();
        self.rows.clear();
        self.profiles.clear();
        self.chase_coords.clear();
        self.separation_coords.clear();
        self.order.clear();
        self.sort_buffer.clear();
        self.serial_counts.clear();
        self.row_positions.clear();
        self.dead.clear();
        self.dead_entities.clear();
        self.teams.clear();
        self.team_boxes.clear();
    }
}

/// The `OrderSerial`s of `root` and every live `SwarmVariant` whose base chain
/// reaches it. Cycles cannot loop because each serial enters the set once.
fn lineage_serials(world: &World, root: u64) -> BTreeSet<u64> {
    let mut allowed = BTreeSet::new();
    allowed.insert(root);
    let mut children: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    if let Some(query) = QueryState::<(Entity, &OrderSerial, &SwarmVariant)>::try_new(world) {
        for (_entity, serial, variant) in query.iter_manual(world) {
            children.entry(variant.base).or_default().push(serial.0);
        }
    }
    let mut pending = vec![root];
    while let Some(parent) = pending.pop() {
        if let Some(next) = children.get(&parent) {
            for &serial in next {
                if allowed.insert(serial) {
                    pending.push(serial);
                }
            }
        }
    }
    allowed
}

/// Members matching `filter` in ascending `OrderSerial` order, capped when
/// requested. Bad filters answer an English reason before touching anything.
pub(crate) fn select_swarm_members(
    world: &World,
    filter: &SwarmFilter,
) -> Result<Vec<SwarmCandidate>, String> {
    filter.validate()?;
    let allowed = match (filter.profile, filter.lineage) {
        (Some(root), true) => Some(lineage_serials(world, root)),
        (Some(root), false) => {
            let mut single = BTreeSet::new();
            single.insert(root);
            Some(single)
        }
        (None, _) => None,
    };
    let mut candidates = Vec::new();
    if let Some(query) = QueryState::<(
        Entity,
        &OrderSerial,
        &SwarmMember,
        Option<&Team>,
        Option<&GlobalTransform>,
    )>::try_new(world)
    {
        for (entity, serial, member, team, global) in query.iter_manual(world) {
            if member.hp.is_nan() || member.hp <= 0.0 {
                continue;
            }
            let Some(team) = team else {
                continue;
            };
            if team.0 != filter.team {
                continue;
            }
            if let Some(allowed) = &allowed {
                if !allowed.contains(&member.profile) {
                    continue;
                }
            }
            let Some(global) = global else {
                continue;
            };
            let center = global.translation();
            if !center.x.is_finite() || !center.y.is_finite() {
                continue;
            }
            if !filter.circles.is_empty()
                && !filter.circles.iter().any(|&(cx, cy, radius)| {
                    let dx = center.x - cx;
                    let dy = center.y - cy;
                    dx * dx + dy * dy <= radius * radius
                })
            {
                continue;
            }
            candidates.push(SwarmCandidate {
                entity,
                serial: serial.0,
                x: center.x,
                y: center.y,
                profile: member.profile,
                team: team.0,
                hp: member.hp,
            });
        }
    }
    candidates.sort_unstable_by_key(|candidate| (candidate.serial, candidate.entity.to_bits()));
    if let Some(cap) = filter.cap {
        candidates.truncate(cap as usize);
    }
    Ok(candidates)
}

/// Apply one status to `slots`: refresh an existing state to the newest slot,
/// append into a free slot or evict the smallest `expires` (ties to the
/// earliest slot) when all three are full. Empty slots stay behind.
fn apply_status_slot(
    slots: &mut [SwarmStatusSlot; SwarmStatus::MAX_SLOTS],
    state: u8,
    expires: u32,
) {
    let mut kept = [SwarmStatusSlot::EMPTY; SwarmStatus::MAX_SLOTS];
    let mut len = 0usize;
    for slot in slots.iter() {
        if slot.state != 0 && slot.state != state && len < SwarmStatus::MAX_SLOTS {
            kept[len] = *slot;
            len += 1;
        }
    }
    if len == SwarmStatus::MAX_SLOTS {
        let mut evict = 0;
        for index in 1..len {
            if kept[index].expires < kept[evict].expires {
                evict = index;
            }
        }
        for index in evict..len - 1 {
            kept[index] = kept[index + 1];
        }
        len -= 1;
    }
    kept[len] = SwarmStatusSlot { state, expires };
    len += 1;
    kept[len..].fill(SwarmStatusSlot::EMPTY);
    *slots = kept;
}

/// Remove every matching non-empty slot, compacting the rest; returns how
/// many slot entries were removed.
fn clear_status_slots(status: &mut SwarmStatus, state: Option<u8>) -> usize {
    let mut kept = [SwarmStatusSlot::EMPTY; SwarmStatus::MAX_SLOTS];
    let mut len = 0usize;
    let mut removed = 0usize;
    for slot in status.slots.iter() {
        if slot.state == 0 {
            continue;
        }
        let clear = match state {
            Some(state) => slot.state == state,
            None => true,
        };
        if clear {
            removed += 1;
            continue;
        }
        if len < SwarmStatus::MAX_SLOTS {
            kept[len] = *slot;
            len += 1;
        }
    }
    status.slots = kept;
    removed
}

/// Drop slots whose `expires <= tick` from one row in its own phase, compact
/// the survivors and remove the component when the last slot goes. Returns
/// the cleaned status carried by a surviving member so the phase does not
/// read the component a second time.
fn expire_status(world: &mut World, row: &mut SwarmRow, tick: u32) -> Option<SwarmStatus> {
    if row.statuses == 0 {
        return None;
    }
    let Some(status) = world.get::<SwarmStatus>(row.entity).copied() else {
        row.statuses = 0;
        return None;
    };
    let mut kept = SwarmStatus::EMPTY;
    let mut len = 0usize;
    for slot in status.slots.iter() {
        if slot.state == 0 || tick >= slot.expires {
            continue;
        }
        if len < SwarmStatus::MAX_SLOTS {
            kept.slots[len] = *slot;
            len += 1;
        }
    }
    row.statuses = len as u8;
    if kept == status {
        return if len == 0 { None } else { Some(kept) };
    }
    if len == 0 {
        if let Ok(mut entity) = world.get_entity_mut(row.entity) {
            entity.remove::<SwarmStatus>();
        }
        None
    } else if let Some(mut existing) = world.get_mut::<SwarmStatus>(row.entity) {
        *existing = kept;
        Some(kept)
    } else {
        None
    }
}

/// Definition of `slot`; a missing definition is recorded once per slot and
/// queues one log line for the world to forward. The phase's cloned table
/// answers declared slots without touching the world resource.
fn status_def(defs: &SwarmStatusDefs, world: &mut World, slot: u8) -> Option<SwarmStatusValues> {
    if let Some(values) = defs.get(slot) {
        return Some(values);
    }
    if let Some(mut defs) = world.get_resource_mut::<SwarmStatusDefs>() {
        if defs.report_missing(slot) {
            defs.pending.push(format!(
                "engine.swarm: member carries undeclared status slot {slot}"
            ));
        }
    }
    None
}

/// Effective attributes computed from a profile and a member's stored slots.
#[derive(Clone, Copy, Debug)]
struct EffectiveStats {
    speed: f32,
    damage: f32,
    attack_ticks: i32,
    reach: f32,
}

impl EffectiveStats {
    fn from_profile(profile: &SwarmProfile) -> Self {
        Self {
            speed: profile.speed,
            damage: profile.damage,
            attack_ticks: profile.attack_ticks,
            reach: profile.reach,
        }
    }
}

/// Fold the stored slots over `profile` in slot order (oldest first): the
/// four multipliers scale their attributes, each finite result clamps to the
/// profile range and a non-finite result falls back to the profile value.
/// Undeclared slots do not participate.
fn effective_stats(
    profile: &SwarmProfile,
    status: Option<&SwarmStatus>,
    defs: &SwarmStatusDefs,
    world: &mut World,
) -> EffectiveStats {
    let Some(status) = status else {
        return EffectiveStats::from_profile(profile);
    };
    let mut speed = profile.speed;
    let mut damage = profile.damage;
    let mut reach = profile.reach;
    let mut attack_ticks = profile.attack_ticks as f32;
    for slot in status.slots.iter() {
        if slot.state == 0 {
            continue;
        }
        let Some(values) = status_def(defs, world, slot.state) else {
            continue;
        };
        speed *= values.speed;
        damage *= values.damage;
        reach *= values.reach;
        attack_ticks /= values.attack_rate;
    }
    let speed = if speed.is_finite() {
        speed.clamp(0.0, MAX_STATUS_SPEED)
    } else {
        profile.speed
    };
    let damage = if damage.is_finite() {
        damage.clamp(0.0, MAX_STATUS_DAMAGE)
    } else {
        profile.damage
    };
    let reach = if reach.is_finite() {
        reach.clamp(0.0, MAX_STATUS_REACH)
    } else {
        profile.reach
    };
    let attack_ticks = if attack_ticks.is_finite() {
        libm::roundf(attack_ticks).clamp(1.0, MAX_STATUS_ATTACK_TICKS) as i32
    } else {
        profile.attack_ticks
    };
    EffectiveStats {
        speed,
        damage,
        attack_ticks,
        reach,
    }
}

/// Effective armor over the stored slots: the latest slot whose definition
/// carries an armor override wins; otherwise the base armor stays.
fn effective_armor(
    base_armor: u8,
    status: Option<&SwarmStatus>,
    defs: &SwarmStatusDefs,
    world: &mut World,
) -> u8 {
    let Some(status) = status else {
        return base_armor;
    };
    let mut armor = base_armor;
    for slot in status.slots.iter() {
        if slot.state == 0 {
            continue;
        }
        let Some(values) = status_def(defs, world, slot.state) else {
            continue;
        };
        if values.armor != -1 {
            armor = values.armor as u8;
        }
    }
    armor
}

/// Per-tick grid configuration derived while rebuilding the tick snapshot.
#[derive(Clone, Copy, Debug)]
struct TickSnapshot {
    /// Largest active separation radius of this tick.
    separation_edge: f32,
    /// Whether this tick uses the dense flat chase grid and the coarse
    /// separation grid.
    use_flat: bool,
    /// Whether this tick uses the direct pairwise query path instead of the
    /// spatial grids.
    direct: bool,
    /// Unresolved unusable members counted when this tick's rows were built.
    unusable_unresolved: u32,
    /// Whether any rebuilt row carries at least one non-empty status slot.
    any_status: bool,
}

/// Audited `Sim` system: the swarm behaviour phases.
///
/// Runs after `propagate_transforms` and before `despawn_dead` with no run
/// condition. Every fixed tick (`phase = SimTick.tick % 6`) rebuilds the
/// profile table, the canonical member rows and the team sums from the current
/// ECS state, plus either direct row scans or the per-team chase grids and the
/// separation grid, then processes the rows whose `OrderSerial % 6` matches the
/// phase in canonical row order: it picks a target scored against the row's
/// current velocity heading, computes separation, writes `Velocity` (holding
/// position inside reach and capping the steering push), settles cooldown and
/// attack damage into the member components and queues combat events. Phase 0
/// advances the beat counter and phase 5 reaps members with `hp <= 0` in
/// ascending `OrderSerial` order. No `HashMap` key order, wall clock or
/// stateful RNG is read.
pub fn swarm(world: &mut World) {
    let Some(tick) = world.get_resource::<SimTick>().copied() else {
        return;
    };
    let phase = tick.tick % BEAT_TICKS;
    if phase == 0 {
        if let Some(mut meters) = world.get_resource_mut::<SwarmMeters>() {
            meters.beats = meters.beats.saturating_add(1);
        }
    }
    let Some(mut scratch) = world.remove_resource::<SwarmScratch>() else {
        return;
    };
    let snapshot = rebuild_tick(world, &mut scratch);
    let candidate_tests = if scratch.rows.is_empty() {
        0
    } else {
        run_phase(world, &mut scratch, &snapshot, phase, tick.tick)
    };
    update_meters(world, &scratch, &snapshot, candidate_tests);
    if phase + 1 == BEAT_TICKS {
        reap_dead(world, &mut scratch);
    }
    world.insert_resource(scratch);
}

/// Rebuild the tick snapshot with the persistent scratch taken out of the
/// world: profiles, canonical rows in `OrderSerial` order, spatial grids and
/// team sums.
fn rebuild_tick(world: &mut World, scratch: &mut SwarmScratch) -> TickSnapshot {
    scratch.begin_tick();
    let SwarmScratch {
        chase,
        separation,
        chase_fallback,
        separation_fallback,
        rows,
        profiles,
        chase_coords,
        separation_coords,
        order,
        sort_buffer,
        serial_counts,
        row_buffer,
        row_positions,
        teams,
        team_boxes,
        work_rebuilds,
        work_rows,
        ..
    } = scratch;

    *work_rebuilds = (*work_rebuilds).saturating_add(1);
    collect_profiles(world, profiles);

    // Build this tick's live usable rows in canonical order. A member enters
    // the table only with positive hp, an `OrderSerial`, a `Team` and a finite
    // `GlobalTransform`; a failed profile resolution counts as unresolved even
    // when the member still takes part as a target.
    let mut unusable_unresolved = 0u32;
    let mut any_status = false;
    if let Some(query) = QueryState::<(
        Entity,
        &OrderSerial,
        &SwarmMember,
        Option<&Team>,
        Option<&GlobalTransform>,
        Option<&SwarmStatus>,
    )>::try_new(world)
    {
        for (entity, serial, member, team, global, status) in query.iter_manual(world) {
            if member.hp > 0.0 {
                let profile_slot = profile_of(profiles, member.profile);
                let separation = profile_slot
                    .map(|slot| profiles[slot as usize].1.separation)
                    .unwrap_or(0.0);
                let mut usable = false;
                if let (Some(team), Some(global)) = (team, global) {
                    let center = global.translation();
                    if center.x.is_finite() && center.y.is_finite() {
                        let statuses = status.map_or(0, |status| status.non_empty_count());
                        if statuses > 0 {
                            any_status = true;
                        }
                        rows.push(SwarmRow {
                            entity,
                            serial: serial.0,
                            profile_serial: member.profile,
                            x: center.x,
                            y: center.y,
                            separation,
                            hp: member.hp,
                            profile_slot: profile_slot.unwrap_or(UNRESOLVED_PROFILE),
                            cooldown: member.cooldown,
                            team: team.0,
                            statuses,
                        });
                        usable = true;
                    }
                }
                if !usable && profile_slot.is_none() {
                    unusable_unresolved = unusable_unresolved.saturating_add(1);
                }
            }
        }
    }
    order_rows_by_serial(
        rows,
        order,
        row_positions,
        sort_buffer,
        serial_counts,
        row_buffer,
    );
    *work_rows = u32::try_from(rows.len()).unwrap_or(u32::MAX);

    // Grids: small ticks skip the spatial grids and only accumulate the team
    // sums; larger ticks build flat chase grids plus the coarse separation
    // density grid when every bounding box fits its cell budget, otherwise
    // the hash grids with exact separation. All keep their buffers across
    // ticks.
    let direct = rows.len() <= SWARM_DIRECT_LIMIT;
    let (separation_edge, use_flat) = if direct {
        accumulate_teams(rows, teams);
        (0.0, false)
    } else {
        build_grids(
            rows,
            chase,
            separation,
            chase_coords,
            separation_coords,
            chase_fallback,
            separation_fallback,
            teams,
            team_boxes,
        )
    };

    TickSnapshot {
        separation_edge,
        use_flat,
        direct,
        unusable_unresolved,
        any_status,
    }
}

/// Accumulate per-team position sums and counts in canonical row order,
/// keeping the table sorted by ascending team value.
fn accumulate_teams(rows: &[SwarmRow], teams: &mut Vec<(u8, TeamSum)>) {
    teams.clear();
    for row in rows.iter() {
        let slot = match teams.binary_search_by_key(&row.team, |(team, _)| *team) {
            Ok(slot) => slot,
            Err(slot) => {
                teams.insert(slot, (row.team, TeamSum::default()));
                slot
            }
        };
        let sum = &mut teams[slot].1;
        sum.sum_x += row.x;
        sum.sum_y += row.y;
        sum.count = sum.count.saturating_add(1);
    }
}

/// Run one phase against the rebuilt tick snapshot: process the rows whose
/// `OrderSerial % 6` equals `phase`, in canonical row order, writing every
/// result back immediately. Returns the query tests accumulated by this phase.
fn run_phase(
    world: &mut World,
    scratch: &mut SwarmScratch,
    snapshot: &TickSnapshot,
    phase: u32,
    tick: u32,
) -> u64 {
    let SwarmScratch {
        chase,
        separation,
        chase_fallback,
        separation_fallback,
        separation_neighbors,
        rows,
        profiles,
        chase_coords,
        separation_coords,
        teams,
        work_phase_rows,
        ..
    } = scratch;
    let use_flat = snapshot.use_flat;
    let separation_edge = snapshot.separation_edge;
    let direct = snapshot.direct;
    let status_defs = if snapshot.any_status {
        world
            .get_resource::<SwarmStatusDefs>()
            .cloned()
            .unwrap_or(SwarmStatusDefs::EMPTY)
    } else {
        SwarmStatusDefs::EMPTY
    };
    let mut candidate_tests = 0u64;
    for i in 0..rows.len() {
        if rows[i].serial % u64::from(BEAT_TICKS) != u64::from(phase) {
            continue;
        }
        *work_phase_rows = (*work_phase_rows).saturating_add(1);
        let status = if rows[i].statuses > 0 {
            expire_status(world, &mut rows[i], tick)
        } else {
            None
        };
        if rows[i].hp <= 0.0 {
            continue;
        }
        let row = rows[i];
        if row.profile_slot == UNRESOLVED_PROFILE {
            continue;
        }
        let profile = profiles[row.profile_slot as usize].1;
        let attacker_profile = profiles[row.profile_slot as usize].2;
        let effective = match status.as_ref() {
            Some(status) => effective_stats(&profile, Some(status), &status_defs, world),
            None => EffectiveStats::from_profile(&profile),
        };

        // A leaking row stops where it stands: no chase queries, no attack and
        // no death tally; the beat end reaps it like any other zero-hp member.
        if profile.leak_damage > 0.0 && row_leaks(&row, &profile) {
            if let Some(mut slot) = world.get_mut::<Velocity>(row.entity) {
                slot.0 = Vec2::ZERO;
            }
            rows[i].hp = 0.0;
            if let Some(mut member) = world.get_mut::<SwarmMember>(row.entity) {
                member.hp = 0.0;
            }
            if let Some(slot) = team_slot(row.team) {
                if let Some(mut tally) = world.get_mut::<SwarmTally>(attacker_profile) {
                    tally.leaks[slot] = tally.leaks[slot].saturating_add(1);
                }
            }
            queue_swarm_event(
                world,
                SwarmEvent {
                    kind: SwarmEventKind::Leak,
                    x: row.x,
                    y: row.y,
                    amount: profile.leak_damage,
                    team: row.team,
                    profile: row.profile_serial,
                },
            );
            continue;
        }

        let heading = world
            .get::<Velocity>(row.entity)
            .map_or((0.0, 0.0), |velocity| normalize(velocity.0.x, velocity.0.y));
        let (best_target, chase_tests) = if direct {
            direct_chase_target(rows, &row, profile.sight, heading)
        } else if use_flat {
            chase_target(
                ChaseGrids::Flat(chase),
                rows,
                &row,
                profile.sight,
                chase_coords[i],
                heading,
            )
        } else {
            chase_target(
                ChaseGrids::Hash(chase_fallback),
                rows,
                &row,
                profile.sight,
                chase_coords[i],
                heading,
            )
        };
        candidate_tests = candidate_tests.saturating_add(chase_tests);

        let ((push_x, push_y), separation_tests) = if direct {
            direct_separation_push(rows, i, &row, profile.separation)
        } else if separation_edge > 0.0 {
            if use_flat {
                separation_push_coarse(separation, &row, separation_coords[i])
            } else {
                separation_push_for_row(
                    rows,
                    separation_fallback,
                    separation_neighbors,
                    i,
                    &row,
                    profile.separation,
                    separation_edge,
                )
            }
        } else {
            ((0.0, 0.0), 0)
        };
        candidate_tests = candidate_tests.saturating_add(separation_tests);

        let (chase_x, chase_y, eff_reach) = match best_target {
            Some(index) => {
                let target = rows[index as usize];
                let dx = target.x - row.x;
                let dy = target.y - row.y;
                let d2 = dx * dx + dy * dy;
                let eff_reach = effective_reach(effective.reach, row.separation, target.separation);
                if d2 <= eff_reach * eff_reach {
                    (0.0, 0.0, eff_reach)
                } else {
                    let (ux, uy) = normalize(dx, dy);
                    (ux, uy, eff_reach)
                }
            }
            None => {
                let (sum_x, sum_y, count) = enemy_sums(teams, row.team);
                if count > 0 {
                    let (ux, uy) =
                        normalize(sum_x / count as f32 - row.x, sum_y / count as f32 - row.y);
                    (ux, uy, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                }
            }
        };
        let velocity = steer_velocity(chase_x, chase_y, push_x, push_y, effective.speed);
        if let Some(mut slot) = world.get_mut::<Velocity>(row.entity) {
            slot.0 = velocity;
        }

        // Attacks read the target's current hp, which includes hits landed by
        // earlier rows of this phase and by earlier phases of this beat.
        if rows[i].cooldown > 0 {
            let cooldown = rows[i].cooldown - 1;
            rows[i].cooldown = cooldown;
            if let Some(mut member) = world.get_mut::<SwarmMember>(row.entity) {
                member.cooldown = cooldown;
            }
            continue;
        }
        let Some(target) = best_target else {
            continue;
        };
        let target_index = target as usize;
        if target_index >= rows.len() || rows[target_index].hp <= 0.0 {
            continue;
        }
        let dx = rows[target_index].x - rows[i].x;
        let dy = rows[target_index].y - rows[i].y;
        let d2 = dx * dx + dy * dy;
        if d2 <= eff_reach * eff_reach {
            let modifier = damage_modifier(
                profile.damage_type,
                row_armor(world, rows, profiles, &status_defs, target_index),
            );
            settle_row_hit(
                world,
                rows,
                profiles,
                attacker_profile,
                row.team,
                target_index,
                effective.damage * modifier,
            );
            if profile.splash > 0.0 {
                let splash = profile.splash;
                let query = if direct {
                    SplashQuery::Direct
                } else if use_flat {
                    SplashQuery::Flat(chase.as_slice())
                } else {
                    SplashQuery::Hash(chase_fallback.as_slice())
                };
                let center = if direct {
                    (0, 0)
                } else {
                    chase_coords[target_index]
                };
                let candidates = collect_splash_targets(
                    query,
                    rows.as_slice(),
                    row.team,
                    rows[target_index].team,
                    target_index,
                    center,
                    splash,
                );
                for j in 0..candidates.len {
                    let (index, distance2) = candidates.entries[j];
                    let index = index as usize;
                    let distance = libm::sqrtf(distance2);
                    let modifier = damage_modifier(
                        profile.damage_type,
                        row_armor(world, rows, profiles, &status_defs, index),
                    );
                    let damage = splash_damage(effective.damage, distance, splash, modifier);
                    if damage <= 0.0 {
                        continue;
                    }
                    settle_row_hit(
                        world,
                        rows,
                        profiles,
                        attacker_profile,
                        row.team,
                        index,
                        damage,
                    );
                }
            }
            // Effective attack ticks clamp to `1..=65535`, so the reload fits u16.
            let cooldown = u16::try_from(effective.attack_ticks - 1).unwrap_or(0);
            rows[i].cooldown = cooldown;
            if let Some(mut member) = world.get_mut::<SwarmMember>(row.entity) {
                member.cooldown = cooldown;
            }
        }
    }
    candidate_tests
}

/// Whether `row` has crossed `profile`'s leak line in its team's attack
/// direction: team 1 moves toward negative x and team 0 toward positive x.
fn row_leaks(row: &SwarmRow, profile: &SwarmProfile) -> bool {
    match row.team {
        0 => row.x >= profile.leak_x,
        1 => row.x <= profile.leak_x,
        _ => false,
    }
}

/// Pair distance from two separation radii: the larger radius applies to both
/// members of the pair.
fn pair_separation(self_separation: f32, neighbor_separation: f32) -> f32 {
    self_separation.max(neighbor_separation)
}

/// Effective reach of an attack: the larger of the profile reach and the pair
/// separation distance, shared by the stop-chase and attack checks.
fn effective_reach(reach: f32, self_separation: f32, target_separation: f32) -> f32 {
    reach.max(pair_separation(self_separation, target_separation))
}

/// One damage-type row against one armor column; the validated tables make
/// every index exist, and an out-of-range code falls back to the neutral
/// modifier.
fn damage_modifier(damage_type: u8, armor: u8) -> f32 {
    DAMAGE_MODIFIER
        .get(usize::from(damage_type))
        .and_then(|row| row.get(usize::from(armor)))
        .copied()
        .unwrap_or(1.0)
}

/// Armor code of the row at `index`: an unresolved profile counts as
/// unarmored.
fn row_armor(
    world: &mut World,
    rows: &[SwarmRow],
    profiles: &[(u64, SwarmProfile, Entity, bool)],
    defs: &SwarmStatusDefs,
    index: usize,
) -> u8 {
    let slot = rows[index].profile_slot;
    let base_armor = if slot == UNRESOLVED_PROFILE {
        0
    } else {
        profiles.get(slot as usize).map_or(0, |entry| entry.1.armor)
    };
    if rows[index].statuses == 0 {
        return base_armor;
    }
    let status = world.get::<SwarmStatus>(rows[index].entity).copied();
    effective_armor(base_armor, status.as_ref(), defs, world)
}

/// Splash damage at `distance` from the main target: linear falloff to half
/// the main-target damage at the splash edge, scaled by the armor modifier.
fn splash_damage(damage: f32, distance: f32, splash: f32, modifier: f32) -> f32 {
    damage * (1.0 - 0.5 * distance / splash) * modifier
}

/// Candidate query path for one splash hit.
enum SplashQuery<'a> {
    Direct,
    Flat(&'a [(u8, FlatGrid)]),
    Hash(&'a [(u8, CellMap<BucketEntry>)]),
}

/// Bounded buffer of the nearest splash candidates: at most
/// `MAX_SPLASH_TARGETS` `(row index, squared distance)` pairs kept in
/// ascending `(d2, row index)` order without sorting every candidate.
struct SplashBuffer {
    entries: [(u32, f32); MAX_SPLASH_TARGETS],
    len: usize,
}

impl SplashBuffer {
    fn new() -> Self {
        Self {
            entries: [(0, 0.0); MAX_SPLASH_TARGETS],
            len: 0,
        }
    }

    /// Keep the offered candidate when it ranks among the nearest
    /// `MAX_SPLASH_TARGETS` by `(d2, row index)`.
    fn offer(&mut self, row: u32, d2: f32) {
        if self.len == MAX_SPLASH_TARGETS {
            let (worst_row, worst_d2) = self.entries[MAX_SPLASH_TARGETS - 1];
            if d2 > worst_d2 || (d2 == worst_d2 && row >= worst_row) {
                return;
            }
        }
        let mut insert = self.len;
        for (index, &(kept_row, kept_d2)) in self.entries[..self.len].iter().enumerate() {
            if d2 < kept_d2 || (d2 == kept_d2 && row < kept_row) {
                insert = index;
                break;
            }
        }
        let end = if self.len == MAX_SPLASH_TARGETS {
            MAX_SPLASH_TARGETS
        } else {
            self.len + 1
        };
        if insert >= end {
            return;
        }
        let mut slot = end - 1;
        while slot > insert {
            self.entries[slot] = self.entries[slot - 1];
            slot -= 1;
        }
        self.entries[insert] = (row, d2);
        self.len = end;
    }
}

/// Offer one row index to the splash buffer when it is a live enemy other than
/// the main target and lies strictly inside the splash radius.
fn consider_splash_candidate(
    buffer: &mut SplashBuffer,
    rows: &[SwarmRow],
    attacker_team: u8,
    main_target: usize,
    center: (f32, f32),
    splash2: f32,
    index: u32,
) {
    let candidate_index = index as usize;
    if candidate_index == main_target || candidate_index >= rows.len() {
        return;
    }
    let candidate = &rows[candidate_index];
    if candidate.team == attacker_team || candidate.hp <= 0.0 {
        return;
    }
    let dx = candidate.x - center.0;
    let dy = candidate.y - center.1;
    let d2 = dx * dx + dy * dy;
    if d2 < splash2 {
        buffer.offer(index, d2);
    }
}

/// Collect the nearest splash candidates around `main_target`: the direct
/// path scans every row, while the flat and hash fallback paths scan the
/// `(2n + 1)^2` cells of the victim team's chase grid around the main target's
/// cell, `n = ceil(splash / SWARM_CELL)`.
fn collect_splash_targets(
    query: SplashQuery<'_>,
    rows: &[SwarmRow],
    attacker_team: u8,
    victim_team: u8,
    main_target: usize,
    center: (i64, i64),
    splash: f32,
) -> SplashBuffer {
    let splash2 = splash * splash;
    let center_position = (rows[main_target].x, rows[main_target].y);
    let mut buffer = SplashBuffer::new();
    match query {
        SplashQuery::Direct => {
            for index in 0..rows.len() {
                consider_splash_candidate(
                    &mut buffer,
                    rows,
                    attacker_team,
                    main_target,
                    center_position,
                    splash2,
                    index as u32,
                );
            }
        }
        SplashQuery::Flat(chase) => {
            let Some((_, grid)) = chase.iter().find(|(team, _)| *team == victim_team) else {
                return buffer;
            };
            let n = cell_radius(splash);
            for dy in -n..=n {
                for dx in -n..=n {
                    let cx = center.0 + dx;
                    let cy = center.1 + dy;
                    for entry in grid.cell_entries(cx, cy) {
                        consider_splash_candidate(
                            &mut buffer,
                            rows,
                            attacker_team,
                            main_target,
                            center_position,
                            splash2,
                            entry.row,
                        );
                    }
                }
            }
        }
        SplashQuery::Hash(chase) => {
            let Some((_, table)) = chase.iter().find(|(team, _)| *team == victim_team) else {
                return buffer;
            };
            let n = cell_radius(splash);
            for dy in -n..=n {
                for dx in -n..=n {
                    let cx = center.0 + dx;
                    let cy = center.1 + dy;
                    if let Some(bucket) = table.get(&(cx, cy)) {
                        for entry in bucket {
                            consider_splash_candidate(
                                &mut buffer,
                                rows,
                                attacker_team,
                                main_target,
                                center_position,
                                splash2,
                                entry.row,
                            );
                        }
                    }
                }
            }
        }
    }
    buffer
}

/// One victim snapshot shared by the row-table attack path and the batch
/// entry point: where it stands, how much health it had, and the resolved
/// profile node whose death tally records a lethal hit.
#[derive(Clone, Copy, Debug)]
struct HitVictim {
    entity: Entity,
    x: f32,
    y: f32,
    team: u8,
    profile_serial: u64,
    hp: f32,
    profile_entity: Option<Entity>,
}

/// Settle one hit on `victim`: subtract the damage from its `SwarmMember`,
/// fold the actual damage and any kill or death into the tallies, and queue
/// the `Damage` event plus a `Death` event on a lethal hit. Returns the new
/// hp so the row-table path can write it back to its row.
fn settle_hit(
    world: &mut World,
    victim: HitVictim,
    attacker_profile: Option<Entity>,
    attacker_team: Option<u8>,
    damage: f32,
) -> f32 {
    let hp = victim.hp - damage;
    if let Some(mut member) = world.get_mut::<SwarmMember>(victim.entity) {
        member.hp = hp;
    }
    record_hit_tally(
        world,
        attacker_profile,
        attacker_team,
        damage,
        hp,
        victim.team,
        victim.profile_entity,
    );
    queue_swarm_event(
        world,
        SwarmEvent {
            kind: SwarmEventKind::Damage,
            x: victim.x,
            y: victim.y,
            amount: damage,
            team: victim.team,
            profile: victim.profile_serial,
        },
    );
    if hp <= 0.0 {
        queue_swarm_event(
            world,
            SwarmEvent {
                kind: SwarmEventKind::Death,
                x: victim.x,
                y: victim.y,
                amount: 0.0,
                team: victim.team,
                profile: victim.profile_serial,
            },
        );
    }
    hp
}

/// Adapt one row-table victim to [`HitVictim`], settle the hit and write the
/// returned hp back into the row.
#[allow(clippy::too_many_arguments)]
fn settle_row_hit(
    world: &mut World,
    rows: &mut [SwarmRow],
    profiles: &[(u64, SwarmProfile, Entity, bool)],
    attacker_profile: Entity,
    attacker_team: u8,
    victim_index: usize,
    damage: f32,
) {
    let row = rows[victim_index];
    let profile_entity =
        (row.profile_slot != UNRESOLVED_PROFILE).then(|| profiles[row.profile_slot as usize].2);
    let victim = HitVictim {
        entity: row.entity,
        x: row.x,
        y: row.y,
        team: row.team,
        profile_serial: row.profile_serial,
        hp: row.hp,
        profile_entity,
    };
    let hp = settle_hit(
        world,
        victim,
        Some(attacker_profile),
        Some(attacker_team),
        damage,
    );
    rows[victim_index].hp = hp;
}

/// Team index into a [`SwarmTally`] array for the two game teams; other team
/// values have no slot and are ignored (the renderer and the spawn command
/// only accept `0` and `1`).
fn team_slot(team: u8) -> Option<usize> {
    (team < 2).then_some(team as usize)
}

/// Add one raw hit to a damage total, saturating any non-finite overflow at
/// `f64::MAX` so the tally stays finite.
fn add_damage(total: &mut f64, raw_damage: f32) {
    let next = *total + f64::from(raw_damage);
    *total = if next.is_finite() { next } else { f64::MAX };
}

/// Fold one landed hit into the tracked attacker and victim profile tallies in
/// the canonical hit order: raw damage first, then a killing blow credits the
/// attacker's kill and the victim's death. Untracked profiles carry no
/// [`SwarmTally`] and are skipped; a victim whose profile did not resolve
/// records no death. Both the row-table path and the batch entry point call
/// this same writeback.
#[allow(clippy::too_many_arguments)]
fn record_hit_tally(
    world: &mut World,
    attacker_profile: Option<Entity>,
    attacker_team: Option<u8>,
    raw_damage: f32,
    victim_hp: f32,
    victim_team: u8,
    victim_profile: Option<Entity>,
) {
    if let (Some(profile), Some(team)) = (attacker_profile, attacker_team) {
        if let Some(slot) = team_slot(team) {
            if let Some(mut tally) = world.get_mut::<SwarmTally>(profile) {
                add_damage(&mut tally.damage[slot], raw_damage);
            }
        }
        if victim_hp <= 0.0 {
            if let Some(slot) = team_slot(team) {
                if let Some(mut tally) = world.get_mut::<SwarmTally>(profile) {
                    tally.kills[slot] = tally.kills[slot].saturating_add(1);
                }
            }
        }
    }
    if victim_hp <= 0.0 {
        if let (Some(victim_entity), Some(slot)) = (victim_profile, team_slot(victim_team)) {
            if let Some(mut tally) = world.get_mut::<SwarmTally>(victim_entity) {
                tally.deaths[slot] = tally.deaths[slot].saturating_add(1);
            }
        }
    }
}

/// Queue one combat event: every event enters both the host queue and the
/// script event ring. A missing or full host queue counts the event as
/// dropped in the meters; the script ring overwrites its oldest entry instead.
fn queue_swarm_event(world: &mut World, event: SwarmEvent) {
    let queued = match world.get_resource_mut::<SwarmEvents>() {
        Some(mut events) => events.push(event),
        None => false,
    };
    if !queued {
        if let Some(mut meters) = world.get_resource_mut::<SwarmMeters>() {
            meters.dropped = meters.dropped.saturating_add(1);
        }
    }
    if let Some(mut log) = world.get_resource_mut::<SwarmEventLog>() {
        log.push(event);
    }
}

/// Update the meter readings from the rows after this tick's phase.
fn update_meters(
    world: &mut World,
    scratch: &SwarmScratch,
    snapshot: &TickSnapshot,
    candidate_tests: u64,
) {
    let mut live = 0u32;
    let mut team0 = 0u32;
    let mut team1 = 0u32;
    let mut unresolved = snapshot.unusable_unresolved;
    {
        let mut profile_lives = world.get_resource_mut::<SwarmProfileLives>();
        if let Some(lives) = profile_lives.as_mut() {
            lives.entries.clear();
            lives.entries.extend(
                scratch
                    .profiles
                    .iter()
                    .map(|(serial, _, _, _)| (*serial, SwarmProfileLive::default())),
            );
        }
        for row in scratch.rows.iter() {
            if row.hp > 0.0 {
                live = live.saturating_add(1);
                match row.team {
                    0 => team0 = team0.saturating_add(1),
                    1 => team1 = team1.saturating_add(1),
                    _ => {}
                }
                if row.profile_slot == UNRESOLVED_PROFILE {
                    unresolved = unresolved.saturating_add(1);
                } else if let Some(lives) = profile_lives.as_mut() {
                    let slot = row.profile_slot as usize;
                    let tracked = scratch
                        .profiles
                        .get(slot)
                        .is_some_and(|(_, _, _, tracked)| *tracked);
                    if tracked {
                        if let Some((_, reading)) = lives.entries.get_mut(slot) {
                            match row.team {
                                0 => {
                                    reading.live_team0 = reading.live_team0.saturating_add(1);
                                    reading.hp_team0 += f64::from(row.hp);
                                }
                                1 => {
                                    reading.live_team1 = reading.live_team1.saturating_add(1);
                                    reading.hp_team1 += f64::from(row.hp);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(mut meters) = world.get_resource_mut::<SwarmMeters>() {
        meters.live = live;
        meters.unresolved = unresolved;
        meters.candidate_tests = meters.candidate_tests.saturating_add(candidate_tests);
    }
    if let Some(mut team_live) = world.get_resource_mut::<SwarmTeamLive>() {
        team_live.team0 = team0;
        team_live.team1 = team1;
    }
}

/// Phase-five reap: collect keyed members with `hp <= 0`, order the dead by
/// ascending `OrderSerial` and despawn them once. Profile nodes carry no
/// `SwarmMember` and stay.
fn reap_dead(world: &mut World, scratch: &mut SwarmScratch) {
    let SwarmScratch {
        dead,
        dead_entities,
        sort_buffer,
        ..
    } = scratch;
    dead.clear();
    dead_entities.clear();
    if let Some(query) = QueryState::<(Entity, &OrderSerial, &SwarmMember)>::try_new(world) {
        for (entity, serial, member) in query.iter_manual(world) {
            if member.hp <= 0.0 {
                dead.push((serial.0, dead_entities.len() as u32));
                dead_entities.push(entity);
            }
        }
    }
    sort_pairs_by_serial(dead, sort_buffer);
    for &(_, index) in dead.iter() {
        let entity = dead_entities[index as usize];
        if let Ok(entity_mut) = world.get_entity_mut(entity) {
            entity_mut.despawn();
        }
    }
}

/// Validate one batch damage/heal pair: both values finite and non-negative,
/// at least one strictly positive.
fn validate_swarm_amount(kind: &str, damage: f32, pct: f32) -> Result<(), String> {
    if !damage.is_finite() || damage < 0.0 {
        return Err(format!(
            "swarm {kind} damage must be finite and non-negative, got {damage}"
        ));
    }
    if !pct.is_finite() || pct < 0.0 {
        return Err(format!(
            "swarm {kind} pct must be finite and non-negative, got {pct}"
        ));
    }
    if damage <= 0.0 && pct <= 0.0 {
        return Err(format!(
            "swarm {kind} requires damage or pct greater than zero"
        ));
    }
    Ok(())
}

/// Validate one batch hit and resolve its optional caster profile node.
fn validate_swarm_hit(world: &World, hit: &SwarmHit) -> Result<Option<Entity>, String> {
    validate_swarm_amount("hit", hit.damage, hit.pct)?;
    if hit.damage_type > 3 {
        return Err(format!(
            "swarm hit damage_type must be in 0..=3, got {}",
            hit.damage_type
        ));
    }
    match (hit.by, hit.by_team) {
        (None, None) => Ok(None),
        (None, Some(team)) => Err(format!(
            "swarm hit by_team requires a caster profile, got {team}"
        )),
        (Some(_), None) => Err("swarm hit by requires by_team 0 or 1".to_owned()),
        (Some(serial), Some(team)) => {
            if team > 1 {
                return Err(format!("swarm hit team must be 0 or 1, got {team}"));
            }
            let entity = profile_entity_by_serial(world, serial).ok_or_else(|| {
                format!("swarm hit caster profile serial {serial} is not a live profile node")
            })?;
            Ok(Some(entity))
        }
    }
}

impl EngineWorld {
    /// Spawn `count` swarm members of `profile`'s unit kind in one formation
    /// around `(x, y)` and return how many were created.
    ///
    /// `team` must be `0` or `1` (the renderer has no other team colour).
    /// `cols` defaults to the integer `ceil_sqrt(count)` and must stay in
    /// `1..=count` when given; `gap` defaults to `2 * profile.radius` and must
    /// be finite and non-negative when given. Member `i` sits at
    /// `(x + (col - (cols - 1) / 2) * gap, y + (row - (rows - 1) / 2) * gap)`
    /// with `col = i % cols`, `row = i / cols` and `rows = ceil(count / cols)`.
    ///
    /// Every member carries `LocalTransform`, `GlobalTransform`, `OrderSerial`
    /// (consecutive, in spawn order), `RenderOrder`, `VisibilityLayer`,
    /// `Team(team)`, `Velocity(0)` and `SwarmMember { profile, hp, cooldown }`
    /// with the profile node's serial, the profile's health and `0` cooldown.
    /// The member's `LocalTransform.scale` copies the profile node's scale
    /// (rotation stays `0`); a missing, non-finite or zero-component scale
    /// falls back to `Vec2::ONE`.
    /// Each presentation component the profile node carries (`SpriteTexture`,
    /// `SpriteRect`, `SpriteAnchor`, `SpriteColor`, `Animator`) is copied onto
    /// every member; member `i`'s copied `Animator` phase is the profile phase
    /// plus `(i % 24) * 100` (saturating), so members animate out of step. A
    /// profile without them produces members without them: they draw as the
    /// 16 x 16 untextured fallback square in the team colour. Members carry no
    /// `Health`: only the swarm reaps them.
    ///
    /// A bad argument (missing profile entity, an entity without `SwarmProfile`
    /// or `OrderSerial`, an out-of-range profile, `team > 1`, `count` outside
    /// `1..=MAX_SWARM_SPAWN`, `cols` outside `1..=count`, a negative or
    /// non-finite `gap`, a non-finite centre) answers an English reason and
    /// leaves the world untouched.
    // The argument list is the batch contract's spawn command (profile, team,
    // count, centre, cols, gap); a parameter struct would change that surface.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_swarm(
        &mut self,
        profile: Entity,
        team: u8,
        count: u32,
        x: f32,
        y: f32,
        cols: Option<u32>,
        gap: Option<f32>,
    ) -> Result<usize, String> {
        if team > 1 {
            return Err(format!("swarm team must be 0 or 1, got {team}"));
        }
        if count == 0 || count > MAX_SWARM_SPAWN {
            return Err(format!(
                "swarm count must be in 1..={MAX_SWARM_SPAWN}, got {count}"
            ));
        }
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("the swarm center ({x}, {y}) must be finite"));
        }
        let cols = match cols {
            Some(cols) if (1..=count).contains(&cols) => cols,
            Some(cols) => return Err(format!("swarm cols must be in 1..={count}, got {cols}")),
            None => ceil_sqrt(count),
        };
        let (
            profile_serial,
            member_hp,
            radius,
            member_scale,
            sprite_texture,
            sprite_rect,
            sprite_anchor,
            sprite_color,
            animator,
        ) = {
            let world = self.world();
            let entity = world.get_entity(profile).map_err(|_| {
                format!("the swarm profile entity {} is not live", profile.to_bits())
            })?;
            let Some(swarm_profile) = entity.get::<SwarmProfile>().copied() else {
                return Err("the profile entity has no SwarmProfile component".to_owned());
            };
            swarm_profile
                .validate()
                .map_err(|reason| format!("the swarm profile is invalid: {reason}"))?;
            let Some(serial) = entity.get::<OrderSerial>().copied() else {
                return Err("the profile entity has no OrderSerial".to_owned());
            };
            let scale = entity
                .get::<LocalTransform>()
                .map_or(Vec2::ONE, |local| local.scale);
            let scale =
                if scale.x.is_finite() && scale.y.is_finite() && scale.x != 0.0 && scale.y != 0.0 {
                    scale
                } else {
                    Vec2::ONE
                };
            (
                serial.0,
                swarm_profile.health,
                swarm_profile.radius,
                scale,
                entity.get::<SpriteTexture>().copied(),
                entity.get::<SpriteRect>().copied(),
                entity.get::<SpriteAnchor>().copied(),
                entity.get::<SpriteColor>().copied(),
                entity.get::<Animator>().copied(),
            )
        };
        let gap = match gap {
            Some(gap) if gap.is_finite() && gap >= 0.0 => gap,
            Some(gap) => {
                return Err(format!(
                    "swarm gap must be a non-negative finite number, got {gap}"
                ))
            }
            None => 2.0 * radius,
        };

        let rows = count.div_ceil(cols);
        let world = self.world_mut();
        for i in 0..count {
            let col = i % cols;
            let row = i / cols;
            let dx = (col as f32 - (cols as f32 - 1.0) / 2.0) * gap;
            let dy = (row as f32 - (rows as f32 - 1.0) / 2.0) * gap;
            let local = LocalTransform {
                scale: member_scale,
                ..LocalTransform::from_translation(Vec2::new(x + dx, y + dy))
            };
            let serial = world.resource_mut::<OrderSerialAllocator>().alloc();
            let mut spawned = world.spawn((
                local,
                GlobalTransform::from_local(local),
                serial,
                RenderOrder::default(),
                VisibilityLayer::default(),
                Team(team),
                Velocity(Vec2::ZERO),
                SwarmMember {
                    profile: profile_serial,
                    hp: member_hp,
                    cooldown: 0,
                },
            ));
            if let Some(texture) = sprite_texture {
                spawned.insert(texture);
            }
            if let Some(rect) = sprite_rect {
                spawned.insert(rect);
            }
            if let Some(anchor) = sprite_anchor {
                spawned.insert(anchor);
            }
            if let Some(color) = sprite_color {
                spawned.insert(color);
            }
            if let Some(template) = animator {
                spawned.insert(Animator {
                    phase: template.phase.saturating_add(u64::from(i % 24) * 100),
                    ..template
                });
            }
        }
        Ok(count as usize)
    }

    /// Create or reuse a hidden runtime profile variant derived from `base`.
    ///
    /// `base` must be a live entity carrying [`SwarmProfile`] and
    /// [`OrderSerial`]; applying `overrides` to its profile must pass
    /// [`SwarmProfile::validate`]. A previously created live variant carrying
    /// the same base serial, the same resolved profile bit for bit, the same
    /// copied presentation components and the same `LocalTransform.scale`
    /// answers its entity instead of spawning another. Matching variants are
    /// scanned in ascending `OrderSerial` order, so the pick is deterministic
    /// and a script can recover the variant id after a save load without
    /// growing the world.
    ///
    /// A new variant carries `LocalTransform { translation: 0, rotation: 0,
    /// scale }` (the base scale when both components are finite and non-zero,
    /// `ONE` otherwise), `GlobalTransform`, a fresh `OrderSerial`,
    /// `RenderOrder`, `VisibilityLayer`, a hidden locked `SceneNodeMeta` named
    /// `"SwarmVariant"`, the resolved `SwarmProfile`, `SwarmVariant { base }`
    /// and whichever presentation components the base carries
    /// (`SpriteTexture`, `SpriteRect`, `SpriteAnchor`, `SpriteColor`,
    /// `Animator`). No other component is copied: a variant has no `Team`, so
    /// it never reaches the sprite columns, and stays out of picking.
    ///
    /// A bad base, an out-of-range resolved profile or the
    /// [`MAX_SWARM_VARIANTS`] cap answers an English reason and leaves the
    /// world untouched.
    pub fn spawn_swarm_variant(
        &mut self,
        base: Entity,
        overrides: &SwarmProfileOverrides,
    ) -> Result<Entity, String> {
        let (base_serial, resolved, scale, presentation) = {
            let world = self.world();
            let entity = world
                .get_entity(base)
                .map_err(|_| format!("the swarm profile entity {} is not live", base.to_bits()))?;
            let Some(profile) = entity.get::<SwarmProfile>().copied() else {
                return Err("the profile entity has no SwarmProfile component".to_owned());
            };
            let Some(serial) = entity.get::<OrderSerial>().copied() else {
                return Err("the profile entity has no OrderSerial".to_owned());
            };
            let resolved = overrides.apply(profile);
            resolved
                .validate()
                .map_err(|reason| format!("the swarm profile is invalid: {reason}"))?;
            let scale = variant_scale(entity.get::<LocalTransform>());
            let presentation = VariantPresentation {
                sprite_texture: entity.get::<SpriteTexture>().copied(),
                sprite_rect: entity.get::<SpriteRect>().copied(),
                sprite_anchor: entity.get::<SpriteAnchor>().copied(),
                sprite_color: entity.get::<SpriteColor>().copied(),
                animator: entity.get::<Animator>().copied(),
            };
            (serial.0, resolved, scale, presentation)
        };

        let existing = {
            let world = self.world();
            let mut matches: Vec<(u64, Entity)> = Vec::new();
            if let Some(query) =
                QueryState::<(Entity, &OrderSerial, &SwarmVariant, &SwarmProfile)>::try_new(world)
            {
                for (candidate, serial, variant, profile) in query.iter_manual(world) {
                    if variant.base != base_serial || !profile_bits_eq(profile, &resolved) {
                        continue;
                    }
                    let Some(local) = world.get::<LocalTransform>(candidate) else {
                        continue;
                    };
                    if local.scale.x.to_bits() != scale.x.to_bits()
                        || local.scale.y.to_bits() != scale.y.to_bits()
                    {
                        continue;
                    }
                    if !presentation.matches(
                        world.get::<SpriteTexture>(candidate).copied(),
                        world.get::<SpriteRect>(candidate).copied(),
                        world.get::<SpriteAnchor>(candidate).copied(),
                        world.get::<SpriteColor>(candidate).copied(),
                        world.get::<Animator>(candidate).copied(),
                    ) {
                        continue;
                    }
                    matches.push((serial.0, candidate));
                }
            }
            matches.sort_unstable_by_key(|&(serial, candidate)| (serial, candidate.to_bits()));
            matches.first().map(|&(_, candidate)| candidate)
        };
        if let Some(existing) = existing {
            return Ok(existing);
        }

        let world = self.world();
        let variant_count = match QueryState::<&SwarmVariant>::try_new(world) {
            Some(query) => query.iter_manual(world).count(),
            None => 0,
        };
        if variant_count >= MAX_SWARM_VARIANTS {
            return Err(format!(
                "the swarm variant limit {MAX_SWARM_VARIANTS} is reached"
            ));
        }

        let world = self.world_mut();
        let serial = world.resource_mut::<OrderSerialAllocator>().alloc();
        let local = LocalTransform {
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale,
        };
        let mut spawned = world.spawn((
            local,
            GlobalTransform::from_local(local),
            serial,
            RenderOrder::default(),
            VisibilityLayer::default(),
            SceneNodeMeta {
                source_id: 0,
                source_asset: AssetGuid::nil(),
                local_id: 0,
                name: "SwarmVariant".to_owned(),
                order: 0,
                visible: false,
                locked: true,
                hidden: true,
                instance_of: None,
            },
            resolved,
            SwarmVariant { base: base_serial },
        ));
        let entity = spawned.id();
        if let Some(texture) = presentation.sprite_texture {
            spawned.insert(texture);
        }
        if let Some(rect) = presentation.sprite_rect {
            spawned.insert(rect);
        }
        if let Some(anchor) = presentation.sprite_anchor {
            spawned.insert(anchor);
        }
        if let Some(color) = presentation.sprite_color {
            spawned.insert(color);
        }
        if let Some(animator) = presentation.animator {
            spawned.insert(animator);
        }
        Ok(entity)
    }

    /// Despawn every matching swarm member in ascending `OrderSerial` order and
    /// return how many were removed.
    ///
    /// `None` reaps every keyed member; `Some(team)` reaps only members whose
    /// `Team` is `team` (a member without `Team` never matches a team filter).
    /// A member without an `OrderSerial` has no place in the order and stays;
    /// profile nodes and other entities are left alone.
    pub fn recycle_swarm(&mut self, team: Option<u8>) -> usize {
        let rows = swarm_members_in_recycle_order(self.world(), team);
        let count = rows.len();
        let world = self.world_mut();
        for entity in rows {
            if let Ok(entity_mut) = world.get_entity_mut(entity) {
                entity_mut.despawn();
            }
        }
        count
    }

    /// Start tallying one profile node's combat and leak counts by inserting a
    /// zeroed [`SwarmTally`] on it; an existing tally is kept as it is, so the
    /// call is idempotent.
    ///
    /// A dead entity or one without [`SwarmProfile`] answers an English reason
    /// and leaves the world untouched. Profiles that never call this keep no
    /// tally and record nothing, so worlds from older saves and scenes hash
    /// exactly as before.
    pub fn track_swarm_profile(&mut self, profile: Entity) -> Result<(), String> {
        let has_tally = {
            let world = self.world();
            let entity = world.get_entity(profile).map_err(|_| {
                format!("the swarm profile entity {} is not live", profile.to_bits())
            })?;
            if entity.get::<SwarmProfile>().is_none() {
                return Err("the profile entity has no SwarmProfile component".to_owned());
            }
            entity.get::<SwarmTally>().is_some()
        };
        if !has_tally {
            self.world_mut()
                .entity_mut(profile)
                .insert(SwarmTally::default());
        }
        Ok(())
    }

    /// Define or replace one status slot's values in the [`SwarmStatusDefs`]
    /// table. Slot `0`, a non-positive or non-finite multiplier or an armor
    /// code outside `-1` and `0..=3` answers an English reason and leaves the
    /// table untouched. Redefinition replaces the whole entry at once.
    pub fn define_swarm_status(
        &mut self,
        slot: u8,
        values: SwarmStatusValues,
    ) -> Result<(), String> {
        let world = self.world_mut();
        match world.get_resource_mut::<SwarmStatusDefs>() {
            Some(mut defs) => defs.define(slot, values),
            None => {
                let mut defs = SwarmStatusDefs::default();
                defs.define(slot, values)?;
                world.insert_resource(defs);
                Ok(())
            }
        }
    }

    /// Apply the declared status `slot` for `ticks` ticks to every member
    /// matching `filter`, returning how many members it reached.
    ///
    /// Members are processed in ascending `OrderSerial` order. A member that
    /// already carries the slot refreshes its `expires` and moves it to the
    /// newest slot; otherwise a free slot takes it, or the full array evicts
    /// the slot with the smallest `expires` (ties keep the earliest slot
    /// position). `expires` is the current tick plus `ticks` (saturating).
    /// A bad filter, zero ticks or an undeclared slot answers an English
    /// reason and leaves the world untouched.
    pub fn apply_swarm_status(
        &mut self,
        filter: &SwarmFilter,
        slot: u8,
        ticks: u32,
    ) -> Result<usize, String> {
        filter.validate()?;
        if ticks == 0 {
            return Err("swarm status ticks must be a positive integer, got 0".to_owned());
        }
        let declared = self
            .world()
            .get_resource::<SwarmStatusDefs>()
            .and_then(|defs| defs.get(slot))
            .is_some();
        if slot == 0 || !declared {
            return Err(format!("swarm status slot {slot} is not declared"));
        }
        let tick = self
            .world()
            .get_resource::<SimTick>()
            .map_or(0, |tick| tick.tick);
        let expires = tick.saturating_add(ticks);
        let candidates = select_swarm_members(self.world(), filter)?;
        let count = candidates.len();
        let world = self.world_mut();
        for candidate in &candidates {
            if world.get::<SwarmStatus>(candidate.entity).is_some() {
                if let Some(mut current) = world.get_mut::<SwarmStatus>(candidate.entity) {
                    apply_status_slot(&mut current.slots, slot, expires);
                }
            } else if let Ok(mut entity) = world.get_entity_mut(candidate.entity) {
                let mut status = SwarmStatus::EMPTY;
                apply_status_slot(&mut status.slots, slot, expires);
                entity.insert(status);
            }
        }
        Ok(count)
    }

    /// Clear the status `slot` (or every status when `slot` is `None`) from
    /// every member matching `filter`, returning how many members lost at
    /// least one slot. Clearing the last slot removes the component; later
    /// slots compact forward. A bad filter or slot `0` answers an English
    /// reason and leaves the world untouched.
    pub fn clear_swarm_status(
        &mut self,
        filter: &SwarmFilter,
        slot: Option<u8>,
    ) -> Result<usize, String> {
        filter.validate()?;
        if slot == Some(0) {
            return Err("swarm status slot must be in 1..=255, got 0".to_owned());
        }
        let candidates = select_swarm_members(self.world(), filter)?;
        let mut affected = 0usize;
        let world = self.world_mut();
        for candidate in &candidates {
            let Some(mut status) = world.get::<SwarmStatus>(candidate.entity).copied() else {
                continue;
            };
            if clear_status_slots(&mut status, slot) == 0 {
                continue;
            }
            affected += 1;
            if status.has_any() {
                if let Some(mut current) = world.get_mut::<SwarmStatus>(candidate.entity) {
                    *current = status;
                }
            } else if let Ok(mut entity) = world.get_entity_mut(candidate.entity) {
                entity.remove::<SwarmStatus>();
            }
        }
        Ok(affected)
    }

    /// Apply one batch hit to every member matching `filter` in ascending
    /// `OrderSerial` order and return how many members were hit.
    ///
    /// Single-member damage is `(damage + pct * profile.health)` scaled by the
    /// damage-type modifier against the victim's effective armor (read from
    /// its stored status slots). The settlement shares the row attack path's
    /// writeback: health is subtracted, a `Damage` event is queued, a lethal
    /// hit records the victim's death tally and queues a `Death` event, and a
    /// given `by` profile records the damage and kill under `by_team`. Lethal
    /// members are reaped at the beat end, never here. A bad filter or hit
    /// answers an English reason and leaves the world untouched.
    pub fn swarm_hit(&mut self, filter: &SwarmFilter, hit: &SwarmHit) -> Result<usize, String> {
        filter.validate()?;
        let by_entity = validate_swarm_hit(self.world(), hit)?;
        let candidates = select_swarm_members(self.world(), filter)?;
        let mut profiles = Vec::new();
        collect_profiles(self.world(), &mut profiles);
        let count = candidates.len();
        let status_defs = self
            .world()
            .get_resource::<SwarmStatusDefs>()
            .cloned()
            .unwrap_or_default();
        let world = self.world_mut();
        for candidate in &candidates {
            let slot = profile_of(&profiles, candidate.profile);
            let base_health = slot.map_or(0.0, |slot| profiles[slot as usize].1.health);
            let base_armor = slot.map_or(0, |slot| profiles[slot as usize].1.armor);
            let victim_profile = slot.map(|slot| profiles[slot as usize].2);
            let status = world.get::<SwarmStatus>(candidate.entity).copied();
            let armor = effective_armor(base_armor, status.as_ref(), &status_defs, world);
            let modifier = damage_modifier(hit.damage_type, armor);
            let damage = (hit.damage + hit.pct * base_health) * modifier;
            let victim = HitVictim {
                entity: candidate.entity,
                x: candidate.x,
                y: candidate.y,
                team: candidate.team,
                profile_serial: candidate.profile,
                hp: candidate.hp,
                profile_entity: victim_profile,
            };
            settle_hit(world, victim, by_entity, hit.by_team, damage);
        }
        Ok(count)
    }

    /// Heal every member matching `filter` in ascending `OrderSerial` order and
    /// return how many live members were treated.
    ///
    /// A member with a resolved profile regains `damage + pct * profile.health`
    /// capped at `profile.health`, and its health never exceeds that cap.
    /// Members with `hp <= 0` are untouched; healing queues no event and
    /// records no tally. A bad filter or heal answers an English reason and
    /// leaves the world untouched.
    pub fn swarm_heal(&mut self, filter: &SwarmFilter, heal: &SwarmHeal) -> Result<usize, String> {
        filter.validate()?;
        validate_swarm_amount("heal", heal.damage, heal.pct)?;
        let candidates = select_swarm_members(self.world(), filter)?;
        let mut profiles = Vec::new();
        collect_profiles(self.world(), &mut profiles);
        let world = self.world_mut();
        let mut treated = 0usize;
        for candidate in &candidates {
            let Some(slot) = profile_of(&profiles, candidate.profile) else {
                continue;
            };
            let health = profiles[slot as usize].1.health;
            let Some(mut member) = world.get_mut::<SwarmMember>(candidate.entity) else {
                continue;
            };
            if !member.hp.is_finite() || member.hp <= 0.0 {
                continue;
            }
            let amount = (heal.damage + heal.pct * health).min(health);
            if member.hp < health {
                member.hp = (member.hp + amount).min(health);
            }
            treated += 1;
        }
        Ok(treated)
    }

    /// Count, remaining-health sum and centroid of the members matching
    /// `filter`, accumulated in ascending `OrderSerial` order. No matches
    /// answer zeros; a bad filter answers an English reason.
    pub fn swarm_query(&self, filter: &SwarmFilter) -> Result<SwarmQuery, String> {
        let candidates = select_swarm_members(self.world(), filter)?;
        let mut hp = 0.0f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for candidate in &candidates {
            hp += f64::from(candidate.hp);
            sum_x += f64::from(candidate.x);
            sum_y += f64::from(candidate.y);
        }
        let count = u32::try_from(candidates.len()).unwrap_or(u32::MAX);
        let (x, y) = if count == 0 {
            (0.0, 0.0)
        } else {
            (sum_x / f64::from(count), sum_y / f64::from(count))
        };
        Ok(SwarmQuery { count, hp, x, y })
    }

    /// The densest 64-unit cell neighborhood for `team`: every live member
    /// with `hp > 0` is bucketed by the 64-unit grid, each non-empty cell
    /// counts the members in its 3 x 3 neighborhood, and the maximum wins
    /// with ties to the smaller cell x then smaller cell y. The answer is the
    /// chosen cell's center and that neighborhood's count; an empty team
    /// answers `{0, 0, 0}`. `radius` is validated only, and a bad team or
    /// radius answers an English reason.
    pub fn swarm_densest(&self, team: u8, radius: f32) -> Result<SwarmDensest, String> {
        if team > 1 {
            return Err(format!("swarm densest team must be 0 or 1, got {team}"));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(format!(
                "swarm densest radius must be finite and positive, got {radius}"
            ));
        }
        let world = self.world();
        let mut counts: BTreeMap<(i64, i64), u32> = BTreeMap::new();
        if let Some(query) = QueryState::<(
            Entity,
            &SwarmMember,
            Option<&Team>,
            Option<&GlobalTransform>,
        )>::try_new(world)
        {
            for (_entity, member, member_team, global) in query.iter_manual(world) {
                if member.hp.is_nan() || member.hp <= 0.0 {
                    continue;
                }
                if member_team.map(|member_team| member_team.0) != Some(team) {
                    continue;
                }
                let Some(global) = global else {
                    continue;
                };
                let center = global.translation();
                if !center.x.is_finite() || !center.y.is_finite() {
                    continue;
                }
                let key = (cell_coord(center.x), cell_coord(center.y));
                let cell = counts.entry(key).or_insert(0);
                *cell = cell.saturating_add(1);
            }
        }
        let mut best: Option<((i64, i64), u32)> = None;
        for &(cx, cy) in counts.keys() {
            let mut total = 0u32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(&count) = counts.get(&(cx + dx, cy + dy)) {
                        total = total.saturating_add(count);
                    }
                }
            }
            let replace = match best {
                None => true,
                Some((best_key, best_count)) => {
                    total > best_count || (total == best_count && (cx, cy) < best_key)
                }
            };
            if replace {
                best = Some(((cx, cy), total));
            }
        }
        match best {
            None => Ok(SwarmDensest {
                x: 0.0,
                y: 0.0,
                count: 0,
            }),
            Some(((cx, cy), count)) => Ok(SwarmDensest {
                x: ((cx as f64 + 0.5) * f64::from(SWARM_CELL)) as f32,
                y: ((cy as f64 + 0.5) * f64::from(SWARM_CELL)) as f32,
                count,
            }),
        }
    }

    /// One page of the script event ring from `cursor` (omitted = the oldest
    /// retained event) with at most 1,024 records. Reading never consumes and
    /// the page resolves every profile serial with one world traversal.
    pub fn swarm_event_page(&self, cursor: Option<u64>) -> SwarmEventPage {
        self.swarm_event_page_limited(cursor, None)
    }

    /// One page of the script event ring from `cursor` (omitted = the oldest
    /// retained event) with at most `limit` records; the limit clamps into
    /// `1..=1,024`, and `None` asks for the full 1,024-record page. Reading
    /// never consumes and the page resolves every profile serial with one
    /// world traversal.
    pub fn swarm_event_page_limited(
        &self,
        cursor: Option<u64>,
        limit: Option<i64>,
    ) -> SwarmEventPage {
        let limit = clamp_event_limit(limit);
        let world = self.world();
        match world.get_resource::<SwarmEventLog>() {
            Some(log) => log.page(world, cursor, limit),
            None => SwarmEventPage {
                events: Vec::new(),
                next: cursor.unwrap_or(1),
                dropped: 0,
            },
        }
    }

    /// The thirteen fields of a live entity carrying [`SwarmProfile`], or
    /// `None` when the script id names no live profiled entity.
    pub fn swarm_profile_values(&self, id: i64) -> Option<SwarmProfileValues> {
        let entity = crate::script::script_entity(id)?;
        let entity_ref = self.world().get_entity(entity).ok()?;
        let profile = entity_ref.get::<SwarmProfile>().copied()?;
        Some(SwarmProfileValues::from(profile))
    }

    /// Entity ids of the live `SwarmVariant` nodes whose base chain reaches
    /// `id`'s `OrderSerial` (the root itself excluded), sorted by `OrderSerial`
    /// ascending. A missing or unkeyed root answers an empty list.
    pub fn swarm_lineage(&self, id: i64) -> Vec<i64> {
        let Some(entity) = crate::script::script_entity(id) else {
            return Vec::new();
        };
        let world = self.world();
        let Ok(entity_ref) = world.get_entity(entity) else {
            return Vec::new();
        };
        let Some(root) = entity_ref.get::<OrderSerial>().copied() else {
            return Vec::new();
        };
        let mut children: BTreeMap<u64, Vec<(u64, Entity)>> = BTreeMap::new();
        if let Some(query) = QueryState::<(Entity, &OrderSerial, &SwarmVariant)>::try_new(world) {
            for (variant_entity, serial, variant) in query.iter_manual(world) {
                children
                    .entry(variant.base)
                    .or_default()
                    .push((serial.0, variant_entity));
            }
        }
        let mut visited = BTreeSet::new();
        visited.insert(root.0);
        let mut pending = vec![root.0];
        let mut found: Vec<(u64, Entity)> = Vec::new();
        while let Some(parent) = pending.pop() {
            if let Some(next) = children.get(&parent) {
                for &(serial, variant_entity) in next {
                    if visited.insert(serial) {
                        found.push((serial, variant_entity));
                        pending.push(serial);
                    }
                }
            }
        }
        found.sort_unstable_by_key(|&(serial, variant_entity)| (serial, variant_entity.to_bits()));
        found
            .into_iter()
            .map(|(_, variant_entity)| variant_entity.to_bits() as i64)
            .collect()
    }

    /// Record one leaked member against its profile's tally: reads the
    /// member's [`SwarmMember`] and `Team`, resolves the profile node by its
    /// `OrderSerial` and increments `leaks[team]`.
    ///
    /// Returns `Ok(false)` when the profile node cannot be resolved or is not
    /// tracked (no [`SwarmTally`]), `Ok(true)` when the count was updated, and
    /// an English reason when `member` is not a usable member (dead entity, no
    /// `SwarmMember`, no `Team` or a team outside `0` / `1`). The member entity
    /// itself is never despawned or changed.
    pub fn record_swarm_leak(&mut self, member: Entity) -> Result<bool, String> {
        let (profile_serial, team) = {
            let world = self.world();
            let entity = world
                .get_entity(member)
                .map_err(|_| format!("the swarm member entity {} is not live", member.to_bits()))?;
            let Some(swarm_member) = entity.get::<SwarmMember>().copied() else {
                return Err("the entity has no SwarmMember component".to_owned());
            };
            let Some(team) = entity.get::<Team>().map(|team| team.0) else {
                return Err("the swarm member has no Team component".to_owned());
            };
            if team > 1 {
                return Err(format!("swarm team must be 0 or 1, got {team}"));
            }
            (swarm_member.profile, team)
        };
        let Some(profile) = profile_entity_by_serial(self.world(), profile_serial) else {
            return Ok(false);
        };
        let Some(mut tally) = self.world_mut().get_mut::<SwarmTally>(profile) else {
            return Ok(false);
        };
        tally.leaks[team as usize] = tally.leaks[team as usize].saturating_add(1);
        Ok(true)
    }

    /// Number of audited entities carrying [`SwarmMember`], for the play
    /// session's audit soft-limit exemption.
    pub fn swarm_member_count(&self) -> usize {
        let world = self.world();
        match QueryState::<&SwarmMember>::try_new(world) {
            Some(query) => query.iter_manual(world).count(),
            None => 0,
        }
    }

    /// Take every swarm event queued since the last take, oldest first, plus
    /// the count dropped since then. Presentation data: never part of the
    /// digest, a save or a snapshot.
    pub fn take_swarm_events(&mut self) -> (Vec<SwarmEvent>, u64) {
        self.world_mut()
            .get_resource_mut::<SwarmEvents>()
            .map(|mut events| events.drain())
            .unwrap_or_default()
    }

    /// Take the swarm phase counters, resetting `beats`, `candidate_tests`
    /// and `dropped`; `live` and `unresolved` keep the latest phase's readings.
    pub fn take_swarm_meters(&mut self) -> SwarmMeters {
        match self.world_mut().get_resource_mut::<SwarmMeters>() {
            Some(mut meters) => {
                let taken = *meters;
                meters.beats = 0;
                meters.candidate_tests = 0;
                meters.dropped = 0;
                taken
            }
            None => SwarmMeters::default(),
        }
    }

    /// Take the swarm rebuild work meters, resetting `rebuilds` and
    /// `phase_rows`; `rows` keeps the latest rebuild's row count.
    pub fn take_swarm_work_meters(&mut self) -> SwarmWorkMeters {
        match self.world_mut().get_resource_mut::<SwarmScratch>() {
            Some(mut scratch) => {
                let taken = SwarmWorkMeters {
                    rebuilds: scratch.work_rebuilds,
                    rows: scratch.work_rows,
                    phase_rows: scratch.work_phase_rows,
                };
                scratch.work_rebuilds = 0;
                scratch.work_phase_rows = 0;
                taken
            }
            None => SwarmWorkMeters::default(),
        }
    }
}

/// Fill `profiles` with every validated `OrderSerial -> SwarmProfile` entry
/// plus whether the node carries a `SwarmTally`, sorted by serial for binary
/// search. Invalid profiles never enter the table.
fn collect_profiles(world: &World, profiles: &mut Vec<(u64, SwarmProfile, Entity, bool)>) {
    if let Some(query) = QueryState::<(Entity, &OrderSerial, &SwarmProfile)>::try_new(world) {
        for (entity, serial, profile) in query.iter_manual(world) {
            if profile.validate().is_ok() {
                let tracked = world.get::<SwarmTally>(entity).is_some();
                profiles.push((serial.0, *profile, entity, tracked));
            }
        }
    }
    profiles.sort_unstable_by_key(|(serial, _, _, _)| *serial);
}

/// Resolve one profile serial to its slot in the sorted per-tick table.
fn profile_of(profiles: &[(u64, SwarmProfile, Entity, bool)], serial: u64) -> Option<u32> {
    profiles
        .binary_search_by_key(&serial, |(key, _, _, _)| *key)
        .ok()
        .map(|index| index as u32)
}

/// Find the live profile node carrying `serial` and a [`SwarmProfile`].
/// Duplicate serials are a broken world, but the lowest raw entity bits still
/// give a stable pick instead of depending on query iteration order.
fn profile_entity_by_serial(world: &World, serial: u64) -> Option<Entity> {
    let query = QueryState::<(Entity, &OrderSerial, &SwarmProfile)>::try_new(world)?;
    let mut found: Option<Entity> = None;
    for (entity, entity_serial, _) in query.iter_manual(world) {
        if entity_serial.0 != serial {
            continue;
        }
        found = Some(match found {
            Some(current) if current.to_bits() <= entity.to_bits() => current,
            _ => entity,
        });
    }
    found
}

/// Keyed member row used by both recycle paths.
struct KeyedSwarmMember {
    entity: Entity,
    serial: u64,
    team: Option<u8>,
}

/// Every member carrying an `OrderSerial`, ascending by serial. A member without
/// a serial has no place in the canonical order and is left out.
fn keyed_swarm_members(world: &World) -> Vec<KeyedSwarmMember> {
    let mut rows: Vec<KeyedSwarmMember> =
        match QueryState::<(Entity, &OrderSerial, &SwarmMember, Option<&Team>)>::try_new(world) {
            Some(query) => query
                .iter_manual(world)
                .map(|(entity, serial, _member, team)| KeyedSwarmMember {
                    entity,
                    serial: serial.0,
                    team: team.map(|team| team.0),
                })
                .collect(),
            None => Vec::new(),
        };
    rows.sort_unstable_by_key(|row| row.serial);
    rows
}

/// Matching members in recycle order: ascending `OrderSerial`, filtered by
/// `team` when given. A member without a serial has no place in the order and
/// is left alone.
fn swarm_members_in_recycle_order(world: &World, team: Option<u8>) -> Vec<Entity> {
    keyed_swarm_members(world)
        .into_iter()
        .filter(|row| match team {
            None => true,
            Some(team) => row.team == Some(team),
        })
        .map(|row| row.entity)
        .collect()
}

/// Cell coordinate of a finite world coordinate, clamped to `+-CELL_LIMIT`.
/// `f32` division by the power-of-two cell edge and truncation keep the
/// mapping exact; a negative fractional cell steps down one, matching floor.
fn cell_coord(value: f32) -> i64 {
    let scaled = value / SWARM_CELL;
    if scaled <= -(CELL_LIMIT as f32) {
        return -CELL_LIMIT;
    }
    if scaled >= CELL_LIMIT as f32 {
        return CELL_LIMIT;
    }
    let mut cell = scaled as i64;
    if scaled < 0.0 && (cell as f32) > scaled {
        cell -= 1;
    }
    cell
}

/// Spatial-grid cell coordinate of a finite world coordinate for cell edge
/// `edge`, clamped to `+-CELL_LIMIT`. The division runs in `f64` so a cell
/// edge that is not a power of two cannot land in the wrong cell far from the
/// origin; a negative fractional cell steps down one, matching floor.
fn separation_coord(value: f32, edge: f32) -> i64 {
    let scaled = value as f64 / edge as f64;
    if scaled <= -(CELL_LIMIT as f64) {
        return -CELL_LIMIT;
    }
    if scaled >= CELL_LIMIT as f64 {
        return CELL_LIMIT;
    }
    let mut cell = scaled as i64;
    if scaled < 0.0 && (cell as f64) > scaled {
        cell -= 1;
    }
    cell
}

/// Cells from the centre cell to cover `radius` world units: the smallest
/// integer `n` with `n * SWARM_CELL >= radius` (bounded by the profile ranges).
fn cell_radius(radius: f32) -> i64 {
    let mut cells: i64 = 0;
    while (cells as f32) * SWARM_CELL < radius {
        cells += 1;
    }
    cells
}

/// Whether `row` takes part in separation: a resolved profile with a positive
/// radius. Unresolved rows and zero-radius rows neither contribute nor feel a
/// push.
fn separation_active(row: &SwarmRow) -> bool {
    row.separation > 0.0
}

/// Build this tick's grids, team table and team sums in three canonical-order
/// passes: one discovery pass for teams, chase bounding boxes, separation
/// bounds and the largest separation radius; one pass for separation
/// coordinates, flat cell counts and density accumulation; and one pass
/// writing the flat entries. Returns the tick's separation edge and whether
/// the dense flat grids fit their cell budgets. When any team grid or the
/// separation grid is over budget, fills the hash chase and exact separation
/// grids and returns `false` for the whole tick.
#[allow(clippy::too_many_arguments)]
fn build_grids(
    rows: &[SwarmRow],
    chase: &mut Vec<(u8, FlatGrid)>,
    separation: &mut DensityGrid,
    chase_coords: &mut Vec<(i64, i64)>,
    separation_coords: &mut Vec<(i64, i64)>,
    chase_fallback: &mut Vec<(u8, CellMap<BucketEntry>)>,
    separation_fallback: &mut CellMap<BucketEntry>,
    teams: &mut Vec<(u8, TeamSum)>,
    team_boxes: &mut Vec<TeamBox>,
) -> (f32, bool) {
    chase_coords.clear();
    separation_coords.clear();
    teams.clear();
    team_boxes.clear();
    for (_, grid) in chase.iter_mut() {
        grid.clear();
    }
    separation.clear();

    // Pass 1, canonical row order: discover the sorted team table and its
    // chase bounding boxes, accumulate team position sums, cache chase
    // coordinates, find the tick's largest separation and the raw bounding
    // box of the separation-contributing rows.
    let mut max_sep = 0.0f32;
    let mut sep_rows = 0u64;
    let mut sep_min_x = f32::INFINITY;
    let mut sep_max_x = f32::NEG_INFINITY;
    let mut sep_min_y = f32::INFINITY;
    let mut sep_max_y = f32::NEG_INFINITY;
    for row in rows.iter() {
        let cx = cell_coord(row.x);
        let cy = cell_coord(row.y);
        chase_coords.push((cx, cy));
        let slot = match teams.binary_search_by_key(&row.team, |(team, _)| *team) {
            Ok(slot) => {
                let bounds = &mut team_boxes[slot];
                bounds.min_x = bounds.min_x.min(cx);
                bounds.max_x = bounds.max_x.max(cx);
                bounds.min_y = bounds.min_y.min(cy);
                bounds.max_y = bounds.max_y.max(cy);
                bounds.rows += 1;
                slot
            }
            Err(slot) => {
                teams.insert(slot, (row.team, TeamSum::default()));
                team_boxes.insert(
                    slot,
                    TeamBox {
                        min_x: cx,
                        max_x: cx,
                        min_y: cy,
                        max_y: cy,
                        rows: 1,
                    },
                );
                slot
            }
        };
        let sum = &mut teams[slot].1;
        sum.sum_x += row.x;
        sum.sum_y += row.y;
        sum.count = sum.count.saturating_add(1);
        if row.separation > max_sep {
            max_sep = row.separation;
        }
        if separation_active(row) {
            sep_rows += 1;
            sep_min_x = sep_min_x.min(row.x);
            sep_max_x = sep_max_x.max(row.x);
            sep_min_y = sep_min_y.min(row.y);
            sep_max_y = sep_max_y.max(row.y);
        }
    }
    let separation_edge = if max_sep > 0.0 {
        max_sep.max(MIN_SEPARATION_EDGE)
    } else {
        0.0
    };

    // Ensure each discovered team has a sorted flat grid slot; stale team
    // entries stay in the vector with cleared grids, as before.
    for (team, _) in teams.iter() {
        if let Err(index) = chase.binary_search_by_key(team, |(entry, _)| *entry) {
            chase.insert(index, (*team, FlatGrid::default()));
        }
    }
    let mut grid_slots = [usize::MAX; 256];
    for (team, _) in teams.iter() {
        if let Ok(index) = chase.binary_search_by_key(team, |(entry, _)| *entry) {
            grid_slots[*team as usize] = index;
        }
    }

    // Check every team's bounding-box budget and derive the separation grid's
    // bounds from the active rows' raw bounding box mapped through the same
    // monotone cell-coordinate function.
    let mut fits = true;
    for bounds in team_boxes.iter() {
        let width = (bounds.max_x - bounds.min_x + 1) as u64;
        let height = (bounds.max_y - bounds.min_y + 1) as u64;
        let cells = width.saturating_mul(height);
        if cells > 4096u64 + 64u64 * bounds.rows {
            fits = false;
            break;
        }
    }
    let coarse_edge = separation_edge.max(MIN_COARSE_SEPARATION_CELL);
    let mut separation_bounds = None;
    if separation_edge > 0.0 && sep_rows > 0 {
        let min_x = separation_coord(sep_min_x, coarse_edge);
        let max_x = separation_coord(sep_max_x, coarse_edge);
        let min_y = separation_coord(sep_min_y, coarse_edge);
        let max_y = separation_coord(sep_max_y, coarse_edge);
        let width = (max_x - min_x + 1) as u64;
        let height = (max_y - min_y + 1) as u64;
        let cells = width.saturating_mul(height);
        if cells > 4096u64 + 64u64 * sep_rows {
            fits = false;
        } else {
            separation_bounds = Some((
                min_x,
                min_y,
                width as usize,
                height as usize,
                cells as usize,
            ));
        }
    }
    if !fits {
        if separation_edge > 0.0 {
            for row in rows.iter() {
                separation_coords.push((
                    separation_coord(row.x, coarse_edge),
                    separation_coord(row.y, coarse_edge),
                ));
            }
        }
        // Preserve the original fallback side effects: every fitting flat team
        // grid is still filled while over-budget grids and the separation grid
        // stay cleared, then the exact hash grids take over for the tick.
        for (slot, (team, _)) in teams.iter().enumerate() {
            let bounds = team_boxes[slot];
            let width = (bounds.max_x - bounds.min_x + 1) as u64;
            let height = (bounds.max_y - bounds.min_y + 1) as u64;
            let cells = width.saturating_mul(height);
            if cells <= 4096u64 + 64u64 * bounds.rows {
                let grid = &mut chase[grid_slots[*team as usize]].1;
                fill_fitting_flat_grid(rows, chase_coords, *team, bounds, grid);
            }
        }
        separation.clear();
        fill_grids(rows, chase_fallback, separation_fallback, separation_edge);
        return (separation_edge, false);
    }

    // Reserve every flat grid and the density grid for this tick.
    for (slot, (team, _)) in teams.iter().enumerate() {
        let bounds = team_boxes[slot];
        let width = (bounds.max_x - bounds.min_x + 1) as u64;
        let height = (bounds.max_y - bounds.min_y + 1) as u64;
        let cells = width.saturating_mul(height) as usize;
        let grid = &mut chase[grid_slots[*team as usize]].1;
        grid.x0 = bounds.min_x;
        grid.y0 = bounds.min_y;
        grid.w = width as usize;
        grid.h = height as usize;
        grid.starts.resize(cells + 1, 0);
    }
    if let Some((x0, y0, w, h, cells)) = separation_bounds {
        separation.x0 = x0;
        separation.y0 = y0;
        separation.w = w;
        separation.h = h;
        separation.cells.resize(cells, DensityCell::default());
    }

    // Pass 2, canonical row order: count each row into its team's flat cell,
    // cache separation coordinates and accumulate the coarse density cells.
    for (index, row) in rows.iter().enumerate() {
        let (cx, cy) = chase_coords[index];
        let grid = &mut chase[grid_slots[row.team as usize]].1;
        let cell = (cy - grid.y0) as usize * grid.w + (cx - grid.x0) as usize;
        grid.starts[cell + 1] += 1;
        if separation_edge > 0.0 {
            let sx = separation_coord(row.x, coarse_edge);
            let sy = separation_coord(row.y, coarse_edge);
            separation_coords.push((sx, sy));
            if separation_active(row) {
                let cell =
                    (sy - separation.y0) as usize * separation.w + (sx - separation.x0) as usize;
                separation.accumulate(cell, row.x, row.y, row.separation);
            }
        }
    }

    // Per-team prefix sums and cursor/entry sizing.
    for (slot, (team, _)) in teams.iter().enumerate() {
        let grid = &mut chase[grid_slots[*team as usize]].1;
        let cells = grid.w * grid.h;
        for cell in 0..cells {
            grid.starts[cell + 1] += grid.starts[cell];
        }
        grid.cursor.extend_from_slice(&grid.starts[..cells]);
        let row_count = team_boxes[slot].rows as usize;
        grid.entries.resize(
            row_count,
            BucketEntry {
                x: 0.0,
                y: 0.0,
                row: 0,
            },
        );
    }

    // Pass 3, canonical row order: write the bucket entries.
    for (index, row) in rows.iter().enumerate() {
        let (cx, cy) = chase_coords[index];
        let grid = &mut chase[grid_slots[row.team as usize]].1;
        let cell = (cy - grid.y0) as usize * grid.w + (cx - grid.x0) as usize;
        let slot = grid.cursor[cell] as usize;
        grid.cursor[cell] += 1;
        grid.entries[slot] = BucketEntry {
            x: row.x,
            y: row.y,
            row: index as u32,
        };
    }
    (separation_edge, true)
}

/// Fill one in-budget flat grid on the fallback path from the tick's cached
/// chase coordinates and precomputed team bounds.
fn fill_fitting_flat_grid(
    rows: &[SwarmRow],
    coords: &[(i64, i64)],
    team: u8,
    bounds: TeamBox,
    grid: &mut FlatGrid,
) {
    let width = (bounds.max_x - bounds.min_x + 1) as u64;
    let height = (bounds.max_y - bounds.min_y + 1) as u64;
    let cells = width.saturating_mul(height);
    let w = width as usize;
    let h = height as usize;
    grid.x0 = bounds.min_x;
    grid.y0 = bounds.min_y;
    grid.w = w;
    grid.h = h;
    grid.starts.resize(cells as usize + 1, 0);
    for (index, row) in rows.iter().enumerate() {
        if row.team != team {
            continue;
        }
        let (cx, cy) = coords[index];
        let cell = (cy - bounds.min_y) as usize * w + (cx - bounds.min_x) as usize;
        grid.starts[cell + 1] += 1;
    }
    for cell in 0..cells as usize {
        grid.starts[cell + 1] += grid.starts[cell];
    }
    grid.cursor
        .extend_from_slice(&grid.starts[..cells as usize]);
    grid.entries.resize(
        bounds.rows as usize,
        BucketEntry {
            x: 0.0,
            y: 0.0,
            row: 0,
        },
    );
    for (index, row) in rows.iter().enumerate() {
        if row.team != team {
            continue;
        }
        let (cx, cy) = coords[index];
        let cell = (cy - bounds.min_y) as usize * w + (cx - bounds.min_x) as usize;
        let slot = grid.cursor[cell] as usize;
        grid.cursor[cell] += 1;
        grid.entries[slot] = BucketEntry {
            x: row.x,
            y: row.y,
            row: index as u32,
        };
    }
}

/// Insert every row into its team's chase grid and, when `separation_edge > 0`,
/// into the separation grid. Rows are inserted in canonical order, so every
/// bucket lists rows in ascending `OrderSerial` order.
fn fill_grids(
    rows: &[SwarmRow],
    chase: &mut Vec<(u8, CellMap<BucketEntry>)>,
    separation: &mut CellMap<BucketEntry>,
    separation_edge: f32,
) {
    for (index, row) in rows.iter().enumerate() {
        let entry = BucketEntry {
            x: row.x,
            y: row.y,
            row: index as u32,
        };
        let slot = match chase.iter().position(|(team, _)| *team == row.team) {
            Some(slot) => slot,
            None => {
                chase.push((row.team, CellMap::default()));
                chase.len() - 1
            }
        };
        chase[slot]
            .1
            .entry((cell_coord(row.x), cell_coord(row.y)))
            .or_default()
            .push(entry);
        if separation_edge > 0.0 {
            separation
                .entry((
                    separation_coord(row.x, separation_edge),
                    separation_coord(row.y, separation_edge),
                ))
                .or_default()
                .push(entry);
        }
    }
    chase.sort_by_key(|(team, _)| *team);
}

/// Visit one chase cell and fold its entries into `state`.
fn scan_chase_cell(
    enemy: &CellMap<BucketEntry>,
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    cell: (i64, i64),
) {
    let Some(bucket) = enemy.get(&cell) else {
        return;
    };
    for entry in bucket {
        if rows[entry.row as usize].hp <= 0.0 {
            continue;
        }
        state.offer(row, entry.row, entry.x, entry.y, sight2);
    }
}

/// Visit one ring of cells on one chase grid and fold its entries into `state`.
fn scan_chase_ring(
    grid: &CellMap<BucketEntry>,
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    center: (i64, i64),
    ring: i64,
) {
    if ring == 0 {
        scan_chase_cell(grid, rows, row, sight2, state, center);
        return;
    }
    for dx in -ring..=ring {
        scan_chase_cell(
            grid,
            rows,
            row,
            sight2,
            state,
            (center.0 + dx, center.1 - ring),
        );
        scan_chase_cell(
            grid,
            rows,
            row,
            sight2,
            state,
            (center.0 + dx, center.1 + ring),
        );
    }
    for dy in (-ring + 1)..ring {
        scan_chase_cell(
            grid,
            rows,
            row,
            sight2,
            state,
            (center.0 - ring, center.1 + dy),
        );
        scan_chase_cell(
            grid,
            rows,
            row,
            sight2,
            state,
            (center.0 + ring, center.1 + dy),
        );
    }
}

/// Fold one slice of chase-cell entries into `state`.
#[inline(always)]
fn scan_chase_entries(
    entries: &[BucketEntry],
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
) {
    for entry in entries {
        if rows[entry.row as usize].hp <= 0.0 {
            continue;
        }
        state.offer(row, entry.row, entry.x, entry.y, sight2);
    }
}

/// Visit a contiguous run of cells on one chase-grid row in one slice read.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_chase_row_segment(
    grid: &FlatGrid,
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    cy: i64,
    from: i64,
    to: i64,
) {
    let dy = cy - grid.y0;
    if dy < 0 || dy >= grid.h as i64 {
        return;
    }
    let from = from.max(grid.x0);
    let to = to.min(grid.x0 + grid.w as i64 - 1);
    if from > to {
        return;
    }
    let base = dy as usize * grid.w;
    let start = grid.starts[base + (from - grid.x0) as usize] as usize;
    let end = grid.starts[base + (to - grid.x0) as usize + 1] as usize;
    scan_chase_entries(&grid.entries[start..end], rows, row, sight2, state);
}

/// Visit one ring of cells on one flat chase grid and fold its entries into
/// `state`.
fn scan_chase_ring_flat(
    grid: &FlatGrid,
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    center: (i64, i64),
    ring: i64,
) {
    if ring == 0 {
        scan_chase_row_segment(grid, rows, row, sight2, state, center.1, center.0, center.0);
        return;
    }
    let left = center.0 - ring;
    let right = center.0 + ring;
    for side in 0..2i64 {
        let cy = if side == 0 {
            center.1 - ring
        } else {
            center.1 + ring
        };
        scan_chase_row_segment(grid, rows, row, sight2, state, cy, left, right);
    }
    for dy in (-ring + 1)..ring {
        let cy = center.1 + dy;
        for side in 0..2i64 {
            let cx = if side == 0 { left } else { right };
            scan_chase_entries(grid.cell_entries(cx, cy), rows, row, sight2, state);
        }
    }
}

/// Chase grids of one tick: the dense flat grids or the hash fallback.
enum ChaseGrids<'a> {
    Flat(&'a [(u8, FlatGrid)]),
    Hash(&'a [(u8, CellMap<BucketEntry>)]),
}

impl ChaseGrids<'_> {
    /// Visit one ring of cells on every grid whose team differs from `row`'s.
    fn scan_ring(
        &self,
        rows: &[SwarmRow],
        row: &SwarmRow,
        sight2: f32,
        state: &mut ChaseState,
        center: (i64, i64),
        ring: i64,
    ) {
        match self {
            ChaseGrids::Flat(chase) => {
                for (team, grid) in chase.iter() {
                    if *team != row.team {
                        scan_chase_ring_flat(grid, rows, row, sight2, state, center, ring);
                    }
                }
            }
            ChaseGrids::Hash(chase) => {
                for (team, grid) in chase.iter() {
                    if *team != row.team {
                        scan_chase_ring(grid, rows, row, sight2, state, center, ring);
                    }
                }
            }
        }
    }
}

/// Pick the best enemy row within `sight` from every chase grid whose team
/// differs from the row's. Candidates are scored by squared distance, with a
/// penalty for candidates behind the row's `heading`; equal scores prefer the
/// smaller row index. Walks rings of cells around the row's own cell, stopping
/// before a ring whose lower distance bound is safely beyond `sight` or the
/// best score found so far. Returns the chosen row index and the number of
/// squared distances computed.
fn chase_target(
    chase: ChaseGrids<'_>,
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight: f32,
    center: (i64, i64),
    heading: (f32, f32),
) -> (Option<u32>, u64) {
    let sight2 = sight * sight;
    let sight2_f64 = sight2 as f64;
    let center_x = center.0;
    let center_y = center.1;
    let span = SWARM_CELL as f64;
    let cell_left = center_x as f64 * span;
    let cell_bottom = center_y as f64 * span;
    let x = row.x as f64;
    let y = row.y as f64;
    let margin = (x - cell_left)
        .min(cell_left + span - x)
        .min(y - cell_bottom)
        .min(cell_bottom + span - y)
        .max(0.0);
    let slack = 1.0 + 1.0 / (1u64 << 20) as f64;
    let max_ring = cell_radius(sight) + 1;
    let mut state = ChaseState {
        target: None,
        best_score: f32::INFINITY,
        tests: 0,
        heading,
    };
    let mut ring = 0i64;
    while ring <= max_ring {
        let lower = if ring == 0 {
            0.0f64
        } else {
            margin + (ring - 1) as f64 * span
        };
        let lower2 = lower * lower;
        if lower2 >= CHASE_STOP_MIN_LOWER2 {
            if lower2 > sight2_f64 * slack {
                break;
            }
            if state.target.is_some() && lower2 > state.best_score as f64 * slack {
                break;
            }
        }
        chase.scan_ring(rows, row, sight2, &mut state, center, ring);
        ring += 1;
    }
    (state.target, state.tests)
}

/// Chase scan on the direct path: examines every live enemy row in canonical
/// order with the same scoring and tie-break as the grid path. Returns the
/// chosen row index and the number of squared distances computed.
fn direct_chase_target(
    rows: &[SwarmRow],
    row: &SwarmRow,
    sight: f32,
    heading: (f32, f32),
) -> (Option<u32>, u64) {
    let sight2 = sight * sight;
    let mut state = ChaseState {
        target: None,
        best_score: f32::INFINITY,
        tests: 0,
        heading,
    };
    for (index, candidate) in rows.iter().enumerate() {
        if candidate.team == row.team || candidate.hp <= 0.0 {
            continue;
        }
        state.offer(row, index as u32, candidate.x, candidate.y, sight2);
    }
    (state.target, state.tests)
}

/// Order contributing neighbours by their canonical row index.
fn sort_neighbors(neighbors: &mut [(u32, f32, f32)]) {
    neighbors.sort_unstable_by_key(|neighbor| neighbor.0);
}

/// Coarse separation query for one row: walks the 3 x 3 cells around the
/// row's cell in fixed row-major order (`dy` then `dx` from `-1` to `1`). The
/// own cell first drops the row itself (`count - 1`, position sum minus the
/// row's position, keeping `max_sep`); empty and self-only cells are skipped.
/// Each remaining cell uses the pair radius `max(row.separation,
/// cell.max_sep)` and pushes away from the cell centroid by
/// `unit * ((radius - dist) / radius)` for `0 < dist < radius`, skipping a
/// coincident centroid. Returns the push and the number of non-empty cells
/// whose centroid distance was examined.
fn separation_push_coarse(
    separation: &DensityGrid,
    row: &SwarmRow,
    center: (i64, i64),
) -> ((f32, f32), u64) {
    if row.separation <= 0.0 {
        return ((0.0, 0.0), 0);
    }
    let mut push_x = 0.0f32;
    let mut push_y = 0.0f32;
    let mut tests = 0u64;
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let mut cell = separation.cell(center.0 + dx, center.1 + dy);
            if dx == 0 && dy == 0 {
                cell.count = cell.count.saturating_sub(1);
                cell.sum_x -= row.x;
                cell.sum_y -= row.y;
            }
            if cell.count == 0 {
                continue;
            }
            tests += 1;
            let radius = pair_separation(row.separation, cell.max_sep);
            let centroid_x = cell.sum_x / cell.count as f32;
            let centroid_y = cell.sum_y / cell.count as f32;
            let offset_x = row.x - centroid_x;
            let offset_y = row.y - centroid_y;
            let d2 = offset_x * offset_x + offset_y * offset_y;
            if d2 == 0.0 {
                continue;
            }
            let dist = libm::sqrtf(d2);
            if dist >= radius {
                continue;
            }
            let weight = (radius - dist) / radius;
            push_x += (offset_x / dist) * weight;
            push_y += (offset_y / dist) * weight;
        }
    }
    ((push_x, push_y), tests)
}

/// Sum the separation pushes of the row at `index` against every other row on
/// the direct path, in canonical row order; each pair uses the larger of the
/// two separation radii. Returns the push and the number of squared distances
/// computed; a zero radius scans nothing.
fn direct_separation_push(
    rows: &[SwarmRow],
    index: usize,
    row: &SwarmRow,
    separation: f32,
) -> ((f32, f32), u64) {
    if separation <= 0.0 {
        return ((0.0, 0.0), 0);
    }
    let mut push_x = 0.0f32;
    let mut push_y = 0.0f32;
    let mut tests = 0u64;
    for (other_index, neighbor) in rows.iter().enumerate() {
        if other_index == index {
            continue;
        }
        tests += 1;
        let (px, py) = separation_push(
            row.x,
            row.y,
            row.serial,
            separation,
            neighbor.x,
            neighbor.y,
            neighbor.serial,
            neighbor.separation,
        );
        push_x += px;
        push_y += py;
    }
    ((push_x, push_y), tests)
}

/// Sum the separation pushes of `row` against every neighbour in its 3 x 3
/// separation cells on the exact hash grid. Contributing neighbours are
/// gathered into `neighbors`, sorted by row index and accumulated in that
/// order, matching the canonical `OrderSerial` summation order. Returns the
/// push and the number of squared distances computed.
fn separation_push_for_row(
    rows: &[SwarmRow],
    separation: &CellMap<BucketEntry>,
    neighbors: &mut Vec<(u32, f32, f32)>,
    index: usize,
    row: &SwarmRow,
    separation_radius: f32,
    separation_edge: f32,
) -> ((f32, f32), u64) {
    neighbors.clear();
    if separation_radius <= 0.0 || separation_edge <= 0.0 {
        return ((0.0, 0.0), 0);
    }
    let center_x = separation_coord(row.x, separation_edge);
    let center_y = separation_coord(row.y, separation_edge);
    let mut tests = 0u64;
    for dx in -1i64..=1 {
        for dy in -1i64..=1 {
            if let Some(bucket) = separation.get(&(center_x + dx, center_y + dy)) {
                for entry in bucket {
                    if entry.row as usize == index {
                        continue;
                    }
                    tests += 1;
                    let offset_x = row.x - entry.x;
                    let offset_y = row.y - entry.y;
                    let d2 = offset_x * offset_x + offset_y * offset_y;
                    let neighbor = rows[entry.row as usize];
                    let radius = pair_separation(separation_radius, neighbor.separation);
                    if d2 == 0.0 || (d2 > 0.0 && d2 < radius * radius) {
                        let (px, py) = separation_push(
                            row.x,
                            row.y,
                            row.serial,
                            separation_radius,
                            entry.x,
                            entry.y,
                            neighbor.serial,
                            neighbor.separation,
                        );
                        if px != 0.0 || py != 0.0 {
                            neighbors.push((entry.row, px, py));
                        }
                    }
                }
            }
        }
    }
    sort_neighbors(neighbors);
    let mut push_x = 0.0f32;
    let mut push_y = 0.0f32;
    for &(_, px, py) in neighbors.iter() {
        push_x += px;
        push_y += py;
    }
    ((push_x, push_y), tests)
}

/// Combine the unit chase direction and the separation push into a velocity:
/// the push loses its backward component along `chase` and is capped at
/// [`SEPARATION_STEER_CAP`], then `chase + push` is normalized before scaling
/// by `speed`. With a zero chase only the capped push moves the row; a zero
/// speed always stands still.
fn steer_velocity(
    chase_x: f32,
    chase_y: f32,
    mut push_x: f32,
    mut push_y: f32,
    speed: f32,
) -> Vec2 {
    let chase_moving = chase_x != 0.0 || chase_y != 0.0;
    if chase_moving {
        let back = push_x * chase_x + push_y * chase_y;
        if back < 0.0 {
            push_x -= chase_x * back;
            push_y -= chase_y * back;
        }
    }
    let push_length = libm::sqrtf(push_x * push_x + push_y * push_y);
    if push_length > SEPARATION_STEER_CAP {
        let scale = SEPARATION_STEER_CAP / push_length;
        push_x *= scale;
        push_y *= scale;
    }
    if speed <= 0.0 {
        return Vec2::ZERO;
    }
    if chase_moving {
        let (ux, uy) = normalize(chase_x + push_x, chase_y + push_y);
        if ux != 0.0 || uy != 0.0 {
            Vec2::new(ux * speed, uy * speed)
        } else {
            Vec2::ZERO
        }
    } else if push_x != 0.0 || push_y != 0.0 {
        Vec2::new(push_x * speed, push_y * speed)
    } else {
        Vec2::ZERO
    }
}

/// Unit vector of `(x, y)` using pure `libm::sqrtf`; `(0, 0)` for the zero
/// vector or a non-finite length (overflowed coordinates stay fail-soft).
fn normalize(x: f32, y: f32) -> (f32, f32) {
    let length = libm::sqrtf(x * x + y * y);
    if length > 0.0 && length.is_finite() {
        (x / length, y / length)
    } else {
        (0.0, 0.0)
    }
}

/// Separation push from one neighbour onto the row at `(self_x, self_y)`
/// using the pair distance `max(self_separation, neighbor_separation)`:
/// `(self - neighbor) / dist * ((separation - dist) / separation)` for
/// `0 < dist < separation`. Coincident positions push apart along x by
/// `OrderSerial` (the larger serial goes to `+x`); both radii zero disables
/// separation entirely.
#[allow(clippy::too_many_arguments)]
fn separation_push(
    self_x: f32,
    self_y: f32,
    self_serial: u64,
    self_separation: f32,
    neighbor_x: f32,
    neighbor_y: f32,
    neighbor_serial: u64,
    neighbor_separation: f32,
) -> (f32, f32) {
    let separation = pair_separation(self_separation, neighbor_separation);
    if separation <= 0.0 {
        return (0.0, 0.0);
    }
    let dx = self_x - neighbor_x;
    let dy = self_y - neighbor_y;
    let d2 = dx * dx + dy * dy;
    if d2 > 0.0 && d2 < separation * separation {
        let dist = libm::sqrtf(d2);
        let weight = (separation - dist) / separation;
        ((dx / dist) * weight, (dy / dist) * weight)
    } else if d2 == 0.0 {
        let sign = if self_serial > neighbor_serial {
            1.0
        } else {
            -1.0
        };
        (sign, 0.0)
    } else {
        (0.0, 0.0)
    }
}

/// One stable counting-sort pass over `src` into `dst` for the serial byte at
/// bit offset `shift`. Returns `false` without writing when every serial
/// shares that byte.
fn radix_pass_pairs(src: &[(u64, u32)], dst: &mut [(u64, u32)], shift: u32) -> bool {
    let n = src.len();
    let mut counts = [0usize; 256];
    for &(serial, _) in src {
        counts[((serial >> shift) & 0xff) as usize] += 1;
    }
    for &count in counts.iter() {
        if count == n {
            return false;
        }
    }
    let mut offset = 0usize;
    for count in counts.iter_mut() {
        let bucket = *count;
        *count = offset;
        offset += bucket;
    }
    for &item in src {
        let bucket = ((item.0 >> shift) & 0xff) as usize;
        let slot = counts[bucket];
        dst[slot] = item;
        counts[bucket] = slot + 1;
    }
    true
}

/// Sort `(serial, index)` pairs by serial, low byte to high byte, with a
/// stable counting pass per byte and no standard-library sort. A byte shared
/// by every pair is skipped, and `pairs` alternates with `buffer` across moved
/// passes, copying back only after an odd number of moves. Equal serials keep
/// their incoming order, so ascending indices stay ascending.
fn sort_pairs_by_serial(pairs: &mut [(u64, u32)], buffer: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    let mut sorted = true;
    for index in 1..n {
        if pairs[index].0 < pairs[index - 1].0 {
            sorted = false;
            break;
        }
    }
    if sorted {
        return;
    }
    buffer.clear();
    buffer.resize(n, (0, 0));
    let mut passes = 0u32;
    for byte in 0..8u32 {
        let shift = byte * 8;
        let moved = if passes.is_multiple_of(2) {
            radix_pass_pairs(pairs, &mut buffer[..n], shift)
        } else {
            radix_pass_pairs(&buffer[..n], pairs, shift)
        };
        if moved {
            passes += 1;
        }
    }
    if !passes.is_multiple_of(2) {
        pairs.copy_from_slice(&buffer[..n]);
    }
}

/// Move rows to the destinations described by `positions` (one destination
/// per incoming source index) using in-place cycle swaps.
fn permute_rows_by_positions(rows: &mut [SwarmRow], positions: &mut [u32]) {
    for start in 0..rows.len() {
        while positions[start] as usize != start {
            let target = positions[start] as usize;
            rows.swap(start, target);
            positions.swap(start, target);
        }
    }
}

/// Radix-sort ordering path: stable sort of `(serial, index)` gives each
/// incoming row its destination position, then rows move in cycle swaps.
fn order_rows_by_serial_radix(
    rows: &mut [SwarmRow],
    order: &mut Vec<(u64, u32)>,
    positions: &mut Vec<u32>,
    sort_buffer: &mut Vec<(u64, u32)>,
) {
    order.clear();
    for (index, row) in rows.iter().enumerate() {
        order.push((row.serial, index as u32));
    }
    sort_pairs_by_serial(order, sort_buffer);
    positions.clear();
    positions.resize(rows.len(), 0);
    for (position, &(_, source)) in order.iter().enumerate() {
        positions[source as usize] = position as u32;
    }
    permute_rows_by_positions(rows, positions);
}

/// Empty placeholder for growing the reusable scatter buffer; every slot is
/// overwritten before the buffer is swapped into `rows`.
fn placeholder_row() -> SwarmRow {
    SwarmRow {
        entity: Entity::PLACEHOLDER,
        serial: 0,
        profile_serial: 0,
        x: 0.0,
        y: 0.0,
        separation: 0.0,
        hp: 0.0,
        profile_slot: UNRESOLVED_PROFILE,
        cooldown: 0,
        team: 0,
        statuses: 0,
    }
}

/// Order the canonical member rows by serial in place. When the serial range
/// fits `usize` and stays within `4 * rows + 4096` slots, a stable counting
/// sort scatters rows directly into the reusable row buffer and swaps the
/// buffers, keeping equal serials in incoming order; otherwise the radix path
/// runs with in-place cycle swaps. `counts` is the reusable serial-count table
/// kept in the scratch.
fn order_rows_by_serial(
    rows: &mut Vec<SwarmRow>,
    order: &mut Vec<(u64, u32)>,
    positions: &mut Vec<u32>,
    sort_buffer: &mut Vec<(u64, u32)>,
    counts: &mut Vec<u32>,
    row_buffer: &mut Vec<SwarmRow>,
) {
    counts.clear();
    let n = rows.len();
    if n > 1 {
        let mut min = rows[0].serial;
        let mut max = min;
        for row in rows[1..].iter() {
            let serial = row.serial;
            if serial < min {
                min = serial;
            }
            if serial > max {
                max = serial;
            }
        }
        let range = max
            .checked_sub(min)
            .and_then(|span| span.checked_add(1))
            .and_then(|range| usize::try_from(range).ok());
        if let Some(range) =
            range.filter(|range| *range <= n.saturating_mul(4).saturating_add(4096))
        {
            counts.resize(range, 0);
            for row in rows.iter() {
                counts[(row.serial - min) as usize] += 1;
            }
            let mut sum = 0u32;
            for count in counts.iter_mut() {
                let current = *count;
                *count = sum;
                sum += current;
            }
            row_buffer.resize(n, placeholder_row());
            for row in rows.iter() {
                let slot = (row.serial - min) as usize;
                let dest = counts[slot];
                counts[slot] = dest + 1;
                row_buffer[dest as usize] = *row;
            }
            std::mem::swap(rows, row_buffer);
            return;
        }
    }
    order_rows_by_serial_radix(rows.as_mut_slice(), order, positions, sort_buffer);
}

/// Summed position and count of every team other than `own_team`, walking the
/// team table in ascending team order.
fn enemy_sums(teams: &[(u8, TeamSum)], own_team: u8) -> (f32, f32, u32) {
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut count = 0u32;
    for (team, sum) in teams {
        if *team != own_team {
            sum_x += sum.sum_x;
            sum_y += sum.sum_y;
            count = count.saturating_add(sum.count);
        }
    }
    (sum_x, sum_y, count)
}

/// Smallest `n` with `n * n >= count`, in integer arithmetic (no floating
/// square root): the default column count of one formation.
fn ceil_sqrt(count: u32) -> u32 {
    let mut n = 1u32;
    while n * n < count {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_sqrt_is_the_smallest_column_count() {
        assert_eq!(ceil_sqrt(1), 1);
        assert_eq!(ceil_sqrt(2), 2);
        assert_eq!(ceil_sqrt(4), 2);
        assert_eq!(ceil_sqrt(5), 3);
        assert_eq!(ceil_sqrt(9), 3);
        assert_eq!(ceil_sqrt(10), 4);
        assert_eq!(ceil_sqrt(MAX_SWARM_SPAWN), 256);
        for count in 1..=200u32 {
            let cols = ceil_sqrt(count);
            assert!(cols * cols >= count, "{count}");
            assert!((cols - 1) * (cols - 1) < count, "{count}");
        }
    }

    #[test]
    fn members_recycle_in_serial_order_and_respect_the_team_filter() {
        let mut world = EngineWorld::with_seed(1);
        let member = SwarmMember {
            profile: 1,
            hp: 1.0,
            cooldown: 0,
        };
        let high = world
            .world_mut()
            .spawn((OrderSerial(30), member, Team(1)))
            .id();
        let low = world
            .world_mut()
            .spawn((OrderSerial(10), member, Team(0)))
            .id();
        let unteamed = world.world_mut().spawn((OrderSerial(20), member)).id();
        let mid = world
            .world_mut()
            .spawn((OrderSerial(15), member, Team(0)))
            .id();
        // A non-member with a serial never joins the recycle list.
        world.world_mut().spawn(OrderSerial(5));
        // A member without a serial cannot be ordered and stays behind.
        let serial_less = world.world_mut().spawn((member, Team(0))).id();

        assert_eq!(
            swarm_members_in_recycle_order(world.world(), None),
            vec![low, mid, unteamed, high],
            "ascending OrderSerial, never raw entity bits"
        );
        assert_eq!(
            swarm_members_in_recycle_order(world.world(), Some(0)),
            vec![low, mid]
        );
        assert!(swarm_members_in_recycle_order(world.world(), None)
            .iter()
            .all(|entity| *entity != serial_less));
        assert_eq!(
            swarm_members_in_recycle_order(world.world(), Some(1)),
            vec![high]
        );
        assert!(swarm_members_in_recycle_order(world.world(), Some(2)).is_empty());
    }

    #[test]
    fn normalize_zero_and_overflowing_vectors_speak_the_zero_vector() {
        assert_eq!(normalize(0.0, 0.0), (0.0, 0.0));
        let length = libm::sqrtf(25.0);
        assert_eq!(normalize(3.0, 4.0), (3.0 / length, 4.0 / length));
        assert_eq!(normalize(f32::MAX, f32::MAX), (0.0, 0.0));
        assert_eq!(normalize(f32::NAN, 1.0), (0.0, 0.0));
    }

    #[test]
    fn separation_push_handles_edges_and_serial_coincidence() {
        assert_eq!(
            separation_push(0.0, 0.0, 1, 0.0, 10.0, 0.0, 2, 0.0),
            (0.0, 0.0),
            "zero separation disables separation"
        );
        // dist 10, separation 16 -> weight (16 - 10) / 16 = 0.375.
        assert_eq!(
            separation_push(0.0, 0.0, 1, 16.0, 10.0, 0.0, 2, 16.0),
            (-0.375, 0.0)
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 0.0, 10.0, 0.0, 2, 16.0),
            (-0.375, 0.0),
            "the pair takes the larger separation radius"
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 16.0, 10.0, 0.0, 2, 0.0),
            (-0.375, 0.0),
            "the pair takes the larger separation radius on either side"
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 10.0, 10.0, 0.0, 2, 10.0),
            (0.0, 0.0),
            "dist equal to separation pushes nothing"
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 10.0, 11.0, 0.0, 2, 10.0),
            (0.0, 0.0),
            "beyond separation pushes nothing"
        );
        // Coincident positions: the smaller serial is pushed to -x, the larger
        // to +x, independent of neighbour visit order.
        assert_eq!(
            separation_push(5.0, 5.0, 10, 16.0, 5.0, 5.0, 11, 16.0),
            (-1.0, 0.0)
        );
        assert_eq!(
            separation_push(5.0, 5.0, 11, 16.0, 5.0, 5.0, 10, 16.0),
            (1.0, 0.0)
        );
        let dist = libm::sqrtf(25.0);
        let weight = (10.0 - dist) / 10.0;
        assert_eq!(
            separation_push(0.0, 0.0, 1, 10.0, 3.0, 4.0, 2, 10.0),
            ((-3.0 / dist) * weight, (-4.0 / dist) * weight)
        );
    }

    #[test]
    fn cell_radius_and_cell_coord_round_out_and_clamp() {
        assert_eq!(cell_radius(0.0), 0);
        assert_eq!(cell_radius(1.0), 1);
        assert_eq!(cell_radius(64.0), 1);
        assert_eq!(cell_radius(256.0), 4);
        assert_eq!(cell_radius(1024.0), 16);
        assert_eq!(cell_coord(0.0), 0);
        assert_eq!(cell_coord(63.9), 0);
        assert_eq!(cell_coord(64.0), 1);
        assert_eq!(cell_coord(-0.1), -1);
        assert_eq!(cell_coord(f32::MAX), CELL_LIMIT);
        assert_eq!(cell_coord(f32::MIN), -CELL_LIMIT);
    }

    fn test_profile(sight: f32, separation: f32) -> SwarmProfile {
        SwarmProfile {
            sight,
            separation,
            ..SwarmProfile::DEFAULT
        }
    }

    fn test_row(serial: u64, team: u8, x: f32, y: f32, profile: Option<SwarmProfile>) -> SwarmRow {
        let entity = Entity::try_from_bits(serial.wrapping_add(1).max(1))
            .expect("index-only entity bits are valid");
        let (profile_slot, separation) = match profile {
            Some(profile) => (0, profile.separation),
            None => (UNRESOLVED_PROFILE, 0.0),
        };
        SwarmRow {
            entity,
            serial,
            profile_serial: 1,
            x,
            y,
            separation,
            hp: 10.0,
            profile_slot,
            cooldown: 0,
            team,
            statuses: 0,
        }
    }

    #[test]
    fn swarm_row_stays_at_or_below_forty_eight_bytes() {
        let size = std::mem::size_of::<SwarmRow>();
        assert!(size <= 48, "SwarmRow is {size} bytes, expected at most 48");
    }

    #[test]
    fn steer_velocity_limits_push_and_never_reverses_chase() {
        let straight = steer_velocity(1.0, 0.0, -1.0, 0.0, 10.0);
        assert_eq!(
            straight,
            Vec2::new(10.0, 0.0),
            "a purely backward push is removed"
        );
        let lateral = steer_velocity(1.0, 0.0, 0.5, 0.5, 10.0);
        assert!(
            lateral.x > 0.0 && lateral.y > 0.0,
            "the forward component stays dominant and lateral push survives: {lateral:?}"
        );
        assert!(
            (lateral.length() - 10.0).abs() < 1e-3,
            "chase steering keeps full speed: {lateral:?}"
        );
        let backward_capped = steer_velocity(1.0, 0.0, -2.0, 1.0, 10.0);
        let length = libm::sqrtf(1.0 + 0.25);
        let expected = Vec2::new((1.0 / length) * 10.0, (0.5 / length) * 10.0);
        assert_eq!(backward_capped.x.to_bits(), expected.x.to_bits());
        assert_eq!(backward_capped.y.to_bits(), expected.y.to_bits());
        assert!(backward_capped.x > 0.0);
        let pushed = steer_velocity(0.0, 0.0, 3.0, 4.0, 10.0);
        assert!(
            (pushed.x - 3.0).abs() < 1e-4 && (pushed.y - 4.0).abs() < 1e-4,
            "a zero chase moves by the capped push: {pushed:?}"
        );
        assert!(pushed.length() <= 0.5 * 10.0 + 1e-4);
        let small = steer_velocity(0.0, 0.0, 0.2, -0.1, 10.0);
        assert!((small.x - 2.0).abs() < 1e-4 && (small.y + 1.0).abs() < 1e-4);
        assert_eq!(steer_velocity(0.0, 0.0, 0.0, 0.0, 10.0), Vec2::ZERO);
        assert_eq!(steer_velocity(1.0, 0.0, 0.3, 0.0, 0.0), Vec2::ZERO);
        assert_eq!(steer_velocity(0.0, 0.0, 0.3, 0.0, 0.0), Vec2::ZERO);
    }

    #[test]
    fn heading_prefers_front_targets_and_ties_go_to_the_smaller_row() {
        let profile = Some(test_profile(256.0, 0.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, profile),
            test_row(2, 1, 100.0, 0.0, profile),
            test_row(3, 1, -90.0, 0.0, profile),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        let row = rows[0];
        let heading = (1.0, 0.0);
        let (flat, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &rows,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (hash, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (direct, _) = direct_chase_target(&rows, &row, 256.0, heading);
        assert_eq!(flat, Some(1), "the slightly closer behind row loses");
        assert_eq!(hash, flat);
        assert_eq!(direct, flat);
        let (flat, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &rows,
            &row,
            256.0,
            scratch.chase_coords[0],
            (0.0, 0.0),
        );
        let (hash, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows,
            &row,
            256.0,
            scratch.chase_coords[0],
            (0.0, 0.0),
        );
        let (direct, _) = direct_chase_target(&rows, &row, 256.0, (0.0, 0.0));
        assert_eq!(
            flat,
            Some(2),
            "a zero heading falls back to the nearest distance"
        );
        assert_eq!(hash, flat);
        assert_eq!(direct, flat);

        let mut closer_behind = vec![
            test_row(1, 0, 0.0, 0.0, profile),
            test_row(2, 1, 100.0, 0.0, profile),
            test_row(3, 1, -60.0, 0.0, profile),
        ];
        let (scratch, _) = build_scratch(&mut closer_behind);
        let row = closer_behind[0];
        let (flat, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &closer_behind,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (hash, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &closer_behind,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (direct, _) = direct_chase_target(&closer_behind, &row, 256.0, heading);
        assert_eq!(flat, Some(2), "a clearly closer behind row still wins");
        assert_eq!(hash, flat);
        assert_eq!(direct, flat);

        let mut tied = vec![
            test_row(1, 0, 0.0, 0.0, profile),
            test_row(2, 1, 100.0, 0.0, profile),
            test_row(3, 1, 0.0, 100.0, profile),
        ];
        let (scratch, _) = build_scratch(&mut tied);
        let row = tied[0];
        let (flat, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &tied,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (hash, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &tied,
            &row,
            256.0,
            scratch.chase_coords[0],
            heading,
        );
        let (direct, _) = direct_chase_target(&tied, &row, 256.0, heading);
        assert_eq!(flat, Some(1), "equal scores prefer the smaller row index");
        assert_eq!(hash, flat);
        assert_eq!(direct, flat);
    }

    #[test]
    fn direct_queries_skip_dead_targets_but_keep_dead_separation_rows() {
        let profile = Some(test_profile(256.0, 32.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, profile),
            test_row(2, 1, 10.0, 0.0, profile),
            test_row(3, 1, 0.0, 10.0, profile),
        ];
        rows[1].hp = 0.0;
        let (target, target_tests) = direct_chase_target(&rows, &rows[0], 256.0, (0.0, 0.0));
        assert_eq!(target, Some(2), "the dead row is skipped as a target");
        assert_eq!(target_tests, 1, "only the live enemy row is tested");
        let ((push_x, push_y), push_tests) = direct_separation_push(&rows, 0, &rows[0], 32.0);
        assert_eq!(push_tests, 2, "separation tests every other row");
        let (dead_x, dead_y) = separation_push(0.0, 0.0, 1, 32.0, 10.0, 0.0, 2, 32.0);
        let (live_x, live_y) = separation_push(0.0, 0.0, 1, 32.0, 0.0, 10.0, 3, 32.0);
        assert_eq!(push_x.to_bits(), (dead_x + live_x).to_bits());
        assert_eq!(push_y.to_bits(), (dead_y + live_y).to_bits());
    }

    #[test]
    fn tick_snapshot_switches_to_direct_path_at_256_rows() {
        assert_eq!(SWARM_DIRECT_LIMIT, 256);
        for (count, expect_direct) in [(SWARM_DIRECT_LIMIT, true), (SWARM_DIRECT_LIMIT + 1, false)]
        {
            let mut world = EngineWorld::with_seed(7);
            for i in 0..count {
                let x = (i % 16) as f32 * 4.0;
                let y = (i / 16) as f32 * 4.0;
                let local = LocalTransform::from_translation(Vec2::new(x, y));
                world.world_mut().spawn((
                    local,
                    GlobalTransform::from_local(local),
                    OrderSerial((count - i) as u64),
                    Team((i % 2) as u8),
                    SwarmMember {
                        profile: 1,
                        hp: 10.0,
                        cooldown: 0,
                    },
                ));
            }
            let mut scratch = world
                .world_mut()
                .remove_resource::<SwarmScratch>()
                .expect("the scratch resource is present");
            let snapshot = rebuild_tick(world.world_mut(), &mut scratch);
            assert_eq!(snapshot.direct, expect_direct, "row count {count}");
            assert_eq!(scratch.rows.len(), count);
            assert_eq!(snapshot.separation_edge, 0.0);
            if expect_direct {
                assert!(!snapshot.use_flat);
                assert!(scratch.chase.is_empty());
                assert!(scratch.separation.is_empty());
                assert!(scratch.chase_fallback.is_empty());
                assert!(scratch.separation_fallback.is_empty());
            } else {
                assert!(snapshot.use_flat, "the compact fixture fits the flat grids");
                assert_eq!(scratch.chase.len(), 2, "the grid path builds chase grids");
            }
            let mut expected: Vec<(u8, f32, f32, u32)> = Vec::new();
            for row in scratch.rows.iter() {
                match expected
                    .iter_mut()
                    .find(|(team, _, _, _)| *team == row.team)
                {
                    Some((_, sum_x, sum_y, count)) => {
                        *sum_x += row.x;
                        *sum_y += row.y;
                        *count += 1;
                    }
                    None => expected.push((row.team, row.x, row.y, 1)),
                }
            }
            expected.sort_by_key(|(team, _, _, _)| *team);
            let actual: Vec<(u8, f32, f32, u32)> = scratch
                .teams
                .iter()
                .map(|(team, sum)| (*team, sum.sum_x, sum.sum_y, sum.count))
                .collect();
            assert_eq!(actual, expected, "team sums accumulate in canonical order");
            world.world_mut().insert_resource(scratch);
        }
    }

    fn row_signature(rows: &[SwarmRow]) -> Vec<(u64, f32, f32, u8)> {
        rows.iter()
            .map(|row| (row.serial, row.x, row.y, row.team))
            .collect()
    }

    fn build_scratch(rows: &mut [SwarmRow]) -> (SwarmScratch, f32) {
        rows.sort_unstable_by_key(|row| row.serial);
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(flat, "the test fixture fits the flat grids");
        fill_grids(
            rows,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            edge,
        );
        (scratch, edge)
    }

    #[test]
    fn queries_match_brute_force_on_a_crowded_field() {
        let mut fixtures = Vec::with_capacity(600);
        let profile_cycle = [
            test_profile(148.0, 16.0),
            test_profile(256.0, 20.0),
            test_profile(73.0, 0.0),
        ];
        let mut state = 0x1357_9bdfu32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for i in 0..600u64 {
            let serial = (i * 7919) % 1000;
            let team = (i % 2) as u8;
            let x = (next() % 1600) as f32 * 0.5 - 400.0;
            let y = (next() % 1600) as f32 * 0.5 - 400.0;
            let profile = if i % 37 == 0 {
                None
            } else {
                Some(profile_cycle[(i % 3) as usize])
            };
            fixtures.push((serial, team, x, y, profile));
        }
        fixtures.sort_by_key(|fixture| fixture.0);
        let mut rows: Vec<SwarmRow> = fixtures
            .iter()
            .map(|&(serial, team, x, y, profile)| test_row(serial, team, x, y, profile))
            .collect();
        let (scratch, edge) = build_scratch(&mut rows);
        assert!(
            rows.len() > SWARM_DIRECT_LIMIT,
            "the crowded fixture exercises the grid path"
        );
        let mut neighbors = Vec::new();
        let mut targets_found = 0u32;
        let mut pushes_found = 0u32;
        for i in 0..rows.len() {
            let row = rows[i];
            let Some(profile) = fixtures[i].4 else {
                continue;
            };
            let heading = if i % 4 == 0 {
                (0.0, 0.0)
            } else {
                normalize((i % 3) as f32 - 1.0, (i % 5) as f32 - 2.0)
            };
            let (target, _) = chase_target(
                ChaseGrids::Flat(&scratch.chase),
                &rows,
                &row,
                profile.sight,
                scratch.chase_coords[i],
                heading,
            );
            let ((push_x, push_y), coarse_tests) =
                separation_push_coarse(&scratch.separation, &row, scratch.separation_coords[i]);
            let ((again_x, again_y), again_tests) =
                separation_push_coarse(&scratch.separation, &row, scratch.separation_coords[i]);
            let (hash_target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &rows,
                &row,
                profile.sight,
                scratch.chase_coords[i],
                heading,
            );
            let (direct_target, direct_target_tests) =
                direct_chase_target(&rows, &row, profile.sight, heading);
            let ((hash_push_x, hash_push_y), _) = separation_push_for_row(
                &rows,
                &scratch.separation_fallback,
                &mut neighbors,
                i,
                &row,
                profile.separation,
                edge,
            );
            let ((direct_push_x, direct_push_y), direct_push_tests) =
                direct_separation_push(&rows, i, &row, profile.separation);
            let sight2 = profile.sight * profile.sight;
            let mut brute_target = None;
            let mut brute_score = f32::INFINITY;
            let mut brute_enemy_rows = 0u64;
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                if neighbor.team == row.team || neighbor.hp <= 0.0 {
                    continue;
                }
                brute_enemy_rows += 1;
                let dx = neighbor.x - row.x;
                let dy = neighbor.y - row.y;
                let d2 = dx * dx + dy * dy;
                if d2 <= sight2 {
                    let forward = dx * heading.0 + dy * heading.1;
                    let score = d2 * if forward < 0.0 { 1.5 } else { 1.0 };
                    if score < brute_score {
                        brute_score = score;
                        brute_target = Some(j as u32);
                    }
                }
            }
            let mut brute_x = 0.0f32;
            let mut brute_y = 0.0f32;
            if profile.separation > 0.0 {
                for (j, neighbor) in rows.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let (px, py) = separation_push(
                        row.x,
                        row.y,
                        row.serial,
                        profile.separation,
                        neighbor.x,
                        neighbor.y,
                        neighbor.serial,
                        neighbor.separation,
                    );
                    brute_x += px;
                    brute_y += py;
                }
            }
            assert_eq!(target, brute_target, "row {i} target");
            assert_eq!(hash_target, brute_target, "row {i} fallback target");
            assert_eq!(direct_target, brute_target, "row {i} direct target");
            assert_eq!(
                direct_target_tests, brute_enemy_rows,
                "row {i} direct target tests every live enemy row"
            );
            assert_eq!(
                hash_push_x.to_bits(),
                brute_x.to_bits(),
                "row {i} fallback push_x"
            );
            assert_eq!(
                hash_push_y.to_bits(),
                brute_y.to_bits(),
                "row {i} fallback push_y"
            );
            assert_eq!(
                direct_push_x.to_bits(),
                brute_x.to_bits(),
                "row {i} direct push_x"
            );
            assert_eq!(
                direct_push_y.to_bits(),
                brute_y.to_bits(),
                "row {i} direct push_y"
            );
            assert_eq!(
                direct_push_tests,
                if profile.separation > 0.0 {
                    (rows.len() - 1) as u64
                } else {
                    0
                },
                "row {i} direct separation counts other rows only with a radius"
            );
            assert_eq!(
                direct_push_x.to_bits(),
                hash_push_x.to_bits(),
                "row {i} direct and hash separation agree bit for bit"
            );
            assert_eq!(
                direct_push_y.to_bits(),
                hash_push_y.to_bits(),
                "row {i} direct and hash separation agree bit for bit"
            );
            assert_eq!(
                push_x.to_bits(),
                again_x.to_bits(),
                "row {i} coarse push_x repeats bit for bit"
            );
            assert_eq!(
                push_y.to_bits(),
                again_y.to_bits(),
                "row {i} coarse push_y repeats bit for bit"
            );
            assert_eq!(coarse_tests, again_tests, "row {i} coarse tests repeat");
            if profile.separation == 0.0 {
                assert_eq!(coarse_tests, 0, "row {i} zero radius has no tests");
                assert_eq!((push_x, push_y), (0.0, 0.0));
            }
            if target.is_some() {
                targets_found += 1;
            }
            if push_x != 0.0 || push_y != 0.0 {
                pushes_found += 1;
            }
        }
        assert!(targets_found > 0, "the fixture produces targets");
        assert!(pushes_found > 0, "the fixture produces separation pushes");
    }

    #[test]
    fn equidistant_cross_ring_tie_prefers_the_smaller_row() {
        let profile = Some(test_profile(256.0, 0.0));
        let mut rows = vec![
            test_row(1, 1, 192.0, 32.0, profile),
            test_row(2, 1, 63.0, 32.0, profile),
            test_row(3, 0, 127.5, 32.0, profile),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        let (target, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &rows,
            &rows[2],
            256.0,
            scratch.chase_coords[2],
            (0.0, 0.0),
        );
        assert_eq!(
            target,
            Some(0),
            "the smaller row wins the equal-distance tie"
        );
        let (hash_target, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows,
            &rows[2],
            256.0,
            scratch.chase_coords[2],
            (0.0, 0.0),
        );
        assert_eq!(
            hash_target,
            Some(0),
            "the fallback grid keeps the smaller row on the equal-distance tie"
        );
    }

    #[test]
    fn fallback_separation_sums_contributors_in_row_order_across_cells() {
        let profile = Some(test_profile(256.0, 16.0));
        let mut rows = vec![
            test_row(1, 0, 8.0, 8.0, profile),
            test_row(2, 1, 18.0, 18.0, profile),
            test_row(3, 1, -1.0, 5.0, profile),
            test_row(4, 0, 2.0, 10.0, profile),
            test_row(5, 1, 9.0, -1.0, profile),
        ];
        let (scratch, edge) = build_scratch(&mut rows);
        assert_eq!(edge.to_bits(), 16.0f32.to_bits());
        let mut neighbors = Vec::new();
        let mut expected_x = 0.0f32;
        let mut expected_y = 0.0f32;
        for neighbor in &rows[1..] {
            let (px, py) = separation_push(
                rows[0].x,
                rows[0].y,
                rows[0].serial,
                16.0,
                neighbor.x,
                neighbor.y,
                neighbor.serial,
                neighbor.separation,
            );
            assert!(
                px != 0.0 || py != 0.0,
                "every fixture neighbour contributes"
            );
            expected_x += px;
            expected_y += py;
        }
        let ((hash_push_x, hash_push_y), hash_tests) = separation_push_for_row(
            &rows,
            &scratch.separation_fallback,
            &mut neighbors,
            0,
            &rows[0],
            16.0,
            edge,
        );
        assert_eq!(
            hash_tests, 4,
            "every fixture neighbour is tested on the fallback grid"
        );
        let hash_order: Vec<u32> = neighbors.iter().map(|neighbor| neighbor.0).collect();
        assert_eq!(
            hash_order,
            vec![1, 2, 3, 4],
            "fallback contributors are sorted by row"
        );
        assert_eq!(hash_push_x.to_bits(), expected_x.to_bits());
        assert_eq!(hash_push_y.to_bits(), expected_y.to_bits());
    }

    #[test]
    fn coarse_separation_pushes_by_cell_centroid_in_fixed_order() {
        let profile = Some(test_profile(256.0, 200.0));
        let mut rows = vec![
            test_row(1, 0, 150.0, 150.0, profile),
            test_row(2, 1, 170.0, 160.0, profile),
            test_row(3, 0, 250.0, 150.0, profile),
            test_row(4, 1, 150.0, 250.0, profile),
            test_row(5, 0, 260.0, 260.0, profile),
        ];
        let (scratch, edge) = build_scratch(&mut rows);
        assert_eq!(edge.to_bits(), 200.0f32.to_bits());
        assert_eq!(scratch.separation_coords[0], (0, 0));
        let own = scratch.separation.cell(0, 0);
        assert_eq!(own.count, 2, "own cell holds the row and its neighbour");
        assert_eq!(own.sum_x.to_bits(), (150.0f32 + 170.0f32).to_bits());
        assert_eq!(own.sum_y.to_bits(), (150.0f32 + 160.0f32).to_bits());
        let ((push_x, push_y), tests) =
            separation_push_coarse(&scratch.separation, &rows[0], (0, 0));
        assert_eq!(
            tests, 4,
            "four non-empty cells have their distance computed"
        );
        // Non-empty cells in the fixed row-major order: own cell (self
        // removed), right, up, up-right.
        let cells = [
            (170.0f32, 160.0f32),
            (250.0, 150.0),
            (150.0, 250.0),
            (260.0, 260.0),
        ];
        let mut expected_x = 0.0f32;
        let mut expected_y = 0.0f32;
        for (centroid_x, centroid_y) in cells {
            let offset_x = rows[0].x - centroid_x;
            let offset_y = rows[0].y - centroid_y;
            let dist = libm::sqrtf(offset_x * offset_x + offset_y * offset_y);
            let weight = (200.0 - dist) / 200.0;
            expected_x += (offset_x / dist) * weight;
            expected_y += (offset_y / dist) * weight;
        }
        assert_eq!(push_x.to_bits(), expected_x.to_bits());
        assert_eq!(push_y.to_bits(), expected_y.to_bits());
        let ((again_x, again_y), again_tests) =
            separation_push_coarse(&scratch.separation, &rows[0], (0, 0));
        assert_eq!(again_x.to_bits(), push_x.to_bits());
        assert_eq!(again_y.to_bits(), push_y.to_bits());
        assert_eq!(again_tests, tests);
    }

    #[test]
    fn coarse_separation_skips_inactive_coincident_and_far_rows() {
        let active = Some(test_profile(256.0, 100.0));
        let zero = Some(test_profile(256.0, 0.0));
        let mut rows = vec![
            test_row(1, 0, 50.0, 50.0, active),
            test_row(2, 1, 50.0, 50.0, active),
            test_row(3, 0, 80.0, 50.0, zero),
            test_row(4, 1, 80.0, 50.0, None),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        let ((push_x, push_y), tests) =
            separation_push_coarse(&scratch.separation, &rows[0], (0, 0));
        assert_eq!(tests, 1, "the coincident own cell is still examined");
        assert_eq!(
            (push_x, push_y),
            (0.0, 0.0),
            "unresolved and zero-radius rows neither contribute nor split the centroid"
        );
        let ((zero_x, zero_y), zero_tests) =
            separation_push_coarse(&scratch.separation, &rows[2], scratch.separation_coords[2]);
        assert_eq!((zero_x, zero_y), (0.0, 0.0));
        assert_eq!(zero_tests, 0);
        let ((none_x, none_y), none_tests) =
            separation_push_coarse(&scratch.separation, &rows[3], scratch.separation_coords[3]);
        assert_eq!((none_x, none_y), (0.0, 0.0));
        assert_eq!(none_tests, 0);

        let boundary = Some(test_profile(256.0, 10.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, boundary),
            test_row(2, 1, 10.0, 0.0, boundary),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        let ((push_x, push_y), tests) =
            separation_push_coarse(&scratch.separation, &rows[0], scratch.separation_coords[0]);
        assert_eq!(tests, 1);
        assert_eq!(
            (push_x, push_y),
            (0.0, 0.0),
            "a centroid at exactly the separation radius pushes nothing"
        );
        let mut lone = vec![test_row(1, 0, 0.0, 0.0, boundary)];
        let (lone_scratch, _) = build_scratch(&mut lone);
        let ((push_x, push_y), tests) = separation_push_coarse(
            &lone_scratch.separation,
            &lone[0],
            lone_scratch.separation_coords[0],
        );
        assert_eq!(tests, 0, "an isolated row has no non-empty neighbour cell");
        assert_eq!((push_x, push_y), (0.0, 0.0));
    }

    #[test]
    fn coarse_separation_uses_unit_weight_without_count_scaling() {
        let profile = Some(test_profile(256.0, 100.0));
        let mut nine = vec![test_row(1, 0, 50.0, 50.0, profile)];
        for i in 0..9u64 {
            nine.push(test_row(2 + i, 1, 60.0 + i as f32, 50.0, profile));
        }
        let (scratch, _) = build_scratch(&mut nine);
        let ((push_x, push_y), tests) =
            separation_push_coarse(&scratch.separation, &nine[0], (0, 0));
        assert_eq!(tests, 1);
        let mut two = vec![test_row(1, 0, 50.0, 50.0, profile)];
        two.push(test_row(2, 1, 60.0, 50.0, profile));
        two.push(test_row(3, 1, 68.0, 50.0, profile));
        let (two_scratch, _) = build_scratch(&mut two);
        let ((two_x, two_y), two_tests) =
            separation_push_coarse(&two_scratch.separation, &two[0], (0, 0));
        assert_eq!(two_tests, 1);
        let offset_x = -14.0f32;
        let dist = libm::sqrtf(offset_x * offset_x);
        let weight = (100.0f32 - dist) / 100.0;
        let expected = (offset_x / dist) * weight;
        let counted = expected * 9.0f32;
        assert_eq!(push_x.to_bits(), expected.to_bits());
        assert_eq!(push_y, 0.0);
        assert_eq!(two_x.to_bits(), expected.to_bits());
        assert_eq!(two_y, 0.0);
        assert_ne!(
            push_x.to_bits(),
            counted.to_bits(),
            "the push never scales with the cell count"
        );
        assert!(
            push_x.abs() <= weight,
            "one cell contributes at most its unit weight"
        );
    }

    #[test]
    fn mixed_separation_radii_share_the_largest_cell_and_zero_disables() {
        let sep16 = Some(test_profile(200.0, 16.0));
        let sep20 = Some(test_profile(200.0, 20.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, sep16),
            test_row(2, 1, 10.0, 0.0, sep20),
            test_row(3, 0, 19.0, 0.0, sep20),
            test_row(4, 0, -10.0, 5.0, sep16),
            test_row(5, 1, 5.0, 12.0, sep20),
            test_row(6, 0, 0.0, 19.0, None),
            test_row(7, 1, -3.0, -4.0, sep16),
        ];
        let (scratch, edge) = build_scratch(&mut rows);
        assert_eq!(edge.to_bits(), 20.0f32.to_bits());
        let cell = scratch.separation.cell(0, 0);
        assert_eq!(
            cell.count, 4,
            "only resolved positive-radius rows enter the coarse cell"
        );
        assert_eq!(cell.sum_x.to_bits(), 34.0f32.to_bits());
        assert_eq!(cell.sum_y.to_bits(), 12.0f32.to_bits());
        assert_eq!(
            cell.max_sep.to_bits(),
            20.0f32.to_bits(),
            "the cell remembers its largest separation radius"
        );
        let mut neighbors = Vec::new();
        for i in 0..rows.len() {
            let row = rows[i];
            if row.profile_slot == UNRESOLVED_PROFILE {
                continue;
            }
            let ((hash_push_x, hash_push_y), _) = separation_push_for_row(
                &rows,
                &scratch.separation_fallback,
                &mut neighbors,
                i,
                &row,
                row.separation,
                edge,
            );
            let mut expected_x = 0.0f32;
            let mut expected_y = 0.0f32;
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                let (px, py) = separation_push(
                    row.x,
                    row.y,
                    row.serial,
                    row.separation,
                    neighbor.x,
                    neighbor.y,
                    neighbor.serial,
                    neighbor.separation,
                );
                expected_x += px;
                expected_y += py;
            }
            assert_eq!(
                hash_push_x.to_bits(),
                expected_x.to_bits(),
                "row {i} fallback push_x"
            );
            assert_eq!(
                hash_push_y.to_bits(),
                expected_y.to_bits(),
                "row {i} fallback push_y"
            );
        }

        let zero = Some(test_profile(200.0, 0.0));
        let mut zero_rows = vec![
            test_row(1, 0, 0.0, 0.0, zero),
            test_row(2, 1, 10.0, 0.0, zero),
            test_row(3, 0, -5.0, 7.0, None),
        ];
        let (zero_scratch, zero_edge) = build_scratch(&mut zero_rows);
        assert_eq!(zero_edge.to_bits(), 0.0f32.to_bits());
        assert!(
            zero_scratch.separation.is_empty(),
            "no separation grid is built when every separation is zero"
        );
        let ((push_x, push_y), tests) =
            separation_push_coarse(&zero_scratch.separation, &zero_rows[0], (0, 0));
        assert_eq!(push_x.to_bits(), 0.0f32.to_bits());
        assert_eq!(push_y.to_bits(), 0.0f32.to_bits());
        assert_eq!(tests, 0);
        let ((hash_push_x, hash_push_y), hash_tests) = separation_push_for_row(
            &zero_rows,
            &zero_scratch.separation_fallback,
            &mut neighbors,
            0,
            &zero_rows[0],
            0.0,
            zero_edge,
        );
        assert_eq!(hash_push_x.to_bits(), 0.0f32.to_bits());
        assert_eq!(hash_push_y.to_bits(), 0.0f32.to_bits());
        assert_eq!(hash_tests, 0);
    }

    #[test]
    fn separation_coord_clamps_and_floors_negative_fractional_values() {
        assert_eq!(separation_coord(f32::MAX, 16.0), CELL_LIMIT);
        assert_eq!(separation_coord(f32::MIN, 16.0), -CELL_LIMIT);
        assert_eq!(separation_coord(0.0, 16.0), 0);
        assert_eq!(separation_coord(15.9, 16.0), 0);
        assert_eq!(separation_coord(16.0, 16.0), 1);
        assert_eq!(separation_coord(-0.1, 16.0), -1);
        assert_eq!(separation_coord(-16.0, 16.0), -1);
        assert_eq!(separation_coord(-16.1, 16.0), -2);
        assert_eq!(separation_coord(f32::MAX, 0.001), CELL_LIMIT);
        assert_eq!(separation_coord(f32::MIN, 0.001), -CELL_LIMIT);
        assert_eq!(separation_coord(0.0, 0.001), 0);
        assert_eq!(separation_coord(0.001, 0.001), 1);
        assert_eq!(separation_coord(-0.001, 0.001), -1);
        assert_eq!(separation_coord(-1.0e-6, 0.001), -1);
    }

    #[test]
    fn chase_compares_every_other_team_value() {
        let profile = test_profile(256.0, 0.0);
        let mut rows = vec![
            test_row(1, 2, 0.0, 0.0, Some(profile)),
            test_row(2, 0, 0.0, 10.0, Some(profile)),
            test_row(3, 1, 10.0, 0.0, Some(profile)),
            test_row(4, 0, 100.0, 0.0, Some(profile)),
            test_row(5, 0, 0.0, -10.0, Some(profile)),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        assert_eq!(
            scratch
                .chase
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "chase grids are sorted by team value"
        );
        assert_eq!(
            scratch
                .chase_fallback
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "fallback chase grids are sorted by team value"
        );
        let mut targets = Vec::new();
        let mut hash_targets = Vec::new();
        let sight = profile.sight;
        for i in 0..rows.len() {
            let row = rows[i];
            let (target, _) = chase_target(
                ChaseGrids::Flat(&scratch.chase),
                &rows,
                &row,
                sight,
                scratch.chase_coords[i],
                (0.0, 0.0),
            );
            let (hash_target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &rows,
                &row,
                sight,
                scratch.chase_coords[i],
                (0.0, 0.0),
            );
            let sight2 = sight * sight;
            let mut brute_target = None;
            let mut brute_d2 = f32::INFINITY;
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                let dx = row.x - neighbor.x;
                let dy = row.y - neighbor.y;
                let d2 = dx * dx + dy * dy;
                if neighbor.team != row.team && d2 <= sight2 && d2 < brute_d2 {
                    brute_d2 = d2;
                    brute_target = Some(j as u32);
                }
            }
            assert_eq!(target, brute_target, "row {i} target");
            assert_eq!(hash_target, brute_target, "row {i} fallback target");
            targets.push(target);
            hash_targets.push(hash_target);
        }
        assert_eq!(targets[0], Some(1), "team 2 ties reach row 1 first");
        assert_eq!(targets[4], Some(0), "team 0 reaches team 2 at row 0");
        assert_eq!(
            hash_targets[0],
            Some(1),
            "fallback team 2 ties reach row 1 first"
        );
        assert_eq!(
            hash_targets[4],
            Some(0),
            "fallback team 0 reaches team 2 at row 0"
        );
    }

    #[test]
    fn chase_does_not_stop_before_f32_distance_underflow() {
        let profile = Some(test_profile(256.0, 0.0));
        let mut rows = vec![
            test_row(1, 1, -1.0e-24, 1.0e-24, profile),
            test_row(2, 1, 2.0e-24, 1.0e-24, profile),
            test_row(3, 0, 1.0e-24, 1.0e-24, profile),
        ];
        let (scratch, _) = build_scratch(&mut rows);
        let (target, _) = chase_target(
            ChaseGrids::Flat(&scratch.chase),
            &rows,
            &rows[2],
            256.0,
            scratch.chase_coords[2],
            (0.0, 0.0),
        );
        assert_eq!(target, Some(0), "the equal zero-distance tie goes to row 0");
        let (hash_target, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows,
            &rows[2],
            256.0,
            scratch.chase_coords[2],
            (0.0, 0.0),
        );
        assert_eq!(
            hash_target,
            Some(0),
            "the fallback equal zero-distance tie goes to row 0"
        );
    }

    #[test]
    fn separation_grid_keeps_a_minimum_cell_edge() {
        let profile = Some(test_profile(256.0, 1.0e-25));
        let mut rows = vec![
            test_row(1, 1, -1.0e-25, 1.0e-25, profile),
            test_row(2, 0, 1.0e-25, 1.0e-25, profile),
        ];
        let (scratch, edge) = build_scratch(&mut rows);
        assert_eq!(edge.to_bits(), MIN_SEPARATION_EDGE.to_bits());
        let mut neighbors = Vec::new();
        let (expected_x, expected_y) = separation_push(
            rows[1].x,
            rows[1].y,
            rows[1].serial,
            1.0e-25,
            rows[0].x,
            rows[0].y,
            rows[0].serial,
            rows[0].separation,
        );
        let ((hash_push_x, hash_push_y), _) = separation_push_for_row(
            &rows,
            &scratch.separation_fallback,
            &mut neighbors,
            1,
            &rows[1],
            1.0e-25,
            edge,
        );
        assert_eq!(hash_push_x.to_bits(), expected_x.to_bits());
        assert_eq!(hash_push_y.to_bits(), expected_y.to_bits());
        assert_eq!((hash_push_x, hash_push_y), (1.0, 0.0));
        let ((push_x, push_y), tests) =
            separation_push_coarse(&scratch.separation, &rows[1], scratch.separation_coords[1]);
        assert_eq!(tests, 1, "the neighbour cell distance is examined");
        assert_eq!(
            (push_x, push_y),
            (0.0, 0.0),
            "a centroid distance that underflows to zero is skipped"
        );
    }

    #[test]
    fn over_budget_bounding_box_uses_the_hash_fallback_and_matches_brute_force() {
        let profile_cycle = [
            test_profile(256.0, 16.0),
            test_profile(148.0, 20.0),
            test_profile(192.0, 0.0),
        ];
        let row_profiles = [
            Some(profile_cycle[0]),
            Some(profile_cycle[1]),
            Some(profile_cycle[2]),
            None,
            Some(profile_cycle[0]),
            Some(profile_cycle[1]),
            Some(profile_cycle[0]),
            Some(profile_cycle[1]),
            Some(profile_cycle[0]),
            Some(profile_cycle[1]),
        ];
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, Some(profile_cycle[0])),
            test_row(2, 0, 10.0, 0.0, Some(profile_cycle[1])),
            test_row(3, 0, 0.0, 10.0, Some(profile_cycle[2])),
            test_row(4, 0, 10.0, 10.0, None),
            test_row(5, 1, 0.0, 20.0, Some(profile_cycle[0])),
            test_row(6, 1, 10.0, 20.0, Some(profile_cycle[1])),
            test_row(7, 0, 1_000_000.0, 0.0, Some(profile_cycle[0])),
            test_row(8, 0, 1_000_010.0, 0.0, Some(profile_cycle[1])),
            test_row(9, 1, 1_000_000.0, 20.0, Some(profile_cycle[0])),
            test_row(10, 1, 1_000_010.0, 20.0, Some(profile_cycle[1])),
        ];
        rows.sort_unstable_by_key(|row| row.serial);
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(
            !flat,
            "a bounding box over the cell budget selects the hash fallback"
        );
        assert!(
            scratch.chase_fallback.len() >= 2,
            "fallback chase grids exist"
        );
        let mut neighbors = Vec::new();
        for i in 0..rows.len() {
            let row = rows[i];
            let Some(profile) = row_profiles[i] else {
                continue;
            };
            let (target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &rows,
                &row,
                profile.sight,
                scratch.chase_coords[i],
                (0.0, 0.0),
            );
            let ((push_x, push_y), _) = separation_push_for_row(
                &rows,
                &scratch.separation_fallback,
                &mut neighbors,
                i,
                &row,
                profile.separation,
                edge,
            );
            let sight2 = profile.sight * profile.sight;
            let mut brute_target = None;
            let mut brute_d2 = f32::INFINITY;
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                let dx = row.x - neighbor.x;
                let dy = row.y - neighbor.y;
                let d2 = dx * dx + dy * dy;
                if neighbor.team != row.team && d2 <= sight2 && d2 < brute_d2 {
                    brute_d2 = d2;
                    brute_target = Some(j as u32);
                }
            }
            let mut brute_x = 0.0f32;
            let mut brute_y = 0.0f32;
            if profile.separation > 0.0 {
                for (j, neighbor) in rows.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let (px, py) = separation_push(
                        row.x,
                        row.y,
                        row.serial,
                        profile.separation,
                        neighbor.x,
                        neighbor.y,
                        neighbor.serial,
                        neighbor.separation,
                    );
                    brute_x += px;
                    brute_y += py;
                }
            }
            assert_eq!(target, brute_target, "row {i} target");
            assert_eq!(push_x.to_bits(), brute_x.to_bits(), "row {i} push_x");
            assert_eq!(push_y.to_bits(), brute_y.to_bits(), "row {i} push_y");
        }
    }

    #[test]
    fn coarse_grid_over_budget_falls_back_to_exact_separation() {
        let profile = Some(test_profile(256.0, 16.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, profile),
            test_row(2, 0, 10.0, 0.0, profile),
            test_row(3, 0, 4000.0, 4000.0, profile),
        ];
        rows.sort_unstable_by_key(|row| row.serial);
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(
            !flat,
            "the coarse grid bounding box selects the exact hash fallback"
        );
        assert!(
            scratch.separation.is_empty(),
            "the unused coarse grid stays empty on the fallback path"
        );
        let mut neighbors = Vec::new();
        let row = rows[0];
        let ((push_x, push_y), _) = separation_push_for_row(
            &rows,
            &scratch.separation_fallback,
            &mut neighbors,
            0,
            &row,
            16.0,
            edge,
        );
        let (expected_x, expected_y) = separation_push(
            row.x,
            row.y,
            row.serial,
            16.0,
            rows[1].x,
            rows[1].y,
            rows[1].serial,
            rows[1].separation,
        );
        assert_eq!(push_x.to_bits(), expected_x.to_bits());
        assert_eq!(push_y.to_bits(), expected_y.to_bits());
    }

    #[test]
    fn order_rows_by_serial_matches_direct_sort_and_keeps_equal_serials_in_order() {
        let mut rows = vec![
            test_row(30, 0, 30.0, 0.0, None),
            test_row(10, 0, 10.0, 0.0, None),
            test_row(20, 0, 20.0, 0.0, None),
            test_row(5, 0, 5.0, 0.0, None),
        ];
        let mut direct = rows.clone();
        direct.sort_by_key(|row| row.serial);
        let mut order = Vec::new();
        let mut positions = Vec::new();
        let mut sort_buffer = Vec::new();
        let mut counts = Vec::new();
        let mut row_buffer = Vec::new();
        order_rows_by_serial(
            &mut rows,
            &mut order,
            &mut positions,
            &mut sort_buffer,
            &mut counts,
            &mut row_buffer,
        );
        let actual: Vec<(u64, f32)> = rows.iter().map(|row| (row.serial, row.x)).collect();
        let expected: Vec<(u64, f32)> = direct.iter().map(|row| (row.serial, row.x)).collect();
        assert_eq!(actual, expected, "out-of-place rows match a direct sort");

        let mut duplicates = vec![
            test_row(5, 0, 1.0, 0.0, None),
            test_row(3, 0, 2.0, 0.0, None),
            test_row(5, 0, 3.0, 0.0, None),
            test_row(4, 0, 4.0, 0.0, None),
            test_row(5, 0, 5.0, 0.0, None),
        ];
        order_rows_by_serial(
            &mut duplicates,
            &mut order,
            &mut positions,
            &mut sort_buffer,
            &mut counts,
            &mut row_buffer,
        );
        let serials: Vec<u64> = duplicates.iter().map(|row| row.serial).collect();
        let xs: Vec<f32> = duplicates.iter().map(|row| row.x).collect();
        assert_eq!(serials, vec![3, 4, 5, 5, 5]);
        assert_eq!(
            xs,
            vec![2.0, 4.0, 1.0, 3.0, 5.0],
            "equal serials keep their incoming order"
        );

        let mut high = vec![
            test_row((3u64 << 56) | 7, 0, 30.0, 0.0, None),
            test_row((1u64 << 56) | 7, 0, 10.0, 0.0, None),
            test_row((4u64 << 56) | 7, 0, 40.0, 0.0, None),
            test_row((2u64 << 56) | 7, 0, 20.0, 0.0, None),
            test_row(7, 0, 0.0, 0.0, None),
        ];
        order_rows_by_serial(
            &mut high,
            &mut order,
            &mut positions,
            &mut sort_buffer,
            &mut counts,
            &mut row_buffer,
        );
        let high_serials: Vec<u64> = high.iter().map(|row| row.serial).collect();
        let high_xs: Vec<f32> = high.iter().map(|row| row.x).collect();
        assert_eq!(
            high_serials,
            vec![
                7,
                (1u64 << 56) | 7,
                (2u64 << 56) | 7,
                (3u64 << 56) | 7,
                (4u64 << 56) | 7,
            ]
        );
        assert_eq!(high_xs, vec![0.0, 10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn counting_sort_fast_path_matches_radix_for_dense_holes_and_duplicates() {
        let cases = vec![
            vec![
                test_row(4, 0, 40.0, 0.0, None),
                test_row(2, 0, 20.0, 0.0, None),
                test_row(5, 0, 50.0, 0.0, None),
                test_row(1, 0, 10.0, 0.0, None),
                test_row(3, 0, 30.0, 0.0, None),
            ],
            vec![
                test_row(100, 1, 1.0, 0.0, None),
                test_row(5, 0, 2.0, 0.0, None),
                test_row(50, 2, 3.0, 0.0, None),
                test_row(1, 0, 4.0, 0.0, None),
                test_row(77, 1, 5.0, 0.0, None),
            ],
            vec![
                test_row(5, 0, 1.0, 0.0, None),
                test_row(3, 0, 2.0, 0.0, None),
                test_row(5, 1, 3.0, 0.0, None),
                test_row(4, 0, 4.0, 0.0, None),
                test_row(5, 2, 5.0, 0.0, None),
            ],
        ];
        for input in cases {
            let mut expected_rows = input.clone();
            expected_rows.sort_by_key(|row| row.serial);
            let expected = row_signature(&expected_rows);

            let mut radix_rows = input.clone();
            let mut radix_order = Vec::new();
            let mut radix_positions = Vec::new();
            let mut radix_buffer = Vec::new();
            order_rows_by_serial_radix(
                &mut radix_rows,
                &mut radix_order,
                &mut radix_positions,
                &mut radix_buffer,
            );
            assert_eq!(row_signature(&radix_rows), expected);

            let mut rows = input.clone();
            let mut order = Vec::new();
            let mut positions = Vec::new();
            let mut buffer = Vec::new();
            let mut counts = Vec::new();
            let mut row_buffer = Vec::new();
            order_rows_by_serial(
                &mut rows,
                &mut order,
                &mut positions,
                &mut buffer,
                &mut counts,
                &mut row_buffer,
            );
            assert_eq!(row_signature(&rows), expected);
            assert_eq!(row_signature(&rows), row_signature(&radix_rows));
            let min = input.iter().map(|row| row.serial).min().unwrap();
            let max = input.iter().map(|row| row.serial).max().unwrap();
            assert_eq!(
                counts.len(),
                (max - min + 1) as usize,
                "dense serial range takes the counting fast path"
            );
        }
    }

    #[test]
    fn counting_sort_fast_path_matches_radix_on_empty_single_and_sparse_rows() {
        let empty: Vec<SwarmRow> = Vec::new();
        let single = vec![test_row(42, 0, 1.0, 2.0, None)];
        for input in [empty, single] {
            let mut rows = input.clone();
            let mut order = Vec::new();
            let mut positions = Vec::new();
            let mut buffer = Vec::new();
            let mut counts = Vec::new();
            let mut row_buffer = Vec::new();
            order_rows_by_serial(
                &mut rows,
                &mut order,
                &mut positions,
                &mut buffer,
                &mut counts,
                &mut row_buffer,
            );
            assert_eq!(row_signature(&rows), row_signature(&input));
            assert!(counts.is_empty(), "edge sizes keep the radix path");
        }

        let sparse_inputs = vec![
            vec![
                test_row(12_345_678, 0, 3.0, 0.0, None),
                test_row(0, 0, 1.0, 0.0, None),
                test_row(1, 0, 2.0, 0.0, None),
            ],
            vec![
                test_row(u64::MAX, 0, 2.0, 0.0, None),
                test_row(0, 0, 1.0, 0.0, None),
                test_row(5, 0, 3.0, 0.0, None),
            ],
        ];
        for input in sparse_inputs {
            let mut rows = input.clone();
            let mut order = Vec::new();
            let mut positions = Vec::new();
            let mut buffer = Vec::new();
            let mut counts = Vec::new();
            let mut row_buffer = Vec::new();
            order_rows_by_serial(
                &mut rows,
                &mut order,
                &mut positions,
                &mut buffer,
                &mut counts,
                &mut row_buffer,
            );
            let mut expected_rows = input.clone();
            expected_rows.sort_by_key(|row| row.serial);
            assert_eq!(row_signature(&rows), row_signature(&expected_rows));
            assert!(
                counts.is_empty(),
                "sparse serial range falls back to radix sorting"
            );
        }
    }

    #[test]
    fn merged_flat_grids_match_expected_teams_entries_and_density() {
        let profile32 = Some(test_profile(100.0, 32.0));
        let profile20 = Some(test_profile(100.0, 20.0));
        let profile0 = Some(test_profile(100.0, 0.0));
        let rows = vec![
            test_row(1, 0, 1.0, 2.0, profile32),
            test_row(2, 0, 3.0, 4.0, profile32),
            test_row(3, 0, 5.0, 6.0, profile32),
            test_row(4, 1, 7.0, 8.0, None),
            test_row(5, 1, 9.0, 10.0, profile0),
            test_row(6, 2, 1.0, 2.0, profile32),
            test_row(7, 2, 130.0, 2.0, profile32),
            test_row(8, 0, 65.0, 2.0, profile20),
        ];
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(flat);
        assert_eq!(edge.to_bits(), 32.0f32.to_bits());

        let team_table: Vec<(u8, f32, f32, u32)> = scratch
            .teams
            .iter()
            .map(|(team, sum)| (*team, sum.sum_x, sum.sum_y, sum.count))
            .collect();
        assert_eq!(
            team_table,
            vec![(0, 74.0, 14.0, 4), (1, 16.0, 18.0, 2), (2, 131.0, 4.0, 2)]
        );
        assert_eq!(
            scratch
                .chase
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert!(scratch.chase_fallback.is_empty());
        assert!(scratch.separation_fallback.is_empty());

        let entries = |grid: &FlatGrid, cx: i64, cy: i64| -> Vec<(f32, f32, u32)> {
            grid.cell_entries(cx, cy)
                .iter()
                .map(|entry| (entry.x, entry.y, entry.row))
                .collect()
        };

        let team0 = &scratch.chase[0].1;
        assert_eq!((team0.x0, team0.y0, team0.w, team0.h), (0, 0, 2, 1));
        assert_eq!(team0.starts.as_slice(), &[0, 3, 4]);
        assert_eq!(
            entries(team0, 0, 0),
            vec![(1.0, 2.0, 0), (3.0, 4.0, 1), (5.0, 6.0, 2)]
        );
        assert_eq!(entries(team0, 1, 0), vec![(65.0, 2.0, 7)]);
        assert!(entries(team0, 9, 9).is_empty());

        let team1 = &scratch.chase[1].1;
        assert_eq!((team1.x0, team1.y0, team1.w, team1.h), (0, 0, 1, 1));
        assert_eq!(team1.starts.as_slice(), &[0, 2]);
        assert_eq!(entries(team1, 0, 0), vec![(7.0, 8.0, 3), (9.0, 10.0, 4)]);

        let team2 = &scratch.chase[2].1;
        assert_eq!((team2.x0, team2.y0, team2.w, team2.h), (0, 0, 3, 1));
        assert_eq!(team2.starts.as_slice(), &[0, 1, 1, 2]);
        assert_eq!(entries(team2, 0, 0), vec![(1.0, 2.0, 5)]);
        assert!(entries(team2, 1, 0).is_empty());
        assert_eq!(entries(team2, 2, 0), vec![(130.0, 2.0, 6)]);

        assert_eq!(
            scratch.separation_coords,
            vec![
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                (4, 0),
                (2, 0)
            ]
        );
        let separation = &scratch.separation;
        assert_eq!(
            (separation.x0, separation.y0, separation.w, separation.h),
            (0, 0, 5, 1)
        );
        let own = separation.cell(0, 0);
        assert_eq!(own.count, 4);
        assert_eq!(own.sum_x.to_bits(), 10.0f32.to_bits());
        assert_eq!(own.sum_y.to_bits(), 14.0f32.to_bits());
        let right = separation.cell(4, 0);
        assert_eq!(right.count, 1);
        assert_eq!(right.sum_x.to_bits(), 130.0f32.to_bits());
        assert_eq!(right.sum_y.to_bits(), 2.0f32.to_bits());
        let middle = separation.cell(2, 0);
        assert_eq!(middle.count, 1);
        assert_eq!(middle.sum_x.to_bits(), 65.0f32.to_bits());
        assert_eq!(middle.sum_y.to_bits(), 2.0f32.to_bits());
    }

    #[test]
    fn zero_separation_edge_keeps_chase_grids_and_team_sums_without_density() {
        let zero_profile = Some(test_profile(100.0, 0.0));
        let rows = vec![
            test_row(1, 0, 0.0, 0.0, zero_profile),
            test_row(2, 0, 0.0, 0.0, None),
            test_row(3, 2, 128.0, 0.0, zero_profile),
        ];
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(flat);
        assert_eq!(edge.to_bits(), 0.0f32.to_bits());
        assert!(scratch.separation.is_empty());
        assert!(scratch.separation_coords.is_empty());
        let team_table: Vec<(u8, f32, f32, u32)> = scratch
            .teams
            .iter()
            .map(|(team, sum)| (*team, sum.sum_x, sum.sum_y, sum.count))
            .collect();
        assert_eq!(team_table, vec![(0, 0.0, 0.0, 2), (2, 128.0, 0.0, 1)]);
        assert_eq!(
            scratch
                .chase
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
        let team0 = &scratch.chase[0].1;
        assert_eq!((team0.x0, team0.y0, team0.w, team0.h), (0, 0, 1, 1));
        assert_eq!(team0.starts.as_slice(), &[0, 2]);
        let team2 = &scratch.chase[1].1;
        assert_eq!((team2.x0, team2.y0, team2.w, team2.h), (2, 0, 1, 1));
        assert_eq!(
            team2
                .cell_entries(2, 0)
                .iter()
                .map(|entry| (entry.x, entry.y, entry.row))
                .collect::<Vec<_>>(),
            vec![(128.0, 0.0, 2)]
        );
    }

    #[test]
    fn merged_density_and_team_sums_keep_canonical_accumulation_order() {
        let sep = Some(test_profile(100.0, 32.0));
        let small = 0.6e-6f32;
        let large = 31.0f32;
        let rows = vec![
            test_row(1, 0, small, 0.0, sep),
            test_row(2, 0, small, 0.0, sep),
            test_row(3, 0, large, 0.0, sep),
        ];
        let mut canonical = 0.0f32;
        for value in [small, small, large] {
            canonical += value;
        }
        let mut reversed = 0.0f32;
        for value in [large, small, small] {
            reversed += value;
        }
        assert_ne!(
            canonical.to_bits(),
            reversed.to_bits(),
            "the fixture distinguishes accumulation order"
        );

        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(flat);
        assert_eq!(edge.to_bits(), 32.0f32.to_bits());
        let cell = scratch.separation.cell(0, 0);
        assert_eq!(cell.count, 3);
        assert_eq!(cell.sum_x.to_bits(), canonical.to_bits());
        assert_eq!(cell.sum_y.to_bits(), 0.0f32.to_bits());
        let (team, sum) = scratch.teams[0];
        assert_eq!(team, 0);
        assert_eq!(sum.count, 3);
        assert_eq!(sum.sum_x.to_bits(), canonical.to_bits());
        assert_eq!(sum.sum_y.to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn over_budget_team_bbox_falls_back_to_hash_grids_with_expected_contents() {
        let sep16 = Some(test_profile(100.0, 16.0));
        let zero = Some(test_profile(100.0, 0.0));
        let rows = vec![
            test_row(1, 0, 0.0, 0.0, sep16),
            test_row(2, 0, 10.0, 0.0, zero),
            test_row(3, 1, 1_000_000.0, 0.0, None),
            test_row(4, 1, 0.0, 0.0, None),
            test_row(5, 2, 0.0, 0.0, sep16),
            test_row(6, 2, 10.0, 0.0, sep16),
            test_row(7, 0, 0.0, 10.0, sep16),
        ];
        let mut scratch = SwarmScratch::default();
        scratch.begin_tick();
        let (edge, flat) = build_grids(
            &rows,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
            &mut scratch.teams,
            &mut scratch.team_boxes,
        );
        assert!(!flat);
        assert_eq!(edge.to_bits(), 16.0f32.to_bits());
        assert!(scratch.separation.is_empty());
        assert_eq!(
            scratch
                .chase
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(scratch.chase_coords[2], (15625, 0));
        assert_eq!(
            scratch.separation_coords,
            vec![(0, 0), (0, 0), (31250, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
        );
        let team_table: Vec<(u8, f32, f32, u32)> = scratch
            .teams
            .iter()
            .map(|(team, sum)| (*team, sum.sum_x, sum.sum_y, sum.count))
            .collect();
        assert_eq!(
            team_table,
            vec![
                (0, 10.0, 10.0, 3),
                (1, 1_000_000.0, 0.0, 2),
                (2, 10.0, 0.0, 2)
            ]
        );
        assert_eq!(
            scratch
                .chase_fallback
                .iter()
                .map(|(team, _)| *team)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let flat_team0 = &scratch.chase[0].1;
        assert_eq!(
            (flat_team0.x0, flat_team0.y0, flat_team0.w, flat_team0.h),
            (0, 0, 1, 1)
        );
        assert_eq!(flat_team0.starts.as_slice(), &[0, 3]);
        assert_eq!(
            flat_team0
                .cell_entries(0, 0)
                .iter()
                .map(|entry| (entry.x, entry.y, entry.row))
                .collect::<Vec<_>>(),
            vec![(0.0, 0.0, 0), (10.0, 0.0, 1), (0.0, 10.0, 6)]
        );
        let flat_team1 = &scratch.chase[1].1;
        assert_eq!((flat_team1.w, flat_team1.h), (0, 0));
        assert!(flat_team1.starts.is_empty());
        assert!(flat_team1.entries.is_empty());
        let flat_team2 = &scratch.chase[2].1;
        assert_eq!(
            (flat_team2.x0, flat_team2.y0, flat_team2.w, flat_team2.h),
            (0, 0, 1, 1)
        );
        assert_eq!(flat_team2.starts.as_slice(), &[0, 2]);
        assert_eq!(
            flat_team2
                .cell_entries(0, 0)
                .iter()
                .map(|entry| (entry.x, entry.y, entry.row))
                .collect::<Vec<_>>(),
            vec![(0.0, 0.0, 4), (10.0, 0.0, 5)]
        );

        let bucket = |table: &CellMap<BucketEntry>, cell: (i64, i64)| -> Vec<(f32, f32, u32)> {
            table
                .get(&cell)
                .map(|entries| {
                    entries
                        .iter()
                        .map(|entry| (entry.x, entry.y, entry.row))
                        .collect()
                })
                .unwrap_or_default()
        };
        assert_eq!(
            bucket(&scratch.chase_fallback[0].1, (0, 0)),
            vec![(0.0, 0.0, 0), (10.0, 0.0, 1), (0.0, 10.0, 6)]
        );
        assert_eq!(
            bucket(&scratch.chase_fallback[1].1, (0, 0)),
            vec![(0.0, 0.0, 3)]
        );
        assert_eq!(
            bucket(&scratch.chase_fallback[1].1, (15625, 0)),
            vec![(1_000_000.0, 0.0, 2)]
        );
        assert_eq!(
            bucket(&scratch.chase_fallback[2].1, (0, 0)),
            vec![(0.0, 0.0, 4), (10.0, 0.0, 5)]
        );
        assert_eq!(
            bucket(&scratch.separation_fallback, (0, 0)),
            vec![
                (0.0, 0.0, 0),
                (10.0, 0.0, 1),
                (0.0, 0.0, 3),
                (0.0, 0.0, 4),
                (10.0, 0.0, 5),
                (0.0, 10.0, 6)
            ]
        );
        assert_eq!(
            bucket(&scratch.separation_fallback, (62500, 0)),
            vec![(1_000_000.0, 0.0, 2)]
        );
    }

    #[test]
    fn swarm_events_reject_the_newest_and_count_drops() {
        let mut events = SwarmEvents::default();
        assert!(events.is_empty());
        for i in 0..SWARM_EVENT_CAPACITY {
            let event = SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: i as f32,
                y: 0.0,
                amount: i as f32,
                team: 0,
                profile: 1,
            };
            assert!(events.push(event), "slot {i} is free");
        }
        assert_eq!(events.len(), SWARM_EVENT_CAPACITY);
        let newest = SwarmEvent {
            kind: SwarmEventKind::Death,
            x: -1.0,
            y: -1.0,
            amount: 0.0,
            team: 1,
            profile: 2,
        };
        assert!(!events.push(newest));
        assert!(!events.push(newest));
        assert_eq!(events.len(), SWARM_EVENT_CAPACITY);
        let (drained, dropped) = events.drain();
        assert_eq!(drained.len(), SWARM_EVENT_CAPACITY);
        assert_eq!(dropped, 2);
        assert_eq!(drained[0].amount, 0.0);
        assert_eq!(drained[SWARM_EVENT_CAPACITY - 1].amount, 8191.0);
        assert_eq!(events.drain(), (Vec::new(), 0));
    }

    #[test]
    fn swarm_event_log_page_limit_truncates_and_clamps() {
        let world = EngineWorld::with_seed(1);
        let mut log = SwarmEventLog::default();
        for index in 0..5u32 {
            log.push(SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: index as f32,
                y: 0.0,
                amount: 1.0,
                team: 0,
                profile: 1,
            });
        }
        let full = log.page(world.world(), None, SWARM_EVENT_PAGE_SIZE);
        assert_eq!(full.events.len(), 5);
        assert_eq!(full.next, 6);
        assert_eq!(full.dropped, 0);

        let limited = log.page(world.world(), None, clamp_event_limit(Some(2)));
        assert_eq!(limited.events.len(), 2);
        assert_eq!(limited.events[0].x, 0.0);
        assert_eq!(limited.events[1].x, 1.0);
        assert_eq!(limited.next, 3, "next points at the truncation point");
        assert_eq!(limited.dropped, 0);

        assert_eq!(clamp_event_limit(None), SWARM_EVENT_PAGE_SIZE);
        assert_eq!(clamp_event_limit(Some(0)), 1);
        assert_eq!(clamp_event_limit(Some(-4)), 1);
        assert_eq!(clamp_event_limit(Some(1)), 1);
        assert_eq!(
            clamp_event_limit(Some(SWARM_EVENT_PAGE_SIZE as i64)),
            SWARM_EVENT_PAGE_SIZE
        );
        assert_eq!(clamp_event_limit(Some(10_000)), SWARM_EVENT_PAGE_SIZE);
        let clamped_low = log.page(world.world(), None, clamp_event_limit(Some(0)));
        assert_eq!(clamped_low.events.len(), 1);
        assert_eq!(clamped_low.next, 2);
        let clamped_high = log.page(world.world(), None, clamp_event_limit(Some(10_000)));
        assert_eq!(clamped_high.events.len(), 5);
        assert_eq!(clamped_high.next, 6);

        let mut log = SwarmEventLog::default();
        for index in 0..(SWARM_EVENT_CAPACITY + 8) {
            log.push(SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: index as f32,
                y: 0.0,
                amount: 1.0,
                team: 0,
                profile: 1,
            });
        }
        let dropped = log.page(world.world(), Some(1), 4);
        assert_eq!(dropped.events.len(), 4);
        assert_eq!(dropped.dropped, 8, "dropped stays the overwritten prefix");
        assert_eq!(dropped.next, 13);
        assert_eq!(dropped.events[0].x, 8.0);
        let no_drop = log.page(world.world(), Some(10), 3);
        assert_eq!(no_drop.events.len(), 3);
        assert_eq!(no_drop.dropped, 0);
        assert_eq!(no_drop.next, 13);
    }

    #[test]
    fn swarm_event_page_limited_none_matches_the_full_page() {
        let mut world = EngineWorld::with_seed(1);
        for index in 0..3u32 {
            queue_swarm_event(
                world.world_mut(),
                SwarmEvent {
                    kind: SwarmEventKind::Damage,
                    x: index as f32,
                    y: 0.0,
                    amount: 1.0,
                    team: 0,
                    profile: 1,
                },
            );
        }
        let full = world.swarm_event_page(None);
        assert_eq!(full.events.len(), 3);
        assert_eq!(
            world.swarm_event_page_limited(None, None),
            full,
            "an omitted limit asks for the full page"
        );
        let limited = world.swarm_event_page_limited(None, Some(2));
        assert_eq!(limited.events.len(), 2);
        assert_eq!(limited.next, 3);
        assert_eq!(limited.dropped, full.dropped);
    }

    #[test]
    fn take_swarm_meters_resets_counters_and_keeps_latest_readings() {
        let mut world = EngineWorld::with_seed(3);
        assert_eq!(world.take_swarm_meters(), SwarmMeters::default());
        world.world_mut().insert_resource(SwarmMeters {
            beats: 3,
            live: 7,
            unresolved: 2,
            candidate_tests: 11,
            dropped: 5,
        });
        assert_eq!(
            world.take_swarm_meters(),
            SwarmMeters {
                beats: 3,
                live: 7,
                unresolved: 2,
                candidate_tests: 11,
                dropped: 5,
            }
        );
        assert_eq!(
            world.take_swarm_meters(),
            SwarmMeters {
                beats: 0,
                live: 7,
                unresolved: 2,
                candidate_tests: 0,
                dropped: 0,
            }
        );
    }

    #[test]
    fn take_swarm_work_meters_counts_rebuilds_rows_and_phase_rows() {
        let mut world = EngineWorld::with_seed(3);
        let profile = SwarmProfile {
            speed: 0.0,
            damage: 0.0,
            reach: 0.0,
            separation: 0.0,
            ..SwarmProfile::DEFAULT
        };
        world.world_mut().spawn((OrderSerial(1), profile));
        for (serial, team, x) in [(10u64, 0u8, 0.0f32), (11, 1, 10.0)] {
            let local = LocalTransform::from_translation(Vec2::new(x, 0.0));
            world.world_mut().spawn((
                local,
                GlobalTransform::from_local(local),
                OrderSerial(serial),
                Team(team),
                SwarmMember {
                    profile: 1,
                    hp: 10.0,
                    cooldown: 0,
                },
            ));
        }
        assert_eq!(world.take_swarm_work_meters(), SwarmWorkMeters::default());

        // Tick 1 is phase 1: two rows rebuild, neither serial matches phase 1.
        world.tick(1.0 / 60.0);
        assert_eq!(
            world.take_swarm_work_meters(),
            SwarmWorkMeters {
                rebuilds: 1,
                rows: 2,
                phase_rows: 0,
            }
        );
        assert_eq!(
            world.take_swarm_work_meters(),
            SwarmWorkMeters {
                rebuilds: 0,
                rows: 2,
                phase_rows: 0,
            },
            "the latest row count survives a take"
        );

        // Ticks 2..=4 rebuild each tick; tick 4 (phase 4) processes serial 10.
        for _ in 0..3 {
            world.tick(1.0 / 60.0);
        }
        assert_eq!(
            world.take_swarm_work_meters(),
            SwarmWorkMeters {
                rebuilds: 3,
                rows: 2,
                phase_rows: 1,
            }
        );
    }

    #[test]
    fn damage_modifier_table_covers_every_type_and_armor() {
        let expected = [
            [1.0f32, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.25, 0.75],
            [1.0, 1.25, 0.75, 1.0],
            [1.0, 1.0, 1.0, 1.25],
        ];
        for (damage_type, row) in expected.iter().enumerate() {
            for (armor, value) in row.iter().enumerate() {
                assert_eq!(
                    damage_modifier(damage_type as u8, armor as u8).to_bits(),
                    value.to_bits(),
                    "damage type {damage_type} against armor {armor}"
                );
            }
        }
        assert_eq!(
            damage_modifier(7, 0).to_bits(),
            1.0f32.to_bits(),
            "an out-of-range code falls back to the neutral modifier"
        );
        assert_eq!(damage_modifier(0, 9).to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn splash_damage_falls_off_linearly_to_half_at_the_edge() {
        assert_eq!(
            splash_damage(10.0, 0.0, 64.0, 1.0).to_bits(),
            10.0f32.to_bits()
        );
        assert_eq!(
            splash_damage(10.0, 32.0, 64.0, 1.0).to_bits(),
            7.5f32.to_bits()
        );
        assert_eq!(
            splash_damage(10.0, 64.0, 64.0, 1.0).to_bits(),
            5.0f32.to_bits()
        );
        let scaled = splash_damage(8.0, 16.0, 64.0, 1.25);
        let expected = 8.0f32 * (1.0 - 0.5 * 16.0 / 64.0) * 1.25;
        assert_eq!(scaled.to_bits(), expected.to_bits());
    }

    #[test]
    fn splash_buffer_keeps_nearest_thirty_two_and_breaks_ties_by_row() {
        let mut buffer = SplashBuffer::new();
        for index in (0..40u32).rev() {
            buffer.offer(index, index as f32);
        }
        assert_eq!(buffer.len, MAX_SPLASH_TARGETS);
        for (slot, &(row, d2)) in buffer.entries[..buffer.len].iter().enumerate() {
            assert_eq!((row, d2), (slot as u32, slot as f32), "slot {slot}");
        }
        let mut ties = SplashBuffer::new();
        for index in [9u32, 2, 7, 0, 5] {
            ties.offer(index, 16.0);
        }
        let order: Vec<u32> = ties.entries[..ties.len]
            .iter()
            .map(|&(row, _)| row)
            .collect();
        assert_eq!(order, vec![0, 2, 5, 7, 9]);
        let mut full = SplashBuffer::new();
        for index in 10..42u32 {
            full.offer(index, 8.0);
        }
        full.offer(3, 8.0);
        full.offer(99, 8.0);
        let kept: Vec<u32> = full.entries[..full.len]
            .iter()
            .map(|&(row, _)| row)
            .collect();
        assert_eq!(kept.len(), MAX_SPLASH_TARGETS);
        assert_eq!(kept[0], 3);
        assert_eq!(kept[MAX_SPLASH_TARGETS - 1], 40);
        assert!(!kept.contains(&41));
        assert!(!kept.contains(&99));
    }

    #[test]
    fn splash_candidates_follow_cap_ties_and_all_three_paths() {
        let profile = Some(test_profile(256.0, 0.0));
        let mut rows = Vec::new();
        rows.push(test_row(1, 1, 0.0, 0.0, profile));
        rows.push(test_row(2, 1, 0.0, 0.0, profile));
        rows[1].hp = 0.0;
        for serial in 3..=42u64 {
            rows.push(test_row(serial, 1, 0.0, 0.0, profile));
        }
        rows.push(test_row(43, 1, 64.0, 0.0, profile));
        rows.push(test_row(44, 0, 0.0, 0.0, profile));
        let (scratch, _) = build_scratch(&mut rows);
        let center = scratch.chase_coords[0];
        let splash = 64.0f32;
        let direct = collect_splash_targets(SplashQuery::Direct, &rows, 0, 1, 0, center, splash);
        let flat = collect_splash_targets(
            SplashQuery::Flat(&scratch.chase),
            &rows,
            0,
            1,
            0,
            center,
            splash,
        );
        let hash = collect_splash_targets(
            SplashQuery::Hash(&scratch.chase_fallback),
            &rows,
            0,
            1,
            0,
            center,
            splash,
        );
        let expected: Vec<(u32, f32)> = (2..=33u32).map(|index| (index, 0.0)).collect();
        assert_eq!(direct.len, MAX_SPLASH_TARGETS);
        assert_eq!(direct.entries[..direct.len].to_vec(), expected);
        assert_eq!(flat.entries[..flat.len].to_vec(), expected);
        assert_eq!(hash.entries[..hash.len].to_vec(), expected);
    }

    #[test]
    fn splash_candidates_match_brute_force_on_a_crowded_field() {
        let profile_cycle = [
            test_profile(148.0, 16.0),
            test_profile(256.0, 20.0),
            test_profile(73.0, 0.0),
        ];
        let mut state = 0x2468_ace0u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut rows = Vec::with_capacity(600);
        for i in 0..600u64 {
            let serial = (i * 7919) % 1000;
            let team = (i % 2) as u8;
            let x = (next() % 1600) as f32 * 0.5 - 400.0;
            let y = (next() % 1600) as f32 * 0.5 - 400.0;
            let profile = if i % 37 == 0 {
                None
            } else {
                Some(profile_cycle[(i % 3) as usize])
            };
            let mut row = test_row(serial, team, x, y, profile);
            if i % 11 == 0 {
                row.hp = 0.0;
            }
            rows.push(row);
        }
        rows.sort_unstable_by_key(|row| row.serial);
        let (scratch, _) = build_scratch(&mut rows);
        assert!(rows.len() > SWARM_DIRECT_LIMIT);
        let mut checks = 0u32;
        for main_target in (0..rows.len()).step_by(37) {
            let victim_team = rows[main_target].team;
            let attacker_team = 1 - victim_team;
            let center = scratch.chase_coords[main_target];
            for splash in [17.0f32, 64.0, 128.0] {
                let center_x = rows[main_target].x;
                let center_y = rows[main_target].y;
                let splash2 = splash * splash;
                let mut expected: Vec<(u32, f32)> = Vec::new();
                for (index, candidate) in rows.iter().enumerate() {
                    if index == main_target
                        || candidate.team == attacker_team
                        || candidate.hp <= 0.0
                    {
                        continue;
                    }
                    let dx = candidate.x - center_x;
                    let dy = candidate.y - center_y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < splash2 {
                        expected.push((index as u32, d2));
                    }
                }
                expected.sort_unstable_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .expect("finite distances")
                        .then(a.0.cmp(&b.0))
                });
                expected.truncate(MAX_SPLASH_TARGETS);
                let direct = collect_splash_targets(
                    SplashQuery::Direct,
                    &rows,
                    attacker_team,
                    victim_team,
                    main_target,
                    center,
                    splash,
                );
                let flat = collect_splash_targets(
                    SplashQuery::Flat(&scratch.chase),
                    &rows,
                    attacker_team,
                    victim_team,
                    main_target,
                    center,
                    splash,
                );
                let hash = collect_splash_targets(
                    SplashQuery::Hash(&scratch.chase_fallback),
                    &rows,
                    attacker_team,
                    victim_team,
                    main_target,
                    center,
                    splash,
                );
                assert_eq!(
                    direct.entries[..direct.len].to_vec(),
                    expected,
                    "row {main_target} splash {splash} direct"
                );
                assert_eq!(
                    flat.entries[..flat.len].to_vec(),
                    expected,
                    "row {main_target} splash {splash} flat"
                );
                assert_eq!(
                    hash.entries[..hash.len].to_vec(),
                    expected,
                    "row {main_target} splash {splash} hash"
                );
                checks += 1;
            }
        }
        assert!(checks > 0);
    }

    #[test]
    fn coarse_separation_uses_cell_max_sep_for_the_pair_radius() {
        let sep16 = Some(test_profile(200.0, 16.0));
        let sep20 = Some(test_profile(200.0, 20.0));
        for (self_profile, neighbor_profile, label) in [
            (sep16, sep20, "small row against a larger cell"),
            (sep20, sep16, "large row keeps its cell max_sep"),
        ] {
            let mut rows = vec![
                test_row(1, 0, 0.0, 0.0, self_profile),
                test_row(2, 1, 10.0, 0.0, neighbor_profile),
            ];
            let (scratch, _) = build_scratch(&mut rows);
            let cell = scratch.separation.cell(0, 0);
            assert_eq!(cell.count, 2, "{label}");
            assert_eq!(cell.max_sep.to_bits(), 20.0f32.to_bits(), "{label}");
            let ((push_x, push_y), tests) =
                separation_push_coarse(&scratch.separation, &rows[0], (0, 0));
            assert_eq!(tests, 1, "{label}");
            assert_eq!(push_x.to_bits(), (-0.5f32).to_bits(), "{label}");
            assert_eq!(push_y, 0.0, "{label}");
        }
    }

    #[test]
    fn effective_reach_takes_the_pair_separation_and_keeps_reach_when_larger() {
        assert_eq!(
            effective_reach(16.0, 16.0, 16.0).to_bits(),
            16.0f32.to_bits()
        );
        assert_eq!(effective_reach(8.0, 40.0, 4.0).to_bits(), 40.0f32.to_bits());
        assert_eq!(effective_reach(8.0, 0.0, 40.0).to_bits(), 40.0f32.to_bits());
        assert_eq!(
            effective_reach(100.0, 16.0, 20.0).to_bits(),
            100.0f32.to_bits()
        );
    }
}
