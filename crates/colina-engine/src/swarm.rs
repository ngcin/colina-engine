//! Deterministic swarm spawning, recycling and per-beat behaviour.
//!
//! One authoring profile node drives a whole formation: [`EngineWorld::spawn_swarm`]
//! creates `count` members in one deterministic grid around a centre and
//! [`EngineWorld::recycle_swarm`] removes them again in `OrderSerial` order.
//! The audited [`swarm`] system is the 10 Hz behaviour beat: every sixth fixed
//! tick it rebuilds the profile table, the canonical member rows, a chase grid
//! per team and a separation grid, picks targets, writes `Velocity`, settles
//! attacks into the bounded [`SwarmEvents`] queue and reaps members whose `hp`
//! reached zero, all in ascending `OrderSerial` row order.
//!
//! Positions use only `f32` arithmetic on integer indices and the column count
//! uses an integer square root, so the same parameters and serials produce the
//! same entities on native and wasm. Distances use squared values or
//! `libm::sqrtf` only; no `HashMap` key order, wall clock or stateful RNG is
//! read.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::components::{SwarmMember, SwarmProfile, Team, Velocity};
use crate::identity::{OrderSerial, OrderSerialAllocator};
use crate::layers::VisibilityLayer;
use crate::ordering::RenderOrder;
use crate::rng::SimTick;
use crate::transform::{GlobalTransform, LocalTransform};
use crate::world::EngineWorld;

/// Most members one [`EngineWorld::spawn_swarm`] call may create.
pub const MAX_SWARM_SPAWN: u32 = 65_536;
/// Edge of one spatial-hash cell, in world units.
pub const SWARM_CELL: f32 = 64.0;
/// Most combat events the queue keeps between two host frames.
pub const SWARM_EVENT_CAPACITY: usize = 8_192;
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

/// Kind of one [`SwarmEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwarmEventKind {
    /// One attack hit; `amount` is the damage dealt.
    Damage,
    /// The killing blow; `amount` is `0`.
    Death,
}

/// One combat event the swarm beat produced for the host's presentation pool.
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

/// Bounded queue of swarm combat events.
///
/// A full queue refuses the newest event and counts it: the host draws the
/// numbers and corpses in the order they happened, so dropping the oldest
/// would silently rewrite the beat. The host drains the queue with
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

/// Swarm beat counters for the host's stats page.
///
/// `beats`, `candidate_tests` and `dropped` accumulate since the last
/// [`EngineWorld::take_swarm_meters`]; `live` and `unresolved` are the latest
/// beat's readings and survive a take. None of these enter the state digest, a
/// save or a play snapshot.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmMeters {
    /// Beats executed since the last take.
    pub beats: u64,
    /// Live usable members after the latest beat's combat (`hp > 0`).
    pub live: u32,
    /// Members whose profile failed to resolve after the latest beat's combat.
    pub unresolved: u32,
    /// Entries whose squared distance the chase and separation queries examined
    /// since the last take.
    pub candidate_tests: u64,
    /// Events refused by `SwarmEvents` since the last take.
    pub dropped: u64,
}

/// One live usable member of the current beat, in canonical row order.
#[derive(Clone, Copy, Debug)]
struct SwarmRow {
    entity: Entity,
    serial: u64,
    x: f32,
    y: f32,
    team: u8,
    profile_serial: u64,
    /// Resolved, validated profile; `None` means unresolved (skip own behaviour).
    profile: Option<SwarmProfile>,
    hp: f32,
    cooldown: u16,
}

/// Position sum of one team, accumulated in canonical row order.
#[derive(Clone, Copy, Debug, Default)]
struct TeamSum {
    sum_x: f32,
    sum_y: f32,
    count: u32,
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

/// One row stored in a spatial bucket: its position, canonical row index and
/// the row profile's separation radius (`0` when unresolved).
#[derive(Clone, Copy, Debug)]
struct BucketEntry {
    x: f32,
    y: f32,
    row: u32,
    /// Row profile separation radius, `0` when unresolved, so queries can read
    /// a neighbour's radius without fetching its row.
    sep: f32,
}

/// Dense row-major spatial grid over one beat's bounding box.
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

    /// Whether the grid holds no entries.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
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

/// Chase result accumulated while scanning rings of cells.
struct ChaseState {
    target: Option<u32>,
    best_d2: f32,
    tests: u64,
}

/// Persistent per-beat scratch for the swarm system: the chase and separation
/// grids, the canonical member rows and the reusable buffers of one 10 Hz beat.
///
/// Derived data only: default empty, never hashed, saved or copied into a play
/// snapshot. The grids keep their bucket capacities across beats and are
/// cleared and rebuilt from components at the start of each beat; queries never
/// walk `HashMap` key order.
#[derive(Resource, Default)]
pub struct SwarmScratch {
    /// Per-team chase grids, sorted by team value, for the flat path.
    chase: Vec<(u8, FlatGrid)>,
    /// Separation grid for the flat path.
    separation: FlatGrid,
    /// Per-team chase hash grids, sorted by team value, for the fallback path.
    chase_fallback: Vec<(u8, CellMap<BucketEntry>)>,
    /// Separation hash grid for the fallback path.
    separation_fallback: CellMap<BucketEntry>,
    /// Reusable contributing-neighbour buffer for one separation query.
    separation_neighbors: Vec<(u32, f32, f32)>,
    /// Live usable members in canonical (`OrderSerial`) order for this beat.
    rows: Vec<SwarmRow>,
    /// `serial -> SwarmProfile` table, sorted by serial for binary search.
    profiles: Vec<(u64, SwarmProfile)>,
    /// Target row chosen in the movement pass, per canonical row.
    targets: Vec<Option<u32>>,
    /// Separation push chosen in the movement pass, per canonical row.
    push: Vec<(f32, f32)>,
    /// Cached chase cell coordinates per canonical row.
    chase_coords: Vec<(i64, i64)>,
    /// Cached separation cell coordinates per canonical row.
    separation_coords: Vec<(i64, i64)>,
    /// Reusable `(serial, index)` buffer for stable row-table ordering.
    order: Vec<(u64, u32)>,
    /// Reusable radix-sort scratch paired with `order` and `dead`.
    sort_buffer: Vec<(u64, u32)>,
    /// Reusable target-position buffer for in-place row-table cycle swaps.
    row_positions: Vec<u32>,
    /// Reusable `(serial, entity index)` buffer for beat-end reaping.
    dead: Vec<(u64, u32)>,
    /// Entities paired with `dead` by their index.
    dead_entities: Vec<Entity>,
    /// Per-team position sums accumulated in canonical row order, kept sorted
    /// by ascending team value.
    teams: Vec<(u8, TeamSum)>,
    /// Combat events produced by this beat, pushed to `SwarmEvents` in order.
    events: Vec<SwarmEvent>,
}

impl SwarmScratch {
    /// Clear the per-beat state, keeping the grid buffers and capacities.
    fn begin_beat(&mut self) {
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
        self.targets.clear();
        self.push.clear();
        self.chase_coords.clear();
        self.separation_coords.clear();
        self.order.clear();
        self.sort_buffer.clear();
        self.row_positions.clear();
        self.dead.clear();
        self.dead_entities.clear();
        self.teams.clear();
        self.events.clear();
    }
}

/// Audited `Sim` system: the swarm behaviour beat.
///
/// Runs after `propagate_transforms` and before `despawn_dead` with no run
/// condition. Only every sixth fixed tick (`SimTick.tick % 6 == 0`, the first
/// beat is tick 6) does a beat run: rebuild the profile table, the canonical
/// member rows, the per-team chase grids and the separation grid, pick targets,
/// write `Velocity`, settle attacks and reap members with `hp <= 0` at the beat
/// end. Every pass walks the canonical `OrderSerial` row order; no `HashMap`
/// key order, wall clock or stateful RNG is read.
pub fn swarm(world: &mut World) {
    let Some(tick) = world.get_resource::<SimTick>().copied() else {
        return;
    };
    if tick.tick % BEAT_TICKS != 0 {
        return;
    }
    let Some(mut scratch) = world.remove_resource::<SwarmScratch>() else {
        return;
    };
    if let Some(mut meters) = world.get_resource_mut::<SwarmMeters>() {
        meters.beats = meters.beats.saturating_add(1);
    }
    run_beat(world, &mut scratch);
    world.insert_resource(scratch);
}

/// Run one 10 Hz beat with the persistent scratch taken out of the world.
fn run_beat(world: &mut World, scratch: &mut SwarmScratch) {
    scratch.begin_beat();
    let SwarmScratch {
        chase,
        separation,
        chase_fallback,
        separation_fallback,
        separation_neighbors,
        rows,
        profiles,
        targets,
        push,
        chase_coords,
        separation_coords,
        order,
        sort_buffer,
        row_positions,
        dead,
        dead_entities,
        teams,
        events,
        ..
    } = scratch;

    collect_profiles(world, profiles);

    // Build the live usable rows in canonical order. A member enters the table
    // only with positive hp, an `OrderSerial`, a `Team` and a finite
    // `GlobalTransform`; a failed profile resolution counts as unresolved even
    // when the member still takes part as a target.
    let mut unusable_unresolved = 0u32;
    if let Some(query) = QueryState::<(
        Entity,
        &OrderSerial,
        &SwarmMember,
        Option<&Team>,
        Option<&GlobalTransform>,
    )>::try_new(world)
    {
        for (entity, serial, member, team, global) in query.iter_manual(world) {
            if member.hp > 0.0 {
                let profile = profile_of(profiles, member.profile);
                let mut usable = false;
                if let (Some(team), Some(global)) = (team, global) {
                    let center = global.translation();
                    if center.x.is_finite() && center.y.is_finite() {
                        rows.push(SwarmRow {
                            entity,
                            serial: serial.0,
                            x: center.x,
                            y: center.y,
                            team: team.0,
                            profile_serial: member.profile,
                            profile,
                            hp: member.hp,
                            cooldown: member.cooldown,
                        });
                        usable = true;
                    }
                }
                if !usable && profile.is_none() {
                    unusable_unresolved = unusable_unresolved.saturating_add(1);
                }
            }
        }
    }
    order_rows_by_serial(rows, order, row_positions, sort_buffer);

    // Persistent grids: flat grids when every bounding box fits its cell
    // budget, otherwise the hash grids. Both keep their buffers across beats.
    let separation_edge = max_separation(rows);
    let use_flat = build_grids(
        rows,
        separation_edge,
        chase,
        separation,
        chase_coords,
        separation_coords,
        chase_fallback,
        separation_fallback,
    );

    // Per-team position sums for the no-target centroid, in canonical order.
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

    targets.resize(rows.len(), None);
    push.resize(rows.len(), (0.0, 0.0));

    // Pass 1a, canonical row order: target selection.
    let mut candidate_tests = 0u64;
    for i in 0..rows.len() {
        let row = rows[i];
        let Some(profile) = row.profile else {
            targets[i] = None;
            continue;
        };
        let (best_target, chase_tests) = if use_flat {
            chase_target(
                ChaseGrids::Flat(chase),
                &row,
                profile.sight,
                chase_coords[i],
            )
        } else {
            chase_target(
                ChaseGrids::Hash(chase_fallback),
                &row,
                profile.sight,
                chase_coords[i],
            )
        };
        candidate_tests = candidate_tests.saturating_add(chase_tests);
        targets[i] = best_target;
    }

    // Pass 1b, canonical row order: separation pushes.
    if separation_edge > 0.0 {
        if use_flat {
            candidate_tests = candidate_tests.saturating_add(separation_pass_pairs(
                rows,
                separation,
                push,
                separation_neighbors,
                separation_coords,
            ));
        } else {
            for i in 0..rows.len() {
                let row = rows[i];
                let Some(profile) = row.profile else {
                    push[i] = (0.0, 0.0);
                    continue;
                };
                let ((push_x, push_y), separation_tests) = separation_push_for_row(
                    rows,
                    separation_fallback,
                    separation_neighbors,
                    i,
                    &row,
                    profile.separation,
                    separation_edge,
                );
                candidate_tests = candidate_tests.saturating_add(separation_tests);
                push[i] = (push_x, push_y);
            }
        }
    }

    // Pass 1c, canonical row order: chase, separation and `Velocity`.
    for i in 0..rows.len() {
        let row = rows[i];
        let Some(profile) = row.profile else {
            continue;
        };
        let (push_x, push_y) = push[i];
        let (chase_x, chase_y) = match targets[i] {
            Some(index) => {
                let target = rows[index as usize];
                normalize(target.x - row.x, target.y - row.y)
            }
            None => {
                let (sum_x, sum_y, count) = enemy_sums(teams, row.team);
                if count > 0 {
                    normalize(sum_x / count as f32 - row.x, sum_y / count as f32 - row.y)
                } else {
                    (0.0, 0.0)
                }
            }
        };
        let (ux, uy) = normalize(chase_x + push_x, chase_y + push_y);
        let velocity = if profile.speed > 0.0 && (ux != 0.0 || uy != 0.0) {
            Vec2::new(ux * profile.speed, uy * profile.speed)
        } else {
            Vec2::ZERO
        };
        if let Some(mut slot) = world.get_mut::<Velocity>(row.entity) {
            slot.0 = velocity;
        }
    }

    // Pass 2, canonical row order: attacks read the target's current hp, which
    // includes hits landed earlier in this beat.
    for i in 0..rows.len() {
        let Some(profile) = rows[i].profile else {
            continue;
        };
        if rows[i].cooldown > 0 {
            rows[i].cooldown -= 1;
            continue;
        }
        let Some(target) = targets[i] else {
            continue;
        };
        let target_index = target as usize;
        if target_index >= rows.len() || rows[target_index].hp <= 0.0 {
            continue;
        }
        let dx = rows[target_index].x - rows[i].x;
        let dy = rows[target_index].y - rows[i].y;
        let d2 = dx * dx + dy * dy;
        let reach = profile.reach;
        if d2 <= reach * reach {
            rows[target_index].hp -= profile.damage;
            let victim = rows[target_index];
            events.push(SwarmEvent {
                kind: SwarmEventKind::Damage,
                x: victim.x,
                y: victim.y,
                amount: profile.damage,
                team: victim.team,
                profile: victim.profile_serial,
            });
            if victim.hp <= 0.0 {
                events.push(SwarmEvent {
                    kind: SwarmEventKind::Death,
                    x: victim.x,
                    y: victim.y,
                    amount: 0.0,
                    team: victim.team,
                    profile: victim.profile_serial,
                });
            }
            // `attack_ticks` is validated in `1..=65535`, so the reload fits u16.
            rows[i].cooldown = u16::try_from(profile.attack_ticks - 1).unwrap_or(0);
        }
    }

    // Write the settled hp and cooldown back in canonical order.
    for row in rows.iter() {
        if let Some(mut member) = world.get_mut::<SwarmMember>(row.entity) {
            member.hp = row.hp;
            member.cooldown = row.cooldown;
        }
    }

    let mut dropped = 0u64;
    match world.get_resource_mut::<SwarmEvents>() {
        Some(mut swarm_events) => {
            for event in events.iter().copied() {
                if !swarm_events.push(event) {
                    dropped = dropped.saturating_add(1);
                }
            }
        }
        None => dropped = events.len() as u64,
    }

    if let Some(mut meters) = world.get_resource_mut::<SwarmMeters>() {
        let mut live = 0u32;
        let mut unresolved = unusable_unresolved;
        for row in rows.iter() {
            if row.hp > 0.0 {
                live = live.saturating_add(1);
                if row.profile.is_none() {
                    unresolved = unresolved.saturating_add(1);
                }
            }
        }
        meters.live = live;
        meters.unresolved = unresolved;
        meters.candidate_tests = meters.candidate_tests.saturating_add(candidate_tests);
        meters.dropped = meters.dropped.saturating_add(dropped);
    }

    // Beat end: collect keyed members with `hp <= 0`, order the dead by
    // ascending `OrderSerial` and reap them. Profile nodes carry no
    // `SwarmMember` and stay.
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
    /// Members carry no `SpriteRect` and no `Health`: they draw as the 16 x 16
    /// untextured fallback square in the team colour, and only the swarm
    /// reaps them.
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
        let (profile_serial, member_hp, radius) = {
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
            (serial.0, swarm_profile.health, swarm_profile.radius)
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
            let local = LocalTransform::from_translation(Vec2::new(x + dx, y + dy));
            let serial = world.resource_mut::<OrderSerialAllocator>().alloc();
            world.spawn((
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
        }
        Ok(count as usize)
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

    /// Take every swarm event queued since the last take, oldest first, plus
    /// the count dropped since then. Presentation data: never part of the
    /// digest, a save or a snapshot.
    pub fn take_swarm_events(&mut self) -> (Vec<SwarmEvent>, u64) {
        self.world_mut()
            .get_resource_mut::<SwarmEvents>()
            .map(|mut events| events.drain())
            .unwrap_or_default()
    }

    /// Take the swarm beat counters, resetting `beats`, `candidate_tests` and
    /// `dropped`; `live` and `unresolved` keep the latest beat's readings.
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
}

/// Fill `profiles` with every validated `OrderSerial -> SwarmProfile` entry,
/// sorted by serial for binary search. Invalid profiles never enter the table.
fn collect_profiles(world: &World, profiles: &mut Vec<(u64, SwarmProfile)>) {
    if let Some(query) = QueryState::<(&OrderSerial, &SwarmProfile)>::try_new(world) {
        for (serial, profile) in query.iter_manual(world) {
            if profile.validate().is_ok() {
                profiles.push((serial.0, *profile));
            }
        }
    }
    profiles.sort_unstable_by_key(|(serial, _)| *serial);
}

/// Resolve one profile serial from the sorted per-beat table.
fn profile_of(profiles: &[(u64, SwarmProfile)], serial: u64) -> Option<SwarmProfile> {
    profiles
        .binary_search_by_key(&serial, |(key, _)| *key)
        .ok()
        .map(|index| profiles[index].1)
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

/// Small-grid cell coordinate of a finite world coordinate for cell edge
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

/// Edge of the separation grid for this beat: the largest `separation` among
/// rows with a resolved profile, raised to `MIN_SEPARATION_EDGE` when any
/// separation is active, or `0` when separation is off for every row.
fn max_separation(rows: &[SwarmRow]) -> f32 {
    let mut edge = 0.0f32;
    for row in rows {
        if let Some(profile) = row.profile {
            if profile.separation > edge {
                edge = profile.separation;
            }
        }
    }
    if edge > 0.0 {
        edge.max(MIN_SEPARATION_EDGE)
    } else {
        0.0
    }
}

/// Compute the per-row cell coordinates once per beat for the flat grids.
fn cache_coords(
    rows: &[SwarmRow],
    separation_edge: f32,
    chase_coords: &mut Vec<(i64, i64)>,
    separation_coords: &mut Vec<(i64, i64)>,
) {
    chase_coords.clear();
    let mut index = 0usize;
    while index < rows.len() {
        let row = &rows[index];
        chase_coords.push((cell_coord(row.x), cell_coord(row.y)));
        index += 1;
    }
    separation_coords.clear();
    if separation_edge > 0.0 {
        let mut index = 0usize;
        while index < rows.len() {
            let row = &rows[index];
            separation_coords.push((
                separation_coord(row.x, separation_edge),
                separation_coord(row.y, separation_edge),
            ));
            index += 1;
        }
    }
}

/// Fill one flat grid from the rows matching `team` (all rows when `None`),
/// using coordinates cached once for the beat. Returns `false` when the
/// bounding box exceeds `4096 + 64 * rows_in_grid` cells, asking for the hash
/// fallback for the whole beat.
fn fill_flat_grid(
    rows: &[SwarmRow],
    coords: &[(i64, i64)],
    team: Option<u8>,
    grid: &mut FlatGrid,
) -> bool {
    grid.clear();
    let mut row_count = 0u64;
    let mut min_x = i64::MAX;
    let mut max_x = i64::MIN;
    let mut min_y = i64::MAX;
    let mut max_y = i64::MIN;
    for (index, row) in rows.iter().enumerate() {
        if let Some(value) = team {
            if row.team != value {
                continue;
            }
        }
        let (cx, cy) = coords[index];
        row_count += 1;
        min_x = min_x.min(cx);
        max_x = max_x.max(cx);
        min_y = min_y.min(cy);
        max_y = max_y.max(cy);
    }
    if row_count == 0 {
        return true;
    }
    let width = (max_x - min_x + 1) as u64;
    let height = (max_y - min_y + 1) as u64;
    let cells = width.saturating_mul(height);
    let limit = 4096u64 + 64u64 * row_count;
    if cells > limit {
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    grid.x0 = min_x;
    grid.y0 = min_y;
    grid.w = w;
    grid.h = h;
    grid.starts.resize(cells as usize + 1, 0);
    for (index, row) in rows.iter().enumerate() {
        if let Some(value) = team {
            if row.team != value {
                continue;
            }
        }
        let (cx, cy) = coords[index];
        let cell = (cy - min_y) as usize * w + (cx - min_x) as usize;
        grid.starts[cell + 1] += 1;
    }
    for cell in 0..cells as usize {
        grid.starts[cell + 1] += grid.starts[cell];
    }
    grid.cursor
        .extend_from_slice(&grid.starts[..cells as usize]);
    grid.entries.resize(
        row_count as usize,
        BucketEntry {
            x: 0.0,
            y: 0.0,
            row: 0,
            sep: 0.0,
        },
    );
    for (index, row) in rows.iter().enumerate() {
        if let Some(value) = team {
            if row.team != value {
                continue;
            }
        }
        let (cx, cy) = coords[index];
        let cell = (cy - min_y) as usize * w + (cx - min_x) as usize;
        let slot = grid.cursor[cell] as usize;
        grid.cursor[cell] += 1;
        let sep = match row.profile {
            Some(profile) => profile.separation,
            None => 0.0,
        };
        grid.entries[slot] = BucketEntry {
            x: row.x,
            y: row.y,
            row: index as u32,
            sep,
        };
    }
    true
}

/// Build the flat chase and separation grids for one beat, keeping the grids'
/// buffers across beats. Returns `false` when any grid's bounding box exceeds
/// its cell budget, asking for the hash fallback for the whole beat.
fn build_flat_grids(
    rows: &[SwarmRow],
    chase_coords: &[(i64, i64)],
    separation_coords: &[(i64, i64)],
    separation_edge: f32,
    chase: &mut Vec<(u8, FlatGrid)>,
    separation: &mut FlatGrid,
) -> bool {
    for row in rows {
        match chase.binary_search_by_key(&row.team, |(team, _)| *team) {
            Ok(_) => {}
            Err(slot) => chase.insert(slot, (row.team, FlatGrid::default())),
        }
    }
    let mut fits = true;
    for (team, grid) in chase.iter_mut() {
        fits &= fill_flat_grid(rows, chase_coords, Some(*team), grid);
    }
    if separation_edge > 0.0 {
        fits &= fill_flat_grid(rows, separation_coords, None, separation);
    } else {
        separation.clear();
    }
    fits
}

/// Build this beat's grids: dense flat grids when every bounding box fits its
/// cell budget, otherwise fill the hash grids and return `false`.
#[allow(clippy::too_many_arguments)]
fn build_grids(
    rows: &[SwarmRow],
    separation_edge: f32,
    chase: &mut Vec<(u8, FlatGrid)>,
    separation: &mut FlatGrid,
    chase_coords: &mut Vec<(i64, i64)>,
    separation_coords: &mut Vec<(i64, i64)>,
    chase_fallback: &mut Vec<(u8, CellMap<BucketEntry>)>,
    separation_fallback: &mut CellMap<BucketEntry>,
) -> bool {
    cache_coords(rows, separation_edge, chase_coords, separation_coords);
    if build_flat_grids(
        rows,
        chase_coords,
        separation_coords,
        separation_edge,
        chase,
        separation,
    ) {
        true
    } else {
        fill_grids(rows, chase_fallback, separation_fallback, separation_edge);
        false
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
            sep: row.profile.map(|profile| profile.separation).unwrap_or(0.0),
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
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    cell: (i64, i64),
) {
    let Some(bucket) = enemy.get(&cell) else {
        return;
    };
    for entry in bucket {
        state.tests += 1;
        let dx = row.x - entry.x;
        let dy = row.y - entry.y;
        let d2 = dx * dx + dy * dy;
        if d2 <= sight2 {
            let replace = match state.target {
                None => true,
                Some(current) => d2 < state.best_d2 || (d2 == state.best_d2 && entry.row < current),
            };
            if replace {
                state.best_d2 = d2;
                state.target = Some(entry.row);
            }
        }
    }
}

/// Visit one ring of cells on one chase grid and fold its entries into `state`.
fn scan_chase_ring(
    grid: &CellMap<BucketEntry>,
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    center: (i64, i64),
    ring: i64,
) {
    if ring == 0 {
        scan_chase_cell(grid, row, sight2, state, center);
        return;
    }
    for dx in -ring..=ring {
        scan_chase_cell(grid, row, sight2, state, (center.0 + dx, center.1 - ring));
        scan_chase_cell(grid, row, sight2, state, (center.0 + dx, center.1 + ring));
    }
    for dy in (-ring + 1)..ring {
        scan_chase_cell(grid, row, sight2, state, (center.0 - ring, center.1 + dy));
        scan_chase_cell(grid, row, sight2, state, (center.0 + ring, center.1 + dy));
    }
}

/// Fold one slice of chase-cell entries into `state`.
#[inline(always)]
fn scan_chase_entries(
    entries: &[BucketEntry],
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
) {
    for entry in entries {
        state.tests += 1;
        let dx = row.x - entry.x;
        let dy = row.y - entry.y;
        let d2 = dx * dx + dy * dy;
        if d2 <= sight2 {
            let replace = match state.target {
                None => true,
                Some(current) => d2 < state.best_d2 || (d2 == state.best_d2 && entry.row < current),
            };
            if replace {
                state.best_d2 = d2;
                state.target = Some(entry.row);
            }
        }
    }
}

/// Visit a contiguous run of cells on one chase-grid row in one slice read.
#[inline(always)]
fn scan_chase_row_segment(
    grid: &FlatGrid,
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
    scan_chase_entries(&grid.entries[start..end], row, sight2, state);
}

/// Visit one ring of cells on one flat chase grid and fold its entries into
/// `state`.
fn scan_chase_ring_flat(
    grid: &FlatGrid,
    row: &SwarmRow,
    sight2: f32,
    state: &mut ChaseState,
    center: (i64, i64),
    ring: i64,
) {
    if ring == 0 {
        scan_chase_row_segment(grid, row, sight2, state, center.1, center.0, center.0);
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
        scan_chase_row_segment(grid, row, sight2, state, cy, left, right);
    }
    for dy in (-ring + 1)..ring {
        let cy = center.1 + dy;
        for side in 0..2i64 {
            let cx = if side == 0 { left } else { right };
            scan_chase_entries(grid.cell_entries(cx, cy), row, sight2, state);
        }
    }
}

/// Chase grids of one beat: the dense flat grids or the hash fallback.
enum ChaseGrids<'a> {
    Flat(&'a [(u8, FlatGrid)]),
    Hash(&'a [(u8, CellMap<BucketEntry>)]),
}

impl ChaseGrids<'_> {
    /// Visit one ring of cells on every grid whose team differs from `row`'s.
    fn scan_ring(
        &self,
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
                        scan_chase_ring_flat(grid, row, sight2, state, center, ring);
                    }
                }
            }
            ChaseGrids::Hash(chase) => {
                for (team, grid) in chase.iter() {
                    if *team != row.team {
                        scan_chase_ring(grid, row, sight2, state, center, ring);
                    }
                }
            }
        }
    }
}

/// Pick the nearest enemy row within `sight` from every chase grid whose team
/// differs from the row's, preferring the smaller row index on equal squared
/// distance. Walks rings of cells around the row's own cell, stopping before a
/// ring whose lower distance bound is safely beyond `sight` or the best
/// distance found so far. Returns the chosen row index and the number of
/// squared distances computed.
fn chase_target(
    chase: ChaseGrids<'_>,
    row: &SwarmRow,
    sight: f32,
    center: (i64, i64),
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
        best_d2: f32::INFINITY,
        tests: 0,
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
            if state.target.is_some() && lower2 > state.best_d2 as f64 * slack {
                break;
            }
        }
        chase.scan_ring(row, sight2, &mut state, center, ring);
        ring += 1;
    }
    (state.target, state.tests)
}

/// Order contributing neighbours by their canonical row index.
fn sort_neighbors(neighbors: &mut [(u32, f32, f32)]) {
    neighbors.sort_unstable_by_key(|neighbor| neighbor.0);
}

/// Pairwise separation over the flat grid: visits every row `j` in ascending
/// order and handles each pair `i < j` sharing a 3 x 3 window around `j`,
/// updating both directions once. Rows with a positive radius accumulate
/// directly on the smaller index and through a per-row contributing-neighbour
/// buffer on the larger index, matching the per-row summation order bit for
/// bit. Returns the number of squared distances computed.
fn separation_pass_pairs(
    rows: &[SwarmRow],
    grid: &FlatGrid,
    push: &mut [(f32, f32)],
    neighbors: &mut Vec<(u32, f32, f32)>,
    separation_coords: &[(i64, i64)],
) -> u64 {
    let mut tests = 0u64;
    let right_edge = grid.x0 + grid.w as i64 - 1;
    for j in 0..rows.len() {
        let row = rows[j];
        let sep_j = match row.profile {
            Some(profile) => profile.separation,
            None => 0.0,
        };
        let j_active = sep_j > 0.0;
        neighbors.clear();
        let center = separation_coords[j];
        let from = (center.0 - 1).max(grid.x0);
        let to = (center.0 + 1).min(right_edge);
        if from <= to {
            for dy in -1i64..=1 {
                let cy = center.1 + dy;
                let row_offset = cy - grid.y0;
                if row_offset < 0 || row_offset >= grid.h as i64 {
                    continue;
                }
                let base = row_offset as usize * grid.w;
                let start = grid.starts[base + (from - grid.x0) as usize] as usize;
                let end = grid.starts[base + (to - grid.x0) as usize + 1] as usize;
                for entry in &grid.entries[start..end] {
                    let i = entry.row as usize;
                    if i >= j {
                        continue;
                    }
                    let sep_i = entry.sep;
                    let i_active = sep_i > 0.0;
                    tests += (j_active as u64) + (i_active as u64);
                    if !i_active && !j_active {
                        continue;
                    }
                    let dx = entry.x - row.x;
                    let dy = entry.y - row.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 == 0.0 {
                        if i_active {
                            push[i].0 += -1.0;
                            push[i].1 += 0.0;
                        }
                        if j_active {
                            neighbors.push((entry.row, 1.0, 0.0));
                        }
                        continue;
                    }
                    let mut dist = 0.0f32;
                    let mut have_dist = false;
                    let mut i_push = (0.0f32, 0.0f32);
                    let mut i_pushed = false;
                    if i_active && d2 < sep_i * sep_i {
                        dist = libm::sqrtf(d2);
                        have_dist = true;
                        let weight = (sep_i - dist) / sep_i;
                        let px = (dx / dist) * weight;
                        let py = (dy / dist) * weight;
                        if px != 0.0 || py != 0.0 {
                            push[i].0 += px;
                            push[i].1 += py;
                            i_push = (px, py);
                            i_pushed = true;
                        }
                    }
                    if j_active && d2 < sep_j * sep_j {
                        let (px, py) = if sep_i == sep_j && i_pushed {
                            (-i_push.0, -i_push.1)
                        } else {
                            let dist = if have_dist { dist } else { libm::sqrtf(d2) };
                            let weight = (sep_j - dist) / sep_j;
                            ((-dx / dist) * weight, (-dy / dist) * weight)
                        };
                        if px != 0.0 || py != 0.0 {
                            neighbors.push((entry.row, px, py));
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
        push[j] = (push_x, push_y);
    }
    tests
}

/// One row's separation scan state over the flat grid.
#[cfg(test)]
struct SeparationScan<'a> {
    rows: &'a [SwarmRow],
    neighbors: &'a mut Vec<(u32, f32, f32)>,
    index: usize,
    row: SwarmRow,
    separation_radius: f32,
    radius_squared: f32,
    tests: u64,
}

/// Fold one slice of separation-cell entries into `scan`, inlining the push
/// formula without fetching the neighbour row unless positions coincide.
#[cfg(test)]
#[inline(always)]
fn scan_separation_entries(entries: &[BucketEntry], scan: &mut SeparationScan<'_>) {
    for entry in entries {
        if entry.row as usize == scan.index {
            continue;
        }
        scan.tests += 1;
        let dx = scan.row.x - entry.x;
        let dy = scan.row.y - entry.y;
        let d2 = dx * dx + dy * dy;
        if d2 > 0.0 && d2 < scan.radius_squared {
            let dist = libm::sqrtf(d2);
            let weight = (scan.separation_radius - dist) / scan.separation_radius;
            let px = (dx / dist) * weight;
            let py = (dy / dist) * weight;
            if px != 0.0 || py != 0.0 {
                scan.neighbors.push((entry.row, px, py));
            }
        } else if d2 == 0.0 {
            let neighbor = scan.rows[entry.row as usize];
            let sign = if scan.row.serial > neighbor.serial {
                1.0
            } else {
                -1.0
            };
            scan.neighbors.push((entry.row, sign, 0.0));
        }
    }
}

/// Flat-grid separation query for one row: reads each of the three grid rows
/// through the 3 x 3 window as one contiguous slice, gathers contributors,
/// sorts them by row index and sums in that order.
// The cached centre cell is passed alongside the query to avoid recomputing it.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn separation_push_for_row_flat(
    rows: &[SwarmRow],
    separation: &FlatGrid,
    neighbors: &mut Vec<(u32, f32, f32)>,
    index: usize,
    row: &SwarmRow,
    separation_radius: f32,
    separation_edge: f32,
    center: (i64, i64),
) -> ((f32, f32), u64) {
    neighbors.clear();
    if separation_radius <= 0.0 || separation_edge <= 0.0 {
        return ((0.0, 0.0), 0);
    }
    let mut scan = SeparationScan {
        rows,
        neighbors,
        index,
        row: *row,
        separation_radius,
        radius_squared: separation_radius * separation_radius,
        tests: 0,
    };
    let from = (center.0 - 1).max(separation.x0);
    let to = (center.0 + 1).min(separation.x0 + separation.w as i64 - 1);
    if from <= to {
        for dy in -1i64..=1 {
            let cy = center.1 + dy;
            let row_offset = cy - separation.y0;
            if row_offset < 0 || row_offset >= separation.h as i64 {
                continue;
            }
            let base = row_offset as usize * separation.w;
            let start = separation.starts[base + (from - separation.x0) as usize] as usize;
            let end = separation.starts[base + (to - separation.x0) as usize + 1] as usize;
            scan_separation_entries(&separation.entries[start..end], &mut scan);
        }
    }
    scan.neighbors.sort_unstable_by_key(|neighbor| neighbor.0);
    let mut push_x = 0.0f32;
    let mut push_y = 0.0f32;
    for &(_, px, py) in scan.neighbors.iter() {
        push_x += px;
        push_y += py;
    }
    ((push_x, push_y), scan.tests)
}

/// Sum the separation pushes of `row` against every neighbour in its 3 x 3
/// separation cells. Contributing neighbours are gathered into `neighbors`,
/// sorted by row index and accumulated in that order, matching the canonical
/// `OrderSerial` summation order. Returns the push and the number of squared
/// distances computed.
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
                    if d2 == 0.0 || (d2 > 0.0 && d2 < separation_radius * separation_radius) {
                        let neighbor = rows[entry.row as usize];
                        let (px, py) = separation_push(
                            row.x,
                            row.y,
                            row.serial,
                            entry.x,
                            entry.y,
                            neighbor.serial,
                            separation_radius,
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

/// Separation push from one neighbour onto the row at `(self_x, self_y)`:
/// `(self - neighbor) / dist * ((separation - dist) / separation)` for
/// `0 < dist < separation`. Coincident positions push apart along x by
/// `OrderSerial` (the larger serial goes to `+x`); `separation == 0` disables
/// separation entirely.
fn separation_push(
    self_x: f32,
    self_y: f32,
    self_serial: u64,
    neighbor_x: f32,
    neighbor_y: f32,
    neighbor_serial: u64,
    separation: f32,
) -> (f32, f32) {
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

/// Order the canonical member rows by serial in place. A stable sort of
/// `(serial, index)` gives each incoming row its destination position; rows
/// then move to their destinations in cycles with swaps, so only out-of-place
/// rows are touched and equal serials keep their incoming order.
fn order_rows_by_serial(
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
    for start in 0..rows.len() {
        while positions[start] as usize != start {
            let target = positions[start] as usize;
            rows.swap(start, target);
            positions.swap(start, target);
        }
    }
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
            separation_push(0.0, 0.0, 1, 10.0, 0.0, 2, 0.0),
            (0.0, 0.0),
            "zero separation disables separation"
        );
        // dist 10, separation 16 -> weight (16 - 10) / 16 = 0.375.
        assert_eq!(
            separation_push(0.0, 0.0, 1, 10.0, 0.0, 2, 16.0),
            (-0.375, 0.0)
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 10.0, 0.0, 2, 10.0),
            (0.0, 0.0),
            "dist equal to separation pushes nothing"
        );
        assert_eq!(
            separation_push(0.0, 0.0, 1, 11.0, 0.0, 2, 10.0),
            (0.0, 0.0),
            "beyond separation pushes nothing"
        );
        // Coincident positions: the smaller serial is pushed to -x, the larger
        // to +x, independent of neighbour visit order.
        assert_eq!(
            separation_push(5.0, 5.0, 10, 5.0, 5.0, 11, 16.0),
            (-1.0, 0.0)
        );
        assert_eq!(
            separation_push(5.0, 5.0, 11, 5.0, 5.0, 10, 16.0),
            (1.0, 0.0)
        );
        let dist = libm::sqrtf(25.0);
        let weight = (10.0 - dist) / 10.0;
        assert_eq!(
            separation_push(0.0, 0.0, 1, 3.0, 4.0, 2, 10.0),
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
        let entity = Entity::try_from_bits(serial + 1).expect("index-only entity bits are valid");
        SwarmRow {
            entity,
            serial,
            x,
            y,
            team,
            profile_serial: 1,
            profile,
            hp: 10.0,
            cooldown: 0,
        }
    }

    fn build_scratch(rows: &mut [SwarmRow]) -> (SwarmScratch, f32) {
        rows.sort_unstable_by_key(|row| row.serial);
        let mut scratch = SwarmScratch::default();
        scratch.begin_beat();
        let edge = max_separation(rows);
        let flat = build_grids(
            rows,
            edge,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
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
        let mut rows = Vec::with_capacity(600);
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
            rows.push(test_row(serial, team, x, y, profile));
        }
        let (scratch, edge) = build_scratch(&mut rows);
        let mut neighbors = Vec::new();
        let mut targets_found = 0u32;
        let mut pushes_found = 0u32;
        for i in 0..rows.len() {
            let row = rows[i];
            let Some(profile) = row.profile else {
                continue;
            };
            let (target, _) = chase_target(
                ChaseGrids::Flat(&scratch.chase),
                &row,
                profile.sight,
                scratch.chase_coords[i],
            );
            let ((push_x, push_y), _) = separation_push_for_row_flat(
                &rows,
                &scratch.separation,
                &mut neighbors,
                i,
                &row,
                profile.separation,
                edge,
                scratch.separation_coords[i],
            );
            let (hash_target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &row,
                profile.sight,
                scratch.chase_coords[i],
            );
            let ((hash_push_x, hash_push_y), _) = separation_push_for_row(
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
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                let (px, py) = separation_push(
                    row.x,
                    row.y,
                    row.serial,
                    neighbor.x,
                    neighbor.y,
                    neighbor.serial,
                    profile.separation,
                );
                brute_x += px;
                brute_y += py;
            }
            assert_eq!(target, brute_target, "row {i} target");
            assert_eq!(hash_target, brute_target, "row {i} fallback target");
            assert_eq!(push_x.to_bits(), brute_x.to_bits(), "row {i} push_x");
            assert_eq!(push_y.to_bits(), brute_y.to_bits(), "row {i} push_y");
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
            &rows[2],
            256.0,
            scratch.chase_coords[2],
        );
        assert_eq!(
            target,
            Some(0),
            "the smaller row wins the equal-distance tie"
        );
        let (hash_target, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows[2],
            256.0,
            scratch.chase_coords[2],
        );
        assert_eq!(
            hash_target,
            Some(0),
            "the fallback grid keeps the smaller row on the equal-distance tie"
        );
    }

    #[test]
    fn separation_sums_contributors_in_row_order_across_cells() {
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
        let ((push_x, push_y), tests) = separation_push_for_row_flat(
            &rows,
            &scratch.separation,
            &mut neighbors,
            0,
            &rows[0],
            16.0,
            edge,
            scratch.separation_coords[0],
        );
        assert_eq!(tests, 4, "every fixture neighbour is tested");
        let order: Vec<u32> = neighbors.iter().map(|neighbor| neighbor.0).collect();
        assert_eq!(order, vec![1, 2, 3, 4], "contributors are sorted by row");
        let mut expected_x = 0.0f32;
        let mut expected_y = 0.0f32;
        for neighbor in &rows[1..] {
            let (px, py) = separation_push(
                rows[0].x,
                rows[0].y,
                rows[0].serial,
                neighbor.x,
                neighbor.y,
                neighbor.serial,
                16.0,
            );
            assert!(
                px != 0.0 || py != 0.0,
                "every fixture neighbour contributes"
            );
            expected_x += px;
            expected_y += py;
        }
        assert_eq!(push_x.to_bits(), expected_x.to_bits());
        assert_eq!(push_y.to_bits(), expected_y.to_bits());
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
    fn pairs_separation_matches_the_per_row_query_bit_for_bit() {
        let sep16 = Some(test_profile(200.0, 16.0));
        let sep20 = Some(test_profile(200.0, 20.0));
        let zero = Some(test_profile(200.0, 0.0));
        let mut rows = vec![
            test_row(1, 0, 0.0, 0.0, sep16),
            test_row(2, 1, 0.0, 0.0, sep20),
            test_row(3, 0, 5.0, 0.0, sep20),
            test_row(4, 1, 5.0, 0.0, sep20),
            test_row(5, 0, 12.0, 7.0, zero),
            test_row(6, 1, -10.0, 4.0, None),
            test_row(7, 1, -10.0, 4.0, None),
            test_row(8, 0, 3.0, 14.0, sep16),
            test_row(9, 1, 14.0, 1.0, sep20),
            test_row(10, 0, -2.0, -1.0, sep16),
        ];
        let (scratch, edge) = build_scratch(&mut rows);
        let mut expected_push = vec![(0.0f32, 0.0f32); rows.len()];
        let mut expected_tests = 0u64;
        let mut neighbors = Vec::new();
        if edge > 0.0 {
            for i in 0..rows.len() {
                let row = rows[i];
                let Some(profile) = row.profile else {
                    expected_push[i] = (0.0, 0.0);
                    continue;
                };
                let ((push_x, push_y), tests) = separation_push_for_row_flat(
                    &rows,
                    &scratch.separation,
                    &mut neighbors,
                    i,
                    &row,
                    profile.separation,
                    edge,
                    scratch.separation_coords[i],
                );
                expected_push[i] = (push_x, push_y);
                expected_tests = expected_tests.saturating_add(tests);
            }
        }
        let mut push = vec![(0.0f32, 0.0f32); rows.len()];
        let tests = separation_pass_pairs(
            &rows,
            &scratch.separation,
            &mut push,
            &mut neighbors,
            &scratch.separation_coords,
        );
        assert_eq!(
            tests, expected_tests,
            "pairwise separation counts the same tests as the per-row query"
        );
        for i in 0..rows.len() {
            assert_eq!(
                push[i].0.to_bits(),
                expected_push[i].0.to_bits(),
                "row {i} push_x"
            );
            assert_eq!(
                push[i].1.to_bits(),
                expected_push[i].1.to_bits(),
                "row {i} push_y"
            );
        }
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
        let cell = scratch.separation.cell_entries(0, 0);
        assert!(
            cell.iter().any(|entry| entry.row == 2),
            "the row at 19.0 shares the edge-20 cell with the origin"
        );
        let mut neighbors = Vec::new();
        for i in 0..rows.len() {
            let row = rows[i];
            let Some(profile) = row.profile else {
                continue;
            };
            let ((push_x, push_y), _) = separation_push_for_row_flat(
                &rows,
                &scratch.separation,
                &mut neighbors,
                i,
                &row,
                profile.separation,
                edge,
                scratch.separation_coords[i],
            );
            let ((hash_push_x, hash_push_y), _) = separation_push_for_row(
                &rows,
                &scratch.separation_fallback,
                &mut neighbors,
                i,
                &row,
                profile.separation,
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
                    neighbor.x,
                    neighbor.y,
                    neighbor.serial,
                    profile.separation,
                );
                expected_x += px;
                expected_y += py;
            }
            assert_eq!(push_x.to_bits(), expected_x.to_bits(), "row {i} push_x");
            assert_eq!(push_y.to_bits(), expected_y.to_bits(), "row {i} push_y");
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
        let ((push_x, push_y), tests) = separation_push_for_row_flat(
            &zero_rows,
            &zero_scratch.separation,
            &mut neighbors,
            0,
            &zero_rows[0],
            0.0,
            zero_edge,
            (0, 0),
        );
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
        let profile = Some(test_profile(256.0, 0.0));
        let mut rows = vec![
            test_row(1, 2, 0.0, 0.0, profile),
            test_row(2, 0, 0.0, 10.0, profile),
            test_row(3, 1, 10.0, 0.0, profile),
            test_row(4, 0, 100.0, 0.0, profile),
            test_row(5, 0, 0.0, -10.0, profile),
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
        for i in 0..rows.len() {
            let row = rows[i];
            let profile = row.profile.expect("every fixture row resolves");
            let (target, _) = chase_target(
                ChaseGrids::Flat(&scratch.chase),
                &row,
                profile.sight,
                scratch.chase_coords[i],
            );
            let (hash_target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &row,
                profile.sight,
                scratch.chase_coords[i],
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
            &rows[2],
            256.0,
            scratch.chase_coords[2],
        );
        assert_eq!(target, Some(0), "the equal zero-distance tie goes to row 0");
        let (hash_target, _) = chase_target(
            ChaseGrids::Hash(&scratch.chase_fallback),
            &rows[2],
            256.0,
            scratch.chase_coords[2],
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
        let ((push_x, push_y), _) = separation_push_for_row_flat(
            &rows,
            &scratch.separation,
            &mut neighbors,
            1,
            &rows[1],
            1.0e-25,
            edge,
            scratch.separation_coords[1],
        );
        let (expected_x, expected_y) = separation_push(
            rows[1].x,
            rows[1].y,
            rows[1].serial,
            rows[0].x,
            rows[0].y,
            rows[0].serial,
            1.0e-25,
        );
        assert_eq!(push_x.to_bits(), expected_x.to_bits());
        assert_eq!(push_y.to_bits(), expected_y.to_bits());
        assert_eq!((push_x, push_y), (1.0, 0.0));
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
    }

    #[test]
    fn over_budget_bounding_box_uses_the_hash_fallback_and_matches_brute_force() {
        let profile_cycle = [
            test_profile(256.0, 16.0),
            test_profile(148.0, 20.0),
            test_profile(192.0, 0.0),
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
        scratch.begin_beat();
        let edge = max_separation(&rows);
        let flat = build_grids(
            &rows,
            edge,
            &mut scratch.chase,
            &mut scratch.separation,
            &mut scratch.chase_coords,
            &mut scratch.separation_coords,
            &mut scratch.chase_fallback,
            &mut scratch.separation_fallback,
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
            let Some(profile) = row.profile else {
                continue;
            };
            let (target, _) = chase_target(
                ChaseGrids::Hash(&scratch.chase_fallback),
                &row,
                profile.sight,
                scratch.chase_coords[i],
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
            for (j, neighbor) in rows.iter().enumerate() {
                if j == i {
                    continue;
                }
                let (px, py) = separation_push(
                    row.x,
                    row.y,
                    row.serial,
                    neighbor.x,
                    neighbor.y,
                    neighbor.serial,
                    profile.separation,
                );
                brute_x += px;
                brute_y += py;
            }
            assert_eq!(target, brute_target, "row {i} target");
            assert_eq!(push_x.to_bits(), brute_x.to_bits(), "row {i} push_x");
            assert_eq!(push_y.to_bits(), brute_y.to_bits(), "row {i} push_y");
        }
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
        order_rows_by_serial(&mut rows, &mut order, &mut positions, &mut sort_buffer);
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
        order_rows_by_serial(&mut high, &mut order, &mut positions, &mut sort_buffer);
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
}
