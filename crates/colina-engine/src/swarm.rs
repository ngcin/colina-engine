//! Deterministic swarm spawning, recycling and per-beat behaviour.
//!
//! One authoring profile node drives a whole formation: [`EngineWorld::spawn_swarm`]
//! creates `count` members in one deterministic grid around a centre and
//! [`EngineWorld::recycle_swarm`] removes them again in `OrderSerial` order.
//! The audited [`swarm`] system is the 10 Hz behaviour beat: every sixth fixed
//! tick it rebuilds the profile table, the canonical member rows and a
//! persistent spatial hash, picks targets, writes `Velocity`, settles attacks
//! into the bounded [`SwarmEvents`] queue and reaps members whose `hp` reached
//! zero, all in ascending `OrderSerial` row order.
//!
//! Positions use only `f32` arithmetic on integer indices and the column count
//! uses an integer square root, so the same parameters and serials produce the
//! same entities on native and wasm. Distances use squared values or
//! `libm::sqrtf` only; no `HashMap` key order, wall clock or stateful RNG is
//! read.

use std::collections::{BTreeMap, HashMap, VecDeque};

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
    /// Grid candidates inspected since the last take (after dedup, self excluded).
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

/// Persistent per-beat scratch for the swarm system: the spatial hash, the
/// canonical member rows and the reusable buffers of one 10 Hz beat.
///
/// Derived data only: default empty, never hashed, saved or copied into a play
/// snapshot. The grid keeps its bucket capacities across beats and is cleared
/// and rebuilt from components at the start of each beat; queries never walk
/// `HashMap` key order.
#[derive(Resource, Default)]
pub struct SwarmScratch {
    /// Cell -> canonical row indices, pushed in ascending `OrderSerial` order.
    buckets: HashMap<(i64, i64), Vec<u32>>,
    /// Live usable members in canonical (`OrderSerial`) order for this beat.
    rows: Vec<SwarmRow>,
    /// `serial -> SwarmProfile` table, sorted by serial for binary search.
    profiles: Vec<(u64, SwarmProfile)>,
    /// Reusable candidate row buffer for one query.
    candidates: Vec<u32>,
    /// Target row chosen in the movement pass, per canonical row.
    targets: Vec<Option<u32>>,
    /// Per-team position sums accumulated in canonical row order.
    teams: BTreeMap<u8, TeamSum>,
    /// Combat events produced by this beat, pushed to `SwarmEvents` in order.
    events: Vec<SwarmEvent>,
}

impl SwarmScratch {
    /// Clear the per-beat state, keeping the grid buckets and buffer capacities.
    fn begin_beat(&mut self) {
        for bucket in self.buckets.values_mut() {
            bucket.clear();
        }
        self.rows.clear();
        self.profiles.clear();
        self.candidates.clear();
        self.targets.clear();
        self.teams.clear();
        self.events.clear();
    }
}

/// Audited `Sim` system: the swarm behaviour beat.
///
/// Runs after `propagate_transforms` and before `despawn_dead` with no run
/// condition. Only every sixth fixed tick (`SimTick.tick % 6 == 0`, the first
/// beat is tick 6) does a beat run: rebuild the profile table, the canonical
/// member rows and the persistent spatial hash, pick targets, write `Velocity`,
/// settle attacks and reap members with `hp <= 0` at the beat end. Every pass
/// walks the canonical `OrderSerial` row order; no `HashMap` key order, wall
/// clock or stateful RNG is read.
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
        buckets,
        rows,
        profiles,
        candidates,
        targets,
        teams,
        events,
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
    rows.sort_unstable_by_key(|row| row.serial);

    // Persistent spatial hash: insert rows in canonical order, buckets keep
    // their capacity across beats.
    for (index, row) in rows.iter().enumerate() {
        let cell = (cell_coord(row.x), cell_coord(row.y));
        buckets.entry(cell).or_default().push(index as u32);
    }

    // Per-team position sums for the no-target centroid, in canonical order.
    for row in rows.iter() {
        let sum = teams.entry(row.team).or_default();
        sum.sum_x += row.x;
        sum.sum_y += row.y;
        sum.count = sum.count.saturating_add(1);
    }

    targets.resize(rows.len(), None);

    // Pass 1, canonical row order: target selection, separation and `Velocity`.
    let mut candidate_tests = 0u64;
    for i in 0..rows.len() {
        let row = rows[i];
        let Some(profile) = row.profile else {
            continue;
        };
        let search_radius = if profile.sight > profile.separation {
            profile.sight
        } else {
            profile.separation
        };
        collect_candidates(
            buckets,
            candidates,
            cell_coord(row.x),
            cell_coord(row.y),
            cell_radius(search_radius),
        );
        let sight2 = profile.sight * profile.sight;
        let separation = profile.separation;
        let mut best_target: Option<u32> = None;
        let mut best_d2 = f32::INFINITY;
        let mut push_x = 0.0f32;
        let mut push_y = 0.0f32;
        // Candidates are sorted ascending by row index, which is ascending
        // `OrderSerial` order; a strict `<` keeps the smaller serial on ties.
        for &candidate in candidates.iter() {
            let other_index = candidate as usize;
            if other_index == i {
                continue;
            }
            candidate_tests = candidate_tests.saturating_add(1);
            let neighbor = rows[other_index];
            let dx = row.x - neighbor.x;
            let dy = row.y - neighbor.y;
            let d2 = dx * dx + dy * dy;
            if neighbor.team != row.team && d2 <= sight2 && d2 < best_d2 {
                best_d2 = d2;
                best_target = Some(candidate);
            }
            let (px, py) = separation_push(
                row.x,
                row.y,
                row.serial,
                neighbor.x,
                neighbor.y,
                neighbor.serial,
                separation,
            );
            push_x += px;
            push_y += py;
        }
        let (chase_x, chase_y) = match best_target {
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
        targets[i] = best_target;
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

    // Beat end: mark first (already written above), reap every keyed member
    // with `hp <= 0` in ascending `OrderSerial` order through the same ordered
    // path `recycle_swarm` uses. Profile nodes carry no `SwarmMember` and stay.
    for row in keyed_swarm_members(world) {
        if row.member.hp <= 0.0 {
            if let Ok(entity_mut) = world.get_entity_mut(row.entity) {
                entity_mut.despawn();
            }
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
    member: SwarmMember,
}

/// Every member carrying an `OrderSerial`, ascending by serial. A member without
/// a serial has no place in the canonical order and is left out.
fn keyed_swarm_members(world: &World) -> Vec<KeyedSwarmMember> {
    let mut rows: Vec<KeyedSwarmMember> =
        match QueryState::<(Entity, &OrderSerial, &SwarmMember, Option<&Team>)>::try_new(world) {
            Some(query) => query
                .iter_manual(world)
                .map(|(entity, serial, member, team)| KeyedSwarmMember {
                    entity,
                    serial: serial.0,
                    team: team.map(|team| team.0),
                    member: *member,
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

/// Cells from the centre cell to cover `radius` world units: the smallest
/// integer `n` with `n * SWARM_CELL >= radius` (bounded by the profile ranges).
fn cell_radius(radius: f32) -> i64 {
    let mut cells: i64 = 0;
    while (cells as f32) * SWARM_CELL < radius {
        cells += 1;
    }
    cells
}

/// Fill `candidates` with every row index stored in the cells around
/// `(cell_x, cell_y)` within `radius` cells, sorted ascending and deduplicated.
/// Bucket lookups only; `HashMap` key order is never walked.
fn collect_candidates(
    buckets: &HashMap<(i64, i64), Vec<u32>>,
    candidates: &mut Vec<u32>,
    cell_x: i64,
    cell_y: i64,
    radius: i64,
) {
    candidates.clear();
    for x in (cell_x - radius)..=(cell_x + radius) {
        for y in (cell_y - radius)..=(cell_y + radius) {
            if let Some(bucket) = buckets.get(&(x, y)) {
                candidates.extend_from_slice(bucket);
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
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

/// Summed position and count of every team other than `own_team`, walking the
/// team table in ascending team order.
fn enemy_sums(teams: &BTreeMap<u8, TeamSum>, own_team: u8) -> (f32, f32, u32) {
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut count = 0u32;
    for (&team, sum) in teams {
        if team != own_team {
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
    fn grid_candidates_are_sorted_deduplicated_and_bounded() {
        let mut scratch = SwarmScratch::default();
        scratch.buckets.insert((0, 0), vec![5, 1, 5]);
        scratch.buckets.insert((1, 0), vec![3, 1]);
        scratch.buckets.insert((0, -1), vec![4]);
        scratch.buckets.insert((10, 10), vec![9]);
        let mut candidates = Vec::new();
        collect_candidates(&scratch.buckets, &mut candidates, 0, 0, 1);
        assert_eq!(candidates, vec![1, 3, 4, 5]);
        collect_candidates(&scratch.buckets, &mut candidates, 10, 10, 0);
        assert_eq!(candidates, vec![9], "the buffer is reused across queries");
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
