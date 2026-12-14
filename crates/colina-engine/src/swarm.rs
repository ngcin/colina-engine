//! Deterministic swarm spawning and recycling.
//!
//! One authoring profile node drives a whole formation: [`EngineWorld::spawn_swarm`]
//! creates `count` members in one deterministic grid around a centre and
//! [`EngineWorld::recycle_swarm`] removes them again in `OrderSerial` order.
//! Both primitives are plain world mutations (no Sim system, no script surface
//! yet); the per-beat behaviour lives in the swarm system of a later batch.
//!
//! Positions use only `f32` arithmetic on integer indices and the column count
//! uses an integer square root, so the same parameters and serials produce the
//! same entities on native and wasm.

use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::components::{SwarmMember, SwarmProfile, Team, Velocity};
use crate::identity::{OrderSerial, OrderSerialAllocator};
use crate::layers::VisibilityLayer;
use crate::ordering::RenderOrder;
use crate::transform::{GlobalTransform, LocalTransform};
use crate::world::EngineWorld;

/// Most members one [`EngineWorld::spawn_swarm`] call may create.
pub const MAX_SWARM_SPAWN: u32 = 65_536;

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
}

/// Matching members in recycle order: ascending `OrderSerial`, filtered by
/// `team` when given. A member without a serial has no place in the order and
/// is left alone.
fn swarm_members_in_recycle_order(world: &World, team: Option<u8>) -> Vec<Entity> {
    let mut rows: Vec<(u64, Entity)> =
        match QueryState::<(Entity, &OrderSerial, &SwarmMember, Option<&Team>)>::try_new(world) {
            Some(query) => query
                .iter_manual(world)
                .filter(|(_, _, _, entity_team)| match team {
                    None => true,
                    Some(team) => entity_team.is_some_and(|entity_team| entity_team.0 == team),
                })
                .map(|(entity, serial, _, _)| (serial.0, entity))
                .collect(),
            None => Vec::new(),
        };
    rows.sort_unstable_by_key(|(serial, _)| *serial);
    rows.into_iter().map(|(_, entity)| entity).collect()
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
}
