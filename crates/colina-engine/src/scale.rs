//! Columns of the scale layer and the swarm health-bar channel.
//!
//! The scale layer is presentation data: the host steps its pools by frame
//! time and packs them as axis-aligned solid world quads, so the renderer
//! knows only the [`QuadCols`] column shape. This module owns that shape, the
//! two-run [`ScaleCols`] view and the [`SwarmBar`] key the engine produces
//! from damaged live members; it stores nothing.

use std::collections::BTreeMap;

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::*;

use crate::components::{SwarmMember, SwarmProfile, Team};
use crate::identity::OrderSerial;
use crate::world::EngineWorld;

/// One frame's axis-aligned solid world quads: centre, full size, linear RGBA.
#[derive(Clone, Copy)]
pub struct QuadCols<'a> {
    pub x: &'a [f32],
    pub y: &'a [f32],
    pub width: &'a [f32],
    pub height: &'a [f32],
    pub color: &'a [[f32; 4]],
}

/// The scale layer's two runs: fading corpses (under the sprites) and health
/// bars (over every sprite).
#[derive(Clone, Copy)]
pub struct ScaleCols<'a> {
    pub ghosts: QuadCols<'a>,
    pub bars: QuadCols<'a>,
}

/// One damaged live member, keyed by its sprite row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwarmBar {
    pub row: u32,
    pub ratio: f32,
    pub team: u8,
}

impl EngineWorld {
    /// Collect one health-bar entry for every damaged live swarm member.
    ///
    /// `out` is cleared first. A member is included when it still has life
    /// (`hp > 0`), has lost some (`hp < profile.health`), its profile serial
    /// resolves to a valid [`SwarmProfile`], it carries a `Team` and the
    /// sprite columns give it a row. The ratio is `hp / health` clamped to
    /// `0..=1`. Entries come out in ascending `row` order, ties broken by
    /// ascending `OrderSerial`.
    ///
    /// The result is recomputed on every call from the current world state;
    /// rows are stable between structural refreshes, so a host calls this
    /// once per frame after the tick refreshed the sprite columns.
    pub fn fill_swarm_bars(&mut self, out: &mut Vec<SwarmBar>) {
        out.clear();
        let world = self.world();
        let mut health_by_serial: BTreeMap<u64, f32> = BTreeMap::new();
        if let Some(profiles) = QueryState::<(&OrderSerial, &SwarmProfile)>::try_new(world) {
            for (serial, profile) in profiles.iter_manual(world) {
                if profile.validate().is_ok() {
                    health_by_serial.insert(serial.0, profile.health);
                }
            }
        }
        let mut bars: Vec<(u32, u64, f32, u8)> = Vec::new();
        if let Some(members) =
            QueryState::<(Entity, &SwarmMember, Option<&Team>, Option<&OrderSerial>)>::try_new(
                world,
            )
        {
            for (entity, member, team, serial) in members.iter_manual(world) {
                let Some(team) = team else {
                    continue;
                };
                let Some(&health) = health_by_serial.get(&member.profile) else {
                    continue;
                };
                if !(member.hp > 0.0 && member.hp < health) {
                    continue;
                }
                let ratio = (member.hp / health).clamp(0.0, 1.0);
                if !ratio.is_finite() {
                    continue;
                }
                let Some(row) = self.sprites().row_of(entity) else {
                    continue;
                };
                bars.push((
                    row,
                    serial.map_or(u64::MAX, |serial| serial.0),
                    ratio,
                    team.0,
                ));
            }
        }
        bars.sort_unstable_by_key(|&(row, serial, _, _)| (row, serial));
        for (row, _, ratio, team) in bars {
            out.push(SwarmBar { row, ratio, team });
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec2;

    use super::*;
    use crate::ordering::RenderOrder;
    use crate::transform::{GlobalTransform, LocalTransform};

    const PROFILE_SERIAL: u64 = 100;

    fn member(profile: u64, hp: f32) -> SwarmMember {
        SwarmMember {
            profile,
            hp,
            cooldown: 0,
        }
    }

    /// Spawn a member that the sprite columns will pick up (a transform plus
    /// the four components the column collector requires).
    fn spawn_sprite_member(
        world: &mut EngineWorld,
        serial: u64,
        team: u8,
        profile: u64,
        hp: f32,
        x: f32,
    ) -> Entity {
        let local = LocalTransform::from_translation(Vec2::new(x, 0.0));
        world
            .world_mut()
            .spawn((
                local,
                GlobalTransform::from_local(local),
                RenderOrder::default(),
                OrderSerial(serial),
                Team(team),
                member(profile, hp),
            ))
            .id()
    }

    fn spawn_profile(world: &mut EngineWorld, serial: u64, profile: SwarmProfile) {
        world.world_mut().spawn((OrderSerial(serial), profile));
    }

    #[test]
    fn only_damaged_live_members_with_a_profile_team_and_row_come_out_in_row_order() {
        let mut world = EngineWorld::with_seed(1);
        spawn_profile(
            &mut world,
            PROFILE_SERIAL,
            SwarmProfile {
                health: 20.0,
                ..SwarmProfile::DEFAULT
            },
        );
        spawn_profile(
            &mut world,
            101,
            SwarmProfile {
                health: f32::NAN,
                ..SwarmProfile::DEFAULT
            },
        );
        // Spawned out of serial order; the fresh rows sort by serial, so the
        // query order is not the row order.
        spawn_sprite_member(&mut world, 30, 1, PROFILE_SERIAL, 5.0, 30.0);
        spawn_sprite_member(&mut world, 10, 0, PROFILE_SERIAL, 10.0, 10.0);
        spawn_sprite_member(&mut world, 20, 0, PROFILE_SERIAL, 15.0, 20.0);
        // Excluded: full health, dead, dangling profile, invalid profile,
        // and a member with no sprite row.
        spawn_sprite_member(&mut world, 40, 0, PROFILE_SERIAL, 20.0, 40.0);
        spawn_sprite_member(&mut world, 50, 0, PROFILE_SERIAL, 0.0, 50.0);
        spawn_sprite_member(&mut world, 60, 0, 999, 5.0, 60.0);
        spawn_sprite_member(&mut world, 70, 0, 101, 5.0, 70.0);
        world
            .world_mut()
            .spawn((OrderSerial(80), Team(0), member(PROFILE_SERIAL, 5.0)));
        world.refresh_sprites();

        let mut out = vec![SwarmBar {
            row: 99,
            ratio: 0.5,
            team: 1,
        }];
        world.fill_swarm_bars(&mut out);

        assert_eq!(out.len(), 3, "only the three damaged live members");
        let rows: Vec<u32> = out.iter().map(|bar| bar.row).collect();
        assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "rows ascend");
        // Serial 10 -> row 0, serial 20 -> row 1, serial 30 -> row 2.
        assert_eq!(
            out,
            vec![
                SwarmBar {
                    row: 0,
                    ratio: 0.5,
                    team: 0,
                },
                SwarmBar {
                    row: 1,
                    ratio: 0.75,
                    team: 0,
                },
                SwarmBar {
                    row: 2,
                    ratio: 0.25,
                    team: 1,
                },
            ]
        );
    }

    #[test]
    fn an_empty_world_clears_the_output() {
        let mut world = EngineWorld::with_seed(2);
        let mut out = vec![SwarmBar {
            row: 3,
            ratio: 0.5,
            team: 0,
        }];
        world.fill_swarm_bars(&mut out);
        assert!(out.is_empty(), "no members means no bars");
    }

    #[test]
    fn a_member_whose_sprite_row_disappears_is_skipped() {
        let mut world = EngineWorld::with_seed(3);
        spawn_profile(
            &mut world,
            100,
            SwarmProfile {
                health: 10.0,
                ..SwarmProfile::DEFAULT
            },
        );
        let entity = spawn_sprite_member(&mut world, 1, 0, 100, 4.0, 0.0);
        world.refresh_sprites();
        let mut out = Vec::new();
        world.fill_swarm_bars(&mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].row, 0);
        // Remove the sprite row (no transform and no column components) and
        // rebuild: the member is still alive but has no row to draw at.
        world
            .world_mut()
            .entity_mut(entity)
            .remove::<GlobalTransform>();
        world
            .world_mut()
            .entity_mut(entity)
            .remove::<LocalTransform>();
        world.refresh_sprites();
        world.fill_swarm_bars(&mut out);
        assert!(out.is_empty());
    }
}
