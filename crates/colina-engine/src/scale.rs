//! Columns of the scale layer and the swarm health-bar channel.
//!
//! The scale layer is presentation data: the host steps its pools by frame
//! time and packs them as axis-aligned solid world quads, so the renderer
//! knows only the [`QuadCols`] column shape. This module owns that shape, the
//! two-run [`ScaleCols`] view and the [`SwarmBar`] key the engine produces
//! from damaged live members; it stores nothing.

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

/// Reusable row-indexed scratch for [`EngineWorld::fill_swarm_bars_with_scratch`].
///
/// Derived display data only: default empty, never hashed, saved or
/// snapshotted. Row marks carry a generation stamp so a frame only touches
/// its own rows, and the profile table is a small sorted vector reused across
/// frames.
#[derive(Default)]
pub struct SwarmBarScratch {
    /// Valid `(profile serial, health)` pairs sorted by serial.
    profiles: Vec<(u64, f32)>,
    /// Row mark stamp; a row belongs to this frame when it equals `stamp`.
    marks: Vec<u32>,
    /// Ratio per marked row, parallel to `marks`.
    ratios: Vec<f32>,
    /// Team per marked row, parallel to `marks`.
    teams: Vec<u8>,
    /// Rows outside the current sprite row count, kept sorted like the old
    /// full sort. Normally empty.
    overflow: Vec<(u32, u64, f32, u8)>,
    /// Current frame's mark stamp.
    stamp: u32,
}

impl SwarmBarScratch {
    /// An empty scratch, ready for the first fill.
    pub fn new() -> Self {
        Self::default()
    }

    fn begin_frame(&mut self) {
        self.profiles.clear();
        self.overflow.clear();
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    fn prepare_rows(&mut self, rows: usize) {
        if self.marks.len() < rows {
            self.marks.resize(rows, 0);
            self.ratios.resize(rows, 0.0);
            self.teams.resize(rows, 0);
        }
    }

    fn profile_health(&self, profile: u64) -> Option<f32> {
        self.profiles
            .binary_search_by_key(&profile, |&(serial, _)| serial)
            .ok()
            .map(|index| self.profiles[index].1)
    }

    fn emit(&mut self, row_count: usize, out: &mut Vec<SwarmBar>) {
        for row in 0..row_count {
            if self.marks[row] == self.stamp {
                out.push(SwarmBar {
                    row: row as u32,
                    ratio: self.ratios[row],
                    team: self.teams[row],
                });
            }
        }
        if !self.overflow.is_empty() {
            self.overflow
                .sort_unstable_by_key(|&(row, serial, _, _)| (row, serial));
            for &(row, _, ratio, team) in &self.overflow {
                out.push(SwarmBar { row, ratio, team });
            }
        }
    }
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
        let mut scratch = SwarmBarScratch::default();
        self.fill_swarm_bars_with_scratch(&mut scratch, out);
    }

    /// [`Self::fill_swarm_bars`] with caller-owned reusable scratch: one
    /// member scan marks row slots, then a single ascending row sweep emits
    /// `out` without a per-frame bar vector, sort or profile map.
    pub fn fill_swarm_bars_with_scratch(
        &mut self,
        scratch: &mut SwarmBarScratch,
        out: &mut Vec<SwarmBar>,
    ) {
        out.clear();
        scratch.begin_frame();
        let world = self.world();
        if let Some(profiles) = QueryState::<(&OrderSerial, &SwarmProfile)>::try_new(world) {
            for (serial, profile) in profiles.iter_manual(world) {
                if profile.validate().is_ok() {
                    scratch.profiles.push((serial.0, profile.health));
                }
            }
        }
        scratch.profiles.sort_by_key(|&(serial, _)| serial);
        // Duplicate profile serials keep the last query-visited value, like
        // the former sequential BTreeMap insert.
        let mut write = 0usize;
        for read in 0..scratch.profiles.len() {
            let (serial, health) = scratch.profiles[read];
            if write > 0 && scratch.profiles[write - 1].0 == serial {
                scratch.profiles[write - 1].1 = health;
            } else {
                scratch.profiles[write] = (serial, health);
                write += 1;
            }
        }
        scratch.profiles.truncate(write);
        let row_count = self.sprites().len();
        scratch.prepare_rows(row_count);
        let stamp = scratch.stamp;
        if let Some(members) =
            QueryState::<(Entity, &SwarmMember, Option<&Team>, Option<&OrderSerial>)>::try_new(
                world,
            )
        {
            for (entity, member, team, serial) in members.iter_manual(world) {
                let Some(team) = team else {
                    continue;
                };
                let Some(health) = scratch.profile_health(member.profile) else {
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
                let row_index = row as usize;
                if row_index < row_count {
                    if scratch.marks[row_index] != stamp {
                        scratch.marks[row_index] = stamp;
                        scratch.ratios[row_index] = ratio;
                        scratch.teams[row_index] = team.0;
                    }
                } else {
                    scratch.overflow.push((
                        row,
                        serial.map_or(u64::MAX, |serial| serial.0),
                        ratio,
                        team.0,
                    ));
                }
            }
        }
        scratch.emit(row_count, out);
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

    fn legacy_fill_swarm_bars(world: &mut EngineWorld, out: &mut Vec<SwarmBar>) {
        use std::collections::BTreeMap;

        out.clear();
        let world_ref = world.world();
        let mut health_by_serial: BTreeMap<u64, f32> = BTreeMap::new();
        if let Some(profiles) = QueryState::<(&OrderSerial, &SwarmProfile)>::try_new(world_ref) {
            for (serial, profile) in profiles.iter_manual(world_ref) {
                if profile.validate().is_ok() {
                    health_by_serial.insert(serial.0, profile.health);
                }
            }
        }
        let mut bars: Vec<(u32, u64, f32, u8)> = Vec::new();
        if let Some(members) =
            QueryState::<(Entity, &SwarmMember, Option<&Team>, Option<&OrderSerial>)>::try_new(
                world_ref,
            )
        {
            for (entity, member, team, serial) in members.iter_manual(world_ref) {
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
                let Some(row) = world.sprites().row_of(entity) else {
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

    fn assert_fill_matches_legacy(world: &mut EngineWorld, scratch: &mut SwarmBarScratch) {
        let mut legacy = Vec::new();
        legacy_fill_swarm_bars(world, &mut legacy);
        let mut wrapper = Vec::new();
        world.fill_swarm_bars(&mut wrapper);
        assert_eq!(wrapper, legacy, "wrapper diverged from the legacy fill");
        let mut out = vec![SwarmBar {
            row: 99,
            ratio: 0.5,
            team: 1,
        }];
        world.fill_swarm_bars_with_scratch(scratch, &mut out);
        assert_eq!(out, legacy, "scratch fill diverged from the legacy fill");
    }

    #[test]
    fn scratch_fill_matches_the_legacy_fill_across_profiles_and_member_states() {
        let mut world = EngineWorld::with_seed(7);
        spawn_profile(
            &mut world,
            100,
            SwarmProfile {
                health: 20.0,
                ..SwarmProfile::DEFAULT
            },
        );
        spawn_profile(
            &mut world,
            100,
            SwarmProfile {
                health: 30.0,
                ..SwarmProfile::DEFAULT
            },
        );
        spawn_profile(
            &mut world,
            101,
            SwarmProfile {
                health: 5.0,
                ..SwarmProfile::DEFAULT
            },
        );
        spawn_profile(
            &mut world,
            102,
            SwarmProfile {
                health: f32::NAN,
                ..SwarmProfile::DEFAULT
            },
        );
        // Out of serial order; rows sort by serial, not query or serial order.
        spawn_sprite_member(&mut world, 40, 1, 100, 5.0, 40.0);
        spawn_sprite_member(&mut world, 10, 0, 100, 15.0, 10.0);
        spawn_sprite_member(&mut world, 30, 1, 101, 2.5, 30.0);
        spawn_sprite_member(&mut world, 20, 0, 101, 5.0, 20.0);
        spawn_sprite_member(&mut world, 50, 0, 100, 30.0, 50.0);
        spawn_sprite_member(&mut world, 60, 0, 100, 0.0, 60.0);
        spawn_sprite_member(&mut world, 70, 0, 100, f32::NAN, 70.0);
        spawn_sprite_member(&mut world, 80, 0, 102, 1.0, 80.0);
        spawn_sprite_member(&mut world, 90, 0, 999, 1.0, 90.0);
        spawn_sprite_member(&mut world, 100, 0, 100, 31.0, 100.0);
        // A member with no Team, a member with no sprite row and a member
        // without an OrderSerial.
        world
            .world_mut()
            .spawn((OrderSerial(110), member(100, 5.0)));
        world
            .world_mut()
            .spawn((OrderSerial(120), Team(0), member(100, 5.0)));
        let local = LocalTransform::from_translation(Vec2::new(130.0, 0.0));
        world.world_mut().spawn((
            local,
            GlobalTransform::from_local(local),
            RenderOrder::default(),
            Team(1),
            member(100, 5.0),
        ));
        world.refresh_sprites();

        let mut scratch = SwarmBarScratch::new();
        assert_fill_matches_legacy(&mut world, &mut scratch);
        let mut out = Vec::new();
        world.fill_swarm_bars_with_scratch(&mut scratch, &mut out);
        assert_eq!(out.len(), 3);
        assert!(out.windows(2).all(|pair| pair[0].row < pair[1].row));
        let mut repeated = Vec::new();
        world.fill_swarm_bars_with_scratch(&mut scratch, &mut repeated);
        assert_eq!(repeated, out, "reusing the scratch keeps the same bars");
    }

    #[test]
    fn scratch_fill_handles_many_rows_shrinking_tables_and_stale_marks() {
        let mut world = EngineWorld::with_seed(8);
        spawn_profile(
            &mut world,
            100,
            SwarmProfile {
                health: 100.0,
                ..SwarmProfile::DEFAULT
            },
        );
        spawn_profile(
            &mut world,
            101,
            SwarmProfile {
                health: 50.0,
                ..SwarmProfile::DEFAULT
            },
        );
        let entities: Vec<Entity> = (0..1_500u64)
            .map(|i| {
                let profile = if i % 3 == 0 { 101 } else { 100 };
                let hp = if i % 5 == 0 {
                    0.0
                } else if i % 7 == 0 {
                    100.0
                } else {
                    (i % 40 + 1) as f32
                };
                spawn_sprite_member(&mut world, i + 1, (i % 2) as u8, profile, hp, i as f32)
            })
            .collect();
        world.refresh_sprites();
        let mut scratch = SwarmBarScratch::new();
        assert_fill_matches_legacy(&mut world, &mut scratch);
        let mut out = Vec::new();
        world.fill_swarm_bars_with_scratch(&mut scratch, &mut out);
        assert!(out.len() > 500);
        assert!(out.windows(2).all(|pair| pair[0].row < pair[1].row));

        for (index, entity) in entities.iter().enumerate() {
            if index % 4 == 0 || index > 1_200 {
                world.world_mut().entity_mut(*entity).despawn();
            }
        }
        world.refresh_sprites();
        assert_fill_matches_legacy(&mut world, &mut scratch);
        world.fill_swarm_bars_with_scratch(&mut scratch, &mut out);
        assert!(out
            .iter()
            .all(|bar| (bar.row as usize) < world.sprites().len()));

        let live: Vec<Entity> = entities
            .iter()
            .copied()
            .filter(|entity| world.world().get_entity(*entity).is_ok())
            .collect();
        for entity in live {
            world.world_mut().entity_mut(entity).despawn();
        }
        world.refresh_sprites();
        assert_fill_matches_legacy(&mut world, &mut scratch);
    }

    #[test]
    fn scratch_emit_orders_out_of_range_rows_and_ignores_stale_marks() {
        let mut scratch = SwarmBarScratch::new();
        scratch.stamp = 7;
        scratch.marks = vec![7, 0, 7, 7];
        scratch.ratios = vec![0.25, 0.0, 0.5, 0.75];
        scratch.teams = vec![0, 0, 1, 0];
        scratch.overflow = vec![(9, 20, 0.1, 1), (9, 10, 0.2, 0), (5, 1, 0.3, 1)];
        let mut out = Vec::new();
        scratch.emit(2, &mut out);
        assert_eq!(
            out,
            vec![
                SwarmBar {
                    row: 0,
                    ratio: 0.25,
                    team: 0,
                },
                SwarmBar {
                    row: 5,
                    ratio: 0.3,
                    team: 1,
                },
                SwarmBar {
                    row: 9,
                    ratio: 0.2,
                    team: 0,
                },
                SwarmBar {
                    row: 9,
                    ratio: 0.1,
                    team: 1,
                },
            ]
        );

        scratch.stamp = u32::MAX;
        scratch.marks = vec![u32::MAX; 4];
        scratch.begin_frame();
        assert_eq!(scratch.stamp, 1);
        assert!(scratch.marks.iter().all(|mark| *mark == 0));
    }
}
