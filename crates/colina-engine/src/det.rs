//! Determinism probe scenarios: fixed scripts of engine calls whose state
//! digests are pinned as golden vectors and reconciled across native and wasm.

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::ChildOf;
use glam::Vec2;

use crate::components::{Health, Velocity};
use crate::rng::RngDomain;
use crate::state_hash::{state_hash, StateDigest, StateHashError};
use crate::transform::{reparent_preserving_world, set_world_position, LocalTransform};
use crate::world::EngineWorld;

pub const DET_SEED: u64 = 0x5EED_CAFE; // JS-safe: <= 2^53
pub const ENGINE_10K_MONSTERS: usize = 10_000;
/// Ticks at which [`engine_10k`] records a digest.
pub const ENGINE_10K_CHECKPOINTS: [u32; 4] = [1, 60, 300, 600];
const STEP: f32 = 1.0 / 60.0;

/// One recorded digest of a probe scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub tick: u32,
    pub digest: StateDigest,
}

/// Root / mid / leaf of one three-level hierarchy built through the public API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hierarchy {
    pub root: Entity,
    pub mid: Entity,
    pub leaf: Entity,
}

/// Builds a three-level player hierarchy. The root scale is uniform so the
/// reparent stays TRS-decomposable: a rotation times a non-uniform scale inverts
/// to a sheared matrix, which `reparent_preserving_world` rejects with
/// `TransformError::NonDecomposable`. The shear-carrying combination moves down
/// to the middle local instead, so the chain still multiplies a rotation and a
/// non-uniform scale into its children every tick. Reparent failures are
/// ignored on purpose: the digest then reflects whatever happened (no panic
/// in a probe).
pub fn spawn_hierarchy(world: &mut EngineWorld, origin: Vec2, variant: u64) -> Hierarchy {
    let root = world.spawn_player(origin.x, origin.y);
    let mid = world.spawn_player(origin.x + 40.0, origin.y + 10.0);
    let leaf = world.spawn_player(origin.x + 55.0, origin.y + 25.0);
    if let Some(mut local) = world.world_mut().get_mut::<LocalTransform>(root) {
        local.rotation = 0.6 + 0.1 * variant as f32;
        local.scale = Vec2::new(1.5, 1.5);
    }
    let _ = reparent_preserving_world(world.world_mut(), mid, Some(root));
    if let Some(mut local) = world.world_mut().get_mut::<LocalTransform>(mid) {
        local.rotation = 0.4;
        local.scale = Vec2::new(1.25, 0.8);
    }
    world.world_mut().entity_mut(leaf).insert(ChildOf(mid));
    if let Some(mut local) = world.world_mut().get_mut::<LocalTransform>(leaf) {
        local.translation = Vec2::new(15.0, 15.0);
        local.rotation = -0.2;
        local.scale = Vec2::new(0.9, 1.1);
    }
    Hierarchy { root, mid, leaf }
}

/// Runs the 10k-entity scenario for `ticks` ticks and returns every checkpoint
/// at or before `ticks`, in order. ≈2 s by design in the dev profile: 10k
/// entities × 600 ticks is the exit criterion itself, not an accident.
pub fn engine_10k(seed: u64, ticks: u32) -> Result<Vec<Checkpoint>, StateHashError> {
    let mut world = EngineWorld::with_seed(seed);
    let mut monsters: Vec<Entity> = Vec::with_capacity(ENGINE_10K_MONSTERS);
    let spawn_x = RngDomain::from_name("det.spawn.x");
    let spawn_y = RngDomain::from_name("det.spawn.y");
    let vel_x = RngDomain::from_name("det.vel.x");
    let vel_y = RngDomain::from_name("det.vel.y");
    let rot = RngDomain::from_name("det.rot");
    let scl = RngDomain::from_name("det.scl");
    let move_x = RngDomain::from_name("det.move.x");
    let move_y = RngDomain::from_name("det.move.y");

    for index in 0..ENGINE_10K_MONSTERS as u64 {
        let x = world.rand_f32(spawn_x, index) * 1280.0;
        let y = world.rand_f32(spawn_y, index) * 720.0;
        let velocity = Vec2::new(
            (world.rand_f32(vel_x, index) - 0.5) * 48.0,
            (world.rand_f32(vel_y, index) - 0.5) * 36.0,
        );
        let rotation = world.rand_f32(rot, index) * 6.0;
        let stretch = world.rand_f32(scl, index ^ 0xFF);
        let entity = world.spawn_monster(x, y);
        let w = world.world_mut();
        if let Some(mut v) = w.get_mut::<Velocity>(entity) {
            v.0 = velocity;
        }
        if index % 7 == 0 {
            if let Some(mut local) = w.get_mut::<LocalTransform>(entity) {
                local.rotation = rotation;
                local.scale = Vec2::new(1.0 + stretch, 1.0 - 0.5 * stretch);
            }
        }
        monsters.push(entity);
    }

    let mut hierarchies = Vec::with_capacity(3);
    for variant in 0..3u64 {
        hierarchies.push(spawn_hierarchy(
            &mut world,
            Vec2::new(100.0 + 300.0 * variant as f32, 80.0),
            variant,
        ));
    }

    let mut checkpoints = Vec::with_capacity(ENGINE_10K_CHECKPOINTS.len());
    for tick in 1..=ticks {
        world.tick(STEP);
        if tick % 120 == 0 {
            for entity in monsters.drain(..100) {
                world.kill(entity.to_bits() as i64);
            }
            for ordinal in 0..100u64 {
                let key = (u64::from(tick) << 20) | ordinal;
                let x = world.rand_f32(spawn_x, key) * 1280.0;
                let y = world.rand_f32(spawn_y, key) * 720.0;
                monsters.push(world.spawn_monster(x, y));
            }
        }
        if tick % 300 == 0 {
            let doomed: Vec<Entity> = monsters.drain(..50).collect();
            for entity in doomed {
                if let Some(mut health) = world.world_mut().get_mut::<Health>(entity) {
                    health.0 = 0.0;
                }
            }
        }
        if tick % 20 == 0 {
            for (index, hierarchy) in hierarchies.iter().enumerate() {
                let key = (u64::from(tick) << 8) | index as u64;
                let x = 100.0 + world.rand_f32(move_x, key) * 1080.0;
                let y = 60.0 + world.rand_f32(move_y, key) * 600.0;
                let _ = set_world_position(world.world_mut(), hierarchy.mid, Vec2::new(x, y));
            }
        }
        if ENGINE_10K_CHECKPOINTS.contains(&tick) {
            checkpoints.push(Checkpoint {
                tick,
                digest: state_hash(world.world())?,
            });
        }
    }
    Ok(checkpoints)
}
