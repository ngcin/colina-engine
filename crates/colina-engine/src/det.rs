//! Determinism probe scenarios: fixed scripts of engine calls whose state
//! digests are pinned as golden vectors and reconciled across native and wasm.

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::ChildOf;
use glam::Vec2;

use crate::anim::{Animator, ClipDef, ClipTable, LoopMode};
use crate::assets::SpriteTexture;
use crate::components::{Health, Velocity};
use crate::identity::AssetGuid;
use crate::rng::RngDomain;
use crate::script::ScriptApi;
use crate::state_hash::{state_hash, StateDigest, StateHashError};
use crate::transform::{reparent_preserving_world, set_world_position, LocalTransform};
use crate::world::EngineWorld;

pub const DET_SEED: u64 = 0x5EED_CAFE; // JS-safe: <= 2^53
pub const ENGINE_10K_MONSTERS: usize = 10_000;
/// Ticks at which [`engine_10k`] records a digest.
pub const ENGINE_10K_CHECKPOINTS: [u32; 4] = [1, 60, 300, 600];
/// Animators the animation probe drives.
pub const ENGINE_ANIM_ENTITIES: usize = 24;
/// Ticks at which [`engine_anim`] records a digest.
pub const ENGINE_ANIM_CHECKPOINTS: [u32; 4] = [1, 45, 90, 150];
/// Sheet and clips of the animation probe, as a host loads them from files.
const ANIM_SHEET: u128 = 0x000A_11CE_0001;
const ANIM_WALK: u128 = 0x000A_11CE_0002;
const ANIM_HIT: u128 = 0x000A_11CE_0003;
const ANIM_SWAY: u128 = 0x000A_11CE_0004;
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

/// The animation probe: `ENGINE_ANIM_ENTITIES` monsters, each on one of
/// three clips — a loop, an `once` and a ping-pong — at a seeded speed and
/// every other one paused. From tick 30 on, the script calls drive them the
/// way a game script would: switches, resumes, pauses, and at tick 120 the
/// calls a slip makes, which must change nothing. Animation is integer
/// arithmetic, so the probe pins that every host advances the same phase and
/// writes the same frame, and that a refused call leaves no trace.
pub fn engine_anim(seed: u64, ticks: u32) -> Result<Vec<Checkpoint>, StateHashError> {
    let mut table = ClipTable::new();
    let sheet = AssetGuid::from_u128(ANIM_SHEET);
    let clip = |frames: Vec<u32>, fps: u16, mode: LoopMode| ClipDef {
        sheet,
        frames,
        fps,
        r#loop: mode,
    };
    table.insert(
        AssetGuid::from_u128(ANIM_WALK),
        "anims/walk.clip",
        clip((0..6).collect(), 8, LoopMode::Loop),
    );
    table.insert(
        AssetGuid::from_u128(ANIM_HIT),
        "anims/hit.clip",
        clip((6..10).collect(), 60, LoopMode::Once),
    );
    table.insert(
        AssetGuid::from_u128(ANIM_SWAY),
        "anims/sway.clip",
        clip(vec![10, 11, 12], 4, LoopMode::PingPong),
    );
    let clips = [ANIM_WALK, ANIM_HIT, ANIM_SWAY].map(AssetGuid::from_u128);

    let mut world = EngineWorld::with_seed(seed);
    world.world_mut().insert_resource(table);
    let place_x = RngDomain::from_name("det.anim.x");
    let place_y = RngDomain::from_name("det.anim.y");
    let choice = RngDomain::from_name("det.anim.clip");
    let pace = RngDomain::from_name("det.anim.pace");
    let held = RngDomain::from_name("det.anim.held");
    let mut entities = Vec::with_capacity(ENGINE_ANIM_ENTITIES);
    for index in 0..ENGINE_ANIM_ENTITIES as u64 {
        let x = world.rand_f32(place_x, index) * 1280.0;
        let y = world.rand_f32(place_y, index) * 720.0;
        let entity = world.spawn_monster(x, y);
        let picked = clips[(world.rand_f32(choice, index) * 3.0) as usize % clips.len()];
        let speed = 50 * (1 + (world.rand_f32(pace, index) * 5.0) as u16);
        let playing = world.rand_f32(held, index) < 0.5;
        world.world_mut().entity_mut(entity).insert((
            Animator {
                set: AssetGuid::nil(),
                clip: picked,
                speed,
                playing,
                phase: 0,
            },
            SpriteTexture {
                guid: sheet,
                region: 0,
            },
        ));
        entities.push(entity);
    }
    let id = |entity: Entity| entity.to_bits() as i64;

    let mut checkpoints = Vec::with_capacity(ENGINE_ANIM_CHECKPOINTS.len());
    for tick in 1..=ticks {
        world.tick(STEP);
        // The script runs after its tick's engine step, so its calls land here.
        for (index, entity) in entities.iter().enumerate() {
            let picked = index % 3;
            if tick == 30 && picked == 0 {
                world.api_anim_play(id(*entity), "anims/hit.clip");
            }
            if tick == 60 && index % 4 == 1 {
                world.api_anim_resume(id(*entity));
            }
            if tick == 90 && index % 5 == 0 {
                world.api_anim_play(id(*entity), "anims/sway.clip");
            }
            if tick == 90 && index % 7 == 0 {
                world.api_anim_pause(id(*entity));
            }
            if tick == 120 && index == 0 {
                // Refused, and each must leave the world as it was: an
                // id that is no entity, a key no clip is keyed by, a
                // negative id.
                world.api_anim_play(0, "anims/walk.clip");
                world.api_anim_play(id(*entity), "anims/none.clip");
                world.api_anim_pause(-1);
                world.api_anim_finished(0);
            }
        }
        if ENGINE_ANIM_CHECKPOINTS.contains(&tick) {
            checkpoints.push(Checkpoint {
                tick,
                digest: state_hash(world.world())?,
            });
        }
    }
    Ok(checkpoints)
}
