//! Host picking: hit-test sprites in world space and snapshot one entity for a
//! host details panel.
//!
//! Picking is intentionally dumb (AABB on the sprite quad, nearest center wins)
//! because a picking host only needs "which sprite did I click". Real scene queries
//! (spatial hash, z-order, hitboxes) come later.

use bevy_ecs::entity::EntityIndex;
use bevy_ecs::prelude::*;

use crate::components::*;
use crate::transform::{GlobalTransform, LocalTransform};

/// Everything a host details panel shows for one entity.
#[derive(Clone, Debug, PartialEq)]
pub struct EntitySnapshot {
    pub index: u32,
    pub kind: &'static str,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub team: u8,
    pub hp: f32,
    pub hp_max: f32,
    pub children: usize,
}

/// Topmost sprite under the point (smallest distance to center wins).
pub fn pick(world: &mut World, x: f32, y: f32) -> Option<Entity> {
    let mut query = world.query::<(Entity, &GlobalTransform, &SpriteSize)>();
    let mut best: Option<(f32, Entity)> = None;

    for (entity, transform, size) in query.iter(world) {
        let center = transform.translation();
        let half = size.0 * 0.5;
        let dx = x - center.x;
        let dy = y - center.y;
        if dx.abs() <= half && dy.abs() <= half {
            let dist = dx * dx + dy * dy;
            if best.is_none_or(|(best_dist, _)| dist < best_dist) {
                best = Some((dist, entity));
            }
        }
    }

    best.map(|(_, entity)| entity)
}

/// Read one entity into a plain struct (no borrows escape to the caller).
pub fn snapshot(world: &World, entity: Entity) -> Option<EntitySnapshot> {
    let position = world
        .get::<GlobalTransform>(entity)
        .map(|global| global.translation())
        .or_else(|| {
            world
                .get::<LocalTransform>(entity)
                .map(|local| local.translation)
        })?;
    let size = world.get::<SpriteSize>(entity).map(|s| s.0).unwrap_or(0.0);
    let team = world.get::<Team>(entity).map(|t| t.0).unwrap_or(0);
    let (hp, hp_max) = world
        .get::<Health>(entity)
        .map(|h| (h.0, h.1))
        .unwrap_or((0.0, 0.0));
    let children = world.get::<Children>(entity).map(|c| c.len()).unwrap_or(0);

    let kind = if world.get::<Player>(entity).is_some() {
        "player"
    } else if world.get::<Monster>(entity).is_some() {
        "monster"
    } else if world.get::<Hitbox>(entity).is_some() {
        "hitbox"
    } else {
        "other"
    };

    Some(EntitySnapshot {
        index: entity.index_u32(),
        kind,
        x: position.x,
        y: position.y,
        size,
        team,
        hp,
        hp_max,
        children,
    })
}

/// The live entity carrying a snapshot `index`, for a host restoring a saved
/// selection without a hit test. `None` when the index was never allocated or
/// its entity is gone. An index is recycled by later entities, so this resolves
/// the entity that holds it now.
pub fn by_index(world: &World, index: u32) -> Option<Entity> {
    let index = EntityIndex::from_raw_u32(index)?;
    let entities = world.entities();
    if !entities.is_index_spawned(index) {
        return None;
    }
    Some(entities.resolve_from_index(index))
}
