//! Host picking: hit-test sprites in world space and snapshot one entity for a
//! host details panel.
//!
//! Picking is intentionally dumb (AABB on the sprite quad, nearest center wins)
//! because a picking host only needs "which sprite did I click". Real scene queries
//! (spatial hash, z-order, hitboxes) come later.

use bevy_ecs::prelude::*;

use crate::components::*;
use crate::identity::{EntityHandle, EntityId};
use crate::scene_runtime::SceneNodeMeta;
use crate::transform::{GlobalTransform, LocalTransform};

/// Everything a host details panel shows for one entity.
#[derive(Clone, Debug, PartialEq)]
pub struct EntitySnapshot {
    pub handle: EntityHandle,
    /// Scene-file node name; a generated entity reports `None`.
    pub name: Option<String>,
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

/// Pickable kind of one entity, shared by snapshots and node tables.
pub fn entity_kind(world: &World, entity: Entity) -> &'static str {
    if world.get::<Player>(entity).is_some() {
        "player"
    } else if world.get::<Monster>(entity).is_some() {
        "monster"
    } else if world.get::<Hitbox>(entity).is_some() {
        "hitbox"
    } else {
        "other"
    }
}

/// Read one entity into a plain struct (no borrows escape to the caller).
///
/// `None` only when the entity no longer exists. Transform-less entities (a
/// Hitbox child) report the origin, so every live row can be selected.
pub fn snapshot(world: &World, entity: Entity) -> Option<EntitySnapshot> {
    let entity_ref = world.get_entity(entity).ok()?;
    let position = world
        .get::<GlobalTransform>(entity)
        .map(|global| global.translation())
        .or_else(|| {
            world
                .get::<LocalTransform>(entity)
                .map(|local| local.translation)
        })
        .unwrap_or_default();
    let size = world.get::<SpriteSize>(entity).map(|s| s.0).unwrap_or(0.0);
    let team = world.get::<Team>(entity).map(|t| t.0).unwrap_or(0);
    let (hp, hp_max) = world
        .get::<Health>(entity)
        .map(|h| (h.0, h.1))
        .unwrap_or((0.0, 0.0));
    let children = world.get::<Children>(entity).map(|c| c.len()).unwrap_or(0);

    // Authoring metadata names the scene node and supplies its stable handle;
    // an entity spawned by a script or prefab has neither.
    let meta = entity_ref.get::<SceneNodeMeta>();
    let handle = match meta {
        Some(meta) => EntityHandle::Local(meta.source_id),
        None => EntityHandle::Runtime(EntityId::from_entity(entity)),
    };
    let name = meta.map(|meta| meta.name.clone());

    Some(EntitySnapshot {
        handle,
        name,
        kind: entity_kind(world, entity),
        x: position.x,
        y: position.y,
        size,
        team,
        hp,
        hp_max,
        children,
    })
}

/// The live entity behind a saved handle; `None` once it is gone.
///
/// `Local` resolves through the authoring metadata. Several entities can claim
/// the same source id (one prefab instantiated twice), so the smallest entity
/// bits win and the choice stays deterministic.
pub fn resolve_handle(world: &World, handle: EntityHandle) -> Option<Entity> {
    match handle {
        EntityHandle::Local(source_id) => {
            let mut matched: Option<Entity> = None;
            // `World::query` needs `&mut World`; the read-only constructor keeps
            // the signature immutable.
            if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(world) {
                for (entity, meta) in query.iter_manual(world) {
                    if meta.source_id != source_id {
                        continue;
                    }
                    if matched.is_none_or(|current| entity.to_bits() < current.to_bits()) {
                        matched = Some(entity);
                    }
                }
            }
            matched
        }
        EntityHandle::Runtime(entity_id) => {
            let entity = entity_id.to_entity()?;
            world.get_entity(entity).ok().map(|_| entity)
        }
    }
}
