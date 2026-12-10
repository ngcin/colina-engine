//! Simulation systems: plain bevy_ecs systems, no engine attachment.

use bevy_ecs::prelude::*;

use crate::components::*;
use crate::transform::LocalTransform;

/// Per-tick simulation clock, updated by `EngineWorld::tick`.
#[derive(Resource, Default)]
pub struct SimTime {
    pub dt: f32,
    pub elapsed: f32,
}

pub const ARENA_W: f32 = 1280.0;
pub const ARENA_H: f32 = 720.0;

pub fn movement(mut query: Query<(&mut LocalTransform, &Velocity)>, time: Res<SimTime>) {
    for (mut transform, velocity) in &mut query {
        transform.translation += velocity.0 * time.dt;
    }
}

/// Wrap-around arena bounds for root entities: a root's local translation is
/// its world position. Children keep their authored local transform and follow
/// their parent; wrapping a child's local coordinates would rewrite authoring
/// data and shift its whole subtree.
pub fn wrap_bounds(mut query: Query<&mut LocalTransform, Without<ChildOf>>) {
    for mut transform in &mut query {
        let translation = &mut transform.translation;
        if translation.x < 0.0 {
            translation.x += ARENA_W;
        }
        if translation.x > ARENA_W {
            translation.x -= ARENA_W;
        }
        if translation.y < 0.0 {
            translation.y += ARENA_H;
        }
        if translation.y > ARENA_H {
            translation.y -= ARENA_H;
        }
    }
}

/// Death by health reaching zero; commands are applied at the end of the schedule.
pub fn despawn_dead(mut commands: Commands, query: Query<(Entity, &Health)>) {
    for (entity, health) in &query {
        if health.0 <= 0.0 {
            commands.entity(entity).despawn();
        }
    }
}

/// Kill every entity with a given marker (used by host "clear" actions).
pub fn despawn_all_with<C: Component>(world: &mut World) {
    let mut to_despawn = Vec::new();
    let mut query = world.query_filtered::<Entity, With<C>>();
    for entity in query.iter(world) {
        to_despawn.push(entity);
    }
    for entity in to_despawn {
        // A recursive parent despawn may already have taken later entries in
        // the list (parent and child both carry C), so only hit live entities.
        if let Ok(entity) = world.get_entity_mut(entity) {
            entity.despawn();
        }
    }
}
