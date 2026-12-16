//! Simulation systems: plain bevy_ecs systems, no engine attachment.

use bevy_ecs::prelude::*;

use crate::assets::SpriteTexture;
use crate::components::*;
use crate::transform::LocalTransform;

/// Per-tick simulation clock, updated by `EngineWorld::tick`.
#[derive(Resource, Default)]
pub struct SimTime {
    pub dt: f32,
    pub elapsed: f32,
}

pub fn movement(
    mut query: Query<(&mut LocalTransform, &Velocity, Option<&SpriteTexture>)>,
    time: Res<SimTime>,
) {
    for (mut transform, velocity, texture) in &mut query {
        transform.translation += velocity.0 * time.dt;
        // Textured sprites flip horizontally to face their travel direction
        // through the negative-scale mirror contract used by rendering,
        // picking and saves: the sign of `scale.x` follows `Velocity.x` while
        // its magnitude is preserved. Zero or non-finite horizontal velocity
        // keeps the current facing, and a zero or non-finite scale is left
        // untouched. Untextured entities never flip automatically.
        if texture.is_some()
            && velocity.0.x.is_finite()
            && velocity.0.x != 0.0
            && transform.scale.x.is_finite()
            && transform.scale.x != 0.0
        {
            let magnitude = transform.scale.x.abs();
            transform.scale.x = if velocity.0.x > 0.0 {
                magnitude
            } else {
                -magnitude
            };
        }
    }
}

/// Wrap-around world bounds for root entities that carry [`WorldWrap`]: a
/// root's local translation is its world position. A root without the
/// component keeps moving past any bounds (no wrap by default); children are
/// never folded, with or without the component, because a child's local
/// coordinates are authoring data and wrapping them would shift its whole
/// subtree.
pub fn wrap_bounds(mut query: Query<(&mut LocalTransform, &WorldWrap), Without<ChildOf>>) {
    for (mut transform, wrap) in &mut query {
        let translation = &mut transform.translation;
        if translation.x < 0.0 {
            translation.x += wrap.width;
        }
        if translation.x > wrap.width {
            translation.x -= wrap.width;
        }
        if translation.y < 0.0 {
            translation.y += wrap.height;
        }
        if translation.y > wrap.height {
            translation.y -= wrap.height;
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
