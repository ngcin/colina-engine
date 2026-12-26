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
        // its magnitude is preserved. A sprite whose rotation is not zero has
        // its facing owned by the script (`engine.rotation`), so the automatic
        // mirror steps aside and clears the sign it wrote earlier: mirroring a
        // rotated sprite is not the same as rotating it, and a script has no
        // scale write to undo it. Zero or non-finite horizontal velocity keeps
        // the current facing, and a zero or non-finite scale is left
        // untouched. Untextured entities never flip automatically.
        if texture.is_some() && transform.scale.x.is_finite() && transform.scale.x != 0.0 {
            let magnitude = transform.scale.x.abs();
            if transform.rotation != 0.0 {
                transform.scale.x = magnitude;
            } else if velocity.0.x.is_finite() && velocity.0.x != 0.0 {
                transform.scale.x = if velocity.0.x > 0.0 {
                    magnitude
                } else {
                    -magnitude
                };
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::EngineWorld;
    use bevy_ecs::entity::Entity;
    use glam::Vec2;

    fn spawn_moving_sprite(
        world: &mut EngineWorld,
        rotation: f32,
        velocity: Vec2,
        textured: bool,
    ) -> Entity {
        let mut entity = world.world_mut().spawn((
            LocalTransform {
                translation: Vec2::ZERO,
                rotation,
                scale: Vec2::new(2.0, 3.0),
            },
            Velocity(velocity),
        ));
        if textured {
            entity.insert(SpriteTexture::default());
        }
        entity.id()
    }

    fn local_scale(world: &EngineWorld, entity: Entity) -> Vec2 {
        world
            .world()
            .get::<LocalTransform>(entity)
            .expect("the entity keeps its local transform")
            .scale
    }

    #[test]
    fn rotated_textured_sprites_keep_their_scale_when_moving_left() {
        let mut world = EngineWorld::new();
        let rotated = spawn_moving_sprite(&mut world, 0.5, Vec2::new(-24.0, 0.0), true);
        let unrotated = spawn_moving_sprite(&mut world, 0.0, Vec2::new(-24.0, 0.0), true);

        world.tick(1.0 / 60.0);
        assert_eq!(
            local_scale(&world, rotated),
            Vec2::new(2.0, 3.0),
            "a rotated sprite owns its facing and is not mirrored"
        );
        assert_eq!(
            local_scale(&world, unrotated),
            Vec2::new(-2.0, 3.0),
            "an unrotated sprite still mirrors scale.x with velocity"
        );
        assert_eq!(
            world
                .world()
                .get::<LocalTransform>(rotated)
                .expect("the rotated sprite keeps its transform")
                .rotation,
            0.5,
            "the movement system never rewrites rotation"
        );
    }

    #[test]
    fn a_script_rotation_clears_the_mirror_movement_wrote_earlier() {
        let mut world = EngineWorld::new();
        let sprite = spawn_moving_sprite(&mut world, 0.0, Vec2::new(-24.0, 0.0), true);
        let id = sprite.to_bits() as i64;

        world.tick(1.0 / 60.0);
        assert_eq!(
            local_scale(&world, sprite).x,
            -2.0,
            "moving left mirrors the sprite first"
        );

        world
            .set_rotations(&[id], &[0.5])
            .expect("the script takes over the facing");
        world.tick(1.0 / 60.0);
        let transform = world
            .world()
            .get::<LocalTransform>(sprite)
            .expect("the sprite keeps its transform");
        assert_eq!(
            transform.scale.x, 2.0,
            "the stale mirror sign is cleared once the script rotates the sprite"
        );
        assert_eq!(transform.rotation, 0.5, "the scripted angle is kept");

        world
            .set_rotations(&[id], &[0.0])
            .expect("the script hands the facing back");
        world.tick(1.0 / 60.0);
        assert_eq!(
            local_scale(&world, sprite).x,
            -2.0,
            "an unrotated sprite moving left mirrors again"
        );
    }
}
