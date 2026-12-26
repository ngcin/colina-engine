//! Host input for scripts: the physical keys held and the pointer's world and
//! screen positions.
//!
//! Input is host data, not simulation state: it never enters the state digest,
//! a play snapshot or a save. A script reads it through `engine.input.*`; a
//! play session clears it on entry and exit so no key survives a session.

use std::collections::BTreeSet;

use bevy_ecs::entity::Entity;
use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::components::Velocity;
use crate::identity::OrderSerial;
use crate::scene_runtime::SceneNodeMeta;
use crate::script::script_entity;
use crate::transform::LocalTransform;
use crate::world::EngineWorld;

/// Most physical keys held at once. A game never needs more; a script that
/// tries to hold more gets a `false` from the host entry instead of unbounded
/// memory.
pub const MAX_HELD_KEYS: usize = 32;
/// Longest physical key code kept, in bytes (`KeyboardEvent.code` values are
/// short ASCII names such as `ArrowRight`).
pub const MAX_KEY_BYTES: usize = 32;
/// Most entities one `engine.velocity` call may write.
pub const MAX_VELOCITY_BATCH: usize = 1024;
/// Most entities one `engine.rotation` call may write.
pub const MAX_ROTATION_BATCH: usize = 1024;

/// Physical keys held and the pointer's world and screen positions.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct InputState {
    keys: BTreeSet<String>,
    pointer: Option<Vec2>,
    screen: Option<Vec2>,
}

impl InputState {
    /// Press or release one physical key. A key already held is idempotent; a
    /// new key past the cap, an empty code or one over [`MAX_KEY_BYTES`] is
    /// refused and leaves the set alone.
    pub fn set_key(&mut self, code: &str, down: bool) -> bool {
        if down {
            if code.is_empty() || code.len() > MAX_KEY_BYTES {
                return false;
            }
            if self.keys.len() >= MAX_HELD_KEYS && !self.keys.contains(code) {
                return false;
            }
            self.keys.insert(code.to_owned());
            true
        } else {
            self.keys.remove(code);
            true
        }
    }

    /// Release every key.
    pub fn clear_keys(&mut self) {
        self.keys.clear();
    }

    /// Set the pointer's world and screen positions together; either point
    /// with a non-finite coordinate is refused and leaves both alone.
    pub fn set_pointer(&mut self, x: f32, y: f32, screen_x: f32, screen_y: f32) -> bool {
        if ![x, y, screen_x, screen_y]
            .iter()
            .all(|value| value.is_finite())
        {
            return false;
        }
        self.pointer = Some(Vec2::new(x, y));
        self.screen = Some(Vec2::new(screen_x, screen_y));
        true
    }

    /// The pointer left the canvas (or entered a letterbox bar).
    pub fn clear_pointer(&mut self) {
        self.pointer = None;
        self.screen = None;
    }

    /// Release keys and forget the pointer.
    pub fn clear(&mut self) {
        self.clear_keys();
        self.clear_pointer();
    }

    /// Whether `code` is currently held. Unknown codes answer `false`.
    pub fn is_down(&self, code: &str) -> bool {
        self.keys.contains(code)
    }

    /// The pointer's world position, or `None` outside the drawn world.
    pub fn pointer(&self) -> Option<Vec2> {
        self.pointer
    }

    /// The pointer's screen position in the design viewport, or `None`
    /// outside the drawn world.
    pub fn screen_pointer(&self) -> Option<Vec2> {
        self.screen
    }

    /// Keys currently held, in stable order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.keys.iter().map(String::as_str)
    }

    /// How many keys are held.
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }
}

impl EngineWorld {
    /// Host entry for `keydown` / `keyup`; returns whether the state changed.
    pub fn set_key(&mut self, code: &str, down: bool) -> bool {
        self.world_mut()
            .resource_mut::<InputState>()
            .set_key(code, down)
    }

    /// Host entry for a window losing focus: release every key.
    pub fn clear_keys(&mut self) {
        self.world_mut().resource_mut::<InputState>().clear_keys();
    }

    /// Host entry for a pointer move: the world position under the pointer
    /// and its screen position in the design viewport.
    pub fn set_pointer(
        &mut self,
        world_x: f32,
        world_y: f32,
        screen_x: f32,
        screen_y: f32,
    ) -> bool {
        self.world_mut()
            .resource_mut::<InputState>()
            .set_pointer(world_x, world_y, screen_x, screen_y)
    }

    /// Host entry for the pointer leaving the drawn world.
    pub fn clear_pointer(&mut self) {
        self.world_mut()
            .resource_mut::<InputState>()
            .clear_pointer();
    }

    /// Release keys and forget the pointer (play entry / exit, world swap).
    pub fn clear_input(&mut self) {
        self.world_mut().resource_mut::<InputState>().clear();
    }

    /// The first authored node with that display name, by order serial. `0`
    /// when no live node has it. Only nodes spawned from a scene file carry
    /// [`SceneNodeMeta`]; script-spawned entities are reached through the id
    /// `engine.spawn` returned.
    pub fn find_by_name(&mut self, name: &str) -> i64 {
        // Display names are short; a giant string is a script slip, not a
        // name, and must not turn into a long compare per entity.
        if name.is_empty() || name.len() > 256 {
            return 0;
        }
        let world = self.world_mut();
        let mut query = world.query::<(Entity, &SceneNodeMeta, Option<&OrderSerial>)>();
        let mut best: Option<(u64, u64)> = None;
        for (entity, meta, serial) in query.iter(world) {
            if meta.name != name {
                continue;
            }
            let serial = serial.map_or(u64::MAX, |serial| serial.0);
            let bits = entity.to_bits();
            if best.is_none_or(|(best_serial, best_bits)| (serial, bits) < (best_serial, best_bits))
            {
                best = Some((serial, bits));
            }
        }
        best.map_or(0, |(_, bits)| bits as i64)
    }
}

impl EngineWorld {
    /// Replace (or attach) the `Velocity` of every named entity in one
    /// validated batch. The whole batch is checked before the first write, so
    /// a refused call leaves the world untouched.
    pub fn set_velocities(&mut self, ids: &[i64], vxs: &[f32], vys: &[f32]) -> Result<u32, String> {
        if ids.len() != vxs.len() || ids.len() != vys.len() {
            return Err(format!(
                "engine.velocity: arrays differ in length ({} ids, {} vx, {} vy)",
                ids.len(),
                vxs.len(),
                vys.len()
            ));
        }
        if ids.is_empty() || ids.len() > MAX_VELOCITY_BATCH {
            return Err(format!(
                "engine.velocity: expected 1..={MAX_VELOCITY_BATCH} entities, got {}",
                ids.len()
            ));
        }
        let mut entities = Vec::with_capacity(ids.len());
        {
            let world = self.world();
            for (index, id) in ids.iter().enumerate() {
                let entity = script_entity(*id).ok_or_else(|| {
                    format!("engine.velocity: id {index} is not an entity id ({id})")
                })?;
                if world.get_entity(entity).is_err() {
                    return Err(format!(
                        "engine.velocity: id {index} is not a live entity ({id})"
                    ));
                }
                if world.get::<LocalTransform>(entity).is_none() {
                    return Err(format!(
                        "engine.velocity: id {index} has no transform ({id})"
                    ));
                }
                if !vxs[index].is_finite() || !vys[index].is_finite() {
                    return Err(format!(
                        "engine.velocity: velocity {index} must be finite ({}, {})",
                        vxs[index], vys[index]
                    ));
                }
                entities.push(entity);
            }
        }
        let world = self.world_mut();
        for (entity, (vx, vy)) in entities.iter().zip(vxs.iter().zip(vys.iter())) {
            world
                .entity_mut(*entity)
                .insert(Velocity(Vec2::new(*vx, *vy)));
        }
        Ok(entities.len() as u32)
    }

    /// Replace the `LocalTransform` rotation of every named entity in one
    /// validated batch. Angles are radians, positive clockwise on screen, 0
    /// facing right; the value is stored as given and never normalized. The
    /// whole batch is checked before the first write, so a refused call leaves
    /// the world untouched.
    pub fn set_rotations(&mut self, ids: &[i64], angles: &[f32]) -> Result<u32, String> {
        if ids.len() != angles.len() {
            return Err(format!(
                "engine.rotation: arrays differ in length ({} ids, {} angles)",
                ids.len(),
                angles.len()
            ));
        }
        if ids.is_empty() || ids.len() > MAX_ROTATION_BATCH {
            return Err(format!(
                "engine.rotation: expected 1..={MAX_ROTATION_BATCH} entities, got {}",
                ids.len()
            ));
        }
        let mut entities = Vec::with_capacity(ids.len());
        {
            let world = self.world();
            for (index, id) in ids.iter().enumerate() {
                let entity = script_entity(*id).ok_or_else(|| {
                    format!("engine.rotation: id {index} is not an entity id ({id})")
                })?;
                if world.get_entity(entity).is_err() {
                    return Err(format!(
                        "engine.rotation: id {index} is not a live entity ({id})"
                    ));
                }
                if world.get::<LocalTransform>(entity).is_none() {
                    return Err(format!(
                        "engine.rotation: id {index} has no transform ({id})"
                    ));
                }
                if !angles[index].is_finite() {
                    return Err(format!(
                        "engine.rotation: angle {index} must be finite ({})",
                        angles[index]
                    ));
                }
                entities.push(entity);
            }
        }
        let world = self.world_mut();
        for (entity, angle) in entities.iter().zip(angles.iter()) {
            if let Some(mut transform) = world.get_mut::<LocalTransform>(*entity) {
                transform.rotation = *angle;
            }
        }
        Ok(entities.len() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::AssetGuid;
    use crate::scene::PrefabLibrary;
    use crate::script::ScriptApi;
    use crate::transform::GlobalTransform;
    use std::f32::consts::FRAC_PI_2;

    const SCENE: &str = r#"{
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 3,
        "nodes": [
            { "id": 1, "parent": null, "order": 1, "name": "Hero",
              "components": { "Transform": { "translation": [10, 20], "scale": [1, 1] }, "Team": 0 } },
            { "id": 2, "parent": null, "order": 2, "name": "Hero",
              "components": { "Transform": { "translation": [30, 40], "scale": [1, 1] }, "Team": 0 } }
        ]
    }"#;

    fn scene_world() -> EngineWorld {
        let mut world = EngineWorld::new();
        world
            .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the test scene must load");
        world
    }

    #[test]
    fn keys_are_bounded_and_release_idempotent() {
        let mut input = InputState::default();
        for i in 0..MAX_HELD_KEYS {
            assert!(input.set_key(&format!("Key{i}"), true));
        }
        assert_eq!(input.key_count(), MAX_HELD_KEYS);
        assert!(
            !input.set_key("Extra", true),
            "a full set refuses a new key"
        );
        assert!(input.set_key("Key0", true), "a held key is idempotent");
        assert!(input.is_down("Key0"));
        assert!(!input.is_down("key0"), "codes are case sensitive");
        assert!(input.set_key("Key0", false));
        assert!(!input.is_down("Key0"));
        assert!(input.set_key("Key0", false), "release is idempotent");
        assert!(!input.set_key(&"x".repeat(MAX_KEY_BYTES + 1), true));
        assert!(!input.set_key("", true));
    }

    #[test]
    fn pointer_refuses_non_finite_without_a_partial_write() {
        let mut input = InputState::default();
        assert!(!input.set_pointer(f32::NAN, 0.0, 1.0, 2.0));
        assert!(!input.set_pointer(0.0, f32::INFINITY, 1.0, 2.0));
        assert!(!input.set_pointer(0.0, 0.0, f32::NAN, 2.0));
        assert!(!input.set_pointer(0.0, 0.0, 1.0, f32::INFINITY));
        assert_eq!(input.pointer(), None);
        assert_eq!(input.screen_pointer(), None);
        assert!(input.set_pointer(3.5, -2.0, 640.0, 360.0));
        assert_eq!(input.pointer(), Some(Vec2::new(3.5, -2.0)));
        assert_eq!(input.screen_pointer(), Some(Vec2::new(640.0, 360.0)));
        // A refused write leaves both points as they were.
        assert!(!input.set_pointer(9.0, 9.0, f32::INFINITY, 360.0));
        assert_eq!(input.pointer(), Some(Vec2::new(3.5, -2.0)));
        assert_eq!(input.screen_pointer(), Some(Vec2::new(640.0, 360.0)));
        input.clear_pointer();
        assert_eq!(input.pointer(), None);
        assert_eq!(input.screen_pointer(), None);
    }

    #[test]
    fn find_returns_the_first_serial_match() {
        let mut world = scene_world();
        let first = world.find_by_name("Hero");
        assert_ne!(first, 0, "the authored node is reachable by name");
        assert_eq!(world.find_by_name("Nobody"), 0);
        assert_eq!(
            world.find_by_name("Hero"),
            first,
            "the same name resolves to the same node"
        );
        let entity = script_entity(first).expect("find returns an entity id");
        let transform = world
            .world()
            .get::<LocalTransform>(entity)
            .copied()
            .unwrap();
        assert_eq!(transform.translation, Vec2::new(10.0, 20.0));
    }

    #[test]
    fn velocity_validates_before_writing() {
        let mut world = scene_world();
        let hero = world.find_by_name("Hero");
        let entity = script_entity(hero).unwrap();
        assert!(world.world().get::<Velocity>(entity).is_none());

        let written = world
            .api_velocity(&[hero], &[12.0], &[-4.0])
            .expect("a valid batch writes");
        assert_eq!(written, 1);
        let velocity = world.world().get::<Velocity>(entity).copied().unwrap();
        assert_eq!(velocity.0, Vec2::new(12.0, -4.0));

        let before = world.world().get::<Velocity>(entity).copied().unwrap();
        let refused = world.api_velocity(&[hero, 0], &[1.0, 2.0], &[3.0, 4.0]);
        assert!(refused.is_err(), "one dead id refuses the whole batch");
        assert_eq!(
            world.world().get::<Velocity>(entity).copied().unwrap(),
            before,
            "a refused batch writes nothing"
        );
        assert!(world.api_velocity(&[], &[], &[]).is_err());
        assert!(world.api_velocity(&[hero], &[f32::NAN], &[0.0]).is_err());
        assert!(world.api_velocity(&[hero], &[1.0], &[0.0, 1.0]).is_err());
    }

    #[test]
    fn rotation_validates_before_writing() {
        let mut world = scene_world();
        let hero = world.find_by_name("Hero");
        let entity = script_entity(hero).unwrap();

        let written = world
            .api_rotation(&[hero], &[0.5])
            .expect("a valid batch writes");
        assert_eq!(written, 1);
        let rotation = |world: &EngineWorld| {
            world
                .world()
                .get::<LocalTransform>(entity)
                .expect("the hero keeps its transform")
                .rotation
        };
        assert_eq!(rotation(&world), 0.5, "the angle is stored as given");

        let before = rotation(&world);
        assert!(
            world.api_rotation(&[hero], &[0.1, 0.2]).is_err(),
            "a length mismatch is refused"
        );
        assert_eq!(rotation(&world), before, "a refused batch writes nothing");
        assert!(
            world.api_rotation(&[], &[]).is_err(),
            "an empty batch is refused"
        );
        let over_cap = vec![hero; MAX_ROTATION_BATCH + 1];
        let angles = vec![0.25; MAX_ROTATION_BATCH + 1];
        assert!(
            world.api_rotation(&over_cap, &angles).is_err(),
            "a batch past the cap is refused"
        );
        assert_eq!(
            rotation(&world),
            before,
            "an oversized batch writes nothing"
        );

        let dead = world.world_mut().spawn(LocalTransform::default()).id();
        let dead_id = dead.to_bits() as i64;
        world.world_mut().entity_mut(dead).despawn();
        assert!(
            world.api_rotation(&[hero, dead_id], &[0.75, 0.75]).is_err(),
            "one dead id refuses the whole batch"
        );
        assert_eq!(rotation(&world), before, "the dead id writes nothing");

        let bare = world.world_mut().spawn(()).id();
        let bare_id = bare.to_bits() as i64;
        assert!(
            world.api_rotation(&[hero, bare_id], &[0.75, 0.75]).is_err(),
            "one entity without a transform refuses the whole batch"
        );
        assert_eq!(
            rotation(&world),
            before,
            "the transform-less id writes nothing"
        );

        for angle in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                world.api_rotation(&[hero], &[angle]).is_err(),
                "a non-finite angle ({angle}) is refused"
            );
            assert!(
                world.api_rotation(&[hero, hero], &[0.9, angle]).is_err(),
                "a non-finite angle past a valid one refuses the whole batch"
            );
            assert_eq!(
                rotation(&world),
                before,
                "a non-finite angle writes nothing"
            );
        }
    }

    #[test]
    fn rotation_write_reaches_the_global_transform_on_the_next_tick() {
        let mut world = scene_world();
        let hero = world.find_by_name("Hero");
        let entity = script_entity(hero).unwrap();
        world.tick(1.0 / 60.0);
        let before = world
            .world()
            .get::<GlobalTransform>(entity)
            .unwrap()
            .linear();
        assert_eq!(before.x_axis, Vec2::new(1.0, 0.0), "unrotated x axis");

        let written = world
            .api_rotation(&[hero], &[FRAC_PI_2])
            .expect("a valid batch writes");
        assert_eq!(written, 1);
        assert_eq!(
            world
                .world()
                .get::<LocalTransform>(entity)
                .unwrap()
                .rotation,
            FRAC_PI_2
        );
        world.tick(1.0 / 60.0);
        let after = world
            .world()
            .get::<GlobalTransform>(entity)
            .unwrap()
            .linear();
        assert!(
            (after.x_axis - Vec2::new(0.0, 1.0)).length() < 1e-5,
            "a clockwise quarter turn maps the x axis to screen-down: {:?}",
            after.x_axis
        );
        assert!(
            (after.y_axis - Vec2::new(-1.0, 0.0)).length() < 1e-5,
            "a clockwise quarter turn maps the y axis to screen-left: {:?}",
            after.y_axis
        );
        assert_ne!(
            before, after,
            "the global linear part follows the local turn"
        );
    }
}
