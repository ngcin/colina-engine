//! Prefab scenes written in Bevy 0.20 BSN (Bevy Scene Notation).
//!
//! BSN is Bevy's current prefab system: `bsn!` returns a composable `Scene`,
//! `bsn_list!` returns a `SceneList`. Scenes are layered patches, not bundles,
//! and they support relationships (`Children [...]`) and observers (`on(...)`).

use bevy_ecs::prelude::*;
use bevy_scene::prelude::*;
use glam::Vec2;

use crate::components::*;
use crate::transform::LocalTransform;

/// Player prefab: big blue hitter with a hitbox child.
pub fn player(x: f32, y: f32) -> impl Scene {
    bsn! {
        LocalTransform {
            translation: { Vec2::new(x, y) },
            rotation: { 0.0f32 },
            scale: { Vec2::ONE }
        }
        SpriteRect { width: { 24.0f32 }, height: { 24.0f32 } }
        Velocity(Vec2::ZERO)
        Team(0)
        Player
        Health(100.0, 100.0)
        Children [ Hitbox ]
    }
}

/// Monster prefab: small red drifter with a hitbox child.
pub fn monster(x: f32, y: f32) -> impl Scene {
    bsn! {
        LocalTransform {
            translation: { Vec2::new(x, y) },
            rotation: { 0.0f32 },
            scale: { Vec2::ONE }
        }
        SpriteRect { width: { 14.0f32 }, height: { 14.0f32 } }
        Velocity({ Vec2::new(-24.0, 18.0) })
        Team(1)
        Monster
        Health(6.0, 6.0)
        Children [ Hitbox ]
    }
}

/// A tiny "level" as a scene list: spawn both prefabs with one call.
pub fn duel_arena() -> impl SceneList {
    bsn_list! {
        @player(0.0, 0.0)
        --
        @monster(100.0, 100.0)
    }
}

/// Spawn a whole level into the world via the scene system.
pub fn spawn_duel_arena(world: &mut World) -> Vec<Entity> {
    world
        .spawn_scene_list(duel_arena())
        .expect("duel arena scene list")
}
