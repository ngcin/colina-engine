use bevy_ecs::prelude::*;
use glam::Vec2;

/// Logical entity kinds exposed to the scripting layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntityKind {
    Player,
    Monster,
}

impl EntityKind {
    /// Fail-soft label parse: unknown labels fall back to `Monster`.
    pub fn from_label(s: &str) -> Self {
        match s {
            "player" => Self::Player,
            _ => Self::Monster,
        }
    }
}

// World-space transforms live in `transform::LocalTransform`; this
// module keeps the plain gameplay components only.
#[derive(Component, Default, Clone, Copy, Debug, PartialEq)]
pub struct Velocity(pub Vec2);

/// Quad edge length in pixels (anchor at center). Renamed from the legacy
/// render-size component so it never collides with transform scale.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SpriteSize(pub f32);

impl Default for SpriteSize {
    fn default() -> Self {
        Self(16.0)
    }
}

/// 0 = player side, 1 = monster side. Renderer maps this to colors.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct Team(pub u8);

impl Default for Team {
    fn default() -> Self {
        Self(1)
    }
}

/// current / max.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct Health(pub f32, pub f32);

impl Default for Health {
    fn default() -> Self {
        Self(10.0, 10.0)
    }
}

#[derive(Component, Default, Clone, Copy, Debug, PartialEq)]
pub struct Player;

#[derive(Component, Default, Clone, Copy, Debug, PartialEq)]
pub struct Monster;

/// Child entity attached to prefabs (demonstrates bevy relationships via BSN).
#[derive(Component, Default, Clone, Copy, Debug, PartialEq)]
pub struct Hitbox;

/// Editor overlay draw (selection outline ring etc.): draws one extra quad **under** the sprites.
#[derive(Clone, Copy, Debug)]
pub struct OverlayQuad {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub team: u8,
}
