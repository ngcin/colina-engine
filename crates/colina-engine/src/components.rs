use bevy_ecs::prelude::*;
use glam::{Mat2, Vec2};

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

/// Normalized point of the sprite quad the entity position sits on.
///
/// The axes run like the texture: y grows downward, so `(0, 0)` is the
/// top-left corner and `(0.5, 1.0)` the bottom centre (the feet). A sprite
/// without the component is anchored at the centre, the picture every
/// pre-anchor scene already had.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SpriteAnchor(pub Vec2);

impl Default for SpriteAnchor {
    fn default() -> Self {
        Self(Vec2::new(0.5, 0.5))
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

/// Host overlay draw (selection outline ring etc.): draws one extra quad **under** the sprites.
/// Placed like a sprite: the `size` x `size` quad centered on `(x, y)` is
/// carried by `linear`, the linear part of the sprite's global transform, so
/// the ring of a rotated or scaled sprite is rotated or scaled with it.
#[derive(Clone, Copy, Debug)]
pub struct OverlayQuad {
    pub x: f32,
    pub y: f32,
    /// Linear part of the placement; the identity draws an upright quad.
    pub linear: Mat2,
    pub size: f32,
    pub team: u8,
}
