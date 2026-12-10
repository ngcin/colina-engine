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

/// Base pixel rectangle of a sprite, before `Transform.scale` (anchor at
/// center): the width and height of the texture region the sprite draws.
///
/// Not an authoring component: the host's texture binding supplies the
/// rectangle from the baked region pixels, and a sprite without a loaded
/// texture falls back to a 16 x 16 square. The component exists so an engine
/// caller can pin a rectangle explicitly (tests, future free-form atlases);
/// the sprite columns and the pick read prefer it to the binding.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SpriteRect {
    pub width: f32,
    pub height: f32,
}

impl SpriteRect {
    /// The rectangle a sprite without a texture draws at scale 1.
    pub const DEFAULT: Self = Self {
        width: 16.0,
        height: 16.0,
    };

    /// A square rectangle, the picture a solid sprite has always drawn.
    pub const fn square(size: f32) -> Self {
        Self {
            width: size,
            height: size,
        }
    }
}

impl Default for SpriteRect {
    fn default() -> Self {
        Self::DEFAULT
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
/// Placed like a sprite: the `size` wide and tall quad centered on `(x, y)`
/// is carried by `linear`, the linear part of the sprite's global transform,
/// so the ring of a rotated or scaled sprite is rotated or scaled with it.
#[derive(Clone, Copy, Debug)]
pub struct OverlayQuad {
    pub x: f32,
    pub y: f32,
    /// Linear part of the placement; the identity draws an upright quad.
    pub linear: Mat2,
    pub size: Vec2,
    pub team: u8,
}
