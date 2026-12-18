use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use glam::{Mat2, Vec2};

use crate::script_state::StateKind;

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

/// Collision shape of one simulation entity, with the centre offset from the
/// entity's world position.
///
/// A shape is axis-aligned and absolute: it does not scale with
/// `Transform.scale` and does not rotate with `Transform.rotation`. It exists
/// for the simulation's own overlap queries; the renderer and the pick keep
/// their sprite rectangles ([`SpriteRect`] / [`SpriteAnchor`]).
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct Collider {
    pub shape: ColliderShape,
    /// Centre relative to the entity's world position, in world units; never
    /// rotated.
    pub offset: Vec2,
}

impl Collider {
    /// The default 16 x 16 box, the same fallback square an untextured sprite
    /// draws at scale 1.
    pub const DEFAULT: Self = Self {
        shape: ColliderShape::Aabb {
            half: Vec2::new(8.0, 8.0),
        },
        offset: Vec2::ZERO,
    };

    /// Whether the geometry is usable for a query: positive finite extents and
    /// a finite offset.
    pub fn is_valid(&self) -> bool {
        self.shape.is_valid() && self.offset.is_finite()
    }
}

impl Default for Collider {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Optional wrap-around world bounds of one root entity.
///
/// A root entity that carries this component folds its translation back into
/// `[0, width] x [0, height]` after the movement step; a root without it keeps
/// moving past any bounds (no wrap by default). The design resolution only
/// decides the zoom-1 framing, never a world boundary, so each world states
/// its own extents here. Children are never folded, with or without the
/// component: a child's local translation is authoring data relative to its
/// parent.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct WorldWrap {
    pub width: f32,
    pub height: f32,
}

impl WorldWrap {
    /// The 1280 x 720 world older scenes assumed, the default an added
    /// component starts with.
    pub const DEFAULT: Self = Self {
        width: 1280.0,
        height: 720.0,
    };

    /// Whether the bounds are usable for the wrap system: positive finite
    /// extents on both axes.
    pub fn is_valid(&self) -> bool {
        self.width.is_finite() && self.height.is_finite() && self.width > 0.0 && self.height > 0.0
    }
}

impl Default for WorldWrap {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Authoring parameters of one swarm unit kind.
///
/// One hidden scene node carries one profile (no `Team` / `SpriteTexture`, so
/// it is never drawn or picked); every member spawned from it reads these
/// thirteen values. The first eight fields are required in a scene block; the
/// five combat values may be omitted and take their defaults (field evolution).
/// Every field must stay inside its documented range.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SwarmProfile {
    /// Chase / travel speed in world units per second: finite, `[0, 2000]`.
    pub speed: f32,
    /// Current and maximum life a spawned member starts with: finite, `(0, 1e7]`.
    pub health: f32,
    /// Damage per attack: finite, `[0, 1e7]`.
    pub damage: f32,
    /// Attack reach, centre to centre: finite, `[0, 1024]`.
    pub reach: f32,
    /// Beats between two attacks at 10 Hz: `[1, 65535]`.
    pub attack_ticks: i32,
    /// Body radius, the default formation spacing (`gap = 2 * radius`) and the
    /// separation / grid scale: finite, `(0, 64]`. Not tied to the drawn size.
    pub radius: f32,
    /// Minimum centre distance kept from neighbours; `0` turns separation off:
    /// finite, `[0, 256]`.
    pub separation: f32,
    /// Target search radius: finite, `(0, 1024]`.
    pub sight: f32,
    /// Splash radius around the main target: finite, `[0, 128]`; `0` is off.
    pub splash: f32,
    /// Damage type code: integer `[0, 3]`.
    pub damage_type: u8,
    /// Armor code: integer `[0, 3]`.
    pub armor: u8,
    /// Damage dealt to the leak line: finite, `[0, 1e6]`; `0` turns it off.
    pub leak_damage: f32,
    /// Leak line x coordinate: finite, `[-1e6, 1e6]`.
    pub leak_x: f32,
}

impl SwarmProfile {
    /// The default profile an added component starts with and a malformed
    /// scene block degrades to.
    pub const DEFAULT: Self = Self {
        speed: 60.0,
        health: 10.0,
        damage: 1.0,
        reach: 16.0,
        attack_ticks: 10,
        radius: 8.0,
        separation: 16.0,
        sight: 256.0,
        splash: 0.0,
        damage_type: 0,
        armor: 0,
        leak_damage: 0.0,
        leak_x: 0.0,
    };

    /// Whether any of the five optional combat fields differs from its default.
    pub(crate) fn has_non_default_combat(&self) -> bool {
        self.splash != 0.0
            || self.damage_type != 0
            || self.armor != 0
            || self.leak_damage != 0.0
            || self.leak_x != 0.0
    }

    /// English reason `self` is not a usable profile: the first field outside
    /// its documented range, naming the field and value. `Ok(())` when every
    /// field is inside its range.
    pub fn validate(&self) -> Result<(), String> {
        let check =
            |name: &str, value: f32, low: f32, high: f32, low_open: bool| -> Result<(), String> {
                let low_ok = if low_open { value > low } else { value >= low };
                if value.is_finite() && low_ok && value <= high {
                    return Ok(());
                }
                let bracket = if low_open { '(' } else { '[' };
                Err(format!(
                    "SwarmProfile.{name} must be finite in {bracket}{low}, {high}], got {value}"
                ))
            };
        check("speed", self.speed, 0.0, 2000.0, false)?;
        check("health", self.health, 0.0, 10_000_000.0, true)?;
        check("damage", self.damage, 0.0, 10_000_000.0, false)?;
        check("reach", self.reach, 0.0, 1024.0, false)?;
        if !(1..=65_535).contains(&self.attack_ticks) {
            return Err(format!(
                "SwarmProfile.attack_ticks must be in [1, 65535], got {}",
                self.attack_ticks
            ));
        }
        check("radius", self.radius, 0.0, 64.0, true)?;
        check("separation", self.separation, 0.0, 256.0, false)?;
        check("sight", self.sight, 0.0, 1024.0, true)?;
        check("splash", self.splash, 0.0, 128.0, false)?;
        if self.damage_type > 3 {
            return Err(format!(
                "SwarmProfile.damage_type must be an integer in [0, 3], got {}",
                self.damage_type
            ));
        }
        if self.armor > 3 {
            return Err(format!(
                "SwarmProfile.armor must be an integer in [0, 3], got {}",
                self.armor
            ));
        }
        check("leak_damage", self.leak_damage, 0.0, 1_000_000.0, false)?;
        check("leak_x", self.leak_x, -1_000_000.0, 1_000_000.0, false)?;
        Ok(())
    }

    /// Whether every field is inside its documented range.
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

impl Default for SwarmProfile {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One live member of a swarm: the profile it reads plus its own combat state.
///
/// A runtime-only component: never authored in a scene and never shown by the
/// Inspector. It travels through the digest, the play snapshot and the save.
/// The profile reference is the profile node's `OrderSerial`, resolved every
/// beat, so a deleted profile leaves the member hashed and saved unchanged.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SwarmMember {
    /// `OrderSerial` of the entity carrying the referenced [`SwarmProfile`];
    /// never a raw entity id.
    pub profile: u64,
    /// Current life; `<= 0` marks the member for reaping at the beat end.
    pub hp: f32,
    /// Beats until the next attack; `0` means ready.
    pub cooldown: u16,
}

/// Marks one hidden runtime profile variant node and records the base profile
/// node it was derived from.
///
/// A runtime-only component: never authored in a scene and never shown by the
/// Inspector. It travels through the digest, the play snapshot and the save.
/// `base` is the `OrderSerial` of the base profile node, never a raw entity
/// id; the variant node itself carries the resolved [`SwarmProfile`], so the
/// swarm simulation uses it like any other profile node.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SwarmVariant {
    /// `OrderSerial` of the base profile node this variant was derived from.
    pub base: u64,
}

/// One timed status slot carried by a member: the slot id and the tick it
/// expires at. `state == 0` marks an unused slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwarmStatusSlot {
    /// Status slot number; `0` is an empty slot.
    pub state: u8,
    /// Tick index (`SimTick.tick`) at which the slot expires.
    pub expires: u32,
}

impl SwarmStatusSlot {
    /// The unused slot value.
    pub const EMPTY: Self = Self {
        state: 0,
        expires: 0,
    };
}

/// The statuses currently active on one swarm member.
///
/// A runtime-only component: never authored in a scene and never shown by the
/// Inspector. It travels through the digest, the play snapshot and the save.
/// Non-empty slots are compact in front in application order (oldest first),
/// empty slots follow, and no two non-empty slots share a state. Clearing the
/// last non-empty slot removes the component.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwarmStatus {
    pub slots: [SwarmStatusSlot; Self::MAX_SLOTS],
}

impl SwarmStatus {
    /// Most statuses one member carries at once.
    pub const MAX_SLOTS: usize = 3;
    /// All slots unused.
    pub const EMPTY: Self = Self {
        slots: [SwarmStatusSlot::EMPTY; Self::MAX_SLOTS],
    };

    /// Number of slots with a non-zero state.
    pub fn non_empty_count(&self) -> u8 {
        self.slots.iter().filter(|slot| slot.state != 0).count() as u8
    }

    /// Whether any slot carries a state.
    pub fn has_any(&self) -> bool {
        self.slots.iter().any(|slot| slot.state != 0)
    }
}

impl Default for SwarmStatus {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Cumulative swarm measurements for one tracked profile node.
///
/// A runtime-only component: added explicitly by
/// [`EngineWorld::track_swarm_profile`](crate::EngineWorld::track_swarm_profile)
/// and never authored in a scene or shown by the Inspector. Arrays are indexed
/// by team (`0` or `1`), defaulting to all zeros. It travels through the
/// digest, the play snapshot and the save once present; an untracked profile
/// carries no tally, so older worlds keep their bytes.
#[derive(Component, Default, Clone, Copy, Debug, PartialEq)]
pub struct SwarmTally {
    /// Kills credited to the profile, per team.
    pub kills: [u64; 2],
    /// Members of the profile that died, per team.
    pub deaths: [u64; 2],
    /// Members of the profile recorded as leaked, per team.
    pub leaks: [u64; 2],
    /// Raw damage dealt by the profile, per team; finite and non-negative.
    pub damage: [f64; 2],
}

/// The two narrow-phase shapes. `Aabb` is deliberately named after the
/// axis-aligned box it is; the authoring word is `"box"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    /// Half extents of an axis-aligned box; the authoring form is a full
    /// width and height.
    Aabb {
        half: Vec2,
    },
    Circle {
        radius: f32,
    },
}

impl ColliderShape {
    /// Positive finite extents, the invariant every loader and writer keeps.
    pub fn is_valid(self) -> bool {
        match self {
            Self::Aabb { half } => {
                half.x.is_finite() && half.y.is_finite() && half.x > 0.0 && half.y > 0.0
            }
            Self::Circle { radius } => radius.is_finite() && radius > 0.0,
        }
    }

    /// Half extents of the broad-phase box around the shape.
    pub fn half_extents(self) -> Vec2 {
        match self {
            Self::Aabb { half } => half,
            Self::Circle { radius } => Vec2::splat(radius),
        }
    }
}

/// One script-declared value of a user component. The three arms are the
/// kinds a script may declare (the same domain as `engine.state`): a finite
/// `f64`, a boolean, or a bounded string. `-0` is stored as `+0`.
#[derive(Clone, Debug, PartialEq)]
pub enum UserValue {
    Number(f64),
    Bool(bool),
    String(Box<str>),
}

impl UserValue {
    /// The declared kind this value names; kind tags follow `StateKind`.
    pub fn kind(&self) -> StateKind {
        match self {
            Self::Number(_) => StateKind::Number,
            Self::Bool(_) => StateKind::Bool,
            Self::String(_) => StateKind::String,
        }
    }

    /// `-0` has the same game meaning as `+0`; keeping one form makes the
    /// digest, the save and a re-declared schema agree on the sign bit.
    pub(crate) fn canonical(self) -> Self {
        match self {
            Self::Number(value) => {
                if value == 0.0 {
                    Self::Number(0.0)
                } else {
                    Self::Number(value)
                }
            }
            other => other,
        }
    }
}

/// The user components attached to one entity: schema name -> field values.
///
/// Neither map is a hot path: scripts attach, read and write these values
/// directly, and the state digest and the save walk the same maps. Both are
/// `BTreeMap`s, so byte order is the canonical order and neither the digest
/// nor the wire bytes depend on attachment or archetype order.
#[derive(Component, Clone, Debug, PartialEq, Default)]
pub struct UserFields {
    pub entries: BTreeMap<Box<str>, BTreeMap<Box<str>, UserValue>>,
}

/// Authoring sRGB color and opacity of one sprite, 8 bits per channel.
///
/// A textured sprite multiplies its sampled texture by this color in linear
/// space; a solid sprite paints it instead of its team color. A sprite without
/// the component keeps the picture every pre-color scene had: white for a
/// textured sprite, the team color for a solid one.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpriteColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Default for SpriteColor {
    /// Opaque white, the identity tint a sprite always multiplied by.
    fn default() -> Self {
        Self {
            r: 255,
            g: 255,
            b: 255,
            a: 255,
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swarm_profile_defaults_and_ranges_are_pinned() {
        let profile = SwarmProfile::DEFAULT;
        assert_eq!(profile, SwarmProfile::default());
        assert_eq!(profile.speed, 60.0);
        assert_eq!(profile.health, 10.0);
        assert_eq!(profile.damage, 1.0);
        assert_eq!(profile.reach, 16.0);
        assert_eq!(profile.attack_ticks, 10);
        assert_eq!(profile.radius, 8.0);
        assert_eq!(profile.separation, 16.0);
        assert_eq!(profile.sight, 256.0);
        assert_eq!(profile.splash, 0.0);
        assert_eq!(profile.damage_type, 0);
        assert_eq!(profile.armor, 0);
        assert_eq!(profile.leak_damage, 0.0);
        assert_eq!(profile.leak_x, 0.0);
        assert!(profile.is_valid(), "the defaults must be usable");
        assert!(!profile.has_non_default_combat());

        for (field, bad) in [
            (
                "speed",
                SwarmProfile {
                    speed: -1.0,
                    ..profile
                },
            ),
            (
                "speed",
                SwarmProfile {
                    speed: 2001.0,
                    ..profile
                },
            ),
            (
                "speed",
                SwarmProfile {
                    speed: f32::NAN,
                    ..profile
                },
            ),
            (
                "health",
                SwarmProfile {
                    health: 0.0,
                    ..profile
                },
            ),
            (
                "health",
                SwarmProfile {
                    health: 10_000_001.0,
                    ..profile
                },
            ),
            (
                "health",
                SwarmProfile {
                    health: f32::INFINITY,
                    ..profile
                },
            ),
            (
                "damage",
                SwarmProfile {
                    damage: -1.0,
                    ..profile
                },
            ),
            (
                "damage",
                SwarmProfile {
                    damage: 10_000_001.0,
                    ..profile
                },
            ),
            (
                "reach",
                SwarmProfile {
                    reach: -1.0,
                    ..profile
                },
            ),
            (
                "reach",
                SwarmProfile {
                    reach: 1024.5,
                    ..profile
                },
            ),
            (
                "attack_ticks",
                SwarmProfile {
                    attack_ticks: 0,
                    ..profile
                },
            ),
            (
                "attack_ticks",
                SwarmProfile {
                    attack_ticks: 65_536,
                    ..profile
                },
            ),
            (
                "radius",
                SwarmProfile {
                    radius: 0.0,
                    ..profile
                },
            ),
            (
                "radius",
                SwarmProfile {
                    radius: 64.5,
                    ..profile
                },
            ),
            (
                "radius",
                SwarmProfile {
                    radius: f32::NEG_INFINITY,
                    ..profile
                },
            ),
            (
                "separation",
                SwarmProfile {
                    separation: -1.0,
                    ..profile
                },
            ),
            (
                "separation",
                SwarmProfile {
                    separation: 256.5,
                    ..profile
                },
            ),
            (
                "sight",
                SwarmProfile {
                    sight: 0.0,
                    ..profile
                },
            ),
            (
                "sight",
                SwarmProfile {
                    sight: 1024.5,
                    ..profile
                },
            ),
            (
                "sight",
                SwarmProfile {
                    sight: f32::NAN,
                    ..profile
                },
            ),
            (
                "splash",
                SwarmProfile {
                    splash: -1.0,
                    ..profile
                },
            ),
            (
                "splash",
                SwarmProfile {
                    splash: 128.5,
                    ..profile
                },
            ),
            (
                "splash",
                SwarmProfile {
                    splash: f32::NAN,
                    ..profile
                },
            ),
            (
                "damage_type",
                SwarmProfile {
                    damage_type: 4,
                    ..profile
                },
            ),
            (
                "armor",
                SwarmProfile {
                    armor: 4,
                    ..profile
                },
            ),
            (
                "leak_damage",
                SwarmProfile {
                    leak_damage: -1.0,
                    ..profile
                },
            ),
            (
                "leak_damage",
                SwarmProfile {
                    leak_damage: 1_000_001.0,
                    ..profile
                },
            ),
            (
                "leak_damage",
                SwarmProfile {
                    leak_damage: f32::INFINITY,
                    ..profile
                },
            ),
            (
                "leak_x",
                SwarmProfile {
                    leak_x: -1_000_001.0,
                    ..profile
                },
            ),
            (
                "leak_x",
                SwarmProfile {
                    leak_x: 1_000_001.0,
                    ..profile
                },
            ),
            (
                "leak_x",
                SwarmProfile {
                    leak_x: f32::NEG_INFINITY,
                    ..profile
                },
            ),
        ] {
            assert!(!bad.is_valid(), "{field} {bad:?} must be invalid");
            let reason = bad.validate().expect_err("the invalid field is named");
            assert!(
                reason.contains(field),
                "{reason:?} names the offending field {field}"
            );
        }
    }
}
