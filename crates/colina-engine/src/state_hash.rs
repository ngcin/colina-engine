//! Simulation state digest.
//!
//! [`state_hash`] folds the simulation state of a [`World`] into a 128-bit
//! [`StateDigest`], the artifact later tasks compare across native, wasm and
//! the checked-in golden vectors.
//!
//! - Simulation state only: tick, RNG seed, serial allocator, spawn counters,
//!   clock and the components in [`COMPONENT_TABLE`]. SoA columns and render
//!   indices are presentation state derived from the ECS and stay out.
//! - Entities are ordered by [`OrderSerial`], never by raw `Entity` bits: in
//!   bevy 0.20 resources and observers are entities, so raw indices shift as a
//!   whole whenever a platform or profile registers a different number of
//!   resources. Serial-less children (`Hitbox`, …) are hashed under their
//!   serial-bearing parent in `Children` order, and `ChildOf` records the
//!   parent *serial*, never the parent entity.
//! - The coverage audit rejects components that are neither hashed nor exempt,
//!   so a forgotten registration turns the next golden run red instead of
//!   silently dropping state (red text, never a panic).
//! - Not cryptographic: the compression is invertible, so the digest detects
//!   divergence; it does not authenticate state.

use std::any::TypeId;
use std::collections::BTreeSet;

use bevy_ecs::component::ComponentId;
use bevy_ecs::observer::Observer;
use bevy_ecs::prelude::*;
use bevy_ecs::resource::IsResource;

use crate::anim::Animator;
use crate::assets::SpriteTexture;
use crate::components::{
    Collider, ColliderShape, CollisionCells, CollisionLayer, Health, Hitbox, Monster, Player,
    SpriteAnchor, SpriteColor, SpriteRect, SwarmMember, SwarmProfile, SwarmStatus, SwarmTally,
    SwarmVariant, Team, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, UserFields,
    UserValue, Velocity, WorldWrap,
};
use crate::identity::{AssetGuid, OrderSerial, OrderSerialAllocator};
use crate::layers::VisibilityLayer;
use crate::ordering::RenderOrder;
use crate::rng::{SimRng, SimTick};
use crate::scene_runtime::{PrefabRemovedComponents, SceneNodeMeta};
use crate::script_state::ScriptState;
use crate::sim::SimTime;
use crate::transform::{GlobalTransform, LocalTransform};
use crate::world::SpawnCounter;

/// Bump when the digest definition changes; golden vectors must be re-pinned with it.
pub const STATE_HASH_FORMAT: u64 = 4;

/// 128-bit simulation state digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateDigest(pub u128);

impl StateDigest {
    /// 32 lowercase hex digits, lane 0 first.
    pub fn to_hex(self) -> String {
        format!("{:032x}", self.0)
    }
}

impl std::fmt::Display for StateDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// One audited entity's handle and digest, for play-exit reconciliation.
///
/// The digest is the same [`COMPONENT_TABLE`] walk [`state_hash`] performs,
/// applied to one entity with a fresh [`StateHasher`]; the row therefore says
/// which entity drifted without depending on raw entity numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityHash {
    /// Canonical handle text: `local:<id>` for a scene-declared node,
    /// `entity:<bits>` for a generated entity or a prefab-internal node.
    pub handle: String,
    /// 32 lowercase hex digits.
    pub hash: String,
}

/// Why no digest could be produced. Reported as red text, never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateHashError {
    /// Components present on hashed entities that are neither hashed nor ignored.
    UncoveredComponent {
        ids: Vec<ComponentId>,
        names: Vec<String>,
    },
    /// Entities that are neither resources nor observers but carry no `OrderSerial`
    /// and are not serial-less children of a serial-bearing parent.
    UnkeyedEntities { count: usize },
    /// Two entities share an `OrderSerial`; the order of equal keys is undefined across platforms.
    DuplicateOrderSerial(OrderSerial),
}

impl std::fmt::Display for StateHashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UncoveredComponent { ids, names } => write!(
                f,
                "Uncovered components [{}] (ids: {ids:?}); hashed: {}",
                names.join(", "),
                registered_names()
            ),
            Self::UnkeyedEntities { count } => {
                write!(f, "{count} entities are unkeyed (no OrderSerial)")
            }
            Self::DuplicateOrderSerial(serial) => {
                write!(
                    f,
                    "OrderSerial {} is shared by more than one entity",
                    serial.0
                )
            }
        }
    }
}

impl std::error::Error for StateHashError {}

/// Two-lane sponge. Independent of the RNG's SplitMix64 on purpose: the digest
/// must not change with the RNG design.
#[derive(Clone, Copy, Debug)]
pub struct StateHasher {
    lane0: u64,
    lane1: u64,
}

impl StateHasher {
    pub const fn new() -> Self {
        Self {
            lane0: 0x243F_6A88_85A3_08D3,
            lane1: 0x1319_8A2E_0370_7344,
        }
    }

    pub fn write_u8(&mut self, byte: u8) {
        self.write_u64(u64::from(byte));
    }

    pub fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }

    pub fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    pub fn write_bool(&mut self, flag: bool) {
        self.write_u8(u8::from(flag));
    }

    /// Length prefix then the UTF-8 bytes, one per step; names and string
    /// values are bounded, so the byte loop stays cheap.
    pub fn write_str(&mut self, text: &str) {
        self.write_usize(text.len());
        for &byte in text.as_bytes() {
            self.write_u8(byte);
        }
    }

    /// NaN payloads differ across platforms and invalid operations; only the
    /// NaN pattern is canonicalized, `+0.0` / `-0.0` stay distinct.
    pub fn write_f32(&mut self, value: f32) {
        let bits = if value.is_nan() {
            0x7FC0_0000
        } else {
            value.to_bits()
        };
        self.write_u32(bits);
    }

    pub fn write_f64(&mut self, value: f64) {
        let bits = if value.is_nan() {
            0x7FF8_0000_0000_0000
        } else {
            value.to_bits()
        };
        self.write_u64(bits);
    }

    pub fn write_u64(&mut self, word: u64) {
        self.lane0 = avalanche(self.lane0 ^ word);
        self.lane1 = avalanche((self.lane1.rotate_left(29) ^ word).wrapping_add(self.lane0));
    }

    pub fn finish(&self) -> StateDigest {
        StateDigest((u128::from(self.lane0) << 64) | u128::from(self.lane1))
    }
}

impl Default for StateHasher {
    /// Hand-written: a derived default would start both lanes at zero.
    fn default() -> Self {
        Self::new()
    }
}

/// xxh64 final avalanche.
const fn avalanche(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z ^= z >> 33;
    z = z.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^= z >> 33;
    z
}

type ComponentSink = fn(&World, &EntityRef, &mut StateHasher) -> Result<(), StateHashError>;

struct ComponentEntry {
    type_id: TypeId,
    name: &'static str,
    sink: ComponentSink,
}

const fn entry<T: 'static>(name: &'static str, sink: ComponentSink) -> ComponentEntry {
    ComponentEntry {
        type_id: TypeId::of::<T>(),
        name,
        sink,
    }
}

/// One simulation component hashed after the component table.
struct TaggedEntry {
    name: &'static str,
    type_id: TypeId,
    /// Writes the component's block when the entity carries it, nothing otherwise.
    hash: fn(&EntityRef, &mut StateHasher),
}

/// Simulation components that joined after the component table was frozen.
///
/// A table entry writes an existence flag for every entity, so adding one
/// there changes every digest ever taken. A tagged component instead writes a
/// block only on the entities that carry it, opened by a tag byte that no
/// flag can equal: a world without such a component hashes exactly as before,
/// and a save written under the older digest still verifies. A component that
/// joins later gets its own tag and block the same way.
const TAGGED_BLOCKS: [TaggedEntry; 17] = [
    TaggedEntry {
        name: "Animator",
        type_id: TypeId::of::<Animator>(),
        hash: hash_animator,
    },
    TaggedEntry {
        name: "Collider",
        type_id: TypeId::of::<Collider>(),
        hash: hash_collider,
    },
    TaggedEntry {
        name: "UserFields",
        type_id: TypeId::of::<UserFields>(),
        hash: hash_user_fields,
    },
    TaggedEntry {
        name: "SpriteColor",
        type_id: TypeId::of::<SpriteColor>(),
        hash: hash_sprite_color,
    },
    TaggedEntry {
        name: "WorldWrap",
        type_id: TypeId::of::<WorldWrap>(),
        hash: hash_world_wrap,
    },
    TaggedEntry {
        name: "SwarmProfile",
        type_id: TypeId::of::<SwarmProfile>(),
        hash: hash_swarm_profile,
    },
    TaggedEntry {
        name: "SwarmMember",
        type_id: TypeId::of::<SwarmMember>(),
        hash: hash_swarm_member,
    },
    TaggedEntry {
        name: "SwarmTally",
        type_id: TypeId::of::<SwarmTally>(),
        hash: hash_swarm_tally,
    },
    TaggedEntry {
        name: "SwarmVariant",
        type_id: TypeId::of::<SwarmVariant>(),
        hash: hash_swarm_variant,
    },
    TaggedEntry {
        name: "SwarmStatus",
        type_id: TypeId::of::<SwarmStatus>(),
        hash: hash_swarm_status,
    },
    TaggedEntry {
        name: "Tilemap",
        type_id: TypeId::of::<Tilemap>(),
        hash: hash_tilemap,
    },
    TaggedEntry {
        name: "TileLayer",
        type_id: TypeId::of::<TileLayer>(),
        hash: hash_tile_layer,
    },
    TaggedEntry {
        name: "TileCells",
        type_id: TypeId::of::<TileCells>(),
        hash: hash_tile_cells,
    },
    TaggedEntry {
        name: "CollisionLayer",
        type_id: TypeId::of::<CollisionLayer>(),
        hash: hash_collision_layer,
    },
    TaggedEntry {
        name: "CollisionCells",
        type_id: TypeId::of::<CollisionCells>(),
        hash: hash_collision_cells,
    },
    TaggedEntry {
        name: "TerrainLayer",
        type_id: TypeId::of::<TerrainLayer>(),
        hash: hash_terrain_layer,
    },
    TaggedEntry {
        name: "TerrainCells",
        type_id: TypeId::of::<TerrainCells>(),
        hash: hash_terrain_cells,
    },
];

/// Opens the animator block; neither existence flag (0 or 1) can equal it.
const ANIM_TAG: u8 = 0xA7;

/// Opens the collider block; distinct from the existence flags, the animator
/// tag and the set tag that follows an animator block.
const COLLIDER_TAG: u8 = 0xC0;

/// Opens the user component block; distinct from the existence flags and the
/// tags above.
const USER_FIELDS_TAG: u8 = 0xC1;

/// Opens the sprite color block; distinct from the existence flags and every
/// tag above.
const SPRITE_COLOR_TAG: u8 = 0xC2;

/// Opens the world wrap block; distinct from the existence flags and every
/// tag above.
const WORLD_WRAP_TAG: u8 = 0xC3;

/// Opens the swarm profile block; distinct from the existence flags and every
/// tag above.
const SWARM_PROFILE_TAG: u8 = 0xC4;

/// Opens the swarm member block; distinct from the existence flags and every
/// tag above.
const SWARM_MEMBER_TAG: u8 = 0xC5;

/// Opens the swarm tally block; distinct from the existence flags and every
/// tag above.
const SWARM_TALLY_TAG: u8 = 0xC6;

/// Opens the swarm variant block; distinct from the existence flags and every
/// tag above.
const SWARM_VARIANT_TAG: u8 = 0xC7;

/// Marks the optional combat tail inside a swarm profile block; not a
/// component tag in [`TAGGED_BLOCKS`], only written when a combat field is
/// non-default so default profiles keep their exact bytes.
const SWARM_COMBAT_TAG: u8 = 0xC8;

/// Opens the swarm status block; distinct from the existence flags and every
/// tag above.
const SWARM_STATUS_TAG: u8 = 0xC9;

/// Opens the tilemap block; continues the tag sequence after the swarm blocks.
const TILEMAP_TAG: u8 = 0xCA;
/// Opens the tile layer block (kind, collision flag, tileset text).
const TILE_LAYER_TAG: u8 = 0xCB;
/// Opens the dense tile cell block.
const TILE_CELLS_TAG: u8 = 0xCC;
/// Opens the collision layer marker block.
const COLLISION_LAYER_TAG: u8 = 0xCD;
/// Opens the dense collision cell block.
const COLLISION_CELLS_TAG: u8 = 0xCE;
/// Opens the terrain layer block (collision flag, tileset text).
const TERRAIN_LAYER_TAG: u8 = 0xCF;
/// Opens the dense terrain id block.
const TERRAIN_CELLS_TAG: u8 = 0xD0;

/// Opens the set binding after an animator block, for an animator that has
/// one. Unlike the other tags it follows a block instead of the component
/// table, so it also has to differ from `ANIM_TAG`.
const SET_TAG: u8 = 0x5E;

/// `[ANIM_TAG, clip low, clip high, speed, playing, phase]`: the animator's
/// four fields, all of them simulation state. A bound set appends
/// `[SET_TAG, set low, set high]`; an animator without one writes nothing
/// more, so every digest taken before sets existed is still what this writes.
fn hash_animator(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(animator) = entity.get::<Animator>() else {
        return;
    };
    let clip = animator.clip.0.as_u128();
    hasher.write_u8(ANIM_TAG);
    hasher.write_u64(clip as u64);
    hasher.write_u64((clip >> 64) as u64);
    hasher.write_u32(u32::from(animator.speed));
    hasher.write_bool(animator.playing);
    hasher.write_u64(animator.phase);
    if animator.set == AssetGuid::nil() {
        return;
    }
    let set = animator.set.0.as_u128();
    hasher.write_u8(SET_TAG);
    hasher.write_u64(set as u64);
    hasher.write_u64((set >> 64) as u64);
}

/// `[COLLIDER_TAG, shape byte, half.x, half.y or radius, offset.x, offset.y]`:
/// the whole simulation-visible shape, opened by a tag no existence flag can
/// equal. A world without colliders writes nothing, so its digest is unchanged.
fn hash_collider(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(collider) = entity.get::<Collider>() else {
        return;
    };
    hasher.write_u8(COLLIDER_TAG);
    match collider.shape {
        ColliderShape::Aabb { half } => {
            hasher.write_u8(0);
            hasher.write_f32(half.x);
            hasher.write_f32(half.y);
        }
        ColliderShape::Circle { radius } => {
            hasher.write_u8(1);
            hasher.write_f32(radius);
        }
    }
    hasher.write_f32(collider.offset.x);
    hasher.write_f32(collider.offset.y);
}

/// `[USER_FIELDS_TAG, schema count, per schema: name, field count, per field:
/// name, kind, value]`: the whole user component, both maps in `BTreeMap`
/// order. Numbers follow the `ScriptState` normalization (`-0` becomes `+0`,
/// so the tag block and the save agree). A world without the component writes
/// nothing, so every digest taken before it existed is unchanged.
fn hash_user_fields(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(fields) = entity.get::<UserFields>() else {
        return;
    };
    hasher.write_u8(USER_FIELDS_TAG);
    hasher.write_usize(fields.entries.len());
    for (schema, entries) in &fields.entries {
        hasher.write_str(schema);
        hasher.write_usize(entries.len());
        for (field, value) in entries {
            hasher.write_str(field);
            hasher.write_u8(value.kind().tag());
            match value {
                UserValue::Number(number) => {
                    hasher.write_f64(if *number == 0.0 { 0.0 } else { *number })
                }
                UserValue::Bool(flag) => hasher.write_bool(*flag),
                UserValue::String(text) => hasher.write_str(text),
            }
        }
    }
}

/// `[SPRITE_COLOR_TAG, r, g, b, a]`: the authoring sprite color, all four
/// channels. A world without the component writes nothing, so every digest
/// taken before it existed is unchanged.
fn hash_sprite_color(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(color) = entity.get::<SpriteColor>() else {
        return;
    };
    hasher.write_u8(SPRITE_COLOR_TAG);
    hasher.write_u8(color.r);
    hasher.write_u8(color.g);
    hasher.write_u8(color.b);
    hasher.write_u8(color.a);
}

/// `[WORLD_WRAP_TAG, width, height]`: the root's wrap extents. A world without
/// the component writes nothing, so every digest taken before it existed is
/// unchanged.
fn hash_world_wrap(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(wrap) = entity.get::<WorldWrap>() else {
        return;
    };
    hasher.write_u8(WORLD_WRAP_TAG);
    hasher.write_f32(wrap.width);
    hasher.write_f32(wrap.height);
}

/// `[SWARM_PROFILE_TAG, speed, health, damage, reach, attack_ticks as i32 bits,
/// radius, separation, sight]`, followed by `[0xC8, splash, damage_type, armor,
/// leak_damage, leak_x]` only when a combat field is non-default. A world
/// without the component writes nothing, and a default profile writes exactly
/// the bytes it wrote before the combat tail existed.
fn hash_swarm_profile(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(profile) = entity.get::<SwarmProfile>() else {
        return;
    };
    hasher.write_u8(SWARM_PROFILE_TAG);
    hasher.write_f32(profile.speed);
    hasher.write_f32(profile.health);
    hasher.write_f32(profile.damage);
    hasher.write_f32(profile.reach);
    hasher.write_u32(profile.attack_ticks as u32);
    hasher.write_f32(profile.radius);
    hasher.write_f32(profile.separation);
    hasher.write_f32(profile.sight);
    if !profile.has_non_default_combat() {
        return;
    }
    hasher.write_u8(SWARM_COMBAT_TAG);
    hasher.write_f32(profile.splash);
    hasher.write_u8(profile.damage_type);
    hasher.write_u8(profile.armor);
    hasher.write_f32(profile.leak_damage);
    hasher.write_f32(profile.leak_x);
}

/// `[SWARM_MEMBER_TAG, profile serial, hp, cooldown as u32]`: the runtime
/// member state. A world without the component writes nothing, so every digest
/// taken before it existed is unchanged.
fn hash_swarm_member(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(member) = entity.get::<SwarmMember>() else {
        return;
    };
    hasher.write_u8(SWARM_MEMBER_TAG);
    hasher.write_u64(member.profile);
    hasher.write_f32(member.hp);
    hasher.write_u32(u32::from(member.cooldown));
}

/// `[SWARM_TALLY_TAG, kills0, kills1, deaths0, deaths1, leaks0, leaks1,
/// damage0 bits, damage1 bits]`: the tracked profile's cumulative counters.
/// Damage follows the script-state normalization (`-0` becomes `+0`). A world
/// without the component writes nothing, so every digest taken before it
/// existed is unchanged.
fn hash_swarm_tally(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(tally) = entity.get::<SwarmTally>() else {
        return;
    };
    hasher.write_u8(SWARM_TALLY_TAG);
    for kills in tally.kills {
        hasher.write_u64(kills);
    }
    for deaths in tally.deaths {
        hasher.write_u64(deaths);
    }
    for leaks in tally.leaks {
        hasher.write_u64(leaks);
    }
    for damage in tally.damage {
        hasher.write_f64(if damage == 0.0 { 0.0 } else { damage });
    }
}

/// `[SWARM_VARIANT_TAG, base serial]`: the runtime variant marker and the
/// serial of the base profile node it was derived from. A world without the
/// component writes nothing, so every digest taken before it existed is
/// unchanged.
fn hash_swarm_variant(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(variant) = entity.get::<SwarmVariant>() else {
        return;
    };
    hasher.write_u8(SWARM_VARIANT_TAG);
    hasher.write_u64(variant.base);
}

/// `[SWARM_STATUS_TAG, count, per non-empty slot: state, expires]`: the timed
/// statuses on one member, oldest slot first. An absent component and one
/// with every slot empty write nothing, so every digest taken before the
/// component existed is unchanged.
fn hash_swarm_status(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(status) = entity.get::<SwarmStatus>() else {
        return;
    };
    let count = status.non_empty_count();
    if count == 0 {
        return;
    }
    hasher.write_u8(SWARM_STATUS_TAG);
    hasher.write_u8(count);
    for slot in &status.slots {
        if slot.state == 0 {
            continue;
        }
        hasher.write_u8(slot.state);
        hasher.write_u32(slot.expires);
    }
}

/// `[TILEMAP_TAG, width, height, tile_size]`: the map grid dimensions. A world
/// without a tilemap writes nothing, so every digest taken before it existed
/// is unchanged.
fn hash_tilemap(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(tilemap) = entity.get::<Tilemap>() else {
        return;
    };
    hasher.write_u8(TILEMAP_TAG);
    hasher.write_u32(tilemap.width);
    hasher.write_u32(tilemap.height);
    hasher.write_u32(tilemap.tile_size);
}

/// `[TILE_LAYER_TAG, collision, tileset text]`: the layer's kind is the tag,
/// its switch and bound tileset text follow. A world without a tile layer
/// writes nothing.
fn hash_tile_layer(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(layer) = entity.get::<TileLayer>() else {
        return;
    };
    hasher.write_u8(TILE_LAYER_TAG);
    hasher.write_bool(layer.collision);
    hasher.write_str(&layer.tileset);
}

/// `[TILE_CELLS_TAG, count, per cell: key]`: the dense tile keys as written,
/// zero cells included. A world without the block writes nothing.
fn hash_tile_cells(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(cells) = entity.get::<TileCells>() else {
        return;
    };
    hasher.write_u8(TILE_CELLS_TAG);
    hasher.write_usize(cells.0.len());
    for &cell in &cells.0 {
        hasher.write_u32(cell);
    }
}

/// `[COLLISION_LAYER_TAG]`: the marker's kind alone; the dense cells follow in
/// their own block. A world without the layer writes nothing.
fn hash_collision_layer(entity: &EntityRef, hasher: &mut StateHasher) {
    if entity.get::<CollisionLayer>().is_none() {
        return;
    }
    hasher.write_u8(COLLISION_LAYER_TAG);
}

/// `[COLLISION_CELLS_TAG, count, per cell: byte]`: the dense collision bytes
/// as written. A world without the block writes nothing.
fn hash_collision_cells(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(cells) = entity.get::<CollisionCells>() else {
        return;
    };
    hasher.write_u8(COLLISION_CELLS_TAG);
    hasher.write_usize(cells.0.len());
    for &cell in &cells.0 {
        hasher.write_u8(cell);
    }
}

/// `[TERRAIN_LAYER_TAG, collision, tileset text]`: the layer's kind is the
/// tag, its switch and bound tileset text follow. Derived display tiles are
/// never hashed. A world without a terrain layer writes nothing.
fn hash_terrain_layer(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(layer) = entity.get::<TerrainLayer>() else {
        return;
    };
    hasher.write_u8(TERRAIN_LAYER_TAG);
    hasher.write_bool(layer.collision);
    hasher.write_str(&layer.tileset);
}

/// `[TERRAIN_CELLS_TAG, count, per cell: id]`: the dense terrain ids as
/// written, zero cells included. A world without the block writes nothing.
fn hash_terrain_cells(entity: &EntityRef, hasher: &mut StateHasher) {
    let Some(cells) = entity.get::<TerrainCells>() else {
        return;
    };
    hasher.write_u8(TERRAIN_CELLS_TAG);
    hasher.write_usize(cells.0.len());
    for &cell in &cells.0 {
        hasher.write_u32(u32::from(cell));
    }
}

/// Presence-only component: the marker carries no simulation state.
const fn marker<T: Component>(name: &'static str) -> ComponentEntry {
    entry::<T>(name, |_, entity, hasher| {
        hasher.write_u8(u8::from(entity.contains::<T>()));
        Ok(())
    })
}

/// Existence flag (1/0) followed by the component fields when present.
fn hash_field<T: Component>(
    entity: &EntityRef,
    hasher: &mut StateHasher,
    write: impl FnOnce(&T, &mut StateHasher),
) {
    match entity.get::<T>() {
        Some(value) => {
            hasher.write_u8(1);
            write(value, hasher);
        }
        None => hasher.write_u8(0),
    }
}

/// Present on hashed entities but deliberately not hashed: `Children` mirrors
/// `ChildOf` (whose sink writes the parent serial) and its element order
/// already decides the order of the serial-less children below; `SceneNodeMeta`
/// is authoring identity for the host, not simulation state; `SpriteTexture`
/// is the author's binding or an animator's derived output, which the
/// simulation never reads; `SpriteAnchor` and `SpriteRect` are presentation
/// placement and shape the renderer and the pick read, never a simulation
/// input.
const EXEMPT: [(&str, TypeId); 6] = [
    ("Children", TypeId::of::<Children>()),
    ("SceneNodeMeta", TypeId::of::<SceneNodeMeta>()),
    ("SpriteTexture", TypeId::of::<SpriteTexture>()),
    ("SpriteAnchor", TypeId::of::<SpriteAnchor>()),
    ("SpriteRect", TypeId::of::<SpriteRect>()),
    (
        "PrefabRemovedComponents",
        TypeId::of::<PrefabRemovedComponents>(),
    ),
];

/// The per-entity component table. A component added here changes every digest
/// ever taken: a new simulation component goes into [`TAGGED_BLOCKS`] instead.
const COMPONENT_TABLE: [ComponentEntry; 12] = [
    entry::<LocalTransform>("LocalTransform", |_, e, h| {
        hash_field::<LocalTransform>(e, h, |t, h| {
            h.write_f32(t.translation.x);
            h.write_f32(t.translation.y);
            h.write_f32(t.rotation);
            h.write_f32(t.scale.x);
            h.write_f32(t.scale.y);
        });
        Ok(())
    }),
    entry::<GlobalTransform>("GlobalTransform", |_, e, h| {
        hash_field::<GlobalTransform>(e, h, |g, h| {
            for value in g.affine().to_cols_array() {
                h.write_f32(value);
            }
        });
        Ok(())
    }),
    entry::<Team>("Team", |_, e, h| {
        hash_field::<Team>(e, h, |v, h| h.write_u8(v.0));
        Ok(())
    }),
    entry::<Health>("Health", |_, e, h| {
        hash_field::<Health>(e, h, |v, h| {
            h.write_f32(v.0);
            h.write_f32(v.1);
        });
        Ok(())
    }),
    entry::<Velocity>("Velocity", |_, e, h| {
        hash_field::<Velocity>(e, h, |v, h| {
            h.write_f32(v.0.x);
            h.write_f32(v.0.y);
        });
        Ok(())
    }),
    entry::<RenderOrder>("RenderOrder", |_, e, h| {
        hash_field::<RenderOrder>(e, h, |v, h| {
            // `i16 -> u16` keeps the two's complement bits.
            h.write_u32(u32::from(v.layer as u16));
            h.write_u32(v.z as u32);
            h.write_bool(v.y_sort);
        });
        Ok(())
    }),
    entry::<VisibilityLayer>("VisibilityLayer", |_, e, h| {
        hash_field::<VisibilityLayer>(e, h, |v, h| h.write_u8(v.0));
        Ok(())
    }),
    entry::<OrderSerial>("OrderSerial", |_, e, h| {
        hash_field::<OrderSerial>(e, h, |v, h| h.write_u64(v.0));
        Ok(())
    }),
    marker::<Player>("Player"),
    marker::<Monster>("Monster"),
    marker::<Hitbox>("Hitbox"),
    entry::<ChildOf>("ChildOf", |world, entity, hasher| {
        let Some(child_of) = entity.get::<ChildOf>() else {
            hasher.write_u8(0);
            return Ok(());
        };
        hasher.write_u8(1);
        let Some(serial) = world.get::<OrderSerial>(child_of.parent()) else {
            return Err(StateHashError::UnkeyedEntities { count: 1 });
        };
        hasher.write_u64(serial.0);
        Ok(())
    }),
];

fn registered_names() -> String {
    let table = COMPONENT_TABLE.iter().map(|entry| entry.name);
    let tagged = TAGGED_BLOCKS.iter().map(|entry| entry.name);
    let exempt = EXEMPT.iter().map(|(name, _)| *name);
    table
        .chain(tagged)
        .chain(exempt)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Digest of the whole simulation state of an `EngineWorld` world.
pub fn state_hash(world: &World) -> Result<StateDigest, StateHashError> {
    let mut hasher = StateHasher::new();
    hasher.write_u64(STATE_HASH_FORMAT);

    let tick = world.get_resource::<SimTick>().copied().unwrap_or_default();
    hasher.write_u32(tick.tick);
    hasher.write_u32(tick.epoch);
    hasher.write_u64(world.get_resource::<SimRng>().map_or(0, |rng| rng.seed));
    let next_serial = world
        .get_resource::<OrderSerialAllocator>()
        .map_or(0, OrderSerialAllocator::next_value);
    hasher.write_u64(next_serial);
    let counter = world
        .get_resource::<SpawnCounter>()
        .copied()
        .unwrap_or_default();
    hasher.write_u64(counter.monsters);
    hasher.write_u64(counter.players);
    let clock = world.get_resource::<SimTime>();
    hasher.write_f32(clock.map_or(0.0, |time| time.dt));
    hasher.write_f32(clock.map_or(0.0, |time| time.elapsed));
    match world.get_resource::<ScriptState>() {
        Some(state) => state.hash_into(&mut hasher),
        // A world that never declared state has an empty table; the zero count
        // keeps the head self-delimiting.
        None => hasher.write_usize(0),
    }

    let keyed = keyed_entities(world)?;
    let children = serial_less_children(world, &keyed);
    let child_count: usize = children.iter().map(Vec::len).sum();
    let audited = audited_entity_count(world);
    let expected = keyed.len() + child_count;
    if audited != expected {
        return Err(StateHashError::UnkeyedEntities {
            count: audited.abs_diff(expected),
        });
    }
    hasher.write_usize(keyed.len());
    hasher.write_usize(child_count);
    let mut seen = BTreeSet::new();
    for ((_, entity), slot_children) in keyed.iter().zip(&children) {
        hash_entity(world, *entity, &mut hasher, &mut seen)?;
        for &child in slot_children {
            hash_entity(world, child, &mut hasher, &mut seen)?;
        }
    }
    audit_coverage(world, &seen)?;
    Ok(hasher.finish())
}

/// One row per audited entity, sorted by `(handle, hash)`.
///
/// Each entity runs the component table on its own fresh hasher, so scene rows
/// stay comparable across worlds whose raw entity numbers differ. Prefab
/// internal nodes answer `entity:<bits>` handles, so their rows are only
/// comparable within the same authoring world, not row-for-row between an
/// authoring world and a session world. The coverage audit is the same one
/// [`state_hash`] applies: a component outside the table is reported here too,
/// never dropped silently.
pub fn entity_hashes(world: &World) -> Result<Vec<EntityHash>, StateHashError> {
    let entities = audited_entities(world);
    let mut seen = BTreeSet::new();
    let mut rows = Vec::with_capacity(entities.len());
    for entity in entities {
        let mut hasher = StateHasher::new();
        hash_entity(world, entity, &mut hasher, &mut seen)?;
        rows.push(EntityHash {
            handle: crate::pick::handle_of(world, entity).to_text(),
            hash: hasher.finish().to_hex(),
        });
    }
    audit_coverage(world, &seen)?;
    rows.sort_unstable_by(|a, b| (&a.handle, &a.hash).cmp(&(&b.handle, &b.hash)));
    Ok(rows)
}

/// Every audited entity (everything except resource and observer entities),
/// ascending by raw bits. The order never enters a digest; sorting keeps row
/// construction and error text stable.
pub(crate) fn audited_entities(world: &World) -> Vec<Entity> {
    let mut entities: Vec<Entity> =
        match QueryState::<Entity, (Without<IsResource>, Without<Observer>)>::try_new(world) {
            Some(query) => query.iter_manual(world).collect(),
            None => world
                .iter_entities()
                .filter(|entity| !entity.contains::<IsResource>() && !entity.contains::<Observer>())
                .map(|entity| entity.id())
                .collect(),
        };
    entities.sort_unstable_by_key(|entity| entity.to_bits());
    entities
}

/// One entity in the deterministic audit order shared by the digest and the
/// whole-world save. `serial` is `None` for a serial-less child.
pub(crate) struct AuditedRow {
    pub entity: Entity,
    pub serial: Option<OrderSerial>,
}

/// Entities the digest and a world save both cover, in save order: keyed
/// entities by ascending [`OrderSerial`], each followed by its serial-less
/// children in `Children` order.
///
/// Raw `Entity` bits never enter this order: they shift with resource and
/// observer registration, so native and wasm would otherwise write different
/// save bytes for the same world.
pub(crate) fn audited_rows(world: &World) -> Result<Vec<AuditedRow>, StateHashError> {
    let keyed = keyed_entities(world)?;
    let children = serial_less_children(world, &keyed);
    let child_count: usize = children.iter().map(Vec::len).sum();
    let row_count = keyed.len() + child_count;
    let audited = audited_entity_count(world);
    if audited != row_count {
        return Err(StateHashError::UnkeyedEntities {
            count: audited.abs_diff(row_count),
        });
    }
    let mut rows = Vec::with_capacity(row_count);
    for ((serial, entity), serial_less) in keyed.iter().zip(&children) {
        rows.push(AuditedRow {
            entity: *entity,
            serial: Some(*serial),
        });
        for &child in serial_less {
            rows.push(AuditedRow {
                entity: child,
                serial: None,
            });
        }
    }
    Ok(rows)
}

/// The hashed component table as `(name, type id)` pairs. A world snapshot
/// mirrors this list and checks the alignment at runtime.
pub(crate) fn hashed_components() -> impl Iterator<Item = (&'static str, TypeId)> {
    COMPONENT_TABLE
        .iter()
        .map(|entry| (entry.name, entry.type_id))
        .chain(
            TAGGED_BLOCKS
                .iter()
                .map(|entry| (entry.name, entry.type_id)),
        )
}

/// Entities carrying an `OrderSerial`, ascending by serial. Equal serials are
/// an error: the relative order of equal keys is undefined across platforms.
fn keyed_entities(world: &World) -> Result<Vec<(OrderSerial, Entity)>, StateHashError> {
    // `World::query` needs `&mut World`; the read-only constructor keeps the
    // public signature immutable.
    let mut keyed: Vec<(OrderSerial, Entity)> =
        match QueryState::<(Entity, &OrderSerial)>::try_new(world) {
            Some(query) => query
                .iter_manual(world)
                .map(|(entity, serial)| (*serial, entity))
                .collect(),
            None => Vec::new(),
        };
    keyed.sort_unstable_by_key(|(serial, _)| serial.0);
    if let Some(pair) = keyed.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(StateHashError::DuplicateOrderSerial(pair[0].0));
    }
    Ok(keyed)
}

/// Serial-less children of each keyed entity, in `Children` order.
fn serial_less_children(world: &World, keyed: &[(OrderSerial, Entity)]) -> Vec<Vec<Entity>> {
    let mut children: Vec<Vec<Entity>> = vec![Vec::new(); keyed.len()];
    for (slot, (_, parent)) in keyed.iter().enumerate() {
        let Some(links) = world.get::<Children>(*parent) else {
            continue;
        };
        for child in links.iter() {
            if world.get::<OrderSerial>(child).is_none() {
                children[slot].push(child);
            }
        }
    }
    children
}

/// Entities that must be hashed: everything except resource and observer
/// entities (engine internals outside the simulation contract).
fn audited_entity_count(world: &World) -> usize {
    match QueryState::<Entity, (Without<IsResource>, Without<Observer>)>::try_new(world) {
        Some(query) => query.iter_manual(world).count(),
        None => world
            .iter_entities()
            .filter(|entity| !entity.contains::<IsResource>() && !entity.contains::<Observer>())
            .count(),
    }
}

fn hash_entity(
    world: &World,
    entity: Entity,
    hasher: &mut StateHasher,
    seen: &mut BTreeSet<ComponentId>,
) -> Result<(), StateHashError> {
    let entity_ref = world
        .get_entity(entity)
        .map_err(|_| StateHashError::UnkeyedEntities { count: 1 })?;
    seen.extend(entity_ref.archetype().components().iter().copied());
    for entry in &COMPONENT_TABLE {
        (entry.sink)(world, &entity_ref, hasher)?;
    }
    for block in &TAGGED_BLOCKS {
        (block.hash)(&entity_ref, hasher);
    }
    Ok(())
}

/// Reject components that are neither hashed nor exempt (red text instead
/// of a digest that silently misses state).
fn audit_coverage(world: &World, seen: &BTreeSet<ComponentId>) -> Result<(), StateHashError> {
    let covered: BTreeSet<ComponentId> = COMPONENT_TABLE
        .iter()
        .map(|entry| entry.type_id)
        .chain(TAGGED_BLOCKS.iter().map(|entry| entry.type_id))
        .chain(EXEMPT.iter().map(|(_, type_id)| *type_id))
        .filter_map(|type_id| world.components().get_id(type_id))
        .collect();
    let ids: Vec<ComponentId> = seen.difference(&covered).copied().collect();
    if ids.is_empty() {
        return Ok(());
    }
    let names = ids
        .iter()
        .map(|&id| {
            world
                .components()
                .get_name(id)
                .map_or_else(|| "<unknown>".to_string(), |name| name.to_string())
        })
        .collect();
    Err(StateHashError::UncoveredComponent { ids, names })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::EngineWorld;
    use bevy_ecs::component::Mutable;
    use glam::Vec2;
    use std::collections::BTreeMap;

    #[derive(Component)]
    struct Unhashed(u8);

    type Mutation = fn(&mut EngineWorld, Entity);

    fn three_players(seed: u64) -> (EngineWorld, [Entity; 3]) {
        let mut world = EngineWorld::with_seed(seed);
        let players = [0.0, 10.0, 20.0].map(|x| world.spawn_player(x, 0.0));
        for _ in 0..3 {
            world.tick(1.0 / 60.0);
        }
        (world, players)
    }

    fn digest(world: &EngineWorld) -> StateDigest {
        state_hash(world.world()).expect("the fixture must hash cleanly")
    }

    fn edit<T: Component<Mutability = Mutable>>(
        world: &mut EngineWorld,
        player: Entity,
        apply: impl FnOnce(&mut T),
    ) {
        let mut value = world.world_mut().get_mut::<T>(player).unwrap();
        apply(&mut value);
    }

    fn digest_after(apply: Mutation) -> StateDigest {
        let (mut world, players) = three_players(11);
        apply(&mut world, players[0]);
        digest(&world)
    }

    #[test]
    fn digest_is_stable_for_identical_worlds() {
        let (first, _) = three_players(11);
        let (second, _) = three_players(11);
        assert_eq!(digest(&first), digest(&second));
        let (other_seed, _) = three_players(12);
        assert_ne!(
            digest(&first),
            digest(&other_seed),
            "the seed is in the head"
        );
    }

    #[test]
    fn digest_changes_with_any_component() {
        let (baseline_world, _) = three_players(11);
        let baseline = digest(&baseline_world);
        let mutations: [(&str, Mutation); 9] = [
            ("translation", |w, p| {
                edit::<LocalTransform>(w, p, |t| t.translation.x += 1.0)
            }),
            ("rotation", |w, p| {
                edit::<LocalTransform>(w, p, |t| t.rotation = 0.5)
            }),
            ("team", |w, p| edit::<Team>(w, p, |t| t.0 = 1)),
            ("health", |w, p| edit::<Health>(w, p, |t| t.0 -= 1.0)),
            ("velocity", |w, p| {
                edit::<Velocity>(w, p, |t| t.0 = Vec2::new(3.0, 4.0))
            }),
            ("render layer", |w, p| {
                edit::<RenderOrder>(w, p, |t| t.layer = 3)
            }),
            ("visibility layer", |w, p| {
                edit::<VisibilityLayer>(w, p, |t| t.0 = 1)
            }),
            ("scale", |w, p| {
                edit::<LocalTransform>(w, p, |t| t.scale.x += 0.5)
            }),
            ("despawn", |w, p| {
                w.world_mut().get_entity_mut(p).unwrap().despawn()
            }),
        ];
        for (label, apply) in mutations {
            assert_ne!(
                digest_after(apply),
                baseline,
                "{label} must change the digest"
            );
        }
    }

    fn user_fields(score: f64) -> UserFields {
        UserFields {
            entries: BTreeMap::from([(
                "hero".into(),
                BTreeMap::from([("score".into(), UserValue::Number(score))]),
            )]),
        }
    }

    #[test]
    fn user_fields_blocks_change_the_digest_and_absent_ones_write_nothing() {
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        assert_eq!(
            baseline.to_hex(),
            "29c25381391a285b5b3e7b80f32a4124",
            "a world without user fields keeps the digest it had before the block existed"
        );

        world
            .world_mut()
            .entity_mut(players[0])
            .insert(user_fields(1.0));
        let with_fields = digest(&world);
        assert_ne!(
            with_fields, baseline,
            "a user component is simulation state"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(user_fields(2.0));
        assert_ne!(
            digest(&world),
            with_fields,
            "a value change moves the digest"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<UserFields>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the block restores the digest exactly"
        );
    }

    #[test]
    fn user_field_numbers_follow_the_state_normalization() {
        let (mut world, players) = three_players(11);
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(user_fields(0.0));
        let positive = digest(&world);
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(user_fields(-0.0));
        assert_eq!(digest(&world), positive, "-0 hashes as +0");
    }

    #[test]
    fn user_fields_do_not_depend_on_component_insertion_order() {
        let (mut first, first_players) = three_players(11);
        first
            .world_mut()
            .entity_mut(first_players[0])
            .insert((user_fields(3.0), Collider::default()));
        let (mut second, second_players) = three_players(11);
        second
            .world_mut()
            .entity_mut(second_players[0])
            .insert((Collider::default(), user_fields(3.0)));
        assert_eq!(
            digest(&first),
            digest(&second),
            "the fixed component walk ignores archetype layout"
        );
    }

    #[test]
    fn user_fields_on_a_serial_less_child_are_hashed() {
        let mut world = EngineWorld::with_seed(5);
        let parent = world.spawn_player(10.0, 10.0);
        let child = world
            .world_mut()
            .spawn((ChildOf(parent), user_fields(1.0)))
            .id();
        let first = digest(&world);
        world
            .world_mut()
            .get_mut::<UserFields>(child)
            .expect("the child carries the component")
            .entries
            .get_mut("hero")
            .expect("the schema")
            .insert("score".into(), UserValue::Number(2.0));
        assert_ne!(digest(&world), first, "the child block is hashed");

        world.world_mut().entity_mut(child).remove::<UserFields>();
        let mut twin = EngineWorld::with_seed(5);
        let twin_parent = twin.spawn_player(10.0, 10.0);
        twin.world_mut().spawn(ChildOf(twin_parent));
        assert_eq!(
            digest(&world),
            digest(&twin),
            "a serial-less child without the component hashes as before"
        );
    }

    #[test]
    fn collider_blocks_change_the_digest_and_absent_ones_write_nothing() {
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(Collider::default());
        let with_box = digest(&world);
        assert_ne!(with_box, baseline, "a collider is simulation state");
        world.world_mut().entity_mut(players[0]).insert(Collider {
            shape: ColliderShape::Circle { radius: 8.0 },
            offset: Vec2::new(1.0, -1.0),
        });
        let with_circle = digest(&world);
        assert_ne!(with_circle, with_box, "the shape and offset are hashed");
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<Collider>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the block restores the digest exactly"
        );
    }

    #[test]
    fn sprite_color_blocks_change_the_digest_and_absent_ones_write_nothing() {
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        assert_eq!(
            baseline.to_hex(),
            "29c25381391a285b5b3e7b80f32a4124",
            "a world without a sprite color keeps the digest it had before the block existed"
        );

        let white = SpriteColor::default();
        world.world_mut().entity_mut(players[0]).insert(white);
        let with_color = digest(&world);
        assert_ne!(with_color, baseline, "a sprite color is simulation state");
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(SpriteColor {
                r: 12,
                g: 200,
                b: 3,
                a: 128,
            });
        assert_ne!(
            digest(&world),
            with_color,
            "every channel is part of the block"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<SpriteColor>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the block restores the digest exactly"
        );
    }

    #[test]
    fn world_wrap_blocks_change_the_digest_and_absent_ones_write_nothing() {
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        assert_eq!(
            baseline.to_hex(),
            "29c25381391a285b5b3e7b80f32a4124",
            "a world without a world wrap keeps the digest it had before the block existed"
        );

        world
            .world_mut()
            .entity_mut(players[0])
            .insert(WorldWrap::default());
        let with_wrap = digest(&world);
        assert_ne!(with_wrap, baseline, "a world wrap is simulation state");
        world.world_mut().entity_mut(players[0]).insert(WorldWrap {
            width: 2000.0,
            height: 1200.0,
        });
        assert_ne!(
            digest(&world),
            with_wrap,
            "both extents are part of the block"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<WorldWrap>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the block restores the digest exactly"
        );
    }

    #[test]
    fn the_tagged_block_table_appends_the_swarm_and_tile_blocks() {
        let names: Vec<&str> = TAGGED_BLOCKS.iter().map(|entry| entry.name).collect();
        assert_eq!(
            names,
            vec![
                "Animator",
                "Collider",
                "UserFields",
                "SpriteColor",
                "WorldWrap",
                "SwarmProfile",
                "SwarmMember",
                "SwarmTally",
                "SwarmVariant",
                "SwarmStatus",
                "Tilemap",
                "TileLayer",
                "TileCells",
                "CollisionLayer",
                "CollisionCells",
                "TerrainLayer",
                "TerrainCells",
            ],
            "tagged blocks are append-only: the digest order is the table order"
        );
        assert_eq!(TAGGED_BLOCKS.len(), 17);
        assert_eq!(SWARM_PROFILE_TAG, 0xC4);
        assert_eq!(SWARM_MEMBER_TAG, 0xC5);
        assert_eq!(SWARM_TALLY_TAG, 0xC6);
        assert_eq!(SWARM_VARIANT_TAG, 0xC7);
        assert_eq!(SWARM_STATUS_TAG, 0xC9);
        assert_eq!(TILEMAP_TAG, 0xCA);
        assert_eq!(TILE_LAYER_TAG, 0xCB);
        assert_eq!(TILE_CELLS_TAG, 0xCC);
        assert_eq!(COLLISION_LAYER_TAG, 0xCD);
        assert_eq!(COLLISION_CELLS_TAG, 0xCE);
        assert_eq!(TERRAIN_LAYER_TAG, 0xCF);
        assert_eq!(TERRAIN_CELLS_TAG, 0xD0);
        let tags: BTreeSet<u8> = [
            ANIM_TAG,
            COLLIDER_TAG,
            USER_FIELDS_TAG,
            SPRITE_COLOR_TAG,
            WORLD_WRAP_TAG,
            SWARM_PROFILE_TAG,
            SWARM_MEMBER_TAG,
            SWARM_TALLY_TAG,
            SWARM_VARIANT_TAG,
            SWARM_STATUS_TAG,
            TILEMAP_TAG,
            TILE_LAYER_TAG,
            TILE_CELLS_TAG,
            COLLISION_LAYER_TAG,
            COLLISION_CELLS_TAG,
            TERRAIN_LAYER_TAG,
            TERRAIN_CELLS_TAG,
            SET_TAG,
        ]
        .into_iter()
        .collect();
        assert_eq!(tags.len(), 18, "every block tag is distinct");
        assert_eq!(SWARM_COMBAT_TAG, 0xC8);
        assert!(
            !tags.contains(&SWARM_COMBAT_TAG),
            "the combat tail marker is not a block tag"
        );
    }

    #[test]
    fn swarm_blocks_change_the_digest_and_absent_ones_write_nothing() {
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        assert_eq!(
            baseline.to_hex(),
            "29c25381391a285b5b3e7b80f32a4124",
            "a world without swarm components keeps the digest it had before the blocks existed"
        );

        world
            .world_mut()
            .entity_mut(players[0])
            .insert(SwarmProfile::default());
        let with_profile = digest(&world);
        assert_ne!(
            with_profile, baseline,
            "a swarm profile is simulation state"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(SwarmProfile {
                speed: 120.0,
                ..SwarmProfile::DEFAULT
            });
        assert_ne!(
            digest(&world),
            with_profile,
            "every profile field is part of the block"
        );
        for (label, profile) in [
            (
                "splash",
                SwarmProfile {
                    splash: 60.0,
                    ..SwarmProfile::DEFAULT
                },
            ),
            (
                "damage_type",
                SwarmProfile {
                    damage_type: 2,
                    ..SwarmProfile::DEFAULT
                },
            ),
            (
                "armor",
                SwarmProfile {
                    armor: 1,
                    ..SwarmProfile::DEFAULT
                },
            ),
            (
                "leak_damage",
                SwarmProfile {
                    leak_damage: 1.0,
                    ..SwarmProfile::DEFAULT
                },
            ),
            (
                "leak_x",
                SwarmProfile {
                    leak_x: 340.0,
                    ..SwarmProfile::DEFAULT
                },
            ),
        ] {
            world.world_mut().entity_mut(players[0]).insert(profile);
            let with_combat = digest(&world);
            assert_ne!(
                with_combat, with_profile,
                "a non-default {label} changes the digest"
            );
            world
                .world_mut()
                .entity_mut(players[0])
                .insert(SwarmProfile::DEFAULT);
            assert_eq!(
                digest(&world),
                with_profile,
                "returning {label} to its default restores the old digest"
            );
        }
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<SwarmProfile>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the profile block restores the digest exactly"
        );

        let member = SwarmMember {
            profile: 7,
            hp: 10.0,
            cooldown: 0,
        };
        world.world_mut().entity_mut(players[0]).insert(member);
        let with_member = digest(&world);
        assert_ne!(with_member, baseline, "a swarm member is simulation state");
        for (label, changed) in [
            (
                "profile reference",
                SwarmMember {
                    profile: 8,
                    ..member
                },
            ),
            ("hp", SwarmMember { hp: 9.0, ..member }),
            (
                "cooldown",
                SwarmMember {
                    cooldown: 3,
                    ..member
                },
            ),
        ] {
            world.world_mut().entity_mut(players[0]).insert(changed);
            assert_ne!(
                digest(&world),
                with_member,
                "the {label} is part of the member block"
            );
        }
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<SwarmMember>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the member block restores the digest exactly"
        );

        world
            .world_mut()
            .entity_mut(players[0])
            .insert(SwarmVariant { base: 7 });
        let with_variant = digest(&world);
        assert_ne!(
            with_variant, baseline,
            "a swarm variant marker is simulation state"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .insert(SwarmVariant { base: 8 });
        assert_ne!(
            digest(&world),
            with_variant,
            "the base serial is part of the variant block"
        );
        world
            .world_mut()
            .entity_mut(players[0])
            .remove::<SwarmVariant>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the variant block restores the digest exactly"
        );
    }

    #[test]
    fn entity_indices_do_not_affect_the_digest() {
        let (baseline_world, baseline_players) = three_players(11);
        let expected = digest(&baseline_world);
        // The extra observer occupies one entity index, shifting every later
        // raw entity number by one; the digest must not notice.
        let mut variant = EngineWorld::with_seed(11);
        variant.world_mut().add_observer(|_: On<Add<Player>>| {});
        let players = [0.0, 10.0, 20.0].map(|x| variant.spawn_player(x, 0.0));
        for _ in 0..3 {
            variant.tick(1.0 / 60.0);
        }
        assert_ne!(
            players[0].to_bits(),
            baseline_players[0].to_bits(),
            "must shift"
        );
        assert_eq!(
            digest(&variant),
            expected,
            "raw entity indices must not be hashed"
        );
    }

    #[test]
    fn uncovered_component_is_reported() {
        let (mut world, players) = three_players(11);
        world.world_mut().entity_mut(players[0]).insert(Unhashed(7));
        assert_eq!(
            world.world().get::<Unhashed>(players[0]).map(|v| v.0),
            Some(7)
        );
        let err = state_hash(world.world()).expect_err("unregistered component must be reported");
        let expected = world
            .world()
            .component_id::<Unhashed>()
            .expect("registered");
        match &err {
            StateHashError::UncoveredComponent { ids, .. } => assert_eq!(ids, &[expected]),
            other => panic!("expected UncoveredComponent, got {other:?}"),
        }
        assert!(format!("{err}").contains("Uncovered"), "red text: {err}");
    }

    #[test]
    fn unkeyed_entity_is_reported() {
        let (mut world, _) = three_players(11);
        world.world_mut().spawn_empty();
        let err = state_hash(world.world());
        assert_eq!(err, Err(StateHashError::UnkeyedEntities { count: 1 }));
    }

    #[test]
    fn duplicate_order_serial_is_reported() {
        let (mut world, players) = three_players(11);
        let serial = *world.world().get::<OrderSerial>(players[0]).unwrap();
        world
            .world_mut()
            .get_mut::<OrderSerial>(players[1])
            .unwrap()
            .0 = serial.0;
        let err = state_hash(world.world());
        assert_eq!(err, Err(StateHashError::DuplicateOrderSerial(serial)));
    }

    #[test]
    fn nan_payloads_are_canonicalized_and_signed_zero_is_kept() {
        fn hash_of(write: fn(&mut StateHasher)) -> StateDigest {
            let mut hasher = StateHasher::new();
            write(&mut hasher);
            hasher.finish()
        }
        let nan32 = hash_of(|h| h.write_f32(f32::NAN));
        assert_eq!(nan32, hash_of(|h| h.write_f32(f32::from_bits(0x7FC0_0001))));
        assert_eq!(nan32, hash_of(|h| h.write_f32(f32::from_bits(0xFFC0_0000))));
        assert_eq!(
            hash_of(|h| h.write_f64(f64::NAN)),
            hash_of(|h| h.write_f64(f64::from_bits(0xFFF8_0000_0000_0001)))
        );
        assert_ne!(
            hash_of(|h| h.write_f32(0.0)),
            hash_of(|h| h.write_f32(-0.0))
        );
    }

    #[test]
    fn hasher_anchor() {
        // Definition anchor: changing the compression or the initial lanes
        // must re-pin these and the golden vectors. The values are what this
        // implementation produced on its first run, not an independent
        // derivation, so they only pin the definition against accidental edits.
        assert_eq!(
            StateHasher::new().finish().to_hex(),
            "243f6a8885a308d313198a2e03707344"
        );
        let mut hasher = StateHasher::new();
        for word in [1, 2, 3] {
            hasher.write_u64(word);
        }
        hasher.write_u8(b'x');
        hasher.write_f32(1.5);
        hasher.write_bool(true);
        assert_eq!(hasher.finish().to_hex(), "bed0e8937229bd97a52908a323dbaa15");
    }

    #[test]
    fn swarm_status_block_changes_only_with_a_used_slot() {
        use crate::components::SwarmStatusSlot;
        let (mut world, players) = three_players(11);
        let baseline = digest(&world);
        let entity = players[0];
        world
            .world_mut()
            .entity_mut(entity)
            .insert(SwarmStatus::EMPTY);
        assert_eq!(
            digest(&world),
            baseline,
            "a manually inserted all-empty status component writes no block"
        );
        let first = SwarmStatus {
            slots: [
                SwarmStatusSlot {
                    state: 1,
                    expires: 10,
                },
                SwarmStatusSlot::EMPTY,
                SwarmStatusSlot::EMPTY,
            ],
        };
        world.world_mut().entity_mut(entity).insert(first);
        let with_first = digest(&world);
        assert_ne!(with_first, baseline, "a used status slot is state");
        world.world_mut().entity_mut(entity).insert(SwarmStatus {
            slots: [
                SwarmStatusSlot {
                    state: 1,
                    expires: 11,
                },
                SwarmStatusSlot::EMPTY,
                SwarmStatusSlot::EMPTY,
            ],
        });
        assert_ne!(digest(&world), with_first, "expires is part of the block");
        let with_second = SwarmStatus {
            slots: [
                SwarmStatusSlot {
                    state: 2,
                    expires: 11,
                },
                SwarmStatusSlot::EMPTY,
                SwarmStatusSlot::EMPTY,
            ],
        };
        world.world_mut().entity_mut(entity).insert(with_second);
        let with_state = digest(&world);
        assert_ne!(with_state, with_first, "state is part of the block");
        world.world_mut().entity_mut(entity).insert(SwarmStatus {
            slots: [
                SwarmStatusSlot {
                    state: 2,
                    expires: 11,
                },
                SwarmStatusSlot {
                    state: 3,
                    expires: 12,
                },
                SwarmStatusSlot::EMPTY,
            ],
        });
        assert_ne!(
            digest(&world),
            with_state,
            "a second used slot is part of the block"
        );
        world.world_mut().entity_mut(entity).remove::<SwarmStatus>();
        assert_eq!(
            digest(&world),
            baseline,
            "removing the status block restores the digest exactly"
        );
    }

    #[test]
    fn serial_less_children_follow_parent_children_order() {
        fn world_with(children: [(f32, u8); 2]) -> EngineWorld {
            let mut world = EngineWorld::with_seed(5);
            let parent = world.spawn_player(10.0, 10.0);
            for (x, team) in children {
                world
                    .world_mut()
                    .spawn((ChildOf(parent), Velocity(Vec2::new(x, 0.0)), Team(team)));
            }
            world
        }
        let first = digest(&world_with([(8.0, 0), (9.0, 1)]));
        assert_eq!(first, digest(&world_with([(8.0, 0), (9.0, 1)])));
        assert_ne!(
            first,
            digest(&world_with([(9.0, 1), (8.0, 0)])),
            "Children order decides"
        );
    }
}
