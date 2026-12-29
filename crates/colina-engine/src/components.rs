use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use glam::{Mat2, Vec2};

use crate::identity::AssetGuid;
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

/// Tilemap grid dimensions in tiles and the pixel size of one square tile.
///
/// The map node of a tilemap tree: layers are descendant entities that resolve
/// their nearest ancestor `Tilemap` for the cell count and the 16-layer cap.
/// `width` and `height` stay in `1..=512` and `tile_size` in `4..=128`; an
/// out-of-range authored value clamps to the nearest legal value with one
/// warning.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tilemap {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
}

impl Tilemap {
    /// Smallest accepted map width and height, in tiles.
    pub const MIN_DIM: u32 = 1;
    /// Largest accepted map width and height, in tiles.
    pub const MAX_DIM: u32 = 512;
    /// Smallest accepted tile edge, in pixels.
    pub const MIN_TILE_SIZE: u32 = 4;
    /// Largest accepted tile edge, in pixels.
    pub const MAX_TILE_SIZE: u32 = 128;

    /// The grid an added component starts with.
    pub const DEFAULT: Self = Self {
        width: 64,
        height: 64,
        tile_size: 16,
    };

    /// Number of cells one layer of this map holds.
    pub fn cell_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Clamp `width`, `height` and `tile_size` into their legal ranges,
    /// returning the clamped map plus one English clause per adjusted field.
    pub fn clamped(width: i64, height: i64, tile_size: i64) -> (Self, Vec<String>) {
        let clamp = |name: &str, raw: i64, low: u32, high: u32, notes: &mut Vec<String>| -> u32 {
            let clamped = raw.clamp(i64::from(low), i64::from(high)) as u32;
            if clamped as i64 != raw {
                notes.push(format!("{name} {raw} clamped to {clamped}"));
            }
            clamped
        };
        let mut notes = Vec::new();
        let width = clamp("width", width, Self::MIN_DIM, Self::MAX_DIM, &mut notes);
        let height = clamp("height", height, Self::MIN_DIM, Self::MAX_DIM, &mut notes);
        let tile_size = clamp(
            "tile_size",
            tile_size,
            Self::MIN_TILE_SIZE,
            Self::MAX_TILE_SIZE,
            &mut notes,
        );
        (
            Self {
                width,
                height,
                tile_size,
            },
            notes,
        )
    }
}

impl Default for Tilemap {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Most layers one Tilemap ancestor may keep; layers past the cap have their
/// cells dropped with one warning.
pub const MAX_TILEMAP_LAYERS: usize = 16;

/// Most cells one layer's RLE text may decode to, before or after the Tilemap
/// size check.
pub const MAX_LAYER_CELLS: usize = 2_000_000;

/// Largest RLE text a host may hand in as a layer's `cells`, in bytes.
pub const MAX_LAYER_CELLS_TEXT_BYTES: usize = 4 * 1024 * 1024;

/// Largest valid tile key: `1 + (source << 16 | row << 8 | col)` with all
/// three indices at most 255, leaving zero as the empty cell.
pub const MAX_TILE_KEY: u32 = 0x0100_0000;

/// One tile layer under a Tilemap: its tileset binding and whether it takes
/// part in collision. The dense `u32` tile keys live in [`TileCells`], parsed
/// from the node-level `cells` field.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct TileLayer {
    /// GUID text of the bound `.tileset`; the nil GUID means unbound.
    pub tileset: String,
    /// Whether this layer participates in aggregated collision.
    pub collision: bool,
}

impl TileLayer {
    /// The default layer an added component starts with: unbound, collision on.
    pub fn default_value() -> Self {
        Self {
            tileset: AssetGuid::nil().to_string(),
            collision: true,
        }
    }

    /// Whether the layer names a non-nil tileset asset.
    pub fn is_bound(&self) -> bool {
        AssetGuid::parse(&self.tileset).is_ok_and(|guid| guid != AssetGuid::nil())
    }
}

impl Default for TileLayer {
    fn default() -> Self {
        Self::default_value()
    }
}

/// Dense tile keys of one Tile layer: `0` is an empty cell, otherwise
/// `1 + (source << 16 | row << 8 | col)`.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct TileCells(pub Vec<u32>);

/// One terrain layer under a Tilemap: its tileset binding and whether it takes
/// part in collision. The dense `u16` terrain ids live in [`TerrainCells`],
/// parsed from the node-level `cells` field. The display tiles are derived,
/// never stored.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct TerrainLayer {
    /// GUID text of the bound `.tileset`; the nil GUID means unbound.
    pub tileset: String,
    /// Whether this layer participates in aggregated collision.
    pub collision: bool,
}

impl TerrainLayer {
    /// The default layer an added component starts with: unbound, collision on.
    pub fn default_value() -> Self {
        Self {
            tileset: AssetGuid::nil().to_string(),
            collision: true,
        }
    }

    /// Whether the layer names a non-nil tileset asset.
    pub fn is_bound(&self) -> bool {
        AssetGuid::parse(&self.tileset).is_ok_and(|guid| guid != AssetGuid::nil())
    }
}

impl Default for TerrainLayer {
    fn default() -> Self {
        Self::default_value()
    }
}

/// Dense terrain ids of one Terrain layer: `0` is an unset cell.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct TerrainCells(pub Vec<u16>);

/// Marker of one Collision layer; its dense `u8` cells live in
/// [`CollisionCells`].
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollisionLayer;

/// Dense collision cells of one Collision layer, parsed from the node-level
/// `cells` field.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct CollisionCells(pub Vec<u8>);

/// Canonical RLE text of dense tile keys: runs joined by `;`, no trailing `;`,
/// and a run of one omits its `1x` count.
pub fn encode_tile_cells(cells: &[u32]) -> String {
    encode_rle(cells.iter().copied())
}

/// Canonical RLE text of dense collision cells, the same codec tile keys use.
pub fn encode_collision_cells(cells: &[u8]) -> String {
    encode_rle(cells.iter().map(|&cell| u32::from(cell)))
}

/// Canonical RLE text of dense terrain ids, the same codec tile keys use.
pub fn encode_terrain_cells(cells: &[u16]) -> String {
    encode_rle(cells.iter().map(|&cell| u32::from(cell)))
}

fn encode_rle(values: impl Iterator<Item = u32>) -> String {
    let mut text = String::new();
    let mut current: Option<(u32, u64)> = None;
    let flush = |text: &mut String, (value, run): (u32, u64)| {
        if !text.is_empty() {
            text.push(';');
        }
        if run == 1 {
            text.push_str(&value.to_string());
        } else {
            text.push_str(&run.to_string());
            text.push('x');
            text.push_str(&value.to_string());
        }
    };
    for value in values {
        match &mut current {
            Some((held, run)) if *held == value => *run += 1,
            Some(done) => {
                flush(&mut text, *done);
                current = Some((value, 1));
            }
            None => current = Some((value, 1)),
        }
    }
    if let Some(done) = current {
        flush(&mut text, done);
    }
    text
}

/// Parse the RLE cell text into raw values: `NxV` runs and bare singleton
/// values joined by `;`; one trailing `;` is accepted on input. Rejects
/// non-digits, zero runs, values past `u64`, more than [`MAX_LAYER_CELLS`]
/// cells and text over [`MAX_LAYER_CELLS_TEXT_BYTES`] before allocating.
fn parse_rle_values(text: &str) -> Result<Vec<u64>, String> {
    if text.len() > MAX_LAYER_CELLS_TEXT_BYTES {
        return Err(format!(
            "cells text is {} bytes (limit {MAX_LAYER_CELLS_TEXT_BYTES})",
            text.len()
        ));
    }
    let body = text.strip_suffix(';').unwrap_or(text);
    if body.is_empty() {
        return Err("cells text is empty".to_owned());
    }
    let mut values = Vec::new();
    for (index, segment) in body.split(';').enumerate() {
        if segment.is_empty() {
            return Err(format!("cells run {index} is empty"));
        }
        let (count, value) = match segment.split_once('x') {
            Some((count, value)) => (
                parse_cell_number(count, index, "run count")?,
                parse_cell_number(value, index, "value")?,
            ),
            None => (1, parse_cell_number(segment, index, "value")?),
        };
        if count == 0 {
            return Err(format!("cells run {index} has a zero count"));
        }
        let total = (values.len() as u64).saturating_add(count);
        if total > MAX_LAYER_CELLS as u64 {
            return Err(format!("cells decode to more than {MAX_LAYER_CELLS} cells"));
        }
        if value > u64::from(u32::MAX) {
            return Err(format!("cells run {index} value {value} is out of range"));
        }
        let value = value as u32;
        let mut remaining = count;
        while remaining > 0 {
            values.push(u64::from(value));
            remaining -= 1;
        }
    }
    Ok(values)
}

fn parse_cell_number(text: &str, index: usize, what: &str) -> Result<u64, String> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!("cells run {index} {what} {text:?} is not a number"));
    }
    text.parse::<u64>()
        .map_err(|_| format!("cells run {index} {what} {text:?} is out of range"))
}

fn parse_tile_cells_text(text: &str, expected: usize) -> Result<Vec<u32>, String> {
    let values = parse_rle_values(text)?;
    let cells = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if value > u64::from(MAX_TILE_KEY) {
                Err(format!(
                    "cells cell {index} value {value} is outside 0..={MAX_TILE_KEY}"
                ))
            } else {
                Ok(value as u32)
            }
        })
        .collect::<Result<Vec<u32>, String>>()?;
    if cells.len() != expected {
        return Err(format!(
            "cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        ));
    }
    Ok(cells)
}

fn parse_collision_cells_text(text: &str, expected: usize) -> Result<Vec<u8>, String> {
    let values = parse_rle_values(text)?;
    let cells = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            u8::try_from(value)
                .map_err(|_| format!("cells cell {index} value {value} is outside 0..=255"))
        })
        .collect::<Result<Vec<u8>, String>>()?;
    if cells.len() != expected {
        return Err(format!(
            "cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        ));
    }
    Ok(cells)
}

fn parse_terrain_cells_text(text: &str, expected: usize) -> Result<Vec<u16>, String> {
    let values = parse_rle_values(text)?;
    let cells = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            u16::try_from(value)
                .map_err(|_| format!("cells cell {index} value {value} is outside 0..=65535"))
        })
        .collect::<Result<Vec<u16>, String>>()?;
    if cells.len() != expected {
        return Err(format!(
            "cells length {} does not match the Tilemap's {expected} cells",
            cells.len()
        ));
    }
    Ok(cells)
}

/// Parse one Tile layer's node-level RLE text against the owning Tilemap's
/// cell count.
pub(crate) fn parse_tile_cells(text: &str, expected: usize) -> Result<Vec<u32>, String> {
    parse_tile_cells_text(text, expected)
}

/// Parse one Collision layer's node-level RLE text against the owning
/// Tilemap's cell count.
pub(crate) fn parse_collision_cells(text: &str, expected: usize) -> Result<Vec<u8>, String> {
    parse_collision_cells_text(text, expected)
}

/// Parse one Terrain layer's node-level RLE text against the owning
/// Tilemap's cell count; values must fit `u16`.
pub(crate) fn parse_terrain_cells(text: &str, expected: usize) -> Result<Vec<u16>, String> {
    parse_terrain_cells_text(text, expected)
}

/// A decoded layer cell array, one variant per layer kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DenseCells {
    Tile(Vec<u32>),
    Terrain(Vec<u16>),
    Collision(Vec<u8>),
}

impl DenseCells {
    /// All-empty cells of `expected` cells for one layer kind.
    pub(crate) fn empty(kind: LayerKind, expected: usize) -> Self {
        match kind {
            LayerKind::Tile => Self::Tile(vec![0; expected]),
            LayerKind::Terrain => Self::Terrain(vec![0; expected]),
            LayerKind::Collision => Self::Collision(vec![0; expected]),
        }
    }

    /// Canonical RLE text.
    pub(crate) fn to_rle(&self) -> String {
        match self {
            Self::Tile(cells) => encode_tile_cells(cells),
            Self::Terrain(cells) => encode_terrain_cells(cells),
            Self::Collision(cells) => encode_collision_cells(cells),
        }
    }
}

/// Which cell plane a layer node carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    Tile,
    Terrain,
    Collision,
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

    #[test]
    fn cell_rle_encodes_canonically_and_accepts_singletons_and_trailing_semicolons() {
        assert_eq!(encode_tile_cells(&[5, 5, 5, 0, 4]), "3x5;0;4");
        assert_eq!(encode_collision_cells(&[0, 0, 1, 1, 1, 0]), "2x0;3x1;0");
        assert_eq!(encode_terrain_cells(&[0, 65535, 1, 1]), "0;65535;2x1");
        assert_eq!(encode_tile_cells(&[]), "");

        assert_eq!(parse_tile_cells("3x5;0;4", 5), Ok(vec![5, 5, 5, 0, 4]));
        assert_eq!(
            parse_tile_cells("3x5;1x0;1x4;", 5),
            Ok(vec![5, 5, 5, 0, 4]),
            "explicit 1x singletons and one trailing semicolon are accepted"
        );
        assert_eq!(parse_collision_cells("1x0;1;1", 3), Ok(vec![0, 1, 1]));
        assert_eq!(
            parse_terrain_cells("2x1;0;65535", 4),
            Ok(vec![1, 1, 0, 65535])
        );
        assert_eq!(
            encode_tile_cells(&parse_tile_cells("3x5;1x0;1x4;", 5).expect("valid text")),
            "3x5;0;4",
            "the encoder always emits the canonical form"
        );

        for bad in [
            "",
            ";",
            "3x5;;4",
            "3x",
            "x3",
            "3x5x1",
            "abc",
            "2xabc",
            "-1",
            "3x-1",
            "0x5",
            "2000001x0",
            "1x16777217",
        ] {
            assert!(
                parse_tile_cells(bad, 5).is_err(),
                "{bad:?} must be refused as tile cells"
            );
        }
        assert!(
            parse_tile_cells("4x1", 5).is_err(),
            "a decoded length different from the Tilemap size is refused"
        );
        for bad in ["1x256", "4x1"] {
            assert!(
                parse_collision_cells(bad, 3).is_err(),
                "{bad:?} must be refused as collision cells"
            );
        }
        for bad in ["1x65536", "3x1"] {
            assert!(
                parse_terrain_cells(bad, 4).is_err(),
                "{bad:?} must be refused as terrain cells"
            );
        }
        assert!(
            parse_tile_cells(&"1;".repeat(10), 5).is_err(),
            "a semantically valid but over-long text is refused"
        );
    }

    #[test]
    fn tilemap_clamps_each_field_and_names_the_adjusted_ones() {
        let (clamped, notes) = Tilemap::clamped(0, 999, 3);
        assert_eq!(
            clamped,
            Tilemap {
                width: 1,
                height: 512,
                tile_size: 4,
            }
        );
        assert_eq!(notes.len(), 3);
        assert!(notes[0].contains("width 0 clamped to 1"));
        assert!(notes[1].contains("height 999 clamped to 512"));
        assert!(notes[2].contains("tile_size 3 clamped to 4"));

        let (in_range, notes) = Tilemap::clamped(80, 45, 16);
        assert_eq!(
            in_range,
            Tilemap {
                width: 80,
                height: 45,
                tile_size: 16,
            }
        );
        assert!(notes.is_empty());
        assert_eq!(in_range.cell_count(), 80 * 45);
    }
}
