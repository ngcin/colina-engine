//! Runtime world save: the audited simulation state as one versioned postcard
//! body.
//!
//! The container (block framing, zstd, checksum) lives in `colina-save`; this
//! module owns the wire schema and the restore rules. A packed save carries
//! two blocks: the world body and the digest of the script source that built
//! it. The body is external data: every length, parent link and allocator
//! high-water mark is checked before it reaches the ECS, and a decoded world
//! is re-hashed before it is returned.
//!
//! The wire version is the container block version ([`WORLD_SAVE_VERSION`]);
//! the body carries no duplicate version field. Field order is the v1 layout
//! and is frozen: a new field belongs to v2 with a migration.

use std::collections::{HashMap, HashSet};

use bevy_ecs::prelude::*;
use colina_save::{block, decode_typed, decode_with_limit, encode, Block};
use glam::{Affine2, Mat2, Vec2};
use serde::{Deserialize, Serialize};

use crate::assets::SpriteTexture;
use crate::components::{Health, Hitbox, Monster, Player, SpriteSize, Team, Velocity};
use crate::identity::{AssetGuid, OrderSerial, OrderSerialAllocator};
use crate::layers::{LayerMask, VisibilityLayer, LAYER_MASK_ALL};
use crate::ordering::RenderOrder;
use crate::rng::{SimRng, SimTick};
use crate::scene_runtime::SceneNodeMeta;
use crate::script_state::{ScriptState, StateError, StateKind, StateValue};
use crate::sim::SimTime;
use crate::state_hash::{
    audited_rows, state_hash, AuditedRow, StateDigest, StateHashError, StateHasher,
};
use crate::transform::{GlobalTransform, LocalTransform};
use crate::world::{EngineWorld, LocalIdAllocator, SpawnCounter};

/// Container block type for a whole-world save, `COLW` in file order.
pub const WORLD_SAVE_BLOCK_TYPE: u32 = 0x574C_4F43;
/// Container block type for the script digest, `COLS` in file order.
pub const SCRIPT_DIGEST_BLOCK_TYPE: u32 = 0x534C_4F43;
/// Current body version. The container skips newer versions; this decoder
/// accepts only this one (older versions need a migration).
pub const WORLD_SAVE_VERSION: u16 = 1;
/// Script digest block version this build reads.
pub const SCRIPT_DIGEST_VERSION: u16 = 1;
/// Upper bound of one decoded save body: 32 MiB.
pub const MAX_SAVE_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Upper bound of entity rows in one save: 500,000.
pub const MAX_SAVE_ENTITIES: usize = 500_000;
/// Upper bound of a saved authoring name: 4 KiB.
const MAX_SAVE_NAME_BYTES: usize = 4096;
/// Compression level of a packed save; the container fixtures use the same.
const SAVE_ZSTD_LEVEL: i32 = 3;
/// Decompressed container cap: the body cap plus the fixed block framing.
const MAX_SAVE_CONTAINER_BYTES: usize = MAX_SAVE_BODY_BYTES + 4096;

/// Why a save could not be written or read. Every variant is user-facing
/// text; decoding never panics on a damaged or hostile body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveError {
    StateHash(StateHashError),
    Postcard(String),
    UnsupportedVersion { version: u16 },
    TooLarge { bytes: usize, limit: usize },
    TooManyEntities { count: usize, limit: usize },
    DuplicateSerial(u64),
    BadNextSerial { next: u64, max: u64 },
    BadNextLocalId { next: u32, max: u32 },
    UncoveredChild { parent: u32 },
    ChildOutOfRange { parent: u32, child: u32 },
    SelfChild { row: u32 },
    DuplicateChild { parent: u32, child: u32 },
    ChildWithoutSerialParent { parent: u32, child: u32 },
    SerialLessChildWithChildren { row: u32 },
    SerialLessRowWithoutParent { row: u32 },
    ChildCycle,
    NonFinite { field: &'static str },
    NameTooLong { row: u32, bytes: usize },
    BadStateKind { index: usize, kind: u8 },
    State(StateError),
    DigestMismatch { expected: u128, actual: u128 },
    Container(String),
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StateHash(err) => write!(f, "save state audit failed: {err}"),
            Self::Postcard(err) => write!(f, "save body serialization failed: {err}"),
            Self::UnsupportedVersion { version } => write!(
                f,
                "unsupported save body version {version} (expected {WORLD_SAVE_VERSION})"
            ),
            Self::TooLarge { bytes, limit } => {
                write!(f, "save body is {bytes} bytes (limit {limit})")
            }
            Self::TooManyEntities { count, limit } => {
                write!(f, "save has {count} entity rows (limit {limit})")
            }
            Self::DuplicateSerial(serial) => {
                write!(f, "OrderSerial {serial} appears on more than one row")
            }
            Self::BadNextSerial { next, max } => write!(
                f,
                "next OrderSerial {next} is not above the highest saved serial {max}"
            ),
            Self::BadNextLocalId { next, max } => write!(
                f,
                "next local id {next} is not above the highest saved local id {max}"
            ),
            Self::UncoveredChild { parent } => {
                write!(f, "save row {parent} has a child outside the audited rows")
            }
            Self::ChildOutOfRange { parent, child } => {
                write!(f, "save row {parent} names child {child} out of range")
            }
            Self::SelfChild { row } => write!(f, "save row {row} is its own child"),
            Self::DuplicateChild { parent, child } => {
                write!(f, "save row {parent} lists child {child} twice or with another parent")
            }
            Self::ChildWithoutSerialParent { parent, child } => write!(
                f,
                "save row {child} is parented to serial-less row {parent}"
            ),
            Self::SerialLessChildWithChildren { row } => {
                write!(f, "serial-less save row {row} has children")
            }
            Self::SerialLessRowWithoutParent { row } => {
                write!(f, "serial-less save row {row} has no parent")
            }
            Self::ChildCycle => f.write_str("save child links contain a cycle"),
            Self::NonFinite { field } => write!(f, "save field {field} is not finite"),
            Self::NameTooLong { row, bytes } => write!(
                f,
                "save row {row} scene name is {bytes} bytes (limit {MAX_SAVE_NAME_BYTES})"
            ),
            Self::BadStateKind { index, kind } => write!(
                f,
                "save state field {index} has kind tag {kind} that does not match its value"
            ),
            Self::State(err) => write!(f, "save script state is invalid: {err}"),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "restored world digest {actual:032x} does not match the saved digest {expected:032x}"
            ),
            Self::Container(err) => write!(f, "save container error: {err}"),
        }
    }
}

impl std::error::Error for SaveError {}

/// One decoded save container: a world body with the digest of the script
/// source it was saved under. The world block version is carried out as it
/// was read; [`EngineWorld::load_body`] decides whether this build runs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveContainer {
    pub version: u16,
    pub body: Vec<u8>,
    pub script: StateDigest,
}

/// Digest of one script source: the same [`StateHasher`] the world digest
/// uses, so it is pure arithmetic and identical on native and wasm. A play
/// world is only resumed under the source it was saved with.
pub fn script_digest(src: &str) -> StateDigest {
    let mut hasher = StateHasher::new();
    hasher.write_str(src);
    hasher.finish()
}

/// Pack one world body and its script digest into a save container: the world
/// block first, the digest block second, at the shared compression level. The
/// same body and digest always give the same bytes.
pub fn pack_save(body: &[u8], script: StateDigest) -> Result<Vec<u8>, SaveError> {
    let digest = block(SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, &script.0)
        .map_err(|err| SaveError::Container(err.to_string()))?;
    encode(
        &[
            Block {
                block_type: WORLD_SAVE_BLOCK_TYPE,
                version: WORLD_SAVE_VERSION,
                body: body.to_vec(),
            },
            digest,
        ],
        SAVE_ZSTD_LEVEL,
    )
    .map_err(|err| SaveError::Container(err.to_string()))
}

/// Decode one save container.
///
/// Exactly one world block and exactly one digest block are required; a
/// missing or duplicate block, a digest block of another version and any
/// damaged container are errors, never a panic and never a silent accept.
/// Unknown block types are skipped by the container framing. The world block
/// version is returned unchanged for [`EngineWorld::load_body`] to judge.
pub fn unpack_save(bytes: &[u8]) -> Result<SaveContainer, SaveError> {
    // Both block types are returned at any version: the digest version is
    // judged below, and the world version is the body decoder's call.
    let blocks = decode_with_limit(bytes, MAX_SAVE_CONTAINER_BYTES, |block_type| {
        (block_type == WORLD_SAVE_BLOCK_TYPE || block_type == SCRIPT_DIGEST_BLOCK_TYPE)
            .then_some(u16::MAX)
    })
    .map_err(|err| SaveError::Container(err.to_string()))?;
    let mut world = None;
    let mut digest = None;
    for block in blocks {
        if block.block_type == WORLD_SAVE_BLOCK_TYPE {
            if world.is_some() {
                return Err(SaveError::Container(
                    "the save container has more than one world block".to_owned(),
                ));
            }
            world = Some(block);
        } else if block.block_type == SCRIPT_DIGEST_BLOCK_TYPE {
            if digest.is_some() {
                return Err(SaveError::Container(
                    "the save container has more than one script digest block".to_owned(),
                ));
            }
            digest = Some(block);
        }
    }
    let Some(world) = world else {
        return Err(SaveError::Container(
            "the save container has no world block".to_owned(),
        ));
    };
    let Some(digest) = digest else {
        return Err(SaveError::Container(
            "the save container has no script digest block".to_owned(),
        ));
    };
    if digest.version != SCRIPT_DIGEST_VERSION {
        return Err(SaveError::Container(format!(
            "unsupported script digest block version {} (expected {SCRIPT_DIGEST_VERSION})",
            digest.version
        )));
    }
    let script: u128 = decode_typed(&digest).map_err(|err| {
        SaveError::Container(format!("the script digest block is malformed: {err}"))
    })?;
    Ok(SaveContainer {
        version: world.version,
        body: world.body,
        script: StateDigest(script),
    })
}

/// The v1 body. Field order is the wire layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WorldSave {
    tick: u32,
    epoch: u32,
    seed: u64,
    time_dt: f32,
    time_elapsed: f32,
    next_serial: u64,
    next_local_id: u32,
    spawn_monsters: u64,
    spawn_players: u64,
    layer_mask: u32,
    state_digest: u128,
    script_state: Vec<SavedStateField>,
    entities: Vec<SavedEntity>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedStateField {
    name: String,
    kind: u8,
    value: SavedStateValue,
}

/// Explicit tags: postcard is not self-describing, so the untagged
/// `StateValue` wire shape cannot be used here. Append variants only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum SavedStateValue {
    Number(f64),
    Bool(bool),
    String(String),
}

impl SavedStateValue {
    fn tag(&self) -> u8 {
        match self {
            Self::Number(_) => StateKind::Number.tag(),
            Self::Bool(_) => StateKind::Bool.tag(),
            Self::String(_) => StateKind::String.tag(),
        }
    }

    fn into_state_value(self) -> StateValue {
        match self {
            Self::Number(value) => StateValue::Number(value),
            Self::Bool(value) => StateValue::Bool(value),
            Self::String(value) => StateValue::String(value),
        }
    }
}

impl From<StateValue> for SavedStateValue {
    fn from(value: StateValue) -> Self {
        match value {
            StateValue::Number(value) => Self::Number(value),
            StateValue::Bool(value) => Self::Bool(value),
            StateValue::String(value) => Self::String(value),
        }
    }
}

/// One entity row. Field order is the wire layout; `children` points at row
/// indices, never raw entity bits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedEntity {
    serial: Option<u64>,
    local: Option<SavedTransform>,
    global: Option<SavedAffine>,
    sprite_size: Option<f32>,
    team: Option<u8>,
    health: Option<SavedHealth>,
    velocity: Option<[f32; 2]>,
    render_order: Option<SavedRenderOrder>,
    visibility: Option<u8>,
    player: bool,
    monster: bool,
    hitbox: bool,
    scene_meta: Option<SavedSceneNodeMeta>,
    texture: Option<SavedSpriteTexture>,
    children: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedTransform {
    translation: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedAffine {
    x_axis: [f32; 2],
    y_axis: [f32; 2],
    translation: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedHealth {
    current: f32,
    max: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedRenderOrder {
    layer: i16,
    z: i32,
    y_sort: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSceneNodeMeta {
    source_id: u32,
    source_asset: AssetGuid,
    local_id: u32,
    name: String,
    order: u32,
    visible: bool,
    locked: bool,
    hidden: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSpriteTexture {
    guid: AssetGuid,
    region: u32,
}

impl WorldSave {
    fn capture(engine: &EngineWorld) -> Result<Self, SaveError> {
        let world = engine.world();
        let digest = state_hash(world).map_err(SaveError::StateHash)?;
        let rows = audited_rows(world).map_err(SaveError::StateHash)?;
        if rows.len() > MAX_SAVE_ENTITIES {
            return Err(SaveError::TooManyEntities {
                count: rows.len(),
                limit: MAX_SAVE_ENTITIES,
            });
        }
        let row_of: HashMap<Entity, u32> = rows
            .iter()
            .enumerate()
            .map(|(index, row)| (row.entity, index as u32))
            .collect();

        let mut entities = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            entities.push(SavedEntity::capture(world, row, index as u32, &row_of)?);
        }

        let tick = world.get_resource::<SimTick>().copied().unwrap_or_default();
        let seed = world.get_resource::<SimRng>().map_or(0, |rng| rng.seed);
        let (time_dt, time_elapsed) = world
            .get_resource::<SimTime>()
            .map_or((0.0, 0.0), |time| (time.dt, time.elapsed));
        let next_serial = world
            .get_resource::<OrderSerialAllocator>()
            .map_or(0, OrderSerialAllocator::next_value);
        let next_local_id = world
            .get_resource::<LocalIdAllocator>()
            .map_or(1, |allocator| allocator.next);
        let counters = world
            .get_resource::<SpawnCounter>()
            .copied()
            .unwrap_or_default();
        let layer_mask = world
            .get_resource::<LayerMask>()
            .map_or(LAYER_MASK_ALL, |mask| mask.0);
        let script_state = world
            .get_resource::<ScriptState>()
            .map(|state| {
                state
                    .fields()
                    .map(|(name, field)| SavedStateField {
                        name: name.to_owned(),
                        kind: field.kind.tag(),
                        value: SavedStateValue::from(field.value.clone()),
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            tick: tick.tick,
            epoch: tick.epoch,
            seed,
            time_dt,
            time_elapsed,
            next_serial,
            next_local_id,
            spawn_monsters: counters.monsters,
            spawn_players: counters.players,
            layer_mask,
            state_digest: digest.0,
            script_state,
            entities,
        })
    }

    fn into_world(self) -> Result<EngineWorld, SaveError> {
        self.validate()?;
        let script_state = self.restore_script_state()?;
        let mut engine = EngineWorld::with_seed(self.seed);
        let mut entities = Vec::with_capacity(self.entities.len());
        for row in &self.entities {
            let entity = engine.world_mut().spawn_empty().id();
            row.insert_components(engine.world_mut(), entity);
            entities.push(entity);
        }
        for (parent, row) in self.entities.iter().enumerate() {
            for &child in &row.children {
                let child = entities[child as usize];
                engine
                    .world_mut()
                    .entity_mut(child)
                    .insert(ChildOf(entities[parent]));
            }
        }
        {
            let world = engine.world_mut();
            world.insert_resource(SimTick {
                tick: self.tick,
                epoch: self.epoch,
            });
            world.insert_resource(SimRng { seed: self.seed });
            world.insert_resource(SimTime {
                dt: self.time_dt,
                elapsed: self.time_elapsed,
            });
            world.insert_resource(OrderSerialAllocator::with_next(self.next_serial));
            world.insert_resource(LocalIdAllocator {
                next: self.next_local_id,
            });
            world.insert_resource(SpawnCounter {
                monsters: self.spawn_monsters,
                players: self.spawn_players,
            });
            world.insert_resource(LayerMask(self.layer_mask));
            world.insert_resource(script_state);
        }
        engine.refresh_sprites();
        let actual = state_hash(engine.world()).map_err(SaveError::StateHash)?;
        if actual.0 != self.state_digest {
            return Err(SaveError::DigestMismatch {
                expected: self.state_digest,
                actual: actual.0,
            });
        }
        Ok(engine)
    }

    fn restore_script_state(&self) -> Result<ScriptState, SaveError> {
        let mut fields = Vec::with_capacity(self.script_state.len());
        for (index, field) in self.script_state.iter().enumerate() {
            if field.kind != field.value.tag() {
                return Err(SaveError::BadStateKind {
                    index,
                    kind: field.kind,
                });
            }
            fields.push((field.name.clone(), field.value.clone().into_state_value()));
        }
        ScriptState::restore(fields).map_err(SaveError::State)
    }

    fn validate(&self) -> Result<(), SaveError> {
        if self.entities.len() > MAX_SAVE_ENTITIES {
            return Err(SaveError::TooManyEntities {
                count: self.entities.len(),
                limit: MAX_SAVE_ENTITIES,
            });
        }
        if !self.time_dt.is_finite() || !self.time_elapsed.is_finite() {
            return Err(SaveError::NonFinite { field: "SimTime" });
        }
        let mut serials = HashSet::new();
        let mut max_serial = 0u64;
        let mut has_serial = false;
        let mut max_local_id = 0u32;
        for (index, row) in self.entities.iter().enumerate() {
            row.validate(index as u32)?;
            if let Some(serial) = row.serial {
                if !serials.insert(serial) {
                    return Err(SaveError::DuplicateSerial(serial));
                }
                max_serial = max_serial.max(serial);
                has_serial = true;
            }
            if let Some(meta) = &row.scene_meta {
                max_local_id = max_local_id.max(meta.local_id);
            }
        }
        if has_serial && self.next_serial <= max_serial {
            return Err(SaveError::BadNextSerial {
                next: self.next_serial,
                max: max_serial,
            });
        }
        if self.next_local_id <= max_local_id {
            return Err(SaveError::BadNextLocalId {
                next: self.next_local_id,
                max: max_local_id,
            });
        }

        let mut parent_of: Vec<Option<usize>> = vec![None; self.entities.len()];
        let mut seen_child = vec![false; self.entities.len()];
        for (parent, row) in self.entities.iter().enumerate() {
            for &child in &row.children {
                let child = child as usize;
                if child >= self.entities.len() {
                    return Err(SaveError::ChildOutOfRange {
                        parent: parent as u32,
                        child: child as u32,
                    });
                }
                if child == parent {
                    return Err(SaveError::SelfChild { row: parent as u32 });
                }
                if seen_child[child] {
                    return Err(SaveError::DuplicateChild {
                        parent: parent as u32,
                        child: child as u32,
                    });
                }
                seen_child[child] = true;
                parent_of[child] = Some(parent);
            }
        }

        for (index, row) in self.entities.iter().enumerate() {
            match parent_of[index] {
                Some(parent) if self.entities[parent].serial.is_none() => {
                    return Err(SaveError::ChildWithoutSerialParent {
                        parent: parent as u32,
                        child: index as u32,
                    });
                }
                None if row.serial.is_none() => {
                    return Err(SaveError::SerialLessRowWithoutParent { row: index as u32 });
                }
                _ => {}
            }
            if row.serial.is_none() && !row.children.is_empty() {
                return Err(SaveError::SerialLessChildWithChildren { row: index as u32 });
            }
        }

        let mut marks = vec![0u8; self.entities.len()];
        for start in 0..self.entities.len() {
            if marks[start] != 0 {
                continue;
            }
            let mut path = Vec::new();
            let mut current = Some(start);
            while let Some(node) = current {
                match marks[node] {
                    0 => {
                        marks[node] = 1;
                        path.push(node);
                        current = parent_of[node];
                    }
                    1 => return Err(SaveError::ChildCycle),
                    _ => break,
                }
            }
            for node in path {
                marks[node] = 2;
            }
        }

        for (index, field) in self.script_state.iter().enumerate() {
            if field.kind != field.value.tag() {
                return Err(SaveError::BadStateKind {
                    index,
                    kind: field.kind,
                });
            }
        }
        Ok(())
    }
}

impl SavedEntity {
    fn capture(
        world: &World,
        row: &AuditedRow,
        row_index: u32,
        row_of: &HashMap<Entity, u32>,
    ) -> Result<Self, SaveError> {
        let entity = row.entity;
        let children = match world.get::<Children>(entity) {
            Some(children) => children
                .iter()
                .map(|child| {
                    row_of
                        .get(&child)
                        .copied()
                        .ok_or(SaveError::UncoveredChild { parent: row_index })
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => Vec::new(),
        };
        let scene_meta = match world.get::<SceneNodeMeta>(entity) {
            Some(meta) => {
                if meta.name.len() > MAX_SAVE_NAME_BYTES {
                    return Err(SaveError::NameTooLong {
                        row: row_index,
                        bytes: meta.name.len(),
                    });
                }
                Some(SavedSceneNodeMeta {
                    source_id: meta.source_id,
                    source_asset: meta.source_asset,
                    local_id: meta.local_id,
                    name: meta.name.clone(),
                    order: meta.order,
                    visible: meta.visible,
                    locked: meta.locked,
                    hidden: meta.hidden,
                })
            }
            None => None,
        };
        Ok(Self {
            serial: row.serial.map(|serial| serial.0),
            local: world
                .get::<LocalTransform>(entity)
                .map(|local| SavedTransform {
                    translation: local.translation.to_array(),
                    rotation: local.rotation,
                    scale: local.scale.to_array(),
                }),
            global: world.get::<GlobalTransform>(entity).map(|global| {
                let affine = global.affine();
                SavedAffine {
                    x_axis: affine.matrix2.x_axis.to_array(),
                    y_axis: affine.matrix2.y_axis.to_array(),
                    translation: affine.translation.to_array(),
                }
            }),
            sprite_size: world.get::<SpriteSize>(entity).map(|size| size.0),
            team: world.get::<Team>(entity).map(|team| team.0),
            health: world.get::<Health>(entity).map(|health| SavedHealth {
                current: health.0,
                max: health.1,
            }),
            velocity: world
                .get::<Velocity>(entity)
                .map(|velocity| velocity.0.to_array()),
            render_order: world
                .get::<RenderOrder>(entity)
                .map(|order| SavedRenderOrder {
                    layer: order.layer,
                    z: order.z,
                    y_sort: order.y_sort,
                }),
            visibility: world
                .get::<VisibilityLayer>(entity)
                .map(|visibility| visibility.0),
            player: world.get::<Player>(entity).is_some(),
            monster: world.get::<Monster>(entity).is_some(),
            hitbox: world.get::<Hitbox>(entity).is_some(),
            scene_meta,
            texture: world
                .get::<SpriteTexture>(entity)
                .map(|texture| SavedSpriteTexture {
                    guid: texture.guid,
                    region: texture.region,
                }),
            children,
        })
    }

    fn validate(&self, row: u32) -> Result<(), SaveError> {
        if let Some(local) = &self.local {
            if !local.translation[0].is_finite()
                || !local.translation[1].is_finite()
                || !local.rotation.is_finite()
                || !local.scale[0].is_finite()
                || !local.scale[1].is_finite()
            {
                return Err(SaveError::NonFinite {
                    field: "LocalTransform",
                });
            }
        }
        if let Some(global) = &self.global {
            if !global.x_axis[0].is_finite()
                || !global.x_axis[1].is_finite()
                || !global.y_axis[0].is_finite()
                || !global.y_axis[1].is_finite()
                || !global.translation[0].is_finite()
                || !global.translation[1].is_finite()
            {
                return Err(SaveError::NonFinite {
                    field: "GlobalTransform",
                });
            }
        }
        if self.sprite_size.is_some_and(|size| !size.is_finite()) {
            return Err(SaveError::NonFinite {
                field: "SpriteSize",
            });
        }
        if let Some(health) = &self.health {
            if !health.current.is_finite() || !health.max.is_finite() {
                return Err(SaveError::NonFinite { field: "Health" });
            }
        }
        if let Some(velocity) = &self.velocity {
            if !velocity[0].is_finite() || !velocity[1].is_finite() {
                return Err(SaveError::NonFinite { field: "Velocity" });
            }
        }
        if let Some(meta) = &self.scene_meta {
            if meta.name.len() > MAX_SAVE_NAME_BYTES {
                return Err(SaveError::NameTooLong {
                    row,
                    bytes: meta.name.len(),
                });
            }
        }
        Ok(())
    }

    fn insert_components(&self, world: &mut World, entity: Entity) {
        let mut entity = world.entity_mut(entity);
        if let Some(serial) = self.serial {
            entity.insert(OrderSerial(serial));
        }
        if let Some(local) = &self.local {
            entity.insert(LocalTransform {
                translation: Vec2::new(local.translation[0], local.translation[1]),
                rotation: local.rotation,
                scale: Vec2::new(local.scale[0], local.scale[1]),
            });
        }
        if let Some(global) = &self.global {
            entity.insert(GlobalTransform(Affine2::from_mat2_translation(
                Mat2::from_cols(
                    Vec2::new(global.x_axis[0], global.x_axis[1]),
                    Vec2::new(global.y_axis[0], global.y_axis[1]),
                ),
                Vec2::new(global.translation[0], global.translation[1]),
            )));
        }
        if let Some(size) = self.sprite_size {
            entity.insert(SpriteSize(size));
        }
        if let Some(team) = self.team {
            entity.insert(Team(team));
        }
        if let Some(health) = &self.health {
            entity.insert(Health(health.current, health.max));
        }
        if let Some(velocity) = &self.velocity {
            entity.insert(Velocity(Vec2::new(velocity[0], velocity[1])));
        }
        if let Some(order) = &self.render_order {
            entity.insert(RenderOrder {
                layer: order.layer,
                z: order.z,
                y_sort: order.y_sort,
            });
        }
        if let Some(visibility) = self.visibility {
            entity.insert(VisibilityLayer(visibility));
        }
        if self.player {
            entity.insert(Player);
        }
        if self.monster {
            entity.insert(Monster);
        }
        if self.hitbox {
            entity.insert(Hitbox);
        }
        if let Some(meta) = &self.scene_meta {
            entity.insert(SceneNodeMeta {
                source_id: meta.source_id,
                source_asset: meta.source_asset,
                local_id: meta.local_id,
                name: meta.name.clone(),
                order: meta.order,
                visible: meta.visible,
                locked: meta.locked,
                hidden: meta.hidden,
            });
        }
        if let Some(texture) = &self.texture {
            entity.insert(SpriteTexture {
                guid: texture.guid,
                region: texture.region,
            });
        }
    }
}

impl EngineWorld {
    /// Serialize the audited simulation state into one v1 body.
    ///
    /// The world is hashed first: a component outside the audit table, an
    /// unkeyed entity or a duplicate serial refuses the save instead of
    /// writing state the digest cannot vouch for.
    pub fn save_body(&self) -> Result<Vec<u8>, SaveError> {
        let save = WorldSave::capture(self)?;
        save.validate()?;
        let body =
            postcard::to_stdvec(&save).map_err(|err| SaveError::Postcard(err.to_string()))?;
        if body.len() > MAX_SAVE_BODY_BYTES {
            return Err(SaveError::TooLarge {
                bytes: body.len(),
                limit: MAX_SAVE_BODY_BYTES,
            });
        }
        Ok(body)
    }

    /// Restore a world from one v1 body.
    ///
    /// `version` is the container block version. A version other than
    /// [`WORLD_SAVE_VERSION`] is refused; the container already skips a newer
    /// version as an unknown block. The restored world is re-hashed and must
    /// match the digest stored in the body.
    pub fn load_body(version: u16, body: &[u8]) -> Result<EngineWorld, SaveError> {
        if version != WORLD_SAVE_VERSION {
            return Err(SaveError::UnsupportedVersion { version });
        }
        if body.len() > MAX_SAVE_BODY_BYTES {
            return Err(SaveError::TooLarge {
                bytes: body.len(),
                limit: MAX_SAVE_BODY_BYTES,
            });
        }
        let save: WorldSave =
            postcard::from_bytes(body).map_err(|err| SaveError::Postcard(err.to_string()))?;
        save.into_world()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCENE: &str = include_str!("../tests/fixtures/nodes.scene");

    fn saved_world() -> EngineWorld {
        let mut world = EngineWorld::with_seed(0x5EED_CAFE);
        world
            .spawn_scene_file(SCENE, AssetGuid::nil(), &crate::scene::PrefabLibrary::new())
            .expect("the fixture loads");
        let entity = world.spawn_monster(20.0, 30.0);
        world.world_mut().entity_mut(entity).insert((
            SpriteTexture {
                guid: AssetGuid::from_u128(7),
                region: 3,
            },
            SceneNodeMeta {
                source_id: 41,
                source_asset: AssetGuid::from_u128(9),
                local_id: 7,
                name: "saved monster".to_owned(),
                order: 2,
                visible: false,
                locked: true,
                hidden: false,
            },
        ));
        world
            .world_mut()
            .resource_mut::<ScriptState>()
            .declare(vec![
                ("gold".to_owned(), StateValue::Number(12.0)),
                ("muted".to_owned(), StateValue::Bool(true)),
                ("title".to_owned(), StateValue::String("run".to_owned())),
            ])
            .expect("state declares");
        world
            .world_mut()
            .insert_resource(LocalIdAllocator { next: 99 });
        world.world_mut().insert_resource(LayerMask(0b101));
        for _ in 0..10 {
            world.tick(1.0 / 60.0);
        }
        world
    }

    fn row(serial: Option<u64>, children: Vec<u32>) -> SavedEntity {
        SavedEntity {
            serial,
            local: None,
            global: None,
            sprite_size: None,
            team: None,
            health: None,
            velocity: None,
            render_order: None,
            visibility: None,
            player: false,
            monster: false,
            hitbox: false,
            scene_meta: None,
            texture: None,
            children,
        }
    }

    fn empty_save() -> WorldSave {
        WorldSave {
            tick: 0,
            epoch: 0,
            seed: 1,
            time_dt: 0.0,
            time_elapsed: 0.0,
            next_serial: 0,
            next_local_id: 1,
            spawn_monsters: 0,
            spawn_players: 0,
            layer_mask: LAYER_MASK_ALL,
            state_digest: 0,
            script_state: Vec::new(),
            entities: Vec::new(),
        }
    }

    #[test]
    fn a_world_round_trips_to_the_same_digest() {
        let source = saved_world();
        let body = source.save_body().expect("the world saves");
        assert_eq!(
            body,
            source.save_body().expect("the world saves twice"),
            "two saves of one world are byte-identical"
        );

        let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
        assert_eq!(
            state_hash(source.world()).expect("the source hashes"),
            state_hash(restored.world()).expect("the restored world hashes"),
            "save and restore preserve the audited state"
        );
        assert_eq!(
            body,
            restored.save_body().expect("the restored world saves"),
            "save -> load -> save is byte-identical"
        );

        assert_eq!(
            restored
                .world()
                .get_resource::<LayerMask>()
                .map(|mask| mask.0),
            Some(0b101)
        );
        assert_eq!(
            restored
                .world()
                .get_resource::<LocalIdAllocator>()
                .map(|allocator| allocator.next),
            Some(99)
        );
        let state = restored
            .world()
            .get_resource::<ScriptState>()
            .expect("state survives");
        assert_eq!(state.read("gold"), Ok(&StateValue::Number(12.0)));
        assert_eq!(state.read("muted"), Ok(&StateValue::Bool(true)));
        assert_eq!(
            state.read("title"),
            Ok(&StateValue::String("run".to_owned()))
        );

        let mut found_texture = false;
        let mut found_meta = false;
        for entity in restored.world().iter_entities() {
            if let Some(texture) = entity.get::<SpriteTexture>() {
                if texture.guid == AssetGuid::from_u128(7) {
                    assert_eq!(texture.region, 3);
                    found_texture = true;
                }
            }
            if let Some(meta) = entity.get::<SceneNodeMeta>() {
                if meta.source_id == 41 {
                    assert_eq!(meta.local_id, 7);
                    assert_eq!(meta.name, "saved monster");
                    assert!(!meta.visible);
                    assert!(meta.locked);
                    found_meta = true;
                }
            }
        }
        assert!(
            found_texture,
            "SpriteTexture is exempt from the digest but saved"
        );
        assert!(
            found_meta,
            "SceneNodeMeta is exempt from the digest but saved"
        );
    }

    #[test]
    fn the_prefab_fixture_spawns_a_serial_less_child() {
        // Guard the row model the save relies on: the monster prefab carries a
        // serial-less Hitbox child, and the save must keep it under its parent.
        let mut world = EngineWorld::with_seed(3);
        let root = world.spawn_monster(1.0, 2.0);
        let world = world.world();
        let children = world.get::<Children>(root).expect("the prefab has a child");
        assert_eq!(children.iter().count(), 1);
        let child = children.iter().next().expect("one child");
        assert!(world.get::<OrderSerial>(child).is_none());
        assert!(world.get::<Hitbox>(child).is_some());
    }

    #[test]
    fn serial_less_children_keep_their_order() {
        let mut world = EngineWorld::with_seed(5);
        let parent = world.spawn_monster(0.0, 0.0);
        let parent_serial = *world
            .world()
            .get::<OrderSerial>(parent)
            .expect("the root is keyed");
        let first = world.world_mut().spawn_empty().id();
        let second = world.world_mut().spawn_empty().id();
        world
            .world_mut()
            .entity_mut(first)
            .insert((VisibilityLayer(11), ChildOf(parent)));
        world
            .world_mut()
            .entity_mut(second)
            .insert((VisibilityLayer(22), ChildOf(parent)));

        let body = world.save_body().expect("the world saves");
        let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
        let parent = restored
            .world()
            .iter_entities()
            .find(|entity| entity.get::<OrderSerial>() == Some(&parent_serial))
            .expect("the keyed root survives")
            .id();
        let children: Vec<u8> = restored
            .world()
            .get::<Children>(parent)
            .expect("the root keeps its children")
            .iter()
            .filter_map(|child| {
                restored
                    .world()
                    .get::<VisibilityLayer>(child)
                    .map(|layer| layer.0)
            })
            .collect();
        assert_eq!(children, vec![0, 11, 22], "Children order must survive");
    }

    #[test]
    fn hostile_parent_links_are_refused() {
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![1]), row(Some(1), vec![0])];
        save.next_serial = 2;
        assert_eq!(save.validate(), Err(SaveError::ChildCycle));

        let mut save = empty_save();
        save.entities = vec![
            row(Some(0), vec![2, 2]),
            row(Some(1), vec![]),
            row(None, vec![]),
        ];
        save.next_serial = 2;
        assert_eq!(
            save.validate(),
            Err(SaveError::DuplicateChild {
                parent: 0,
                child: 2
            })
        );

        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.next_serial = 0;
        assert_eq!(
            save.validate(),
            Err(SaveError::BadNextSerial { next: 0, max: 0 })
        );

        let mut save = empty_save();
        save.entities = vec![row(None, vec![])];
        assert_eq!(
            save.validate(),
            Err(SaveError::SerialLessRowWithoutParent { row: 0 })
        );

        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![1]), row(None, vec![0])];
        save.next_serial = 1;
        assert_eq!(
            save.validate(),
            Err(SaveError::ChildWithoutSerialParent {
                parent: 1,
                child: 0
            })
        );

        let mut save = empty_save();
        save.time_dt = f32::NAN;
        assert_eq!(
            save.validate(),
            Err(SaveError::NonFinite { field: "SimTime" })
        );

        let mut save = empty_save();
        save.script_state = vec![SavedStateField {
            name: "gold".to_owned(),
            kind: 9,
            value: SavedStateValue::Number(1.0),
        }];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadStateKind { index: 0, kind: 9 })
        );
    }

    #[test]
    fn versions_truncation_and_the_digest_are_checked() {
        let source = saved_world();
        let body = source.save_body().expect("the world saves");
        assert_eq!(
            EngineWorld::load_body(0, &body).err(),
            Some(SaveError::UnsupportedVersion { version: 0 })
        );
        assert!(matches!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &body[..body.len() / 2]),
            Err(SaveError::Postcard(_))
        ));
        assert_eq!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &vec![0; MAX_SAVE_BODY_BYTES + 1]).err(),
            Some(SaveError::TooLarge {
                bytes: MAX_SAVE_BODY_BYTES + 1,
                limit: MAX_SAVE_BODY_BYTES,
            })
        );

        let mut save = WorldSave::capture(&source).expect("the world captures");
        save.state_digest ^= 1;
        let tampered = postcard::to_stdvec(&save).expect("the tampered body serializes");
        assert!(matches!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &tampered),
            Err(SaveError::DigestMismatch { .. })
        ));
    }

    fn saved_container() -> (Vec<u8>, StateDigest) {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let bytes = pack_save(&body, script).expect("the container packs");
        (bytes, script)
    }

    #[test]
    fn a_saved_container_round_trips_its_body_and_digest() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let bytes = pack_save(&body, script).expect("the container packs");
        assert_eq!(
            pack_save(&body, script).expect("the container packs twice"),
            bytes,
            "two packs of one body are byte-identical"
        );

        let container = unpack_save(&bytes).expect("the container unpacks");
        assert_eq!(container.version, WORLD_SAVE_VERSION);
        assert_eq!(container.body, body);
        assert_eq!(container.script, script);
        assert!(
            EngineWorld::load_body(container.version, &container.body).is_ok(),
            "the decoded body still restores"
        );
    }

    #[test]
    fn a_damaged_truncated_or_empty_container_is_refused() {
        let (bytes, _) = saved_container();
        for index in [0, bytes.len() - 1] {
            let mut flipped = bytes.clone();
            flipped[index] ^= 1;
            assert!(
                matches!(unpack_save(&flipped), Err(SaveError::Container(_))),
                "a flipped bit at byte {index} must be refused"
            );
        }
        assert!(
            matches!(
                unpack_save(&bytes[..bytes.len() / 2]),
                Err(SaveError::Container(_))
            ),
            "a truncated container must be refused"
        );
        assert!(
            matches!(unpack_save(&[]), Err(SaveError::Container(_))),
            "empty input must be refused"
        );
    }

    #[test]
    fn a_missing_duplicate_or_newer_digest_block_is_refused() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("src");
        let world = Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: WORLD_SAVE_VERSION,
            body,
        };
        let encoded =
            |blocks: &[Block]| encode(blocks, SAVE_ZSTD_LEVEL).expect("the container encodes");

        assert!(
            matches!(
                unpack_save(&encoded(std::slice::from_ref(&world))),
                Err(SaveError::Container(_))
            ),
            "a container without a digest block must be refused"
        );

        let digest = block(SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, &script.0)
            .expect("the digest block builds");
        assert!(
            matches!(
                unpack_save(&encoded(&[world.clone(), digest.clone(), digest])),
                Err(SaveError::Container(_))
            ),
            "two digest blocks must be refused"
        );

        let newer = block(
            SCRIPT_DIGEST_BLOCK_TYPE,
            SCRIPT_DIGEST_VERSION + 1,
            &script.0,
        )
        .expect("the newer digest block builds");
        assert!(
            matches!(
                unpack_save(&encoded(&[world, newer])),
                Err(SaveError::Container(_))
            ),
            "a digest block of another version must be refused"
        );
    }

    #[test]
    fn the_script_digest_is_stable_and_follows_the_source() {
        let src = "function update(dt) { engine.state.gold = 1; }";
        let first = script_digest(src);
        let second = script_digest(src);
        assert_eq!(first, second, "one source keeps one digest");
        assert_ne!(first, script_digest(""), "another source changes it");
        assert_ne!(
            script_digest("a b"),
            script_digest("ab"),
            "the digest covers the source bytes, not a concatenation"
        );
    }
}
