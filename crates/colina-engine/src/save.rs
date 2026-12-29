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
//! the body carries no duplicate version field. The head and a row's fixed
//! fields are the v1 layout and are frozen. A component that is not one of
//! them is an extension record ([`SavedExtension`]): version 2 added the
//! records, and every later component appends a variant. A version 1 body is
//! still read, through its own row layout.

use std::collections::{BTreeMap, HashMap, HashSet};

use bevy_ecs::prelude::*;
use colina_save::{block, decode_typed, decode_with_limit, encode, Block};
use glam::{Affine2, Mat2, Vec2};
use serde::{Deserialize, Deserializer, Serialize};

use crate::anim::{Animator, MAX_ANIM_SPEED};
use crate::assets::SpriteTexture;
use crate::components::{
    Collider, ColliderShape, CollisionCells, CollisionLayer, Health, Hitbox, Monster, Player,
    SpriteAnchor, SpriteColor, SwarmMember, SwarmProfile, SwarmStatus, SwarmStatusSlot, SwarmTally,
    SwarmVariant, Team, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, UserFields,
    UserValue, Velocity, WorldWrap, MAX_TILE_KEY,
};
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
use crate::user::{
    MAX_ENTITY_SCHEMAS, MAX_USER_FIELDS, MAX_USER_NAME_BYTES, MAX_USER_STRING_BYTES,
};
use crate::world::{EngineWorld, LocalIdAllocator, SpawnCounter};

/// Container block type for a whole-world save, `COLW` in file order.
pub const WORLD_SAVE_BLOCK_TYPE: u32 = 0x574C_4F43;
/// Container block type for the script digest, `COLS` in file order.
pub const SCRIPT_DIGEST_BLOCK_TYPE: u32 = 0x534C_4F43;
/// Container block type for the loaded table-set digest, `COLT` in file order.
pub const TABLE_DIGEST_BLOCK_TYPE: u32 = 0x544C_4F43;
/// Current body version. The container skips newer versions; this decoder
/// reads this one and [`WORLD_SAVE_VERSION_V1`].
pub const WORLD_SAVE_VERSION: u16 = 2;
/// The body version before extension records; still read, migrated on load.
pub const WORLD_SAVE_VERSION_V1: u16 = 1;
/// Script digest block version this build reads.
pub const SCRIPT_DIGEST_VERSION: u16 = 1;
/// Table-set digest block version this build reads.
pub const TABLE_DIGEST_VERSION: u16 = 1;
/// Upper bound of one decoded save body: 32 MiB.
pub const MAX_SAVE_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Upper bound of entity rows in one save: 500,000.
pub const MAX_SAVE_ENTITIES: usize = 500_000;
/// Upper bound of a saved authoring name: 4 KiB.
const MAX_SAVE_NAME_BYTES: usize = 4096;
/// Extension records one row may hold. A row carries at most one of each
/// variant, so the bound only keeps a hostile body from turning a few bytes
/// into a long vector.
pub const MAX_SAVE_EXTENSIONS: usize = 64;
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
    UnsupportedVersion {
        version: u16,
    },
    TooLarge {
        bytes: usize,
        limit: usize,
    },
    TooManyEntities {
        count: usize,
        limit: usize,
    },
    DuplicateSerial(u64),
    BadNextSerial {
        next: u64,
        max: u64,
    },
    BadNextLocalId {
        next: u32,
        max: u32,
    },
    BadNextSerialHeadroom {
        next: u64,
        limit: u64,
    },
    BadNextLocalIdHeadroom {
        next: u32,
        limit: u32,
    },
    UncoveredChild {
        parent: u32,
    },
    ChildOutOfRange {
        parent: u32,
        child: u32,
    },
    SelfChild {
        row: u32,
    },
    DuplicateChild {
        parent: u32,
        child: u32,
    },
    ChildWithoutSerialParent {
        parent: u32,
        child: u32,
    },
    SerialLessChildWithChildren {
        row: u32,
    },
    SerialLessRowWithoutParent {
        row: u32,
    },
    ChildCycle,
    NonFinite {
        field: &'static str,
    },
    NameTooLong {
        row: u32,
        bytes: usize,
    },
    TooManyExtensions {
        row: u32,
        count: usize,
        limit: usize,
    },
    DuplicateExtension {
        row: u32,
    },
    BadAnimator {
        row: u32,
    },
    /// A set record names no set, or rides on a row without an animator.
    BadAnimSet {
        row: u32,
    },
    /// A collider record carries a non-positive extent.
    BadCollider {
        row: u32,
    },
    /// A world wrap record carries a non-positive extent.
    BadWorldWrap {
        row: u32,
    },
    /// A swarm profile record carries a field outside its documented range.
    BadSwarmProfile {
        row: u32,
    },
    /// A swarm combat record has no swarm profile in the same row or carries
    /// a combat field outside its documented range.
    BadSwarmCombat {
        row: u32,
    },
    /// A swarm tally record carries a negative damage value.
    BadSwarmTally {
        row: u32,
    },
    /// A swarm status record breaks its row or slot invariants.
    BadSwarmStatus {
        row: u32,
    },
    /// A tilemap or tile layer record is out of range or unpaired.
    BadTileLayer {
        row: u32,
    },
    /// A terrain layer record is out of range or unpaired.
    BadTerrainLayer {
        row: u32,
    },
    /// A row carries more user schemas than an entity may hold.
    TooManyUserSchemas {
        row: u32,
        count: usize,
        limit: usize,
    },
    /// One user schema carries more fields than a declaration may hold.
    TooManyUserFields {
        row: u32,
        count: usize,
        limit: usize,
    },
    /// A user schema or field name is empty or over the byte bound.
    BadUserName {
        row: u32,
        bytes: usize,
    },
    /// A user string value is over the byte bound.
    BadUserString {
        row: u32,
        bytes: usize,
    },
    BadStateKind {
        index: usize,
        kind: u8,
    },
    State(StateError),
    DigestMismatch {
        expected: u128,
        actual: u128,
    },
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
            Self::BadNextSerialHeadroom { next, limit } => write!(
                f,
                "next OrderSerial {next} is above {limit}: fewer than {MAX_SAVE_ENTITIES} serials remain below the u64 ceiling"
            ),
            Self::BadNextLocalIdHeadroom { next, limit } => write!(
                f,
                "next local id {next} is above {limit}: fewer than {MAX_SAVE_ENTITIES} ids remain below the u32 ceiling"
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
            Self::TooManyExtensions { row, count, limit } => write!(
                f,
                "save row {row} has {count} extension records (limit {limit})"
            ),
            Self::DuplicateExtension { row } => {
                write!(f, "save row {row} repeats an extension record")
            }
            Self::BadAnimator { row } => write!(
                f,
                "save row {row} has an animator faster than {MAX_ANIM_SPEED}"
            ),
            Self::BadAnimSet { row } => write!(
                f,
                "save row {row} has a set record without a bound set and an animator"
            ),
            Self::BadStateKind { index, kind } => write!(
                f,
                "save state field {index} has kind tag {kind} that does not match its value"
            ),
            Self::BadCollider { row } => {
                write!(f, "save row {row} has a collider with a non-positive extent")
            }
            Self::BadWorldWrap { row } => write!(
                f,
                "save row {row} has a world wrap with a non-positive extent"
            ),
            Self::BadSwarmProfile { row } => write!(
                f,
                "save row {row} has a swarm profile field outside its documented range"
            ),
            Self::BadSwarmCombat { row } => write!(
                f,
                "save row {row} has a swarm combat record without a swarm profile or with a combat field outside its documented range"
            ),
            Self::BadSwarmTally { row } => {
                write!(f, "save row {row} has a swarm tally with negative damage")
            }
            Self::BadSwarmStatus { row } => write!(
                f,
                "save row {row} has a swarm status record without a swarm member, with an empty slot before a used slot, with no used slot or with duplicate states"
            ),
            Self::BadTileLayer { row } => write!(
                f,
                "save row {row} has an invalid tilemap or layer record"
            ),
            Self::BadTerrainLayer { row } => write!(
                f,
                "save row {row} has an invalid terrain layer record"
            ),
            Self::TooManyUserSchemas { row, count, limit } => write!(
                f,
                "save row {row} has {count} user schemas (limit {limit})"
            ),
            Self::TooManyUserFields { row, count, limit } => write!(
                f,
                "save row {row} has a user schema with {count} fields (limit {limit})"
            ),
            Self::BadUserName { row, bytes } => write!(
                f,
                "save row {row} has a user schema or field name of {bytes} bytes (limit {MAX_USER_NAME_BYTES})"
            ),
            Self::BadUserString { row, bytes } => write!(
                f,
                "save row {row} has a user string of {bytes} bytes (limit {MAX_USER_STRING_BYTES})"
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
/// source it was saved under, plus the digest of the loaded table set when
/// the saved world had one. The world block version is carried out as it
/// was read; [`EngineWorld::load_body`] decides whether this build runs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveContainer {
    pub version: u16,
    pub body: Vec<u8>,
    pub script: StateDigest,
    pub tables: Option<StateDigest>,
}

/// Digest of one script source: the same [`StateHasher`] the world digest
/// uses, so it is pure arithmetic and identical on native and wasm. A play
/// world is only resumed under the source it was saved with.
pub fn script_digest(src: &str) -> StateDigest {
    let mut hasher = StateHasher::new();
    hasher.write_str(src);
    hasher.finish()
}

/// Pack one world body, its script digest and an optional table-set digest
/// into a save container: the world block first, the script digest block
/// second and, when the saved world had loaded tables, the table digest
/// block last, at the shared compression level. A `None` table digest writes
/// the two-block container byte for byte; the same inputs always give the
/// same bytes.
pub fn pack_save(
    body: &[u8],
    script: StateDigest,
    tables: Option<StateDigest>,
) -> Result<Vec<u8>, SaveError> {
    let script_block = block(SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, &script.0)
        .map_err(|err| SaveError::Container(err.to_string()))?;
    let mut blocks = vec![
        Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: WORLD_SAVE_VERSION,
            body: body.to_vec(),
        },
        script_block,
    ];
    if let Some(tables) = tables {
        blocks.push(
            block(TABLE_DIGEST_BLOCK_TYPE, TABLE_DIGEST_VERSION, &tables.0)
                .map_err(|err| SaveError::Container(err.to_string()))?,
        );
    }
    encode(&blocks, SAVE_ZSTD_LEVEL).map_err(|err| SaveError::Container(err.to_string()))
}

/// Decode one save container.
///
/// Exactly one world block and exactly one digest block are required; an
/// optional table-set digest block, when present, must be unique and at
/// [`TABLE_DIGEST_VERSION`]. A missing or duplicate required block, a digest
/// block of another version and any damaged container are errors, never a
/// panic and never a silent accept. Unknown block types are skipped by the
/// container framing. The world block version is returned unchanged for
/// [`EngineWorld::load_body`] to judge.
pub fn unpack_save(bytes: &[u8]) -> Result<SaveContainer, SaveError> {
    // All block types are returned at any version: the digest versions are
    // judged below, and the world version is the body decoder's call.
    let blocks = decode_with_limit(bytes, MAX_SAVE_CONTAINER_BYTES, |block_type| {
        (block_type == WORLD_SAVE_BLOCK_TYPE
            || block_type == SCRIPT_DIGEST_BLOCK_TYPE
            || block_type == TABLE_DIGEST_BLOCK_TYPE)
            .then_some(u16::MAX)
    })
    .map_err(|err| SaveError::Container(err.to_string()))?;
    let mut world = None;
    let mut digest = None;
    let mut tables = None;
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
        } else if block.block_type == TABLE_DIGEST_BLOCK_TYPE {
            if tables.is_some() {
                return Err(SaveError::Container(
                    "the save container has more than one table digest block".to_owned(),
                ));
            }
            tables = Some(block);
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
    let tables = match tables {
        None => None,
        Some(block) => {
            if block.version != TABLE_DIGEST_VERSION {
                return Err(SaveError::Container(format!(
                    "unsupported table digest block version {} (expected {TABLE_DIGEST_VERSION})",
                    block.version
                )));
            }
            let digest: u128 = decode_typed(&block).map_err(|err| {
                SaveError::Container(format!("the table digest block is malformed: {err}"))
            })?;
            Some(StateDigest(digest))
        }
    };
    Ok(SaveContainer {
        version: world.version,
        body: world.body,
        script: StateDigest(script),
        tables,
    })
}

/// The world-wide fields of a body, ahead of the entity rows. Field order is
/// the wire layout, and every body version starts with it unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WorldHead {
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
}

/// The body version 2 writes: the head, then one row per audited entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WorldSave {
    head: WorldHead,
    entities: Vec<SavedEntity>,
}

/// The body version 1 wrote, kept to read it. A postcard struct carries no
/// tags, so a v1 row is the shared fields followed directly by `children`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WorldSaveV1 {
    head: WorldHead,
    entities: Vec<SavedEntityV1>,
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

/// The user component values one row carries. Both maps are ordered, so the
/// wire bytes follow the same canonical name order as the digest. The value
/// variant is the kind: postcard is not self-describing, so an explicit kind
/// byte would only duplicate the variant index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedUserFields {
    schemas: BTreeMap<String, BTreeMap<String, SavedUserValue>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum SavedUserValue {
    Number(f64),
    Bool(bool),
    String(String),
}

impl From<&UserFields> for SavedUserFields {
    fn from(fields: &UserFields) -> Self {
        let schemas = fields
            .entries
            .iter()
            .map(|(schema, entries)| {
                (
                    schema.to_string(),
                    entries
                        .iter()
                        .map(|(field, value)| (field.to_string(), SavedUserValue::from(value)))
                        .collect(),
                )
            })
            .collect();
        Self { schemas }
    }
}

impl From<&UserValue> for SavedUserValue {
    fn from(value: &UserValue) -> Self {
        match value {
            // The same canonical form the digest writes, so a save -> load ->
            // save round trip stays byte-identical.
            UserValue::Number(number) => Self::Number(if *number == 0.0 { 0.0 } else { *number }),
            UserValue::Bool(flag) => Self::Bool(*flag),
            UserValue::String(text) => Self::String(text.to_string()),
        }
    }
}

impl SavedUserValue {
    fn into_user_value(self) -> UserValue {
        match self {
            Self::Number(number) => UserValue::Number(number).canonical(),
            Self::Bool(flag) => UserValue::Bool(flag),
            Self::String(text) => UserValue::String(text.into_boxed_str()),
        }
    }
}

impl SavedUserFields {
    /// The external-data bounds of one row's user component: the per-entity
    /// schema cap, each schema's field cap, the name bounds and the value
    /// bounds. A damaged record is a readable error, never a panic.
    fn validate(&self, row: u32) -> Result<(), SaveError> {
        if self.schemas.len() > MAX_ENTITY_SCHEMAS {
            return Err(SaveError::TooManyUserSchemas {
                row,
                count: self.schemas.len(),
                limit: MAX_ENTITY_SCHEMAS,
            });
        }
        for (schema, fields) in &self.schemas {
            if schema.is_empty() || schema.len() > MAX_USER_NAME_BYTES {
                return Err(SaveError::BadUserName {
                    row,
                    bytes: schema.len(),
                });
            }
            if fields.len() > MAX_USER_FIELDS {
                return Err(SaveError::TooManyUserFields {
                    row,
                    count: fields.len(),
                    limit: MAX_USER_FIELDS,
                });
            }
            for (field, value) in fields {
                if field.is_empty() || field.len() > MAX_USER_NAME_BYTES {
                    return Err(SaveError::BadUserName {
                        row,
                        bytes: field.len(),
                    });
                }
                match value {
                    SavedUserValue::Number(number) if !number.is_finite() => {
                        return Err(SaveError::NonFinite {
                            field: "UserFields",
                        });
                    }
                    SavedUserValue::String(text) if text.len() > MAX_USER_STRING_BYTES => {
                        return Err(SaveError::BadUserString {
                            row,
                            bytes: text.len(),
                        });
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn into_fields(self) -> UserFields {
        UserFields {
            entries: self
                .schemas
                .into_iter()
                .map(|(schema, entries)| {
                    (
                        schema.into_boxed_str(),
                        entries
                            .into_iter()
                            .map(|(field, value)| (field.into_boxed_str(), value.into_user_value()))
                            .collect(),
                    )
                })
                .collect(),
        }
    }
}

/// The component fields every body version writes for one row. Field order
/// is the wire layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct EntityParts {
    serial: Option<u64>,
    local: Option<SavedTransform>,
    global: Option<SavedAffine>,
    /// Retired `SpriteSize` wire slot. The frozen v1 layout keeps the field so
    /// old bodies still align; this build never writes it and ignores it on
    /// restore (sprite size now comes from the texture region and
    /// `Transform.scale`).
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
}

/// A record a row holds beyond its fixed fields. Variants are appended and
/// never reordered: the variant index is the wire tag, so an index this build
/// does not know fails to decode instead of being skipped.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum SavedExtension {
    Animator(SavedAnimator),
    SpriteAnchor(SavedAnchor),
    /// The animator's set binding; written only for a bound set, and only
    /// ever beside a [`SavedExtension::Animator`] record of the same row.
    AnimSet(SavedAnimSet),
    /// The simulation collider: shape tag plus the active geometry and the
    /// offset from the entity position.
    Collider(SavedCollider),
    /// The entity's script-attached user component: both maps in canonical
    /// name order.
    UserFields(SavedUserFields),
    /// The authoring sprite color: four display sRGB bytes, alpha as opacity.
    SpriteColor(SavedColor),
    /// The optional wrap-around world bounds of a root entity: both extents.
    WorldWrap(SavedWrap),
    /// The authoring swarm profile: all eight fields of one unit kind.
    SwarmProfile(SavedSwarmProfile),
    /// The runtime swarm member: its profile serial, life and attack cooldown.
    SwarmMember(SavedSwarmMember),
    /// The tracked profile's cumulative swarm counters, per team.
    SwarmTally(SavedSwarmTally),
    /// The runtime swarm variant marker: the base profile node's serial.
    SwarmVariant(SavedSwarmVariant),
    /// The optional combat fields of a swarm profile; written only when one of
    /// them is non-default and only beside a [`SavedExtension::SwarmProfile`]
    /// record of the same row.
    SwarmCombat(SavedSwarmCombat),
    /// The timed statuses of a swarm member; written only when at least one
    /// slot is used and only beside a [`SavedExtension::SwarmMember`] record of
    /// the same row.
    SwarmStatus(SavedSwarmStatus),
    /// The tilemap grid dimensions.
    Tilemap(SavedTilemap),
    /// The tile layer's tileset binding and collision switch.
    TileLayer(SavedTileLayer),
    /// The dense tile keys of one tile layer.
    TileCells(SavedTileCells),
    /// The collision layer marker.
    CollisionLayer,
    /// The dense collision cells of one collision layer.
    CollisionCells(SavedCollisionCells),
    /// The terrain layer's tileset binding and collision switch.
    TerrainLayer(SavedTerrainLayer),
    /// The dense terrain ids of one terrain layer.
    TerrainCells(SavedTerrainCells),
}

/// The tilemap dimensions in wire form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedTilemap {
    width: u32,
    height: u32,
    tile_size: u32,
}

impl From<Tilemap> for SavedTilemap {
    fn from(tilemap: Tilemap) -> Self {
        Self {
            width: tilemap.width,
            height: tilemap.height,
            tile_size: tilemap.tile_size,
        }
    }
}

impl From<SavedTilemap> for Tilemap {
    fn from(saved: SavedTilemap) -> Self {
        Self {
            width: saved.width,
            height: saved.height,
            tile_size: saved.tile_size,
        }
    }
}

/// The tile layer in wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedTileLayer {
    tileset: String,
    collision: bool,
}

impl From<TileLayer> for SavedTileLayer {
    fn from(layer: TileLayer) -> Self {
        Self {
            tileset: layer.tileset,
            collision: layer.collision,
        }
    }
}

impl From<SavedTileLayer> for TileLayer {
    fn from(saved: SavedTileLayer) -> Self {
        Self {
            tileset: saved.tileset,
            collision: saved.collision,
        }
    }
}

/// The dense tile keys in wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedTileCells {
    cells: Vec<u32>,
}

/// The dense collision cells in wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedCollisionCells {
    cells: Vec<u8>,
}

/// The terrain layer in wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedTerrainLayer {
    tileset: String,
    collision: bool,
}

impl From<TerrainLayer> for SavedTerrainLayer {
    fn from(layer: TerrainLayer) -> Self {
        Self {
            tileset: layer.tileset,
            collision: layer.collision,
        }
    }
}

impl From<SavedTerrainLayer> for TerrainLayer {
    fn from(saved: SavedTerrainLayer) -> Self {
        Self {
            tileset: saved.tileset,
            collision: saved.collision,
        }
    }
}

/// The dense terrain ids in wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedTerrainCells {
    cells: Vec<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedAnimator {
    clip: AssetGuid,
    speed: u16,
    playing: bool,
    phase: u64,
}

/// The animation set an animator resolves segment names against. It rides in
/// its own record because `SavedAnimator` is a frozen postcard layout: a
/// field added there would leave every body written before it unreadable.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedAnimSet {
    set: AssetGuid,
}

/// Normalized anchor of the sprite quad; validated finite before it reaches
/// the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedAnchor {
    anchor: [f32; 2],
}

/// The authoring sprite color in wire form. Every channel is a byte, so a
/// decoded record can never be out of range.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedColor {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}

impl From<SpriteColor> for SavedColor {
    fn from(color: SpriteColor) -> Self {
        Self {
            r: color.r,
            g: color.g,
            b: color.b,
            a: color.a,
        }
    }
}

impl From<SavedColor> for SpriteColor {
    fn from(saved: SavedColor) -> Self {
        Self {
            r: saved.r,
            g: saved.g,
            b: saved.b,
            a: saved.a,
        }
    }
}

/// The wrap-around world bounds in wire form. Both extents are validated
/// finite and positive before they reach the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedWrap {
    width: f32,
    height: f32,
}

impl From<WorldWrap> for SavedWrap {
    fn from(wrap: WorldWrap) -> Self {
        Self {
            width: wrap.width,
            height: wrap.height,
        }
    }
}

impl From<SavedWrap> for WorldWrap {
    fn from(saved: SavedWrap) -> Self {
        Self {
            width: saved.width,
            height: saved.height,
        }
    }
}

/// The swarm profile in wire form. Every field is validated finite and inside
/// its documented range before it reaches the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmProfile {
    speed: f32,
    health: f32,
    damage: f32,
    reach: f32,
    attack_ticks: i32,
    radius: f32,
    separation: f32,
    sight: f32,
}

impl From<SwarmProfile> for SavedSwarmProfile {
    fn from(profile: SwarmProfile) -> Self {
        Self {
            speed: profile.speed,
            health: profile.health,
            damage: profile.damage,
            reach: profile.reach,
            attack_ticks: profile.attack_ticks,
            radius: profile.radius,
            separation: profile.separation,
            sight: profile.sight,
        }
    }
}

impl From<SavedSwarmProfile> for SwarmProfile {
    fn from(saved: SavedSwarmProfile) -> Self {
        Self {
            speed: saved.speed,
            health: saved.health,
            damage: saved.damage,
            reach: saved.reach,
            attack_ticks: saved.attack_ticks,
            radius: saved.radius,
            separation: saved.separation,
            sight: saved.sight,
            splash: 0.0,
            damage_type: 0,
            armor: 0,
            leak_damage: 0.0,
            leak_x: 0.0,
        }
    }
}

/// The optional combat fields of one swarm profile in wire form. Validated
/// finite and inside the profile range before it reaches the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmCombat {
    splash: f32,
    damage_type: u8,
    armor: u8,
    leak_damage: f32,
    leak_x: f32,
}

impl From<SwarmProfile> for SavedSwarmCombat {
    fn from(profile: SwarmProfile) -> Self {
        Self {
            splash: profile.splash,
            damage_type: profile.damage_type,
            armor: profile.armor,
            leak_damage: profile.leak_damage,
            leak_x: profile.leak_x,
        }
    }
}

impl SavedSwarmCombat {
    /// Merge the combat fields onto the row's profile.
    fn apply_to(&self, profile: &mut SwarmProfile) {
        profile.splash = self.splash;
        profile.damage_type = self.damage_type;
        profile.armor = self.armor;
        profile.leak_damage = self.leak_damage;
        profile.leak_x = self.leak_x;
    }

    /// The external-data bounds of one combat record: non-finite floats are
    /// refused as such and out-of-range values follow the profile validator.
    fn validate(&self, row: u32) -> Result<(), SaveError> {
        let floats = [self.splash, self.leak_damage, self.leak_x];
        if floats.iter().any(|value| !value.is_finite()) {
            return Err(SaveError::NonFinite {
                field: "SwarmCombat",
            });
        }
        let profile = SwarmProfile {
            splash: self.splash,
            damage_type: self.damage_type,
            armor: self.armor,
            leak_damage: self.leak_damage,
            leak_x: self.leak_x,
            ..SwarmProfile::DEFAULT
        };
        if profile.validate().is_err() {
            return Err(SaveError::BadSwarmCombat { row });
        }
        Ok(())
    }
}

impl SavedSwarmProfile {
    /// The external-data bounds of one profile record: a non-finite float is
    /// refused as such and a finite value outside the profile range is refused
    /// as a bad profile.
    fn validate(&self, row: u32) -> Result<(), SaveError> {
        let profile = SwarmProfile::from(*self);
        let floats = [
            profile.speed,
            profile.health,
            profile.damage,
            profile.reach,
            profile.radius,
            profile.separation,
            profile.sight,
        ];
        if floats.iter().any(|value| !value.is_finite()) {
            return Err(SaveError::NonFinite {
                field: "SwarmProfile",
            });
        }
        if profile.validate().is_err() {
            return Err(SaveError::BadSwarmProfile { row });
        }
        Ok(())
    }
}

/// The swarm member in wire form. A profile serial may reference a profile
/// node that is gone; only the life float is validated finite.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmMember {
    profile: u64,
    hp: f32,
    cooldown: u16,
}

impl From<SwarmMember> for SavedSwarmMember {
    fn from(member: SwarmMember) -> Self {
        Self {
            profile: member.profile,
            hp: member.hp,
            cooldown: member.cooldown,
        }
    }
}

impl From<SavedSwarmMember> for SwarmMember {
    fn from(saved: SavedSwarmMember) -> Self {
        Self {
            profile: saved.profile,
            hp: saved.hp,
            cooldown: saved.cooldown,
        }
    }
}

/// The swarm tally in wire form: three u64 pairs for kills, deaths and leaks,
/// then the two damage totals. Validated finite and non-negative before it
/// reaches the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmTally {
    kills: [u64; 2],
    deaths: [u64; 2],
    leaks: [u64; 2],
    damage: [f64; 2],
}

impl From<SwarmTally> for SavedSwarmTally {
    fn from(tally: SwarmTally) -> Self {
        Self {
            kills: tally.kills,
            deaths: tally.deaths,
            leaks: tally.leaks,
            damage: tally.damage,
        }
    }
}

impl From<SavedSwarmTally> for SwarmTally {
    fn from(saved: SavedSwarmTally) -> Self {
        Self {
            kills: saved.kills,
            deaths: saved.deaths,
            leaks: saved.leaks,
            damage: saved.damage,
        }
    }
}

impl SavedSwarmTally {
    /// The external-data bounds of one tally record: every damage total must
    /// be finite and non-negative.
    fn validate(&self, row: u32) -> Result<(), SaveError> {
        if self.damage.iter().any(|value| !value.is_finite()) {
            return Err(SaveError::NonFinite {
                field: "SwarmTally",
            });
        }
        if self.damage.iter().any(|value| *value < 0.0) {
            return Err(SaveError::BadSwarmTally { row });
        }
        Ok(())
    }
}

/// The swarm variant marker in wire form: the base profile node's serial.
/// Any value is a usable reference (a deleted base leaves the marker intact).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmVariant {
    base: u64,
}

impl From<SwarmVariant> for SavedSwarmVariant {
    fn from(variant: SwarmVariant) -> Self {
        Self { base: variant.base }
    }
}

impl From<SavedSwarmVariant> for SwarmVariant {
    fn from(saved: SavedSwarmVariant) -> Self {
        Self { base: saved.base }
    }
}

/// One timed status slot in wire form.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmStatusSlot {
    state: u8,
    expires: u32,
}

/// The swarm member statuses in wire form: all three slots, non-empty ones
/// compact in front. Validated before it reaches the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct SavedSwarmStatus {
    slots: [SavedSwarmStatusSlot; SwarmStatus::MAX_SLOTS],
}

impl From<SwarmStatus> for SavedSwarmStatus {
    fn from(status: SwarmStatus) -> Self {
        Self {
            slots: status.slots.map(|slot| SavedSwarmStatusSlot {
                state: slot.state,
                expires: slot.expires,
            }),
        }
    }
}

impl From<SavedSwarmStatus> for SwarmStatus {
    fn from(saved: SavedSwarmStatus) -> Self {
        Self {
            slots: saved.slots.map(|slot| {
                if slot.state == 0 {
                    SwarmStatusSlot::EMPTY
                } else {
                    SwarmStatusSlot {
                        state: slot.state,
                        expires: slot.expires,
                    }
                }
            }),
        }
    }
}

impl SavedSwarmStatus {
    /// External-data bounds of one status record: at least one used slot,
    /// used slots before empty ones, non-zero distinct states.
    fn validate(&self, row: u32) -> Result<(), SaveError> {
        let mut seen_empty = false;
        let mut states = [0u8; SwarmStatus::MAX_SLOTS];
        let mut count = 0usize;
        for slot in &self.slots {
            if slot.state == 0 {
                seen_empty = true;
                continue;
            }
            if seen_empty || states[..count].contains(&slot.state) {
                return Err(SaveError::BadSwarmStatus { row });
            }
            states[count] = slot.state;
            count += 1;
        }
        if count == 0 {
            return Err(SaveError::BadSwarmStatus { row });
        }
        Ok(())
    }
}

/// The collider shape in wire form: one variant per shape, each carrying only
/// the geometry that shape owns. Validated finite and positive before it
/// reaches the ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum SavedCollider {
    Aabb { half: [f32; 2], offset: [f32; 2] },
    Circle { radius: f32, offset: [f32; 2] },
}

impl From<Collider> for SavedCollider {
    fn from(collider: Collider) -> Self {
        let offset = collider.offset.to_array();
        match collider.shape {
            ColliderShape::Aabb { half } => Self::Aabb {
                half: half.to_array(),
                offset,
            },
            ColliderShape::Circle { radius } => Self::Circle { radius, offset },
        }
    }
}

impl From<SavedCollider> for Collider {
    fn from(saved: SavedCollider) -> Self {
        match saved {
            SavedCollider::Aabb { half, offset } => Self {
                shape: ColliderShape::Aabb {
                    half: Vec2::from(half),
                },
                offset: Vec2::from(offset),
            },
            SavedCollider::Circle { radius, offset } => Self {
                shape: ColliderShape::Circle { radius },
                offset: Vec2::from(offset),
            },
        }
    }
}

/// A row as version 1 wrote it: the shared fields, then `children`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedEntityV1 {
    parts: EntityParts,
    children: Vec<u32>,
}

/// One entity row as version 2 writes it. `children` points at row indices,
/// never raw entity bits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SavedEntity {
    parts: EntityParts,
    /// Decoded through [`decode_extensions`]: a length over the cap is refused
    /// while decoding, before it can turn into an allocation.
    #[serde(deserialize_with = "decode_extensions")]
    extensions: Vec<SavedExtension>,
    children: Vec<u32>,
}

/// A row's extension records, refused as soon as one more than the cap
/// arrives. The record list is the one field whose wire form is far smaller
/// than its memory form, so the bound is enforced here and not only in
/// [`WorldSave::validate`], which runs after the whole body is in memory.
fn decode_extensions<'de, D>(deserializer: D) -> Result<Vec<SavedExtension>, D::Error>
where
    D: Deserializer<'de>,
{
    // serde's traits by name: the ECS prelude brings its own `Visitor`.
    struct Capped;
    impl<'de> serde::de::Visitor<'de> for Capped {
        type Value = Vec<SavedExtension>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of extension records")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut extensions = Vec::new();
            while let Some(extension) = seq.next_element()? {
                if extensions.len() == MAX_SAVE_EXTENSIONS {
                    return Err(<A::Error as serde::de::Error>::custom(format!(
                        "a row holds more than {MAX_SAVE_EXTENSIONS} extension records"
                    )));
                }
                extensions.push(extension);
            }
            Ok(extensions)
        }
    }
    deserializer.deserialize_seq(Capped)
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

impl WorldSaveV1 {
    /// The same world as a version 2 body holds it: no v1 row carried a
    /// record beyond its fixed fields. This is the first link of the
    /// migration chain.
    fn migrate(self) -> WorldSave {
        WorldSave {
            head: self.head,
            entities: self
                .entities
                .into_iter()
                .map(|row| SavedEntity {
                    parts: row.parts,
                    extensions: Vec::new(),
                    children: row.children,
                })
                .collect(),
        }
    }
}

impl WorldHead {
    fn capture(world: &World, digest: StateDigest) -> Self {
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
        Self {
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
        }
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

    /// Put the world-wide state back: tick, seed, allocators, counters, the
    /// layer mask and the script state. The clip table is not saved state:
    /// the host owns it and reinstalls it after the swap.
    fn install(&self, world: &mut World) -> Result<(), SaveError> {
        let script_state = self.restore_script_state()?;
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
        Ok(())
    }

    fn validate(&self) -> Result<(), SaveError> {
        if !self.time_dt.is_finite() || !self.time_elapsed.is_finite() {
            return Err(SaveError::NonFinite { field: "SimTime" });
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

impl WorldSave {
    /// The world is hashed first: a component outside the audit table, an
    /// unkeyed entity or a duplicate serial refuses the save instead of
    /// writing state the digest cannot vouch for.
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
        let entities = rows
            .iter()
            .enumerate()
            .map(|(index, row)| SavedEntity::capture(world, row, index as u32, &row_of))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            head: WorldHead::capture(world, digest),
            entities,
        })
    }

    fn into_world(self) -> Result<EngineWorld, SaveError> {
        self.validate()?;
        let mut engine = EngineWorld::with_seed(self.head.seed);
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
        self.head.install(engine.world_mut())?;
        engine.refresh_sprites();
        let actual = state_hash(engine.world()).map_err(SaveError::StateHash)?;
        if actual.0 != self.head.state_digest {
            return Err(SaveError::DigestMismatch {
                expected: self.head.state_digest,
                actual: actual.0,
            });
        }
        Ok(engine)
    }

    fn validate(&self) -> Result<(), SaveError> {
        if self.entities.len() > MAX_SAVE_ENTITIES {
            return Err(SaveError::TooManyEntities {
                count: self.entities.len(),
                limit: MAX_SAVE_ENTITIES,
            });
        }
        self.head.validate()?;
        let mut serials = HashSet::new();
        let mut max_serial = 0u64;
        let mut has_serial = false;
        let mut max_local_id = 0u32;
        for (index, row) in self.entities.iter().enumerate() {
            row.validate(index as u32)?;
            if let Some(serial) = row.parts.serial {
                if !serials.insert(serial) {
                    return Err(SaveError::DuplicateSerial(serial));
                }
                max_serial = max_serial.max(serial);
                has_serial = true;
            }
            if let Some(meta) = &row.parts.scene_meta {
                max_local_id = max_local_id.max(meta.local_id);
            }
        }
        if has_serial && self.head.next_serial <= max_serial {
            return Err(SaveError::BadNextSerial {
                next: self.head.next_serial,
                max: max_serial,
            });
        }
        // A restored allocator needs room for a whole save worth of new ids:
        // at the top of the type range its saturating add stalls and repeats
        // one serial, so every later save of the world would be refused.
        if self.head.next_serial > u64::MAX - MAX_SAVE_ENTITIES as u64 {
            return Err(SaveError::BadNextSerialHeadroom {
                next: self.head.next_serial,
                limit: u64::MAX - MAX_SAVE_ENTITIES as u64,
            });
        }
        if self.head.next_local_id <= max_local_id {
            return Err(SaveError::BadNextLocalId {
                next: self.head.next_local_id,
                max: max_local_id,
            });
        }
        if self.head.next_local_id > u32::MAX - MAX_SAVE_ENTITIES as u32 {
            return Err(SaveError::BadNextLocalIdHeadroom {
                next: self.head.next_local_id,
                limit: u32::MAX - MAX_SAVE_ENTITIES as u32,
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
                Some(parent) if self.entities[parent].parts.serial.is_none() => {
                    return Err(SaveError::ChildWithoutSerialParent {
                        parent: parent as u32,
                        child: index as u32,
                    });
                }
                None if row.parts.serial.is_none() => {
                    return Err(SaveError::SerialLessRowWithoutParent { row: index as u32 });
                }
                _ => {}
            }
            if row.parts.serial.is_none() && !row.children.is_empty() {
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
        Ok(())
    }
}

impl EntityParts {
    fn capture(world: &World, row: &AuditedRow, row_index: u32) -> Result<Self, SaveError> {
        let entity = row.entity;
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
            // The slot is frozen into the wire layout but never written: the
            // retired component no longer exists.
            sprite_size: None,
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

    fn insert(&self, entity: &mut EntityWorldMut) {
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
        // `sprite_size` is a retired wire slot: a body that still carries a
        // value is ignored, exactly as the scene loader now warns and skips a
        // retired `SpriteSize` component.
        let _ = self.sprite_size;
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
                instance_of: None,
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
        let extensions =
            world
                .get::<Animator>(entity)
                .map(|animator| {
                    SavedExtension::Animator(SavedAnimator {
                        clip: animator.clip,
                        speed: animator.speed,
                        playing: animator.playing,
                        phase: animator.phase,
                    })
                })
                .into_iter()
                .chain(world.get::<SpriteAnchor>(entity).map(|anchor| {
                    SavedExtension::SpriteAnchor(SavedAnchor {
                        anchor: anchor.0.to_array(),
                    })
                }))
                // The binding rides in its own record, and only when one is bound:
                // a row without it is written exactly as it was before sets existed.
                .chain(world.get::<Animator>(entity).and_then(|animator| {
                    (animator.set != AssetGuid::nil())
                        .then_some(SavedExtension::AnimSet(SavedAnimSet { set: animator.set }))
                }))
                .chain(
                    world
                        .get::<Collider>(entity)
                        .map(|collider| SavedExtension::Collider(SavedCollider::from(*collider))),
                )
                .chain(
                    world
                        .get::<UserFields>(entity)
                        .map(|fields| SavedExtension::UserFields(SavedUserFields::from(fields))),
                )
                .chain(
                    world
                        .get::<SpriteColor>(entity)
                        .map(|color| SavedExtension::SpriteColor(SavedColor::from(*color))),
                )
                .chain(
                    world
                        .get::<WorldWrap>(entity)
                        .map(|wrap| SavedExtension::WorldWrap(SavedWrap::from(*wrap))),
                )
                .chain(
                    world.get::<SwarmProfile>(entity).map(|profile| {
                        SavedExtension::SwarmProfile(SavedSwarmProfile::from(*profile))
                    }),
                )
                .chain(world.get::<SwarmProfile>(entity).and_then(|profile| {
                    profile
                        .has_non_default_combat()
                        .then(|| SavedExtension::SwarmCombat(SavedSwarmCombat::from(*profile)))
                }))
                .chain(
                    world
                        .get::<SwarmMember>(entity)
                        .map(|member| SavedExtension::SwarmMember(SavedSwarmMember::from(*member))),
                )
                .chain(
                    world
                        .get::<SwarmTally>(entity)
                        .map(|tally| SavedExtension::SwarmTally(SavedSwarmTally::from(*tally))),
                )
                .chain(
                    world.get::<SwarmVariant>(entity).map(|variant| {
                        SavedExtension::SwarmVariant(SavedSwarmVariant::from(*variant))
                    }),
                )
                .chain(world.get::<SwarmStatus>(entity).and_then(|status| {
                    status
                        .has_any()
                        .then(|| SavedExtension::SwarmStatus(SavedSwarmStatus::from(*status)))
                }))
                .chain(
                    world
                        .get::<Tilemap>(entity)
                        .map(|tilemap| SavedExtension::Tilemap(SavedTilemap::from(*tilemap))),
                )
                .chain(
                    world.get::<TileLayer>(entity).map(|layer| {
                        SavedExtension::TileLayer(SavedTileLayer::from(layer.clone()))
                    }),
                )
                .chain(world.get::<TileCells>(entity).map(|cells| {
                    SavedExtension::TileCells(SavedTileCells {
                        cells: cells.0.clone(),
                    })
                }))
                .chain(
                    world
                        .get::<CollisionLayer>(entity)
                        .map(|_| SavedExtension::CollisionLayer),
                )
                .chain(world.get::<CollisionCells>(entity).map(|cells| {
                    SavedExtension::CollisionCells(SavedCollisionCells {
                        cells: cells.0.clone(),
                    })
                }))
                .chain(world.get::<TerrainLayer>(entity).map(|layer| {
                    SavedExtension::TerrainLayer(SavedTerrainLayer::from(layer.clone()))
                }))
                .chain(world.get::<TerrainCells>(entity).map(|cells| {
                    SavedExtension::TerrainCells(SavedTerrainCells {
                        cells: cells.0.clone(),
                    })
                }))
                .collect();
        Ok(Self {
            parts: EntityParts::capture(world, row, row_index)?,
            extensions,
            children,
        })
    }

    fn validate(&self, row: u32) -> Result<(), SaveError> {
        self.parts.validate(row)?;
        if self.extensions.len() > MAX_SAVE_EXTENSIONS {
            return Err(SaveError::TooManyExtensions {
                row,
                count: self.extensions.len(),
                limit: MAX_SAVE_EXTENSIONS,
            });
        }
        let mut seen = HashSet::new();
        for extension in &self.extensions {
            match extension {
                SavedExtension::Animator(animator) => {
                    if animator.speed > MAX_ANIM_SPEED {
                        return Err(SaveError::BadAnimator { row });
                    }
                }
                SavedExtension::SpriteAnchor(anchor) => {
                    if !anchor.anchor[0].is_finite() || !anchor.anchor[1].is_finite() {
                        return Err(SaveError::NonFinite {
                            field: "SpriteAnchor",
                        });
                    }
                }
                // A record with nothing to bind is a damaged body, and the
                // binding lands on an animator's field: with no animator
                // record in the same row there is nowhere for it to go.
                SavedExtension::AnimSet(saved) => {
                    let bound = saved.set != AssetGuid::nil()
                        && self
                            .extensions
                            .iter()
                            .any(|other| matches!(other, SavedExtension::Animator(_)));
                    if !bound {
                        return Err(SaveError::BadAnimSet { row });
                    }
                }
                SavedExtension::Collider(saved) => {
                    let (extents, offset): (&[f32], &[f32]) = match saved {
                        SavedCollider::Aabb { half, offset } => (half, offset),
                        SavedCollider::Circle { radius, offset } => {
                            (std::slice::from_ref(radius), offset)
                        }
                    };
                    if !extents.iter().all(|value| value.is_finite())
                        || !offset.iter().all(|value| value.is_finite())
                    {
                        return Err(SaveError::NonFinite { field: "Collider" });
                    }
                    if !extents.iter().all(|value| *value > 0.0) {
                        return Err(SaveError::BadCollider { row });
                    }
                }
                SavedExtension::UserFields(saved) => saved.validate(row)?,
                // A byte channel has no invalid wire value; the duplicate
                // check below still keeps a row to one color record.
                SavedExtension::SpriteColor(_) => {}
                SavedExtension::WorldWrap(saved) => {
                    if !saved.width.is_finite() || !saved.height.is_finite() {
                        return Err(SaveError::NonFinite { field: "WorldWrap" });
                    }
                    if saved.width <= 0.0 || saved.height <= 0.0 {
                        return Err(SaveError::BadWorldWrap { row });
                    }
                }
                SavedExtension::SwarmProfile(saved) => saved.validate(row)?,
                SavedExtension::SwarmCombat(saved) => {
                    let paired = self
                        .extensions
                        .iter()
                        .any(|other| matches!(other, SavedExtension::SwarmProfile(_)));
                    if !paired {
                        return Err(SaveError::BadSwarmCombat { row });
                    }
                    saved.validate(row)?;
                }
                SavedExtension::SwarmMember(saved) => {
                    if !saved.hp.is_finite() {
                        return Err(SaveError::NonFinite {
                            field: "SwarmMember",
                        });
                    }
                }
                SavedExtension::SwarmTally(saved) => saved.validate(row)?,
                // The base serial has no invalid wire value; the duplicate
                // check below still keeps a row to one variant record.
                SavedExtension::SwarmVariant(_) => {}
                SavedExtension::SwarmStatus(saved) => {
                    let paired = self
                        .extensions
                        .iter()
                        .any(|other| matches!(other, SavedExtension::SwarmMember(_)));
                    if !paired {
                        return Err(SaveError::BadSwarmStatus { row });
                    }
                    saved.validate(row)?;
                }
                SavedExtension::Tilemap(saved) => {
                    if !(1..=Tilemap::MAX_DIM).contains(&saved.width)
                        || !(1..=Tilemap::MAX_DIM).contains(&saved.height)
                        || !(Tilemap::MIN_TILE_SIZE..=Tilemap::MAX_TILE_SIZE)
                            .contains(&saved.tile_size)
                    {
                        return Err(SaveError::BadTileLayer { row });
                    }
                }
                SavedExtension::TileLayer(saved) => {
                    if AssetGuid::parse(&saved.tileset).is_err() {
                        return Err(SaveError::BadTileLayer { row });
                    }
                }
                SavedExtension::TileCells(saved) => {
                    let paired = self
                        .extensions
                        .iter()
                        .any(|other| matches!(other, SavedExtension::TileLayer(_)));
                    let limit = (Tilemap::MAX_DIM * Tilemap::MAX_DIM) as usize;
                    if !paired
                        || saved.cells.len() > limit
                        || saved.cells.iter().any(|&cell| cell > MAX_TILE_KEY)
                    {
                        return Err(SaveError::BadTileLayer { row });
                    }
                }
                SavedExtension::CollisionLayer => {}
                SavedExtension::CollisionCells(saved) => {
                    let paired = self
                        .extensions
                        .iter()
                        .any(|other| matches!(other, SavedExtension::CollisionLayer));
                    let limit = (Tilemap::MAX_DIM * Tilemap::MAX_DIM) as usize;
                    if !paired || saved.cells.len() > limit {
                        return Err(SaveError::BadTileLayer { row });
                    }
                }
                SavedExtension::TerrainLayer(saved) => {
                    if AssetGuid::parse(&saved.tileset).is_err() {
                        return Err(SaveError::BadTerrainLayer { row });
                    }
                }
                SavedExtension::TerrainCells(saved) => {
                    let paired = self
                        .extensions
                        .iter()
                        .any(|other| matches!(other, SavedExtension::TerrainLayer(_)));
                    let limit = (Tilemap::MAX_DIM * Tilemap::MAX_DIM) as usize;
                    if !paired || saved.cells.len() > limit {
                        return Err(SaveError::BadTerrainLayer { row });
                    }
                }
            }
            if !seen.insert(std::mem::discriminant(extension)) {
                return Err(SaveError::DuplicateExtension { row });
            }
        }
        Ok(())
    }

    fn insert_components(&self, world: &mut World, entity: Entity) {
        let mut entity = world.entity_mut(entity);
        self.parts.insert(&mut entity);
        for extension in &self.extensions {
            match extension {
                SavedExtension::Animator(saved) => {
                    entity.insert(Animator {
                        set: AssetGuid::nil(),
                        clip: saved.clip,
                        speed: saved.speed,
                        playing: saved.playing,
                        phase: saved.phase,
                    });
                }
                SavedExtension::SpriteAnchor(saved) => {
                    entity.insert(SpriteAnchor(Vec2::from(saved.anchor)));
                }
                SavedExtension::AnimSet(_) => {}
                SavedExtension::Collider(saved) => {
                    entity.insert(Collider::from(*saved));
                }
                SavedExtension::UserFields(saved) => {
                    entity.insert(saved.clone().into_fields());
                }
                SavedExtension::SpriteColor(saved) => {
                    entity.insert(SpriteColor::from(*saved));
                }
                SavedExtension::WorldWrap(saved) => {
                    entity.insert(WorldWrap::from(*saved));
                }
                SavedExtension::SwarmProfile(saved) => {
                    entity.insert(SwarmProfile::from(*saved));
                }
                SavedExtension::SwarmCombat(_) => {}
                SavedExtension::SwarmMember(saved) => {
                    entity.insert(SwarmMember::from(*saved));
                }
                SavedExtension::SwarmTally(saved) => {
                    entity.insert(SwarmTally::from(*saved));
                }
                SavedExtension::SwarmVariant(saved) => {
                    entity.insert(SwarmVariant::from(*saved));
                }
                SavedExtension::SwarmStatus(saved) => {
                    entity.insert(SwarmStatus::from(*saved));
                }
                SavedExtension::Tilemap(saved) => {
                    entity.insert(Tilemap::from(*saved));
                }
                SavedExtension::TileLayer(saved) => {
                    entity.insert(TileLayer::from(saved.clone()));
                }
                SavedExtension::TileCells(saved) => {
                    entity.insert(TileCells(saved.cells.clone()));
                }
                SavedExtension::CollisionLayer => {
                    entity.insert(CollisionLayer);
                }
                SavedExtension::CollisionCells(saved) => {
                    entity.insert(CollisionCells(saved.cells.clone()));
                }
                SavedExtension::TerrainLayer(saved) => {
                    entity.insert(TerrainLayer::from(saved.clone()));
                }
                SavedExtension::TerrainCells(saved) => {
                    entity.insert(TerrainCells(saved.cells.clone()));
                }
            }
        }
        // The binding lands on the animator whatever order the records came
        // in; `validate` has seen to it that the row carries one.
        if let Some(SavedExtension::AnimSet(saved)) = self
            .extensions
            .iter()
            .find(|extension| matches!(extension, SavedExtension::AnimSet(_)))
        {
            if let Some(mut animator) = entity.get_mut::<Animator>() {
                animator.set = saved.set;
            }
        }
        // The combat tail lands on the row's profile whatever order the two
        // records came in; `validate` has seen to it that the row carries one.
        if let Some(SavedExtension::SwarmCombat(saved)) = self
            .extensions
            .iter()
            .find(|extension| matches!(extension, SavedExtension::SwarmCombat(_)))
        {
            if let Some(mut profile) = entity.get_mut::<SwarmProfile>() {
                saved.apply_to(&mut profile);
            }
        }
    }
}

impl EngineWorld {
    /// Serialize the audited simulation state into one body of
    /// [`WORLD_SAVE_VERSION`].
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

    /// Restore a world from one body.
    ///
    /// `version` is the container block version. [`WORLD_SAVE_VERSION`] is
    /// the body this build writes; [`WORLD_SAVE_VERSION_V1`] is read through
    /// its own row layout and migrated with no extension records. Anything
    /// else is refused, and the container already skips a newer version as an
    /// unknown block. The restored world is re-hashed and must match the
    /// digest stored in the body.
    pub fn load_body(version: u16, body: &[u8]) -> Result<EngineWorld, SaveError> {
        if body.len() > MAX_SAVE_BODY_BYTES {
            return Err(SaveError::TooLarge {
                bytes: body.len(),
                limit: MAX_SAVE_BODY_BYTES,
            });
        }
        // The layout is picked by the version alone: the two bodies differ by
        // one length prefix per row, so a body read as the other version would
        // be misaligned, never migrated.
        let save = match version {
            WORLD_SAVE_VERSION => postcard::from_bytes::<WorldSave>(body),
            WORLD_SAVE_VERSION_V1 => {
                postcard::from_bytes::<WorldSaveV1>(body).map(WorldSaveV1::migrate)
            }
            version => return Err(SaveError::UnsupportedVersion { version }),
        }
        .map_err(|err| SaveError::Postcard(err.to_string()))?;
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
                instance_of: None,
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
            parts: EntityParts {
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
            },
            extensions: Vec::new(),
            children,
        }
    }

    fn empty_save() -> WorldSave {
        WorldSave {
            head: WorldHead {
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
            },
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
        save.head.next_serial = 2;
        assert_eq!(save.validate(), Err(SaveError::ChildCycle));

        let mut save = empty_save();
        save.entities = vec![
            row(Some(0), vec![2, 2]),
            row(Some(1), vec![]),
            row(None, vec![]),
        ];
        save.head.next_serial = 2;
        assert_eq!(
            save.validate(),
            Err(SaveError::DuplicateChild {
                parent: 0,
                child: 2
            })
        );

        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 0;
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
        save.head.next_serial = 1;
        assert_eq!(
            save.validate(),
            Err(SaveError::ChildWithoutSerialParent {
                parent: 1,
                child: 0
            })
        );

        let mut save = empty_save();
        save.head.time_dt = f32::NAN;
        assert_eq!(
            save.validate(),
            Err(SaveError::NonFinite { field: "SimTime" })
        );

        let mut save = empty_save();
        save.head.script_state = vec![SavedStateField {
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
    fn allocator_high_water_marks_must_keep_save_headroom() {
        let serial_limit = u64::MAX - MAX_SAVE_ENTITIES as u64;
        let local_id_limit = u32::MAX - MAX_SAVE_ENTITIES as u32;

        // The last value that still leaves a full save worth of room is
        // accepted; one past it is refused, because the restored allocator
        // would saturate and repeat an id before the next save fills up.
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = serial_limit;
        save.head.next_local_id = local_id_limit;
        assert!(save.validate().is_ok(), "the headroom boundary is accepted");

        save.head.next_serial = serial_limit + 1;
        assert_eq!(
            save.validate(),
            Err(SaveError::BadNextSerialHeadroom {
                next: serial_limit + 1,
                limit: serial_limit,
            })
        );

        save.head.next_serial = u64::MAX;
        assert_eq!(
            save.validate(),
            Err(SaveError::BadNextSerialHeadroom {
                next: u64::MAX,
                limit: serial_limit,
            })
        );

        save.head.next_serial = 1;
        save.head.next_local_id = local_id_limit + 1;
        assert_eq!(
            save.validate(),
            Err(SaveError::BadNextLocalIdHeadroom {
                next: local_id_limit + 1,
                limit: local_id_limit,
            })
        );

        save.head.next_local_id = u32::MAX;
        assert_eq!(
            save.validate(),
            Err(SaveError::BadNextLocalIdHeadroom {
                next: u32::MAX,
                limit: local_id_limit,
            })
        );
    }

    #[test]
    fn a_hostile_allocator_high_water_mark_fails_the_restore() {
        // A crafted body can pass the "above the highest saved id" checks and
        // still restore an allocator that can never issue another id; loading
        // it must fail instead of returning a world that cannot be saved.
        let source = saved_world();
        let save = WorldSave::capture(&source).expect("the world captures");
        let next_serial = save.head.next_serial;
        let mut hostile = save;

        hostile.head.next_serial = u64::MAX;
        let body = postcard::to_stdvec(&hostile).expect("the body serializes");
        assert_eq!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &body).err(),
            Some(SaveError::BadNextSerialHeadroom {
                next: u64::MAX,
                limit: u64::MAX - MAX_SAVE_ENTITIES as u64,
            })
        );

        hostile.head.next_serial = next_serial;
        hostile.head.next_local_id = u32::MAX;
        let body = postcard::to_stdvec(&hostile).expect("the body serializes");
        assert_eq!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &body).err(),
            Some(SaveError::BadNextLocalIdHeadroom {
                next: u32::MAX,
                limit: u32::MAX - MAX_SAVE_ENTITIES as u32,
            })
        );
    }

    #[test]
    fn hostile_extension_records_are_refused() {
        let record = |speed: u16| {
            SavedExtension::Animator(SavedAnimator {
                clip: AssetGuid::from_u128(4),
                speed,
                playing: true,
                phase: 7,
            })
        };
        let set_record = |set: u128| {
            SavedExtension::AnimSet(SavedAnimSet {
                set: AssetGuid::from_u128(set),
            })
        };

        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![record(MAX_ANIM_SPEED)];
        assert!(save.validate().is_ok(), "one record is inside every bound");

        save.entities[0].extensions = vec![record(MAX_ANIM_SPEED); MAX_SAVE_EXTENSIONS + 1];
        assert_eq!(
            save.validate(),
            Err(SaveError::TooManyExtensions {
                row: 0,
                count: MAX_SAVE_EXTENSIONS + 1,
                limit: MAX_SAVE_EXTENSIONS,
            })
        );

        save.entities[0].extensions = vec![record(100), record(100)];
        assert_eq!(
            save.validate(),
            Err(SaveError::DuplicateExtension { row: 0 })
        );

        save.entities[0].extensions = vec![record(MAX_ANIM_SPEED + 1)];
        assert_eq!(save.validate(), Err(SaveError::BadAnimator { row: 0 }));

        // A variant index this build does not know is a decode error, never a
        // skipped record. The animator is 0, the anchor 1, the set 2, the
        // collider 3, the user component 4, the color 5, the world wrap 6, the
        // swarm profile 7, the swarm member 8, the swarm tally 9, the swarm
        // variant 10, the swarm combat 11 and the swarm status 12, so 13 is
        // unknown.
        let known = postcard::to_stdvec(&record(100)).expect("a record serializes");
        assert_eq!(known[0], 0, "the animator is variant 0");
        let anchor = postcard::to_stdvec(&SavedExtension::SpriteAnchor(SavedAnchor {
            anchor: [0.5, 1.0],
        }))
        .expect("an anchor record serializes");
        assert_eq!(anchor[0], 1, "the anchor is the appended variant 1");
        let set = postcard::to_stdvec(&set_record(9)).expect("a set record serializes");
        assert_eq!(set[0], 2, "the set is the appended variant 2");
        let collider = postcard::to_stdvec(&SavedExtension::Collider(SavedCollider::Circle {
            radius: 4.0,
            offset: [0.0, 0.0],
        }))
        .expect("a collider record serializes");
        assert_eq!(collider[0], 3, "the collider is the appended variant 3");
        let user = postcard::to_stdvec(&SavedExtension::UserFields(SavedUserFields {
            schemas: BTreeMap::from([(
                "hero".to_owned(),
                BTreeMap::from([("score".to_owned(), SavedUserValue::Number(1.0))]),
            )]),
        }))
        .expect("a user component record serializes");
        assert_eq!(user[0], 4, "the user component is the appended variant 4");
        let color = postcard::to_stdvec(&SavedExtension::SpriteColor(SavedColor {
            r: 1,
            g: 2,
            b: 3,
            a: 4,
        }))
        .expect("a color record serializes");
        assert_eq!(color[0], 5, "the color is the appended variant 5");
        let wrap = postcard::to_stdvec(&SavedExtension::WorldWrap(SavedWrap {
            width: 1280.0,
            height: 720.0,
        }))
        .expect("a world wrap record serializes");
        assert_eq!(wrap[0], 6, "the world wrap is the appended variant 6");
        let profile = postcard::to_stdvec(&SavedExtension::SwarmProfile(SavedSwarmProfile {
            speed: 60.0,
            health: 10.0,
            damage: 1.0,
            reach: 16.0,
            attack_ticks: 10,
            radius: 8.0,
            separation: 16.0,
            sight: 256.0,
        }))
        .expect("a swarm profile record serializes");
        assert_eq!(profile[0], 7, "the swarm profile is the appended variant 7");
        let member = postcard::to_stdvec(&SavedExtension::SwarmMember(SavedSwarmMember {
            profile: 3,
            hp: 10.0,
            cooldown: 0,
        }))
        .expect("a swarm member record serializes");
        assert_eq!(member[0], 8, "the swarm member is the appended variant 8");
        let tally = postcard::to_stdvec(&SavedExtension::SwarmTally(SavedSwarmTally {
            kills: [1, 2],
            deaths: [3, 4],
            leaks: [5, 6],
            damage: [7.0, 8.0],
        }))
        .expect("a swarm tally record serializes");
        assert_eq!(tally[0], 9, "the swarm tally is the appended variant 9");
        let variant =
            postcard::to_stdvec(&SavedExtension::SwarmVariant(SavedSwarmVariant { base: 7 }))
                .expect("a swarm variant record serializes");
        assert_eq!(
            variant[0], 10,
            "the swarm variant is the appended variant 10"
        );
        let combat = postcard::to_stdvec(&SavedExtension::SwarmCombat(SavedSwarmCombat {
            splash: 60.0,
            damage_type: 2,
            armor: 1,
            leak_damage: 1.0,
            leak_x: 340.0,
        }))
        .expect("a swarm combat record serializes");
        assert_eq!(combat[0], 11, "the swarm combat is the appended variant 11");
        let status = postcard::to_stdvec(&SavedExtension::SwarmStatus(SavedSwarmStatus {
            slots: [
                SavedSwarmStatusSlot {
                    state: 1,
                    expires: 4,
                },
                SavedSwarmStatusSlot {
                    state: 0,
                    expires: 0,
                },
                SavedSwarmStatusSlot {
                    state: 0,
                    expires: 0,
                },
            ],
        }))
        .expect("a swarm status record serializes");
        assert_eq!(status[0], 12, "the swarm status is the appended variant 12");
        assert!(postcard::from_bytes::<SavedExtension>(&[13, 0]).is_err());

        // A set record must have something to bind and an animator to land on,
        // whichever order the two records come in.
        save.entities[0].extensions = vec![record(100), set_record(0)];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadAnimSet { row: 0 }),
            "the nil UUID binds nothing"
        );
        save.entities[0].extensions = vec![set_record(9)];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadAnimSet { row: 0 }),
            "no animator record in the row"
        );
        save.entities[0].extensions = vec![set_record(9), record(100)];
        assert!(save.validate().is_ok(), "the set may precede its animator");

        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![SavedExtension::SpriteAnchor(SavedAnchor {
            anchor: [f32::NAN, 0.5],
        })];
        assert_eq!(
            save.validate(),
            Err(SaveError::NonFinite {
                field: "SpriteAnchor"
            })
        );

        // A hostile length is refused while the list decodes, whatever the
        // surrounding body says about it.
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![record(100); MAX_SAVE_EXTENSIONS + 1];
        let oversized = postcard::to_stdvec(&save).expect("the body serializes");
        // The refusal is a decode failure and not the later validation: the
        // list never became a vector. (postcard keeps no custom text.)
        assert!(matches!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &oversized),
            Err(SaveError::Postcard(_))
        ));
    }

    #[test]
    fn a_sprite_anchor_round_trips_as_an_extension_record() {
        let mut source = saved_world();
        let entity = source.spawn_monster(70.0, 80.0);
        source
            .world_mut()
            .entity_mut(entity)
            .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));
        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let mut query = restored.world_mut().query::<&SpriteAnchor>();
        let anchors: Vec<[f32; 2]> = query
            .iter(restored.world())
            .map(|anchor| anchor.0.to_array())
            .collect();
        assert_eq!(anchors, vec![[0.5, 1.0]], "the anchor travels alone");
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps the extension record"
        );
    }

    #[test]
    fn a_collider_round_trips_as_an_extension_record() {
        let boxed = Collider {
            shape: ColliderShape::Aabb {
                half: Vec2::new(16.0, 120.0),
            },
            offset: Vec2::new(0.0, -4.0),
        };
        let circular = Collider {
            shape: ColliderShape::Circle { radius: 20.0 },
            offset: Vec2::new(3.0, 5.0),
        };
        let mut source = saved_world();
        let first = source.spawn_monster(70.0, 80.0);
        let second = source.spawn_monster(90.0, 80.0);
        source.world_mut().entity_mut(first).insert(boxed);
        source.world_mut().entity_mut(second).insert(circular);

        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let colliders: Vec<Collider> = {
            let mut query = restored.world_mut().query::<&Collider>();
            query.iter(restored.world()).copied().collect()
        };
        assert_eq!(colliders.len(), 2);
        assert!(colliders.contains(&boxed), "{colliders:?}");
        assert!(colliders.contains(&circular), "{colliders:?}");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the collider block hashes on both sides"
        );
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps both shape records"
        );
    }

    #[test]
    fn a_world_wrap_round_trips_as_an_extension_record() {
        let wrap = WorldWrap {
            width: 2000.0,
            height: 1200.0,
        };
        let mut source = saved_world();
        let entity = source.spawn_monster(70.0, 80.0);
        source.world_mut().entity_mut(entity).insert(wrap);
        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let wraps: Vec<WorldWrap> = {
            let mut query = restored.world_mut().query::<&WorldWrap>();
            query.iter(restored.world()).copied().collect()
        };
        assert_eq!(wraps, vec![wrap], "both extents travel");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the wrap block hashes on both sides"
        );
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps the wrap record"
        );
    }

    #[test]
    fn a_hostile_world_wrap_record_is_refused() {
        let wrap = |width: f32, height: f32| SavedExtension::WorldWrap(SavedWrap { width, height });
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![wrap(1280.0, 720.0)];
        assert!(save.validate().is_ok(), "a valid wrap is accepted");

        for (width, height) in [
            (f32::NAN, 720.0),
            (1280.0, f32::INFINITY),
            (f32::NEG_INFINITY, 720.0),
        ] {
            save.entities[0].extensions = vec![wrap(width, height)];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite { field: "WorldWrap" })
            );
        }
        for (width, height) in [(0.0, 720.0), (1280.0, 0.0), (-1.0, 720.0), (1280.0, -4.0)] {
            save.entities[0].extensions = vec![wrap(width, height)];
            assert_eq!(save.validate(), Err(SaveError::BadWorldWrap { row: 0 }));
        }
    }

    #[test]
    fn an_older_v2_body_without_a_world_wrap_record_still_loads() {
        let source = saved_world();
        let save = WorldSave::capture(&source).expect("the world captures");
        assert!(
            save.entities.iter().all(|row| row
                .extensions
                .iter()
                .all(|extension| !matches!(extension, SavedExtension::WorldWrap(_)))),
            "the fixture world carries no wrap record"
        );
        let body = postcard::to_stdvec(&save).expect("the body serializes");
        assert_eq!(
            body,
            source.save_body().expect("the world saves"),
            "a world without the component writes the same bytes as before"
        );
        let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body)
            .expect("a v2 body written before world wrap loads");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes")
        );
    }

    #[test]
    fn swarm_components_round_trip_as_extension_records() {
        let profile = SwarmProfile {
            speed: 120.0,
            health: 25.0,
            damage: 3.0,
            reach: 20.0,
            attack_ticks: 6,
            radius: 4.0,
            separation: 8.0,
            sight: 512.0,
            splash: 60.0,
            damage_type: 2,
            armor: 1,
            leak_damage: 1.5,
            leak_x: 340.0,
        };
        let member = SwarmMember {
            profile: 41,
            hp: 22.5,
            cooldown: 3,
        };
        let variant = SwarmVariant { base: 7 };
        let mut source = saved_world();
        let profiled = source.spawn_monster(70.0, 80.0);
        source.world_mut().entity_mut(profiled).insert(profile);
        let spawned = source.spawn_monster(90.0, 80.0);
        source
            .world_mut()
            .entity_mut(spawned)
            .insert((member, variant));

        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let profiles: Vec<SwarmProfile> = {
            let mut query = restored.world_mut().query::<&SwarmProfile>();
            query.iter(restored.world()).copied().collect()
        };
        let members: Vec<SwarmMember> = {
            let mut query = restored.world_mut().query::<&SwarmMember>();
            query.iter(restored.world()).copied().collect()
        };
        let variants: Vec<SwarmVariant> = {
            let mut query = restored.world_mut().query::<&SwarmVariant>();
            query.iter(restored.world()).copied().collect()
        };
        assert_eq!(profiles, vec![profile], "all thirteen fields travel");
        assert_eq!(members, vec![member], "the member record travels");
        assert_eq!(variants, vec![variant], "the variant record travels");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "all three swarm blocks hash on both sides"
        );
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps all three swarm records"
        );
    }

    #[test]
    fn swarm_status_records_round_trip_and_bad_slots_are_refused() {
        let status = |slots: [(u8, u32); 3]| {
            SavedExtension::SwarmStatus(SavedSwarmStatus {
                slots: slots.map(|(state, expires)| SavedSwarmStatusSlot { state, expires }),
            })
        };
        let member = SavedExtension::SwarmMember(SavedSwarmMember {
            profile: 1,
            hp: 10.0,
            cooldown: 0,
        });
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        let valid = status([(1, 5), (2, 9), (0, 0)]);
        save.entities[0].extensions = vec![valid.clone(), member.clone()];
        assert!(
            save.validate().is_ok(),
            "a used status beside a member is valid"
        );
        save.entities[0].extensions = vec![member.clone(), valid.clone()];
        assert!(
            save.validate().is_ok(),
            "the record order in the row does not matter"
        );

        let mut world = World::new();
        let entity = world.spawn_empty().id();
        save.entities[0].insert_components(&mut world, entity);
        assert_eq!(
            world.get::<SwarmStatus>(entity),
            Some(&SwarmStatus {
                slots: [
                    SwarmStatusSlot {
                        state: 1,
                        expires: 5,
                    },
                    SwarmStatusSlot {
                        state: 2,
                        expires: 9,
                    },
                    SwarmStatusSlot::EMPTY,
                ],
            })
        );

        save.entities[0].extensions = vec![valid];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadSwarmStatus { row: 0 }),
            "a status without a member record is refused"
        );
        for (label, bad) in [
            ("empty before used", [(0, 0), (1, 5), (0, 0)]),
            ("duplicate state", [(1, 5), (1, 9), (0, 0)]),
            ("all empty", [(0, 0), (0, 0), (0, 0)]),
        ] {
            save.entities[0].extensions = vec![member.clone(), status(bad)];
            assert_eq!(
                save.validate(),
                Err(SaveError::BadSwarmStatus { row: 0 }),
                "{label}"
            );
        }
        save.entities[0].extensions = vec![member.clone(), status([(1, 1), (2, 2), (3, 3)])];
        assert!(save.validate().is_ok(), "three distinct states are valid");
        let message = SaveError::BadSwarmStatus { row: 4 }.to_string();
        assert!(
            message.contains("row 4") && message.contains("swarm status"),
            "{message}"
        );
    }

    #[test]
    fn empty_status_slots_discard_stale_expires_on_load() {
        let member = SavedExtension::SwarmMember(SavedSwarmMember {
            profile: 1,
            hp: 10.0,
            cooldown: 0,
        });
        let status = SavedExtension::SwarmStatus(SavedSwarmStatus {
            slots: [
                SavedSwarmStatusSlot {
                    state: 1,
                    expires: 5,
                },
                SavedSwarmStatusSlot {
                    state: 0,
                    expires: 77,
                },
                SavedSwarmStatusSlot {
                    state: 0,
                    expires: 99,
                },
            ],
        });
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![member, status];
        assert!(
            save.validate().is_ok(),
            "trailing empty slots may carry stale wire expires"
        );
        let mut world = World::new();
        let entity = world.spawn_empty().id();
        save.entities[0].insert_components(&mut world, entity);
        assert_eq!(
            world.get::<SwarmStatus>(entity),
            Some(&SwarmStatus {
                slots: [
                    SwarmStatusSlot {
                        state: 1,
                        expires: 5,
                    },
                    SwarmStatusSlot::EMPTY,
                    SwarmStatusSlot::EMPTY,
                ],
            }),
            "empty slots normalize to EMPTY and drop their stale expires"
        );
    }

    #[test]
    fn a_hostile_swarm_record_is_refused() {
        let profile = |profile: SavedSwarmProfile| SavedExtension::SwarmProfile(profile);
        let valid = SavedSwarmProfile {
            speed: 60.0,
            health: 10.0,
            damage: 1.0,
            reach: 16.0,
            attack_ticks: 10,
            radius: 8.0,
            separation: 16.0,
            sight: 256.0,
        };
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![profile(valid)];
        assert!(save.validate().is_ok(), "a valid profile is accepted");

        let non_finite: [fn(&mut SavedSwarmProfile); 7] = [
            |p| p.speed = f32::NAN,
            |p| p.health = f32::INFINITY,
            |p| p.damage = f32::NEG_INFINITY,
            |p| p.reach = f32::NAN,
            |p| p.radius = f32::INFINITY,
            |p| p.separation = f32::NAN,
            |p| p.sight = f32::NEG_INFINITY,
        ];
        for mutate in non_finite {
            let mut bad = valid;
            mutate(&mut bad);
            save.entities[0].extensions = vec![profile(bad)];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite {
                    field: "SwarmProfile"
                })
            );
        }
        let out_of_range: [fn(&mut SavedSwarmProfile); 13] = [
            |p| p.speed = -1.0,
            |p| p.speed = 2001.0,
            |p| p.health = 0.0,
            |p| p.health = 10_000_001.0,
            |p| p.damage = -1.0,
            |p| p.reach = 1025.0,
            |p| p.attack_ticks = 0,
            |p| p.attack_ticks = 65_536,
            |p| p.radius = 0.0,
            |p| p.radius = 65.0,
            |p| p.separation = 257.0,
            |p| p.sight = 0.0,
            |p| p.sight = 1025.0,
        ];
        for mutate in out_of_range {
            let mut bad = valid;
            mutate(&mut bad);
            save.entities[0].extensions = vec![profile(bad)];
            assert_eq!(save.validate(), Err(SaveError::BadSwarmProfile { row: 0 }));
        }

        let member = |profile: u64, hp: f32, cooldown: u16| {
            SavedExtension::SwarmMember(SavedSwarmMember {
                profile,
                hp,
                cooldown,
            })
        };
        save.entities[0].extensions = vec![member(3, 10.0, 0)];
        assert!(save.validate().is_ok(), "a valid member is accepted");
        save.entities[0].extensions = vec![member(3, 0.0, 7)];
        assert!(
            save.validate().is_ok(),
            "a marked corpse is a valid member state"
        );
        for hp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            save.entities[0].extensions = vec![member(3, hp, 0)];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite {
                    field: "SwarmMember"
                })
            );
        }

        let tally = |kills: [u64; 2], deaths: [u64; 2], leaks: [u64; 2], damage: [f64; 2]| {
            SavedExtension::SwarmTally(SavedSwarmTally {
                kills,
                deaths,
                leaks,
                damage,
            })
        };
        save.entities[0].extensions = vec![tally([1, 2], [3, 4], [5, 6], [7.0, 8.0])];
        assert!(save.validate().is_ok(), "a valid tally is accepted");
        save.entities[0].extensions = vec![tally([9, 10], [11, 12], [13, 14], [0.0, -0.0])];
        assert!(
            save.validate().is_ok(),
            "negative zero damage is not a negative value"
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for slot in 0..2 {
                let mut damage = [1.0, 2.0];
                damage[slot] = bad;
                save.entities[0].extensions = vec![tally([0, 0], [0, 0], [0, 0], damage)];
                assert_eq!(
                    save.validate(),
                    Err(SaveError::NonFinite {
                        field: "SwarmTally"
                    })
                );
            }
        }
        for bad in [-1.0, -0.001, -10_000.0] {
            for slot in 0..2 {
                let mut damage = [1.0, 2.0];
                damage[slot] = bad;
                save.entities[0].extensions = vec![tally([0, 0], [0, 0], [0, 0], damage)];
                assert_eq!(save.validate(), Err(SaveError::BadSwarmTally { row: 0 }));
            }
        }
        let message = SaveError::BadSwarmTally { row: 4 }.to_string();
        assert!(
            message.contains("row 4") && message.contains("negative"),
            "{message}"
        );
    }

    #[test]
    fn a_hostile_swarm_combat_record_is_refused() {
        let profile = |profile: SavedSwarmProfile| SavedExtension::SwarmProfile(profile);
        let combat = |combat: SavedSwarmCombat| SavedExtension::SwarmCombat(combat);
        let valid_profile = SavedSwarmProfile {
            speed: 60.0,
            health: 10.0,
            damage: 1.0,
            reach: 16.0,
            attack_ticks: 10,
            radius: 8.0,
            separation: 16.0,
            sight: 256.0,
        };
        let valid_combat = SavedSwarmCombat {
            splash: 60.0,
            damage_type: 2,
            armor: 1,
            leak_damage: 1.0,
            leak_x: 340.0,
        };
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;
        save.entities[0].extensions = vec![profile(valid_profile), combat(valid_combat)];
        assert!(
            save.validate().is_ok(),
            "a paired combat record is accepted"
        );
        save.entities[0].extensions = vec![combat(valid_combat), profile(valid_profile)];
        assert!(
            save.validate().is_ok(),
            "the combat record may precede its profile"
        );

        for mutate in [
            |c: &mut SavedSwarmCombat| c.splash = f32::NAN,
            |c: &mut SavedSwarmCombat| c.leak_damage = f32::INFINITY,
            |c: &mut SavedSwarmCombat| c.leak_x = f32::NEG_INFINITY,
        ] {
            let mut bad = valid_combat;
            mutate(&mut bad);
            save.entities[0].extensions = vec![profile(valid_profile), combat(bad)];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite {
                    field: "SwarmCombat"
                })
            );
        }

        for mutate in [
            |c: &mut SavedSwarmCombat| c.splash = -1.0,
            |c: &mut SavedSwarmCombat| c.splash = 129.0,
            |c: &mut SavedSwarmCombat| c.damage_type = 4,
            |c: &mut SavedSwarmCombat| c.armor = 4,
            |c: &mut SavedSwarmCombat| c.leak_damage = -1.0,
            |c: &mut SavedSwarmCombat| c.leak_damage = 1_000_001.0,
            |c: &mut SavedSwarmCombat| c.leak_x = -1_000_001.0,
            |c: &mut SavedSwarmCombat| c.leak_x = 1_000_001.0,
        ] {
            let mut bad = valid_combat;
            mutate(&mut bad);
            save.entities[0].extensions = vec![profile(valid_profile), combat(bad)];
            assert_eq!(save.validate(), Err(SaveError::BadSwarmCombat { row: 0 }));
        }

        save.entities[0].extensions = vec![combat(valid_combat)];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadSwarmCombat { row: 0 }),
            "a combat record without a profile in the same row is refused"
        );

        // Order never loses the merge: the combat fields land on the profile
        // whichever record comes first.
        for extensions in [
            vec![profile(valid_profile), combat(valid_combat)],
            vec![combat(valid_combat), profile(valid_profile)],
        ] {
            let mut save_row = row(Some(0), vec![]);
            save_row.extensions = extensions;
            let mut world = World::new();
            let entity = world.spawn_empty().id();
            save_row.insert_components(&mut world, entity);
            let restored = *world
                .get::<SwarmProfile>(entity)
                .expect("the row carries the merged profile");
            assert_eq!(restored.speed, 60.0);
            assert_eq!(restored.splash, valid_combat.splash);
            assert_eq!(restored.damage_type, valid_combat.damage_type);
            assert_eq!(restored.armor, valid_combat.armor);
            assert_eq!(restored.leak_damage, valid_combat.leak_damage);
            assert_eq!(restored.leak_x, valid_combat.leak_x);
        }
    }

    #[test]
    fn a_sprite_color_round_trips_as_an_extension_record() {
        let color = SpriteColor {
            r: 12,
            g: 200,
            b: 3,
            a: 128,
        };
        let mut source = saved_world();
        let entity = source.spawn_monster(70.0, 80.0);
        source.world_mut().entity_mut(entity).insert(color);
        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let colors: Vec<SpriteColor> = {
            let mut query = restored.world_mut().query::<&SpriteColor>();
            query.iter(restored.world()).copied().collect()
        };
        assert_eq!(colors, vec![color], "all four channels travel");
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the color block hashes on both sides"
        );
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps the color record"
        );
    }

    #[test]
    fn a_hostile_collider_record_is_refused() {
        let collider = |collider: SavedCollider| SavedExtension::Collider(collider);
        let boxed = |half: [f32; 2], offset: [f32; 2]| SavedCollider::Aabb { half, offset };
        let circular = |radius: f32, offset: [f32; 2]| SavedCollider::Circle { radius, offset };

        let mut save = empty_save();
        save.entities = vec![row(Some(0), Vec::new())];
        save.head.next_serial = 1;

        save.entities[0].extensions = vec![collider(boxed([8.0, 8.0], [1.0, -1.0]))];
        assert!(save.validate().is_ok(), "a valid box is accepted");
        save.entities[0].extensions = vec![collider(circular(4.0, [0.0, 0.0]))];
        assert!(save.validate().is_ok(), "a valid circle is accepted");

        for half in [[f32::NAN, 8.0], [8.0, f32::INFINITY]] {
            save.entities[0].extensions = vec![collider(boxed(half, [0.0, 0.0]))];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite { field: "Collider" })
            );
        }
        for offset in [[f32::NAN, 0.0], [0.0, f32::INFINITY]] {
            save.entities[0].extensions = vec![collider(boxed([8.0, 8.0], offset))];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite { field: "Collider" })
            );
        }
        for half in [[0.0, 8.0], [8.0, -1.0]] {
            save.entities[0].extensions = vec![collider(boxed(half, [0.0, 0.0]))];
            assert_eq!(save.validate(), Err(SaveError::BadCollider { row: 0 }));
        }
        for radius in [0.0, -2.0] {
            save.entities[0].extensions = vec![collider(circular(radius, [0.0, 0.0]))];
            assert_eq!(save.validate(), Err(SaveError::BadCollider { row: 0 }));
        }
        save.entities[0].extensions = vec![collider(circular(f32::NAN, [0.0, 0.0]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::NonFinite { field: "Collider" })
        );
    }

    #[test]
    fn a_user_component_round_trips_and_keeps_running_the_same_way() {
        let mut source = saved_world();
        let keyed = source.spawn_monster(70.0, 80.0);
        source.world_mut().entity_mut(keyed).insert(UserFields {
            entries: BTreeMap::from([(
                "hero".into(),
                BTreeMap::from([
                    ("score".into(), UserValue::Number(-0.0)),
                    ("muted".into(), UserValue::Bool(true)),
                    ("title".into(), UserValue::String("run".into())),
                ]),
            )]),
        });
        let parent = source.spawn_player(0.0, 0.0);
        source.world_mut().spawn((
            ChildOf(parent),
            UserFields {
                entries: BTreeMap::from([(
                    "loot".into(),
                    BTreeMap::from([("value".into(), UserValue::Number(10.0))]),
                )]),
            },
        ));

        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        assert_eq!(
            state_hash(source.world()).expect("the source hashes"),
            state_hash(restored.world()).expect("the restored world hashes"),
            "the user component block hashes on both sides"
        );

        let mut hero_checked = false;
        let mut loot_checked = false;
        for entity in restored.world().iter_entities() {
            if let Some(fields) = entity.get::<UserFields>() {
                if let Some(hero) = fields.entries.get("hero") {
                    assert!(
                        matches!(&hero["score"], UserValue::Number(value) if *value == 0.0 && !value.is_sign_negative()),
                        "-0 travels as +0"
                    );
                    assert_eq!(hero["muted"], UserValue::Bool(true));
                    assert_eq!(hero["title"], UserValue::String("run".into()));
                    hero_checked = true;
                }
                if let Some(loot) = fields.entries.get("loot") {
                    assert_eq!(loot["value"], UserValue::Number(10.0));
                    loot_checked = true;
                }
            }
        }
        assert!(hero_checked, "the keyed entity's user component survives");
        assert!(loot_checked, "the serial-less child's component survives");
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save is byte-identical"
        );

        // A restored world and the uninterrupted one stay in step.
        for _ in 0..5 {
            source.tick(1.0 / 60.0);
            restored.tick(1.0 / 60.0);
        }
        assert_eq!(
            state_hash(source.world()).expect("the running source hashes"),
            state_hash(restored.world()).expect("the running copy hashes"),
            "a restored run continues with the same state"
        );
    }

    #[test]
    fn a_hostile_user_component_record_is_refused() {
        let record = |schemas: BTreeMap<String, BTreeMap<String, SavedUserValue>>| {
            SavedExtension::UserFields(SavedUserFields { schemas })
        };
        let mut save = empty_save();
        save.entities = vec![row(Some(0), vec![])];
        save.head.next_serial = 1;

        save.entities[0].extensions = vec![record(BTreeMap::from([(
            "hero".to_owned(),
            BTreeMap::from([("score".to_owned(), SavedUserValue::Number(1.0))]),
        )]))];
        assert!(save.validate().is_ok(), "a valid record is accepted");

        let many = (0..=MAX_ENTITY_SCHEMAS)
            .map(|index| (format!("s{index}"), BTreeMap::new()))
            .collect();
        save.entities[0].extensions = vec![record(many)];
        assert_eq!(
            save.validate(),
            Err(SaveError::TooManyUserSchemas {
                row: 0,
                count: MAX_ENTITY_SCHEMAS + 1,
                limit: MAX_ENTITY_SCHEMAS,
            })
        );

        let wide = (0..=MAX_USER_FIELDS)
            .map(|index| (format!("f{index}"), SavedUserValue::Number(0.0)))
            .collect();
        save.entities[0].extensions = vec![record(BTreeMap::from([("hero".to_owned(), wide)]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::TooManyUserFields {
                row: 0,
                count: MAX_USER_FIELDS + 1,
                limit: MAX_USER_FIELDS,
            })
        );

        save.entities[0].extensions =
            vec![record(BTreeMap::from([(String::new(), BTreeMap::new())]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadUserName { row: 0, bytes: 0 })
        );
        let long_name = "s".repeat(MAX_USER_NAME_BYTES + 1);
        save.entities[0].extensions = vec![record(BTreeMap::from([(
            long_name.clone(),
            BTreeMap::new(),
        )]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadUserName {
                row: 0,
                bytes: long_name.len(),
            })
        );
        save.entities[0].extensions = vec![record(BTreeMap::from([(
            "hero".to_owned(),
            BTreeMap::from([(long_name.clone(), SavedUserValue::Bool(true))]),
        )]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadUserName {
                row: 0,
                bytes: long_name.len(),
            })
        );

        for number in [f64::NAN, f64::INFINITY] {
            save.entities[0].extensions = vec![record(BTreeMap::from([(
                "hero".to_owned(),
                BTreeMap::from([("score".to_owned(), SavedUserValue::Number(number))]),
            )]))];
            assert_eq!(
                save.validate(),
                Err(SaveError::NonFinite {
                    field: "UserFields"
                })
            );
        }

        let long_string = "x".repeat(MAX_USER_STRING_BYTES + 1);
        save.entities[0].extensions = vec![record(BTreeMap::from([(
            "hero".to_owned(),
            BTreeMap::from([(
                "title".to_owned(),
                SavedUserValue::String(long_string.clone()),
            )]),
        )]))];
        assert_eq!(
            save.validate(),
            Err(SaveError::BadUserString {
                row: 0,
                bytes: long_string.len(),
            })
        );
    }

    #[test]
    fn a_set_binding_rides_in_its_own_record() {
        let clip = AssetGuid::from_u128(4);
        let set = AssetGuid::from_u128(0x5E7);
        let mut source = saved_world();
        let entity = source.spawn_monster(70.0, 80.0);
        source
            .world_mut()
            .entity_mut(entity)
            .insert(Animator::start(clip));

        // Unbound, the row carries the animator record and nothing beside it:
        // a body written before sets existed has exactly this shape.
        let capture = WorldSave::capture(&source).expect("the world captures");
        let row = capture
            .entities
            .iter()
            .find(|row| {
                row.extensions
                    .iter()
                    .any(|e| matches!(e, SavedExtension::Animator(_)))
            })
            .expect("the animator's row");
        assert_eq!(row.extensions.len(), 1, "no binding, no set record");

        source
            .world_mut()
            .entity_mut(entity)
            .get_mut::<Animator>()
            .expect("the animator")
            .set = set;
        let body = source.save_body().expect("the world saves");
        let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let animators: Vec<Animator> = {
            let mut query = restored.world_mut().query::<&Animator>();
            query.iter(restored.world()).copied().collect()
        };
        assert_eq!(
            animators,
            vec![Animator {
                set,
                ..Animator::start(clip)
            }],
            "the binding lands on the animator it was saved with"
        );
        assert_eq!(
            state_hash(restored.world()).expect("the restored world hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the binding is hashed on both sides"
        );
        assert_eq!(
            restored.save_body().expect("the restored world saves"),
            body,
            "save -> load -> save keeps the record"
        );
    }

    #[test]
    fn a_v1_body_loads_and_a_body_never_reads_as_the_other_version() {
        let source = saved_world();
        let body = source.save_body().expect("the world saves");
        let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
        let source_digest = state_hash(source.world()).expect("the source hashes");

        // The same world as version 1 wrote it: rows without the record list.
        let save = WorldSave::capture(&source).expect("the world captures");
        let v1 = postcard::to_stdvec(&WorldSaveV1 {
            head: save.head,
            entities: save
                .entities
                .into_iter()
                .map(|row| SavedEntityV1 {
                    parts: row.parts,
                    children: row.children,
                })
                .collect(),
        })
        .expect("the v1 body serializes");
        assert_eq!(
            body.len() - v1.len(),
            audited_rows(restored.world())
                .expect("the restored world audits")
                .len(),
            "v2 adds exactly one byte per row: the empty record list"
        );
        let migrated = EngineWorld::load_body(WORLD_SAVE_VERSION_V1, &v1).expect("v1 loads");
        assert_eq!(
            state_hash(migrated.world()).expect("the migrated world hashes"),
            source_digest,
            "a v1 digest was taken under the same hash format and still verifies"
        );
        assert_eq!(
            migrated.save_body().expect("the migrated world saves"),
            body,
            "a migrated world saves as v2 with no change but the record lists"
        );
        for (version, bytes) in [
            (WORLD_SAVE_VERSION, v1.as_slice()),
            (WORLD_SAVE_VERSION_V1, body.as_slice()),
        ] {
            assert!(
                matches!(
                    EngineWorld::load_body(version, bytes),
                    Err(SaveError::Postcard(_)) | Err(SaveError::DigestMismatch { .. })
                ),
                "version {version} must not read a body of the other version"
            );
        }
        assert_eq!(
            EngineWorld::load_body(WORLD_SAVE_VERSION + 1, &body).err(),
            Some(SaveError::UnsupportedVersion {
                version: WORLD_SAVE_VERSION + 1
            })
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
        save.head.state_digest ^= 1;
        let tampered = postcard::to_stdvec(&save).expect("the tampered body serializes");
        assert!(matches!(
            EngineWorld::load_body(WORLD_SAVE_VERSION, &tampered),
            Err(SaveError::DigestMismatch { .. })
        ));
    }

    fn saved_container() -> (Vec<u8>, StateDigest) {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let bytes = pack_save(&body, script, None).expect("the container packs");
        (bytes, script)
    }

    #[test]
    fn a_saved_container_round_trips_its_body_and_digest() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let bytes = pack_save(&body, script, None).expect("the container packs");
        assert_eq!(
            pack_save(&body, script, None).expect("the container packs twice"),
            bytes,
            "two packs of one body are byte-identical"
        );

        let container = unpack_save(&bytes).expect("the container unpacks");
        assert_eq!(container.version, WORLD_SAVE_VERSION);
        assert_eq!(container.body, body);
        assert_eq!(container.script, script);
        assert_eq!(
            container.tables, None,
            "a two-block container has no tables"
        );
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

    #[test]
    fn a_none_table_digest_packs_byte_identical_to_the_two_block_container() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let old = encode(
            &[
                Block {
                    block_type: WORLD_SAVE_BLOCK_TYPE,
                    version: WORLD_SAVE_VERSION,
                    body: body.clone(),
                },
                block(SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, &script.0)
                    .expect("the script digest block builds"),
            ],
            SAVE_ZSTD_LEVEL,
        )
        .expect("the old two-block container encodes");
        let packed = pack_save(&body, script, None).expect("the container packs");
        assert_eq!(packed, old, "no tables writes the same bytes as before");
        assert_eq!(
            unpack_save(&old).expect("the old form unpacks").tables,
            None
        );
    }

    #[test]
    fn a_table_digest_block_round_trips() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("function update(dt) {}");
        let tables = crate::data::table_entries_digest(std::iter::once(("data/demo.asset", "raw")));
        let bytes = pack_save(&body, script, Some(tables)).expect("the container packs");
        assert_eq!(
            pack_save(&body, script, Some(tables)).expect("the container packs twice"),
            bytes,
            "the same inputs give the same bytes"
        );
        let container = unpack_save(&bytes).expect("the container unpacks");
        assert_eq!(container.version, WORLD_SAVE_VERSION);
        assert_eq!(container.body, body);
        assert_eq!(container.script, script);
        assert_eq!(container.tables, Some(tables));
    }

    #[test]
    fn a_duplicate_newer_or_malformed_table_block_is_refused() {
        let body = saved_world().save_body().expect("the world saves");
        let script = script_digest("src");
        let tables = crate::data::empty_table_digest();
        let world = Block {
            block_type: WORLD_SAVE_BLOCK_TYPE,
            version: WORLD_SAVE_VERSION,
            body,
        };
        let script_block = block(SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, &script.0)
            .expect("the script block builds");
        let table_block = block(TABLE_DIGEST_BLOCK_TYPE, TABLE_DIGEST_VERSION, &tables.0)
            .expect("the table block builds");
        let encoded = |blocks: &[Block]| encode(blocks, SAVE_ZSTD_LEVEL).expect("encodes");

        assert!(
            matches!(
                unpack_save(&encoded(&[
                    world.clone(),
                    script_block.clone(),
                    table_block.clone(),
                    table_block,
                ])),
                Err(SaveError::Container(_))
            ),
            "two table digest blocks must be refused"
        );

        let newer = block(TABLE_DIGEST_BLOCK_TYPE, TABLE_DIGEST_VERSION + 1, &tables.0)
            .expect("the newer table block builds");
        assert!(
            matches!(
                unpack_save(&encoded(&[world.clone(), script_block.clone(), newer])),
                Err(SaveError::Container(_))
            ),
            "a table digest block of another version must be refused"
        );

        let short = Block {
            block_type: TABLE_DIGEST_BLOCK_TYPE,
            version: TABLE_DIGEST_VERSION,
            body: Vec::new(),
        };
        assert!(
            matches!(
                unpack_save(&encoded(&[world, script_block, short])),
                Err(SaveError::Container(_))
            ),
            "a malformed table digest block must be refused without panicking"
        );
    }

    #[test]
    fn save_rejects_bad_tilemap_and_layer_records() {
        let row_with = |extensions: Vec<SavedExtension>| {
            let mut row = row(Some(1), Vec::new());
            row.extensions = extensions;
            row
        };
        let cases: Vec<SavedEntity> = vec![
            row_with(vec![SavedExtension::Tilemap(SavedTilemap {
                width: 0,
                height: 4,
                tile_size: 16,
            })]),
            row_with(vec![SavedExtension::Tilemap(SavedTilemap {
                width: 4,
                height: 4,
                tile_size: 2,
            })]),
            row_with(vec![SavedExtension::TileLayer(SavedTileLayer {
                tileset: "not-a-guid".to_owned(),
                collision: true,
            })]),
            row_with(vec![SavedExtension::TileCells(SavedTileCells {
                cells: vec![1, 2],
            })]),
            row_with(vec![
                SavedExtension::TileLayer(SavedTileLayer {
                    tileset: AssetGuid::nil().to_string(),
                    collision: true,
                }),
                SavedExtension::TileCells(SavedTileCells {
                    cells: vec![MAX_TILE_KEY + 1],
                }),
            ]),
            row_with(vec![SavedExtension::CollisionCells(SavedCollisionCells {
                cells: vec![1],
            })]),
        ];
        for row in cases {
            let mut save = empty_save();
            save.entities.push(row);
            save.head.next_serial = 2;
            assert_eq!(
                save.validate(),
                Err(SaveError::BadTileLayer { row: 0 }),
                "a damaged tile record is refused"
            );
        }
        let terrain_cases: Vec<SavedEntity> = vec![
            row_with(vec![SavedExtension::TerrainLayer(SavedTerrainLayer {
                tileset: "not-a-guid".to_owned(),
                collision: true,
            })]),
            row_with(vec![SavedExtension::TerrainCells(SavedTerrainCells {
                cells: vec![1, 2],
            })]),
        ];
        for row in terrain_cases {
            let mut save = empty_save();
            save.entities.push(row);
            save.head.next_serial = 2;
            assert_eq!(
                save.validate(),
                Err(SaveError::BadTerrainLayer { row: 0 }),
                "a damaged terrain record is refused"
            );
        }
    }
}
