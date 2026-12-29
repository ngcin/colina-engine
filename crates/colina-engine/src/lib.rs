//! colina engine core.
//!
//! Layering rules (enforced by crate boundaries):
//! - `engine` depends on nothing above it (pure ECS + scenes + script API trait).
//! - `binding` depends on `engine` only.
//! - downstream hosts (runtime, tooling) depend on `engine` + `binding`.

pub use bevy_ecs::entity::Entity;

pub mod anim;
pub mod assets;
pub mod audio;
pub mod boot_scene;
pub mod camera;
pub mod collision;
pub mod color;
pub mod component;
pub mod components;
pub mod data;
pub mod det;
pub mod edit;
pub mod fx;
pub mod identity;
pub mod input;
pub mod inspect;
pub mod layers;
pub mod ordering;
pub mod pick;
pub mod play;
pub mod prefabs;
pub mod rng;
pub mod save;
pub mod scale;
pub mod scene;
pub mod scene_export;
pub mod scene_runtime;
pub mod script;
pub mod script_state;
pub mod sim;
pub mod sim_order;
pub mod snapshot;
pub mod soa;
pub mod state_hash;
pub mod stats;
pub mod swarm;
pub mod terrain;
pub mod text;
pub mod tile_plane;
pub mod transform;
pub mod ui;
pub mod user;
pub mod world;

pub use anim::{
    animate, sample, slots_at, AnimSetDef, AnimSetTable, Animator, ClipDef, ClipTable, LoopMode,
    MAX_ANIM_SPEED, TICK_HZ,
};
pub use assets::{SpriteKeyTable, SpriteTexture, TextureBinding, TextureSlots};
pub use audio::{
    AudioBus, AudioCommand, AudioCommands, AudioPlayOptions, AUDIO_DEFAULT_PITCH,
    AUDIO_DEFAULT_VOLUME, AUDIO_MAX_PITCH, AUDIO_MIN_PITCH, AUDIO_QUEUE_CAPACITY,
    MAX_AUDIO_PATH_BYTES,
};
pub use boot_scene::BOOT_SCENE;
pub use camera::{Camera2d, CameraTarget, Fit, Framing, Rect};
pub use collision::{CollisionError, CollisionMeters, MAX_COLLISION_CELLS, MAX_COLLISION_PAIRS};
pub use component::{
    ComponentCategory, ComponentDescriptor, ComponentError, ComponentRegistry, FieldKind,
    FieldSchema, FieldValue, InsertFn, ReadFn, RemoveFn, WriteFn,
};
pub use components::{
    Collider, ColliderShape, EntityKind, OverlayQuad, SpriteColor, SwarmMember, SwarmProfile,
    SwarmStatus, SwarmStatusSlot, SwarmTally, SwarmVariant, UserFields, UserValue, WorldWrap,
};
pub use data::{
    empty_table_digest, table_entries_digest, DataColumn, DataColumnType, DataRow, DataTable,
    DataValue, TableStore, TerrainEntry, TerrainTileRef, TileSetEntry, TileSetSourceEntry,
    TileSetStore, TABLE_FORMAT, TABLE_VERSION,
};
pub use det::{
    engine_10k, engine_anim, spawn_hierarchy, Checkpoint, Hierarchy, DET_SEED,
    ENGINE_10K_CHECKPOINTS, ENGINE_10K_MONSTERS, ENGINE_ANIM_CHECKPOINTS, ENGINE_ANIM_ENTITIES,
};
pub use edit::{spawn_prefab, EditError, NewNode};
pub use fx::{
    validate_burst, FxBurst, FxBurstOptions, FxCommands, ParticleCols, FX_BURST_CAPACITY,
    FX_DEFAULT_COUNT, FX_DEFAULT_LIFE, FX_DEFAULT_SIZE, FX_DEFAULT_SPEED, FX_MAX_COUNT,
    FX_MAX_LIFE, FX_MAX_SIZE, FX_MAX_SPEED,
};
pub use identity::{
    AssetGuid, AuthoringId, EntityHandle, EntityId, OrderSerial, OrderSerialAllocator,
};
pub use input::{InputState, MAX_HELD_KEYS, MAX_KEY_BYTES, MAX_VELOCITY_BATCH};
pub use inspect::{
    ComponentInfo, ComponentValues, FieldInfo, HandleKind, LoadError, LoadReport, NodePrefab,
    NodePrefabRole, NodeRow, NodeTable, QuadPayload, SnapshotPayload,
};
pub use ordering::{build_render_index, RenderKey, RenderOrder};
pub use pick::{handle_of, EntitySnapshot, SpriteQuad};
pub use play::{
    enter_warnings, play_enter_json, play_exit_json, play_failure_json, reconcile_play_exit,
    PlayEnter, PlayExit, PlayFailure, PLAY_ENTITY_SOFT_LIMIT,
};
pub use rng::{
    mix, splitmix64_out, to_u32, to_unit_f32, to_unit_f64, RngDomain, SimRng, SimTick,
    DEFAULT_SEED, GAMMA,
};
pub use save::{
    pack_save, script_digest, unpack_save, SaveContainer, SaveError, MAX_SAVE_BODY_BYTES,
    MAX_SAVE_ENTITIES, SCRIPT_DIGEST_BLOCK_TYPE, SCRIPT_DIGEST_VERSION, TABLE_DIGEST_BLOCK_TYPE,
    TABLE_DIGEST_VERSION, WORLD_SAVE_BLOCK_TYPE, WORLD_SAVE_VERSION, WORLD_SAVE_VERSION_V1,
};
pub use scale::{QuadCols, ScaleCols, SwarmBar, SwarmBarScratch};
pub use scene::{
    ensure_prefab_entry, prefab_library, prefab_text, variant_prefab_text, AddedComponent,
    PrefabEntryStatus, PrefabLibrary, PrefabLibraryEntry, PrefabRef, PrefabStore, PropertyOverride,
    RemovedComponent, ResolvedNode, ResolvedScene, SceneError, SceneFile, SceneKind, SceneNode,
    SceneStore, SceneTree, SceneWarning, TreeNode, SCENE_FORMAT, SCENE_VERSION,
};
pub use scene_export::{
    apply_overrides_to_prefab, compute_instance_overrides, export_scene_file,
    export_scene_file_with_deleted, instance_override_leaves, is_prefab_node_locked, ApplyLeaf,
    EntityPrefabState, OverrideLeaf, PrefabMergeReport, PrefabOverrideRow,
};
pub use scene_runtime::{
    apply_property_override, is_prefab_component_locked, is_prefab_internal,
    PrefabRemovedComponents, SceneAsset, SceneLoadReport, SceneNodeMeta, SpawnedScene,
};
pub use script::{
    ScriptApi, ScriptEvent, ScriptEvents, SpriteFlashTable, SwarmProfileStats, SwarmStats,
    MAX_SPRITE_FLASH_SECONDS,
};
pub use script_state::{
    ScriptState, StateError, StateField, StateKind, StateValue, MAX_DECLARE_BYTES, MAX_FIELDS,
    MAX_NAME_BYTES, MAX_STRING_BYTES, SCRIPT_STATE_FORMAT,
};
pub use sim_order::{
    audit_schedule, Sim, SimOrderReport, SimOrderViolation, SystemPin, SIM_SYSTEM_NAMES,
};
pub use soa::{BindingsDirty, Refresh, SpriteCols, SpriteSoa, StructureRev};
pub use state_hash::{
    entity_hashes, state_hash, EntityHash, StateDigest, StateHashError, StateHasher,
    STATE_HASH_FORMAT,
};
pub use stats::{GpuCounts, StatsPayload};
pub use swarm::{
    SwarmDensest, SwarmEvent, SwarmEventKind, SwarmEventLog, SwarmEventPage, SwarmEventRecord,
    SwarmEvents, SwarmFilter, SwarmHeal, SwarmHit, SwarmMeters, SwarmProfileOverrides,
    SwarmProfileValues, SwarmQuery, SwarmScratch, SwarmStatusDefs, SwarmStatusValues,
    SwarmTeamLive, MAX_SWARM_CIRCLES, MAX_SWARM_SPAWN, MAX_SWARM_VARIANTS, SWARM_CELL,
    SWARM_EVENT_CAPACITY,
};
pub use terrain::{derive_tiles, DerivedTile, TerrainIndex};
pub use text::{TextCols, TextQuad, MAX_LABEL_TEXT_BYTES};
pub use tile_plane::{
    TileChunk, TileCols, TileMeters, TileQuad, TileSoa, TILE_CHUNK_BUDGET, TILE_ROW_FLAG,
    TILE_ROW_MASK,
};
pub use transform::{
    global_of, propagate_transforms, reparent_preserving_world, set_world_position,
    GlobalTransform, LocalTransform, TransformError,
};
pub use ui::{
    UiCols, UiCommand, UiCommands, UiEdit, UiEvents, UiHover, UiOp, UiPointerEvent, UiPointerKind,
    UiQuad, UiScroll, UiTexture,
};
pub use user::{
    UserFieldSchema, UserSchema, UserSchemas, MAX_ENTITY_SCHEMAS, MAX_USER_DECLARE_BYTES,
    MAX_USER_FIELDS, MAX_USER_NAME_BYTES, MAX_USER_SCHEMAS, MAX_USER_STRING_BYTES,
};
pub use world::{EngineWorld, LocalIdAllocator, SpawnCounter, UiViewport};
