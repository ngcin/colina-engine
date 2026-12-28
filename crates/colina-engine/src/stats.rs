//! Host statistics payload: simulation counters plus the GPU resource ledger.
//!
//! Counters are `f64` because they cross to a host as JavaScript numbers; the
//! only 64-bit integer a payload carries is [`crate::EntityId`], which widens
//! to a `bigint`.

use schemars::JsonSchema;
use serde::Serialize;
use ts_rs::TS;

/// Live GPU objects the renderer owns, one counter per wgpu object kind.
///
/// Counts are taken before a play session starts and after it ends; the two
/// readings must match, so a leaked or duplicated object is visible without a
/// GPU profiler.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
pub struct GpuCounts {
    pub buffers: u32,
    pub bind_groups: u32,
    pub bind_group_layouts: u32,
    pub pipeline_layouts: u32,
    pub render_pipelines: u32,
    pub shader_modules: u32,
    pub textures: u32,
    pub texture_views: u32,
    pub samplers: u32,
}

/// One host statistics snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema, TS)]
pub struct StatsPayload {
    pub entities: f64,
    pub monsters: f64,
    pub players: f64,
    pub sprites: f64,
    /// Sprites the last drawn frame kept after view culling (display data; not
    /// part of the world hash).
    pub visible: f64,
    pub structure: f64,
    pub script_available: bool,
    pub elapsed: f32,
    pub frames: f64,
    pub paused: bool,
    /// Whether the world is a play-session snapshot rather than authored state.
    pub playing: bool,
    pub frame_ms: f64,
    pub script_errors: u32,
    pub fuse_tripped: bool,
    pub script_error: Option<String>,
    /// Native calls addressed at one entity in the last host frame.
    pub script_entity_calls: f64,
    /// Wall time inside user script callbacks in the last host frame.
    pub script_frame_ms: f64,
    /// QuickJS allocator calls in the last host frame.
    pub script_allocs: f64,
    /// Collision query meters for the last host frame (display data; not part of the world hash).
    pub collision_queries: f64,
    pub collision_pair_tests: f64,
    pub collision_ms: f64,
    /// Particles the running pool holds this frame (display data; not part of the world hash).
    pub particles_alive: u32,
    /// Particles dropped this session by the pool cap or a full burst queue.
    pub particles_dropped: u32,
    /// Swarm members alive after the latest beat (display data; not part of
    /// the world hash).
    pub swarm_live: u32,
    /// Swarm members whose profile did not resolve after the latest beat.
    pub swarm_unresolved: u32,
    /// Swarm beats run since the last host frame.
    pub swarm_beats: f64,
    /// Swarm query tests since the last host frame: chase entries plus coarse separation neighbour cells, or fallback separation entries.
    pub swarm_candidate_tests: f64,
    /// Swarm events dropped since the last host frame.
    pub swarm_dropped: f64,
    /// Host wall time inside the render call in the last host frame, in
    /// milliseconds; zero when the host clock does not advance.
    pub render_ms: f64,
    /// Sprite texture draw runs submitted by the last drawn frame (display
    /// data; not part of the world hash).
    pub draw_runs: f64,
    /// Sprite column-store rows after the latest refresh (display data; not
    /// part of the world hash).
    pub sprite_rows: f64,
    /// Column-store render-order sorts since the last host frame.
    pub sprite_sorts: f64,
    /// Structural column-store refreshes since the last host frame.
    pub sprite_structural: f64,
    /// Tile chunk rows after the latest refresh (display data; not part of the
    /// world hash).
    pub tile_chunks: f64,
    /// Dirty tile chunks the latest refresh rebuilt (display data; not part of
    /// the world hash).
    pub tile_dirty: f64,
    /// Swarm tick rebuilds since the last host frame.
    pub swarm_rebuilds: f64,
    /// Row count of the latest swarm rebuild (display data; not part of the
    /// world hash).
    pub swarm_rows: f64,
    /// Swarm rows processed by the phase pass since the last host frame.
    pub swarm_phase_rows: f64,
    pub gpu: GpuCounts,
}
