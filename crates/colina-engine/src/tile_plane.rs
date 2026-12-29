//! Tile chunk plane: baked quads per (layer entity, 16 x 16 cell chunk).
//!
//! This plane sits beside the sprite column store, never inside [`crate::soa::SpriteSoa`]:
//! tile layer entities carry no `Team` row, so they need their own rows and
//! their own bake. One row is one chunk of one layer, in layer order then
//! chunk index order. Every chunk row carries the layer's [`RenderKey`], so
//! chunk rows and sprite rows are merged into one draw index and tie-break on
//! the same `OrderSerial` space.
//!
//! A refresh rebuilds at most [`TILE_CHUNK_BUDGET`] dirty chunks and leaves
//! the rest queued for later frames; the first fill of a large map goes
//! through the same budget. A cells change marks only the chunks it touches
//! dirty (the touched chunk's cells are compared against the last seen cells),
//! and a layer whose geometry changed (width, height or another Tilemap) resets
//! to a fresh budgeted fill. A Tilemap transform or tile-size change keeps the
//! rows and re-places every quad centre, the row linear part and the chunk
//! bounds the same frame through one cell-space delta (`T_new * T_old^-1`);
//! a transform-only change marks no chunk dirty, while a tile-size change
//! marks every chunk dirty; a tileset, atlas grid or binding change keeps the
//! rows and marks every chunk dirty, with stale quads left until the budgeted
//! rebuild replaces them. Key-only changes (`RenderOrder.z`, a y-sorted
//! layer's position) update the row keys and the merged draw index in the same
//! frame without a rebake.
//!
//! The plane is a world resource and display data only: it enters no state
//! hash, save or snapshot. A layer that cannot be resolved (no dense cells, no
//! tileset binding, unloaded tile set, a key naming no source, a length
//! mismatch, no ancestor `Tilemap` or a singular or non-finite Tilemap
//! transform) bakes zero instances and queues one English warning naming the
//! node.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::*;
use glam::{Affine2, Mat2, Vec2};

use crate::assets::{TextureBinding, TextureSlots};
use crate::components::{TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, MAX_TILE_KEY};
use crate::data::{TerrainEntry, TileSetEntry, TileSetSourceEntry, TileSetStore};
use crate::identity::OrderSerial;
use crate::layers::{layer_mask_of, layer_visible, VisibilityLayer};
use crate::ordering::{RenderKey, RenderOrder};
use crate::scene_runtime::SceneNodeMeta;
use crate::script::ScriptWarnings;
use crate::soa::SpriteSoa;
use crate::terrain::TerrainIndex;
use crate::transform::{try_invert, GlobalTransform, LocalTransform};

/// Chunk edge in tiles.
pub const TILE_CHUNK: u32 = 16;
/// Most dirty chunks one refresh rebuilds; the rest wait for later frames.
pub const TILE_CHUNK_BUDGET: usize = 4;
/// High bit of a merged draw-index entry: set for a tile chunk row, clear for
/// a sprite row. Sprite rows and chunk rows share one `Vec<u32>` draw index.
pub const TILE_ROW_FLAG: u32 = 1 << 31;
/// Low bits of a tagged tile chunk row: index into [`TileCols::rows`].
pub const TILE_ROW_MASK: u32 = !TILE_ROW_FLAG;

/// One baked chunk row: a rectangle of the map that has at least one non-empty
/// cell, the range of quads it owns in [`TileSoa`]'s quad list and the layer's
/// sort key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileChunk {
    /// The layer entity this chunk belongs to.
    pub layer: Entity,
    /// Display sublayer inside the layer: `0` for a tile layer and the
    /// zero-based ascending-level index for a terrain layer.
    pub sublayer: u16,
    /// Row-major chunk index (`chunk_y * chunks_x + chunk_x`).
    pub chunk_index: u32,
    /// First quad in the plane's quad list.
    pub first_quad: u32,
    /// Number of quads this chunk owns.
    pub quad_count: u32,
    /// Linear part of the layer's `Tilemap` transform (rotation, scale,
    /// mirror); every quad in the row is drawn through it.
    pub linear: Mat2,
    /// World-space axis-aligned rectangle `[min_x, min_y, max_x, max_y]`
    /// covering the chunk's transformed corners.
    pub bounds: [f32; 4],
}

/// One baked tile quad: a square cell of the map sampling one atlas region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileQuad {
    /// Quad centre x in world space.
    pub x: f32,
    /// Quad centre y in world space.
    pub y: f32,
    /// Quad edge in pixels (the map's tile size).
    pub size: f32,
    /// Renderer texture slot of the source texture.
    pub texture: u32,
    /// Atlas region UV rectangle `[u0, v0, u1, v1]`.
    pub uv: [f32; 4],
}

const ZERO_QUAD: TileQuad = TileQuad {
    x: 0.0,
    y: 0.0,
    size: 0.0,
    texture: 0,
    uv: [0.0; 4],
};

/// Read-only view of the tile plane (and the merged draw index) handed to the
/// renderer.
#[derive(Clone, Copy, Debug)]
pub struct TileCols<'a> {
    /// Chunk rows in layer order then chunk index order.
    pub rows: &'a [TileChunk],
    /// Baked quads, referenced by each row's `first_quad` and `quad_count`.
    pub quads: &'a [TileQuad],
    /// Merged draw index: plain sprite row numbers and `TILE_ROW_FLAG`-tagged
    /// chunk row numbers in `RenderKey` order.
    pub draw_index: &'a [u32],
}

/// Tile-plane meters for the host statistics page. Display data only: never
/// part of the state digest, a save or a play snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileMeters {
    /// Chunk rows in the plane after the latest refresh.
    pub chunks: u32,
    /// Dirty chunks the latest refresh rebuilt.
    pub dirty: u32,
}

/// Cached state of one usable layer: its structural signature, the dense
/// cells it last saw and the chunks waiting for a rebuild.
#[derive(Debug)]
struct LayerState {
    order_key: (u32, u64, u64),
    tilemap: Entity,
    width: u32,
    height: u32,
    tile_size: u32,
    origin: Vec2,
    linear: Mat2,
    render_key: RenderKey,
    tileset: String,
    set_tile_size: [u32; 2],
    set_sources: Vec<TileSetSourceEntry>,
    bindings: Vec<Option<TextureBinding>>,
    cells: Vec<u32>,
    dirty: BTreeSet<u32>,
}

impl LayerState {
    /// A geometry change drops the layer's rows: the chunk grid itself moved.
    fn geometry_differs(&self, plan: &PlanInputs) -> bool {
        self.tilemap != plan.tilemap || self.width != plan.width || self.height != plan.height
    }

    /// A Tilemap transform or tile-size change keeps the rows and re-places
    /// them.
    fn placement_differs(&self, plan: &PlanInputs) -> bool {
        origin_differs(self.origin, plan.origin)
            || linear_differs(self.linear, plan.linear)
            || self.tile_size != plan.tile_size
    }

    /// A tileset, atlas grid or texture binding change keeps the rows and
    /// marks every chunk dirty so each rebuilds from the new sources.
    fn tileset_differs(&self, plan: &PlanInputs) -> bool {
        self.tileset != plan.tileset
            || self.set_tile_size != plan.set_tile_size
            || self.set_sources != plan.set_sources
            || self.bindings != plan.bindings
    }
}

/// Cached state of one usable terrain layer: like a tile layer's state, but
/// over the `(width + 1) x (height + 1)` display grid and with the level
/// sorted terrain definitions.
#[derive(Debug)]
struct TerrainLayerState {
    order_key: (u32, u64, u64),
    tilemap: Entity,
    width: u32,
    height: u32,
    tile_size: u32,
    origin: Vec2,
    linear: Mat2,
    render_order: RenderOrder,
    global_y: f32,
    serial: OrderSerial,
    tileset: String,
    set_tile_size: [u32; 2],
    set_sources: Vec<TileSetSourceEntry>,
    terrains: Vec<TerrainEntry>,
    bindings: Vec<Option<TextureBinding>>,
    cells: Vec<u16>,
    dirty: BTreeSet<u32>,
}

impl TerrainLayerState {
    fn geometry_differs(&self, plan: &TerrainPlanInputs) -> bool {
        self.tilemap != plan.tilemap || self.width != plan.width || self.height != plan.height
    }

    fn placement_differs(&self, plan: &TerrainPlanInputs) -> bool {
        origin_differs(self.origin, plan.origin)
            || linear_differs(self.linear, plan.linear)
            || self.tile_size != plan.tile_size
    }

    fn tileset_differs(&self, plan: &TerrainPlanInputs) -> bool {
        self.tileset != plan.tileset
            || self.set_tile_size != plan.set_tile_size
            || self.set_sources != plan.set_sources
            || self.terrains != plan.terrains
            || self.bindings != plan.bindings
    }

    fn render_changed(&self, plan: &TerrainPlanInputs) -> bool {
        self.render_order != plan.render_order
            || self.global_y.to_bits() != plan.global_y.to_bits()
            || self.serial != plan.serial
    }
}

fn origin_differs(a: Vec2, b: Vec2) -> bool {
    a.x.to_bits() != b.x.to_bits() || a.y.to_bits() != b.y.to_bits()
}

fn linear_differs(a: Mat2, b: Mat2) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array().iter())
        .any(|(left, right)| left.to_bits() != right.to_bits())
}

/// Validated inputs of one layer before any chunk bake.
struct PlanInputs {
    order_key: (u32, u64, u64),
    tilemap: Entity,
    width: u32,
    height: u32,
    tile_size: u32,
    origin: Vec2,
    linear: Mat2,
    render_key: RenderKey,
    tileset: String,
    set_tile_size: [u32; 2],
    set_sources: Vec<TileSetSourceEntry>,
    bindings: Vec<Option<TextureBinding>>,
}

/// Validated inputs of one terrain layer before any display chunk bake.
struct TerrainPlanInputs {
    order_key: (u32, u64, u64),
    tilemap: Entity,
    width: u32,
    height: u32,
    tile_size: u32,
    origin: Vec2,
    linear: Mat2,
    render_order: RenderOrder,
    global_y: f32,
    serial: OrderSerial,
    tileset: String,
    set_tile_size: [u32; 2],
    set_sources: Vec<TileSetSourceEntry>,
    terrains: Vec<TerrainEntry>,
    bindings: Vec<Option<TextureBinding>>,
}

enum TerrainLayerPlan {
    Skipped,
    Degraded(String),
    Valid(TerrainPlanInputs),
}

enum LayerPlan {
    /// Hidden or invisible layer: no rows and no warning.
    Skipped,
    /// Unusable layer: no rows and one warning naming the node.
    Degraded(String),
    Valid(PlanInputs),
}

/// World resource holding the baked tile chunk plane and its merged draw
/// index. Display data only: never hashed, saved or copied into a snapshot.
#[derive(Resource, Default, Debug)]
pub struct TileSoa {
    rows: Vec<TileChunk>,
    quads: Vec<TileQuad>,
    row_keys: Vec<RenderKey>,
    /// Free quad ranges in `quads` as `(start, count)`, sorted by start and
    /// coalesced, so a rebuild that changes a chunk's quad count reuses space.
    free_ranges: Vec<(u32, u32)>,
    /// Row indices sorted by row key (stable on row order for equal keys).
    key_order: Vec<u32>,
    draw_index: Vec<u32>,
    layers: BTreeMap<Entity, LayerState>,
    terrain_layers: BTreeMap<Entity, TerrainLayerState>,
    /// Last warning queued per degraded layer, so one degraded state warns
    /// once instead of once per refresh.
    warned: BTreeMap<Entity, String>,
    rows_need_order: bool,
    keys_changed: bool,
    last_rebuilt: u32,
}

impl TileSoa {
    /// Chunk rows in layer order then chunk index order.
    pub fn rows(&self) -> &[TileChunk] {
        &self.rows
    }

    /// Baked quads in row bake order.
    pub fn quads(&self) -> &[TileQuad] {
        &self.quads
    }

    /// Merged draw index of sprite rows and tagged chunk rows.
    pub fn draw_index(&self) -> &[u32] {
        &self.draw_index
    }

    /// Sort key of each chunk row, in row order.
    pub fn row_keys(&self) -> &[RenderKey] {
        &self.row_keys
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn quad_count(&self) -> usize {
        self.quads.len()
    }

    /// Dirty chunks still waiting for a rebuild; zero when the plane is
    /// current with the world's cells.
    pub fn pending_dirty(&self) -> usize {
        self.layers
            .values()
            .map(|state| state.dirty.len())
            .chain(self.terrain_layers.values().map(|state| state.dirty.len()))
            .sum()
    }

    /// Latest tile-plane meters for the host statistics page.
    pub fn meters(&self) -> TileMeters {
        TileMeters {
            chunks: u32::try_from(self.rows.len()).unwrap_or(u32::MAX),
            dirty: self.last_rebuilt,
        }
    }

    /// The renderer view over the current plane and draw index.
    pub fn cols(&self) -> TileCols<'_> {
        TileCols {
            rows: &self.rows,
            quads: &self.quads,
            draw_index: &self.draw_index,
        }
    }

    /// Advance the plane one frame: detect what changed, rebuild at most
    /// [`TILE_CHUNK_BUDGET`] dirty chunks and merge the chunk rows with the
    /// sprite plane's visible rows into one draw index.
    pub fn refresh(&mut self, world: &mut World, sprites: &SpriteSoa) {
        let mask = layer_mask_of(world);
        let tilesets = world.get_resource::<TileSetStore>().cloned();
        let textures = world.get_resource::<TextureSlots>().cloned();

        let mut candidates: Vec<Entity> = Vec::new();
        {
            let mut query = world.query_filtered::<Entity, With<TileLayer>>();
            candidates.extend(query.iter(world));
        }
        {
            let mut query = world.query_filtered::<Entity, With<TerrainLayer>>();
            candidates.extend(query.iter(world));
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.sort_by_key(|entity| layer_sort_key(world, *entity));
        let candidate_set: BTreeSet<Entity> = candidates.iter().copied().collect();
        let stale: Vec<Entity> = self
            .layers
            .keys()
            .chain(self.terrain_layers.keys())
            .filter(|entity| !candidate_set.contains(entity))
            .copied()
            .collect();
        for entity in stale {
            self.remove_layer_rows(entity);
            self.layers.remove(&entity);
            self.terrain_layers.remove(&entity);
        }

        let mut new_warned: BTreeMap<Entity, String> = BTreeMap::new();
        let mut warnings: Vec<String> = Vec::new();

        {
            let world: &World = world;
            for entity in candidates {
                if is_terrain_layer(world, entity) {
                    if self.layers.remove(&entity).is_some() {
                        self.remove_layer_rows(entity);
                    }
                    self.refresh_terrain_layer(
                        world,
                        entity,
                        mask,
                        tilesets.as_ref(),
                        textures.as_ref(),
                        &mut new_warned,
                    );
                    continue;
                }
                if self.terrain_layers.remove(&entity).is_some() {
                    self.remove_layer_rows(entity);
                }
                let label = layer_label(world, entity);
                let inputs =
                    match plan_layer(world, entity, mask, tilesets.as_ref(), textures.as_ref()) {
                        LayerPlan::Skipped => {
                            self.remove_layer_rows(entity);
                            self.layers.remove(&entity);
                            continue;
                        }
                        LayerPlan::Degraded(reason) => {
                            new_warned
                                .insert(entity, format!("tile layer {label} skipped: {reason}"));
                            self.remove_layer_rows(entity);
                            self.layers.remove(&entity);
                            continue;
                        }
                        LayerPlan::Valid(inputs) => inputs,
                    };
                let Some(entry) = tilesets
                    .as_ref()
                    .and_then(|store| store.lookup_text(&inputs.tileset))
                else {
                    new_warned.insert(
                        entity,
                        format!(
                            "tile layer {label} skipped: tileset {} is not loaded",
                            inputs.tileset
                        ),
                    );
                    self.remove_layer_rows(entity);
                    self.layers.remove(&entity);
                    continue;
                };
                let Some(cells) = world.get::<TileCells>(entity) else {
                    new_warned.insert(
                        entity,
                        format!("tile layer {label} skipped: layer has no dense cells"),
                    );
                    self.remove_layer_rows(entity);
                    self.layers.remove(&entity);
                    continue;
                };
                let geometry = ChunkGeometry::new(inputs.width, inputs.height);
                let geometry_changed = self
                    .layers
                    .get(&entity)
                    .is_none_or(|state| state.geometry_differs(&inputs));

                if geometry_changed {
                    self.remove_layer_rows(entity);
                    let mut checker = TileKeyChecker::new(entry, textures.as_ref());
                    match checker.validate_all(&geometry, &cells.0) {
                        Ok(nonempty) => {
                            self.layers.insert(
                                entity,
                                LayerState {
                                    order_key: inputs.order_key,
                                    tilemap: inputs.tilemap,
                                    width: inputs.width,
                                    height: inputs.height,
                                    tile_size: inputs.tile_size,
                                    origin: inputs.origin,
                                    linear: inputs.linear,
                                    render_key: inputs.render_key,
                                    tileset: inputs.tileset,
                                    set_tile_size: inputs.set_tile_size,
                                    set_sources: inputs.set_sources,
                                    bindings: inputs.bindings,
                                    cells: cells.0.clone(),
                                    dirty: nonempty.into_iter().collect(),
                                },
                            );
                        }
                        Err(reason) => {
                            new_warned
                                .insert(entity, format!("tile layer {label} skipped: {reason}"));
                            self.layers.remove(&entity);
                        }
                    }
                    continue;
                }

                let (old_origin, old_linear, old_tile, placement_changed, tileset_changed) = {
                    let state = self
                        .layers
                        .get(&entity)
                        .expect("a layer without geometry drift keeps its state");
                    (
                        state.origin,
                        state.linear,
                        state.tile_size,
                        state.placement_differs(&inputs),
                        state.tileset_differs(&inputs),
                    )
                };

                if tileset_changed {
                    let mut checker = TileKeyChecker::new(entry, textures.as_ref());
                    let nonempty = match checker.validate_all(&geometry, &cells.0) {
                        Ok(nonempty) => nonempty,
                        Err(reason) => {
                            new_warned
                                .insert(entity, format!("tile layer {label} skipped: {reason}"));
                            self.remove_layer_rows(entity);
                            self.layers.remove(&entity);
                            continue;
                        }
                    };
                    let row_chunks: Vec<u32> = self
                        .rows
                        .iter()
                        .filter(|row| row.layer == entity)
                        .map(|row| row.chunk_index)
                        .collect();
                    if let Some(state) = self.layers.get_mut(&entity) {
                        state.tileset = inputs.tileset.clone();
                        state.set_tile_size = inputs.set_tile_size;
                        state.set_sources = inputs.set_sources.clone();
                        state.bindings = inputs.bindings.clone();
                        state.cells = cells.0.clone();
                        state.dirty.extend(row_chunks);
                        state.dirty.extend(nonempty);
                    }
                }

                if placement_changed {
                    let row_chunks: Vec<u32> = self
                        .rows
                        .iter()
                        .filter(|row| row.layer == entity)
                        .map(|row| row.chunk_index)
                        .collect();
                    let new_origin = inputs.origin;
                    let new_linear = inputs.linear;
                    let new_tile = inputs.tile_size;
                    let old_space = cell_space_transform(old_origin, old_linear, old_tile as f32);
                    let new_space = cell_space_transform(new_origin, new_linear, new_tile as f32);
                    match try_invert(old_space) {
                        Some(inverse) => {
                            let delta = new_space * inverse;
                            let new_tile_f = new_tile as f32;
                            for index in 0..self.rows.len() {
                                let row = self.rows[index];
                                if row.layer != entity {
                                    continue;
                                }
                                let start = row.first_quad as usize;
                                let end = start.saturating_add(row.quad_count as usize);
                                if let Some(quads) = self.quads.get_mut(start..end) {
                                    for quad in quads {
                                        let centre =
                                            delta.transform_point2(Vec2::new(quad.x, quad.y));
                                        quad.x = centre.x;
                                        quad.y = centre.y;
                                        quad.size = new_tile_f;
                                    }
                                }
                                self.rows[index].linear = new_linear;
                                self.rows[index].bounds = chunk_bounds(
                                    &geometry,
                                    row.chunk_index,
                                    new_origin,
                                    new_linear,
                                    new_tile_f,
                                );
                            }
                        }
                        None => {
                            // A degenerate previous placement has no inverse;
                            // rebuild the rows under the new transform instead.
                            if let Some(state) = self.layers.get_mut(&entity) {
                                state.dirty.extend(row_chunks.iter().copied());
                            }
                        }
                    }
                    if let Some(state) = self.layers.get_mut(&entity) {
                        state.origin = new_origin;
                        state.linear = new_linear;
                        state.tile_size = new_tile;
                        if old_tile != new_tile {
                            state.dirty.extend(row_chunks);
                        }
                    }
                }

                let mut order_changed = false;
                let mut key_changed = false;
                if let Some(state) = self.layers.get_mut(&entity) {
                    order_changed = state.order_key != inputs.order_key;
                    key_changed = state.render_key != inputs.render_key;
                    if order_changed {
                        state.order_key = inputs.order_key;
                    }
                    if key_changed {
                        state.render_key = inputs.render_key;
                    }
                }
                if order_changed {
                    self.rows_need_order = true;
                    self.keys_changed = true;
                }
                if key_changed {
                    for (index, row) in self.rows.iter().enumerate() {
                        if row.layer == entity {
                            self.row_keys[index] = inputs.render_key;
                        }
                    }
                    self.keys_changed = true;
                }

                let mut changed: Vec<u32> = Vec::new();
                if let Some(state) = self.layers.get(&entity) {
                    for chunk_index in 0..geometry.chunk_count() {
                        if geometry.cells_differ(&state.cells, &cells.0, chunk_index) {
                            changed.push(chunk_index);
                        }
                    }
                }
                if changed.is_empty() {
                    continue;
                }
                let mut checker = TileKeyChecker::new(entry, textures.as_ref());
                let mut failure: Option<String> = None;
                for &chunk_index in &changed {
                    if let Err(reason) = checker.validate_chunk(&geometry, &cells.0, chunk_index) {
                        failure = Some(reason);
                        break;
                    }
                }
                if let Some(reason) = failure {
                    new_warned.insert(entity, format!("tile layer {label} skipped: {reason}"));
                    self.remove_layer_rows(entity);
                    self.layers.remove(&entity);
                    continue;
                }
                if let Some(state) = self.layers.get_mut(&entity) {
                    for chunk_index in changed {
                        geometry.copy_cells(&cells.0, &mut state.cells, chunk_index);
                        state.dirty.insert(chunk_index);
                    }
                }
            }

            for (entity, line) in &new_warned {
                if self.warned.get(entity) != Some(line) {
                    warnings.push(line.clone());
                }
            }
            self.warned = new_warned;

            let mut dirty_candidates: Vec<((u32, u64, u64), Entity, u32)> = Vec::new();
            for (entity, state) in &self.layers {
                for &chunk_index in &state.dirty {
                    dirty_candidates.push((state.order_key, *entity, chunk_index));
                }
            }
            for (entity, state) in &self.terrain_layers {
                for &chunk_index in &state.dirty {
                    dirty_candidates.push((state.order_key, *entity, chunk_index));
                }
            }
            dirty_candidates.sort_by_key(|left| (left.0, left.2));

            let mut rebuilt = 0u32;
            for (_, entity, chunk_index) in dirty_candidates.into_iter().take(TILE_CHUNK_BUDGET) {
                if self.terrain_layers.contains_key(&entity) {
                    self.rebuild_terrain_chunk(
                        world,
                        entity,
                        chunk_index,
                        tilesets.as_ref(),
                        textures.as_ref(),
                        &mut warnings,
                        &mut rebuilt,
                    );
                    continue;
                }
                let Some((width, height, tile_size, origin, linear, tileset, render_key)) =
                    self.layers.get(&entity).map(|state| {
                        (
                            state.width,
                            state.height,
                            state.tile_size,
                            state.origin,
                            state.linear,
                            state.tileset.clone(),
                            state.render_key,
                        )
                    })
                else {
                    continue;
                };
                let Some(entry) = tilesets
                    .as_ref()
                    .and_then(|store| store.lookup_text(&tileset))
                else {
                    degrade_after_plan(
                        self,
                        world,
                        entity,
                        format!("tileset {tileset} is not loaded"),
                        &mut warnings,
                    );
                    continue;
                };
                let Some(cells) = world.get::<TileCells>(entity) else {
                    degrade_after_plan(
                        self,
                        world,
                        entity,
                        "layer has no dense cells".to_owned(),
                        &mut warnings,
                    );
                    continue;
                };
                let geometry = ChunkGeometry::new(width, height);
                let mut checker = TileKeyChecker::new(entry, textures.as_ref());
                match bake_chunk(
                    &mut checker,
                    &geometry,
                    &cells.0,
                    origin,
                    linear,
                    tile_size as f32,
                    chunk_index,
                ) {
                    Ok((quads, bounds)) => {
                        self.write_chunk_row(
                            entity,
                            0,
                            chunk_index,
                            bounds,
                            linear,
                            quads,
                            render_key,
                        );
                        if let Some(state) = self.layers.get_mut(&entity) {
                            state.dirty.remove(&chunk_index);
                        }
                        rebuilt += 1;
                    }
                    Err(reason) => {
                        degrade_after_plan(self, world, entity, reason, &mut warnings);
                    }
                }
            }
            self.last_rebuilt = rebuilt;
        }

        if !warnings.is_empty() {
            if let Some(mut sink) = world.get_resource_mut::<ScriptWarnings>() {
                for line in &warnings {
                    sink.push(line);
                }
            }
        }

        if self.rows_need_order {
            self.sort_rows_by_layer();
        }
        if self.keys_changed {
            self.key_order.clear();
            self.key_order.extend(0..self.rows.len() as u32);
            let keys = &self.row_keys;
            self.key_order
                .sort_by(|&left, &right| keys[left as usize].cmp_total(&keys[right as usize]));
            self.keys_changed = false;
        }
        self.merge_draw_index(sprites);
    }

    /// Refresh one terrain layer's state after the world's terrain cells or
    /// the tile set changed: detect geometry, placement, tileset, order and
    /// cell changes, marking only the display chunks the changed cells touch.
    #[allow(clippy::too_many_arguments)]
    fn refresh_terrain_layer(
        &mut self,
        world: &World,
        entity: Entity,
        mask: u32,
        tilesets: Option<&TileSetStore>,
        textures: Option<&TextureSlots>,
        new_warned: &mut BTreeMap<Entity, String>,
    ) {
        let label = layer_label(world, entity);
        let inputs = match plan_terrain_layer(world, entity, mask, tilesets, textures) {
            TerrainLayerPlan::Skipped => {
                self.remove_layer_rows(entity);
                self.terrain_layers.remove(&entity);
                return;
            }
            TerrainLayerPlan::Degraded(reason) => {
                new_warned.insert(entity, format!("terrain layer {label} skipped: {reason}"));
                self.remove_layer_rows(entity);
                self.terrain_layers.remove(&entity);
                return;
            }
            TerrainLayerPlan::Valid(inputs) => inputs,
        };
        let Some(cells) = world.get::<TerrainCells>(entity) else {
            new_warned.insert(
                entity,
                format!("terrain layer {label} skipped: layer has no dense cells"),
            );
            self.remove_layer_rows(entity);
            self.terrain_layers.remove(&entity);
            return;
        };
        let geometry = DisplayGeometry::new(inputs.width, inputs.height);
        let geometry_changed = self
            .terrain_layers
            .get(&entity)
            .is_none_or(|state| state.geometry_differs(&inputs));
        if geometry_changed {
            self.remove_layer_rows(entity);
            let Some(entry) = tilesets.and_then(|store| store.lookup_text(&inputs.tileset)) else {
                new_warned.insert(
                    entity,
                    format!(
                        "terrain layer {label} skipped: tileset {} is not loaded",
                        inputs.tileset
                    ),
                );
                self.terrain_layers.remove(&entity);
                return;
            };
            let checker = TileKeyChecker::new(entry, textures);
            if let Err(reason) = validate_terrain_tiles(&checker, &inputs.terrains) {
                new_warned.insert(entity, format!("terrain layer {label} skipped: {reason}"));
                self.terrain_layers.remove(&entity);
                return;
            }
            let dirty = affected_display_chunks(inputs.width, inputs.height, &cells.0);
            self.terrain_layers.insert(
                entity,
                TerrainLayerState {
                    order_key: inputs.order_key,
                    tilemap: inputs.tilemap,
                    width: inputs.width,
                    height: inputs.height,
                    tile_size: inputs.tile_size,
                    origin: inputs.origin,
                    linear: inputs.linear,
                    render_order: inputs.render_order,
                    global_y: inputs.global_y,
                    serial: inputs.serial,
                    tileset: inputs.tileset,
                    set_tile_size: inputs.set_tile_size,
                    set_sources: inputs.set_sources,
                    terrains: inputs.terrains,
                    bindings: inputs.bindings,
                    cells: cells.0.clone(),
                    dirty,
                },
            );
            return;
        }

        let (
            old_origin,
            old_linear,
            old_tile,
            placement_changed,
            tileset_changed,
            order_changed,
            render_changed,
        ) = {
            let state = self
                .terrain_layers
                .get(&entity)
                .expect("a terrain layer without geometry drift keeps its state");
            (
                state.origin,
                state.linear,
                state.tile_size,
                state.placement_differs(&inputs),
                state.tileset_differs(&inputs),
                state.order_key != inputs.order_key,
                state.render_changed(&inputs),
            )
        };

        if tileset_changed {
            let Some(entry) = tilesets.and_then(|store| store.lookup_text(&inputs.tileset)) else {
                new_warned.insert(
                    entity,
                    format!(
                        "terrain layer {label} skipped: tileset {} is not loaded",
                        inputs.tileset
                    ),
                );
                self.remove_layer_rows(entity);
                self.terrain_layers.remove(&entity);
                return;
            };
            let checker = TileKeyChecker::new(entry, textures);
            if let Err(reason) = validate_terrain_tiles(&checker, &inputs.terrains) {
                new_warned.insert(entity, format!("terrain layer {label} skipped: {reason}"));
                self.remove_layer_rows(entity);
                self.terrain_layers.remove(&entity);
                return;
            }
            self.remove_layer_rows(entity);
            if let Some(state) = self.terrain_layers.get_mut(&entity) {
                state.tileset = inputs.tileset.clone();
                state.set_tile_size = inputs.set_tile_size;
                state.set_sources = inputs.set_sources.clone();
                state.terrains = inputs.terrains.clone();
                state.bindings = inputs.bindings.clone();
                state.cells = cells.0.clone();
                state.dirty = affected_display_chunks(inputs.width, inputs.height, &cells.0);
            }
        }

        if placement_changed {
            let row_chunks: Vec<u32> = self
                .rows
                .iter()
                .filter(|row| row.layer == entity)
                .map(|row| row.chunk_index)
                .collect();
            let new_origin = inputs.origin;
            let new_linear = inputs.linear;
            let new_tile = inputs.tile_size;
            let old_space = cell_space_transform(old_origin, old_linear, old_tile as f32);
            let new_space = cell_space_transform(new_origin, new_linear, new_tile as f32);
            match try_invert(old_space) {
                Some(inverse) => {
                    let delta = new_space * inverse;
                    let new_tile_f = new_tile as f32;
                    for index in 0..self.rows.len() {
                        let row = self.rows[index];
                        if row.layer != entity {
                            continue;
                        }
                        let start = row.first_quad as usize;
                        let end = start.saturating_add(row.quad_count as usize);
                        if let Some(quads) = self.quads.get_mut(start..end) {
                            for quad in quads {
                                let centre = delta.transform_point2(Vec2::new(quad.x, quad.y));
                                quad.x = centre.x;
                                quad.y = centre.y;
                                quad.size = new_tile_f;
                            }
                        }
                        self.rows[index].linear = new_linear;
                        self.rows[index].bounds = display_chunk_bounds(
                            &geometry,
                            row.chunk_index,
                            new_origin,
                            new_linear,
                            new_tile_f,
                        );
                    }
                }
                None => {
                    if let Some(state) = self.terrain_layers.get_mut(&entity) {
                        state.dirty.extend(row_chunks.iter().copied());
                    }
                }
            }
            if let Some(state) = self.terrain_layers.get_mut(&entity) {
                state.origin = new_origin;
                state.linear = new_linear;
                state.tile_size = new_tile;
                if old_tile != new_tile {
                    let dirty = affected_display_chunks(state.width, state.height, &state.cells);
                    state.dirty.extend(dirty);
                }
            }
        }

        if order_changed {
            if let Some(state) = self.terrain_layers.get_mut(&entity) {
                state.order_key = inputs.order_key;
            }
            self.rows_need_order = true;
            self.keys_changed = true;
        }
        if render_changed {
            if let Some(state) = self.terrain_layers.get_mut(&entity) {
                state.render_order = inputs.render_order;
                state.global_y = inputs.global_y;
                state.serial = inputs.serial;
            }
            for (index, row) in self.rows.iter().enumerate() {
                if row.layer == entity {
                    self.row_keys[index] = terrain_sublayer_key(
                        inputs.render_order,
                        inputs.global_y,
                        inputs.serial,
                        row.sublayer,
                    );
                }
            }
            self.keys_changed = true;
        }

        let changed: Vec<(u32, u32)> = {
            let state = self
                .terrain_layers
                .get(&entity)
                .expect("the terrain layer state is present");
            if state.cells == cells.0 {
                Vec::new()
            } else {
                let mut changed = Vec::new();
                for (index, (&old, &new)) in state.cells.iter().zip(cells.0.iter()).enumerate() {
                    if old != new {
                        let x = (index as u32) % inputs.width;
                        let y = (index as u32) / inputs.width;
                        changed.push((x, y));
                    }
                }
                changed
            }
        };
        if !changed.is_empty() {
            let mut dirty = BTreeSet::new();
            for (x, y) in changed {
                for (vx, vy) in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
                    dirty.insert(geometry.chunk_of(vx, vy));
                }
            }
            if let Some(state) = self.terrain_layers.get_mut(&entity) {
                state.dirty.extend(dirty);
                state.cells = cells.0.clone();
            }
        }
    }

    /// Rebuild one display chunk of a terrain layer for every terrain level,
    /// writing one row per level (removing rows whose level now draws
    /// nothing). Maps to the same dirty-chunk budget as a tile chunk.
    #[allow(clippy::too_many_arguments)]
    fn rebuild_terrain_chunk(
        &mut self,
        world: &World,
        entity: Entity,
        chunk_index: u32,
        tilesets: Option<&TileSetStore>,
        textures: Option<&TextureSlots>,
        warnings: &mut Vec<String>,
        rebuilt: &mut u32,
    ) {
        let Some((
            width,
            height,
            tile_size,
            origin,
            linear,
            tileset,
            terrains,
            render_order,
            global_y,
            serial,
        )) = self.terrain_layers.get(&entity).map(|state| {
            (
                state.width,
                state.height,
                state.tile_size,
                state.origin,
                state.linear,
                state.tileset.clone(),
                state.terrains.clone(),
                state.render_order,
                state.global_y,
                state.serial,
            )
        })
        else {
            return;
        };
        let Some(entry) = tilesets.and_then(|store| store.lookup_text(&tileset)) else {
            degrade_after_plan(
                self,
                world,
                entity,
                format!("tileset {tileset} is not loaded"),
                warnings,
            );
            return;
        };
        let Some(cells) = world.get::<TerrainCells>(entity) else {
            degrade_after_plan(
                self,
                world,
                entity,
                "layer has no dense cells".to_owned(),
                warnings,
            );
            return;
        };
        let geometry = DisplayGeometry::new(width, height);
        let mut checker = TileKeyChecker::new(entry, textures);
        match bake_terrain_chunk(
            &mut checker,
            &geometry,
            width,
            height,
            &cells.0,
            &terrains,
            origin,
            linear,
            tile_size as f32,
            chunk_index,
        ) {
            Ok(rows) => {
                let bounds =
                    display_chunk_bounds(&geometry, chunk_index, origin, linear, tile_size as f32);
                for (sublayer, quads) in rows {
                    let key = terrain_sublayer_key(render_order, global_y, serial, sublayer);
                    self.write_chunk_row(entity, sublayer, chunk_index, bounds, linear, quads, key);
                }
                if let Some(state) = self.terrain_layers.get_mut(&entity) {
                    state.dirty.remove(&chunk_index);
                }
                *rebuilt += 1;
            }
            Err(reason) => degrade_after_plan(self, world, entity, reason, warnings),
        }
    }

    fn merge_draw_index(&mut self, sprites: &SpriteSoa) {
        self.draw_index.clear();
        let sprite_index = sprites.render_index();
        if self.key_order.is_empty() {
            self.draw_index.reserve(sprite_index.len());
            self.draw_index.extend(
                sprite_index
                    .iter()
                    .copied()
                    .filter(|&row| row < TILE_ROW_FLAG),
            );
            return;
        }
        self.draw_index
            .reserve(sprite_index.len() + self.key_order.len());
        let mut sprite_pos = 0usize;
        let mut chunk_pos = 0usize;
        loop {
            while sprite_pos < sprite_index.len() {
                let row = sprite_index[sprite_pos];
                if row < TILE_ROW_FLAG && sprites.row_key(row).is_some() {
                    break;
                }
                sprite_pos += 1;
            }
            if sprite_pos >= sprite_index.len() {
                for &row in &self.key_order[chunk_pos..] {
                    self.draw_index.push(TILE_ROW_FLAG | row);
                }
                break;
            }
            if chunk_pos >= self.key_order.len() {
                for &row in &sprite_index[sprite_pos..] {
                    if row < TILE_ROW_FLAG && sprites.row_key(row).is_some() {
                        self.draw_index.push(row);
                    }
                }
                break;
            }
            let sprite_row = sprite_index[sprite_pos];
            let sprite_key = sprites
                .row_key(sprite_row)
                .expect("checked in the skip loop");
            let chunk_row = self.key_order[chunk_pos];
            let chunk_key = self.row_keys[chunk_row as usize];
            if sprite_key.cmp_total(&chunk_key) != Ordering::Greater {
                self.draw_index.push(sprite_row);
                sprite_pos += 1;
            } else {
                self.draw_index.push(TILE_ROW_FLAG | chunk_row);
                chunk_pos += 1;
            }
        }
    }

    fn remove_layer_rows(&mut self, entity: Entity) -> bool {
        let mut removed = false;
        let mut index = 0usize;
        while index < self.rows.len() {
            if self.rows[index].layer == entity {
                let row = self.rows.remove(index);
                self.row_keys.remove(index);
                self.free_quads(row.first_quad, row.quad_count);
                removed = true;
            } else {
                index += 1;
            }
        }
        if removed {
            self.keys_changed = true;
        }
        removed
    }

    fn sort_rows_by_layer(&mut self) {
        self.rows_need_order = false;
        if self.rows.len() <= 1 {
            return;
        }
        let mut order: Vec<usize> = (0..self.rows.len()).collect();
        order.sort_by_key(|&index| {
            let row = &self.rows[index];
            let layer_key = self.row_layer_order_key(row.layer);
            (layer_key, row.chunk_index, row.sublayer)
        });
        let rows: Vec<TileChunk> = order.iter().map(|&index| self.rows[index]).collect();
        let keys: Vec<RenderKey> = order.iter().map(|&index| self.row_keys[index]).collect();
        self.rows = rows;
        self.row_keys = keys;
        self.keys_changed = true;
    }

    fn row_layer_order_key(&self, layer: Entity) -> (u32, u64, u64) {
        self.layers
            .get(&layer)
            .map(|state| state.order_key)
            .or_else(|| self.terrain_layers.get(&layer).map(|state| state.order_key))
            .unwrap_or((u32::MAX, u64::MAX, u64::MAX))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_chunk_row(
        &mut self,
        entity: Entity,
        sublayer: u16,
        chunk_index: u32,
        bounds: [f32; 4],
        linear: Mat2,
        quads: Vec<TileQuad>,
        key: RenderKey,
    ) {
        if let Some(row_index) = self.rows.iter().position(|row| {
            row.layer == entity && row.sublayer == sublayer && row.chunk_index == chunk_index
        }) {
            if quads.is_empty() {
                let row = self.rows.remove(row_index);
                self.row_keys.remove(row_index);
                self.free_quads(row.first_quad, row.quad_count);
                self.keys_changed = true;
                return;
            }
            let old = self.rows[row_index];
            self.rows[row_index].bounds = bounds;
            self.rows[row_index].linear = linear;
            if quads.len() == old.quad_count as usize {
                let first = old.first_quad as usize;
                self.quads[first..first + quads.len()].copy_from_slice(&quads);
            } else {
                self.free_quads(old.first_quad, old.quad_count);
                let first = self.alloc_quads(quads.len());
                let range = first as usize..first as usize + quads.len();
                self.quads[range].copy_from_slice(&quads);
                self.rows[row_index].first_quad = first;
                self.rows[row_index].quad_count = quads.len() as u32;
            }
            if self.row_keys[row_index] != key {
                self.row_keys[row_index] = key;
                self.keys_changed = true;
            }
            return;
        }
        if quads.is_empty() {
            return;
        }
        let first = self.alloc_quads(quads.len());
        let range = first as usize..first as usize + quads.len();
        self.quads[range].copy_from_slice(&quads);
        self.rows.push(TileChunk {
            layer: entity,
            sublayer,
            chunk_index,
            first_quad: first,
            quad_count: quads.len() as u32,
            linear,
            bounds,
        });
        self.row_keys.push(key);
        self.rows_need_order = true;
        self.keys_changed = true;
    }

    fn alloc_quads(&mut self, count: usize) -> u32 {
        let count = count as u32;
        if let Some(index) = self
            .free_ranges
            .iter()
            .position(|&(_, length)| length >= count)
        {
            let (start, length) = self.free_ranges[index];
            if length == count {
                self.free_ranges.remove(index);
            } else {
                self.free_ranges[index] = (start + count, length - count);
            }
            return start;
        }
        let start = self.quads.len() as u32;
        self.quads
            .resize(self.quads.len() + count as usize, ZERO_QUAD);
        start
    }

    fn free_quads(&mut self, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mut free_start = start;
        let mut free_count = count;
        let position = self
            .free_ranges
            .partition_point(|&(range_start, _)| range_start < free_start);
        if let Some(&(next_start, next_count)) = self.free_ranges.get(position) {
            if free_start + free_count == next_start {
                free_count += next_count;
                self.free_ranges.remove(position);
            }
        }
        if position > 0 {
            let (prev_start, prev_count) = self.free_ranges[position - 1];
            if prev_start + prev_count == free_start {
                free_start = prev_start;
                free_count += prev_count;
                self.free_ranges.remove(position - 1);
                self.free_ranges
                    .insert(position - 1, (free_start, free_count));
            } else {
                self.free_ranges.insert(position, (free_start, free_count));
            }
        } else {
            self.free_ranges.insert(position, (free_start, free_count));
        }
        while let Some(&(last_start, last_count)) = self.free_ranges.last() {
            if last_start + last_count == self.quads.len() as u32 {
                self.free_ranges.pop();
                self.quads.truncate(last_start as usize);
            } else {
                break;
            }
        }
    }
}

fn degrade_after_plan(
    tiles: &mut TileSoa,
    world: &World,
    entity: Entity,
    reason: String,
    warnings: &mut Vec<String>,
) {
    let label = layer_label(world, entity);
    let kind = if is_terrain_layer(world, entity) {
        "terrain layer"
    } else {
        "tile layer"
    };
    let line = format!("{kind} {label} skipped: {reason}");
    if tiles.warned.get(&entity) != Some(&line) {
        warnings.push(line.clone());
    }
    tiles.warned.insert(entity, line);
    tiles.remove_layer_rows(entity);
    tiles.layers.remove(&entity);
    tiles.terrain_layers.remove(&entity);
}

/// One precedence rule for a node carrying both layer components: the loader
/// parses the node's cells into `TileCells` and leaves no `TerrainCells`, so a
/// terrain layer is one with dense `TerrainCells` only.
fn is_terrain_layer(world: &World, entity: Entity) -> bool {
    world.get::<TerrainCells>(entity).is_some()
}

/// Check every drawable slot of a terrain layer's terrain definitions against
/// the tileset sources and loaded texture bindings, so an unresolvable layer
/// degrades in the plan phase like the tile path's key check.
fn validate_terrain_tiles(
    checker: &TileKeyChecker<'_>,
    terrains: &[TerrainEntry],
) -> Result<(), String> {
    for terrain in terrains {
        if terrain.id == 0 {
            continue;
        }
        for (code, slot) in terrain.tiles.iter().enumerate().skip(1) {
            let Some(tile_ref) = slot else {
                continue;
            };
            checker
                .check_key(tile_ref.tile_key())
                .map_err(|reason| format!("terrain {} tile code {code}: {reason}", terrain.id))?;
        }
    }
    Ok(())
}

/// Stable layer order: scene sibling order, creation serial, entity bits.
fn layer_sort_key(world: &World, entity: Entity) -> (u32, u64, u64) {
    let order = world
        .get::<SceneNodeMeta>(entity)
        .map_or(u32::MAX, |meta| meta.order);
    let serial = world
        .get::<OrderSerial>(entity)
        .map_or(u64::MAX, |serial| serial.0);
    (order, serial, entity.to_bits())
}

/// Human label of one layer for warnings: authoring id and name when the
/// node carries scene metadata, else the entity bits.
fn layer_label(world: &World, entity: Entity) -> String {
    match world.get::<SceneNodeMeta>(entity) {
        Some(meta) => format!("node {} ({})", meta.source_id, meta.name),
        None => format!("entity {}", entity.to_bits()),
    }
}

fn nearest_tilemap(world: &World, entity: Entity) -> Option<Entity> {
    let mut current = world.get::<ChildOf>(entity).map(ChildOf::parent);
    let mut seen = BTreeSet::new();
    while let Some(ancestor) = current {
        if !seen.insert(ancestor) {
            return None;
        }
        if world.get::<Tilemap>(ancestor).is_some() {
            return Some(ancestor);
        }
        current = world.get::<ChildOf>(ancestor).map(ChildOf::parent);
    }
    None
}

fn plan_layer(
    world: &World,
    entity: Entity,
    mask: u32,
    tilesets: Option<&TileSetStore>,
    textures: Option<&TextureSlots>,
) -> LayerPlan {
    let visibility = world
        .get::<VisibilityLayer>(entity)
        .copied()
        .unwrap_or_default();
    if !layer_visible(visibility.0, mask) {
        return LayerPlan::Skipped;
    }
    let Some(tile_layer) = world.get::<TileLayer>(entity) else {
        return LayerPlan::Skipped;
    };
    if world
        .get::<SceneNodeMeta>(entity)
        .is_some_and(|meta| meta.hidden)
    {
        return LayerPlan::Skipped;
    }
    let Some(tilemap_entity) = nearest_tilemap(world, entity) else {
        return LayerPlan::Degraded("layer has no ancestor Tilemap".to_owned());
    };
    if world
        .get::<SceneNodeMeta>(tilemap_entity)
        .is_some_and(|meta| meta.hidden)
    {
        return LayerPlan::Skipped;
    }
    let Some(map) = world.get::<Tilemap>(tilemap_entity).copied() else {
        return LayerPlan::Degraded("layer has no ancestor Tilemap".to_owned());
    };
    let Some(cells) = world.get::<TileCells>(entity) else {
        return LayerPlan::Degraded("layer has no dense cells".to_owned());
    };
    let expected = map.cell_count();
    if cells.0.len() != expected {
        return LayerPlan::Degraded(format!(
            "tile cells length {} do not match the Tilemap's {expected} cells",
            cells.0.len()
        ));
    }
    if !tile_layer.is_bound() {
        return LayerPlan::Skipped;
    }
    let Some(entry) = tilesets.and_then(|store| store.lookup_text(&tile_layer.tileset)) else {
        return LayerPlan::Degraded(format!("tileset {} is not loaded", tile_layer.tileset));
    };
    let Some(order) = world.get::<RenderOrder>(entity).copied() else {
        return LayerPlan::Degraded("layer has no RenderOrder".to_owned());
    };
    let Some(serial) = world.get::<OrderSerial>(entity).copied() else {
        return LayerPlan::Degraded("layer has no OrderSerial".to_owned());
    };
    let global_y = world
        .get::<GlobalTransform>(entity)
        .map(|global| global.translation().y)
        .unwrap_or(0.0);
    let render_key = RenderKey::for_row(order, global_y, serial);
    let map_affine = world
        .get::<GlobalTransform>(tilemap_entity)
        .map(|global| global.affine())
        .or_else(|| {
            world
                .get::<LocalTransform>(tilemap_entity)
                .map(|local| local.to_affine())
        })
        .unwrap_or(Affine2::IDENTITY);
    let origin = map_affine.translation;
    let linear = map_affine.matrix2;
    if !origin.is_finite() || !linear.is_finite() {
        return LayerPlan::Degraded("Tilemap transform is not finite".to_owned());
    }
    if linear.determinant() == 0.0 {
        return LayerPlan::Degraded("Tilemap transform is not invertible".to_owned());
    }
    let set_sources = entry.sources.clone();
    let set_tile_size = entry.tile_size;
    let bindings = set_sources
        .iter()
        .map(|source| {
            textures
                .and_then(|slots| slots.get(source.texture))
                .cloned()
        })
        .collect();
    LayerPlan::Valid(PlanInputs {
        order_key: layer_sort_key(world, entity),
        tilemap: tilemap_entity,
        width: map.width,
        height: map.height,
        tile_size: map.tile_size,
        origin,
        linear,
        render_key,
        tileset: tile_layer.tileset.clone(),
        set_tile_size,
        set_sources,
        bindings,
    })
}

fn plan_terrain_layer(
    world: &World,
    entity: Entity,
    mask: u32,
    tilesets: Option<&TileSetStore>,
    textures: Option<&TextureSlots>,
) -> TerrainLayerPlan {
    let visibility = world
        .get::<VisibilityLayer>(entity)
        .copied()
        .unwrap_or_default();
    if !layer_visible(visibility.0, mask) {
        return TerrainLayerPlan::Skipped;
    }
    let Some(layer) = world.get::<TerrainLayer>(entity) else {
        return TerrainLayerPlan::Skipped;
    };
    if world
        .get::<SceneNodeMeta>(entity)
        .is_some_and(|meta| meta.hidden)
    {
        return TerrainLayerPlan::Skipped;
    }
    let Some(tilemap_entity) = nearest_tilemap(world, entity) else {
        return TerrainLayerPlan::Degraded("layer has no ancestor Tilemap".to_owned());
    };
    if world
        .get::<SceneNodeMeta>(tilemap_entity)
        .is_some_and(|meta| meta.hidden)
    {
        return TerrainLayerPlan::Skipped;
    }
    let Some(map) = world.get::<Tilemap>(tilemap_entity).copied() else {
        return TerrainLayerPlan::Degraded("layer has no ancestor Tilemap".to_owned());
    };
    let Some(cells) = world.get::<TerrainCells>(entity) else {
        return TerrainLayerPlan::Degraded("layer has no dense cells".to_owned());
    };
    let expected = map.cell_count();
    if cells.0.len() != expected {
        return TerrainLayerPlan::Degraded(format!(
            "terrain cells length {} do not match the Tilemap's {expected} cells",
            cells.0.len()
        ));
    }
    if !layer.is_bound() {
        return TerrainLayerPlan::Skipped;
    }
    let Some(entry) = tilesets.and_then(|store| store.lookup_text(&layer.tileset)) else {
        return TerrainLayerPlan::Degraded(format!("tileset {} is not loaded", layer.tileset));
    };
    let Some(order) = world.get::<RenderOrder>(entity).copied() else {
        return TerrainLayerPlan::Degraded("layer has no RenderOrder".to_owned());
    };
    let Some(serial) = world.get::<OrderSerial>(entity).copied() else {
        return TerrainLayerPlan::Degraded("layer has no OrderSerial".to_owned());
    };
    let global_y = world
        .get::<GlobalTransform>(entity)
        .map(|global| global.translation().y)
        .unwrap_or(0.0);
    let map_affine = world
        .get::<GlobalTransform>(tilemap_entity)
        .map(|global| global.affine())
        .or_else(|| {
            world
                .get::<LocalTransform>(tilemap_entity)
                .map(|local| local.to_affine())
        })
        .unwrap_or(Affine2::IDENTITY);
    let origin = map_affine.translation;
    let linear = map_affine.matrix2;
    if !origin.is_finite() || !linear.is_finite() {
        return TerrainLayerPlan::Degraded("Tilemap transform is not finite".to_owned());
    }
    if linear.determinant() == 0.0 {
        return TerrainLayerPlan::Degraded("Tilemap transform is not invertible".to_owned());
    }
    let set_sources = entry.sources.clone();
    let set_tile_size = entry.tile_size;
    let mut terrains = entry.terrains.clone();
    terrains.sort_by_key(|terrain| (terrain.level, terrain.id));
    let bindings = set_sources
        .iter()
        .map(|source| {
            textures
                .and_then(|slots| slots.get(source.texture))
                .cloned()
        })
        .collect();
    TerrainLayerPlan::Valid(TerrainPlanInputs {
        order_key: layer_sort_key(world, entity),
        tilemap: tilemap_entity,
        width: map.width,
        height: map.height,
        tile_size: map.tile_size,
        origin,
        linear,
        render_order: order,
        global_y,
        serial,
        tileset: layer.tileset.clone(),
        set_tile_size,
        set_sources,
        terrains,
        bindings,
    })
}

/// Chunk geometry over the `(width + 1) x (height + 1)` terrain display grid.
struct DisplayGeometry {
    width: u32,
    height: u32,
    chunks_x: u32,
    chunks_y: u32,
}

impl DisplayGeometry {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            chunks_x: width.saturating_add(1).div_ceil(TILE_CHUNK),
            chunks_y: height.saturating_add(1).div_ceil(TILE_CHUNK),
        }
    }

    fn chunk_count(&self) -> u32 {
        self.chunks_x * self.chunks_y
    }

    fn display_width(&self) -> u32 {
        self.width.saturating_add(1)
    }

    fn display_height(&self) -> u32 {
        self.height.saturating_add(1)
    }

    fn chunk_of(&self, vx: u32, vy: u32) -> u32 {
        (vy / TILE_CHUNK) * self.chunks_x + (vx / TILE_CHUNK)
    }

    /// `(x0, y0, x1, y1)` half-open display-cell bounds of one chunk.
    fn bounds(&self, chunk_index: u32) -> (u32, u32, u32, u32) {
        let cx = chunk_index % self.chunks_x;
        let cy = chunk_index / self.chunks_x;
        let x0 = cx * TILE_CHUNK;
        let y0 = cy * TILE_CHUNK;
        (
            x0,
            y0,
            (x0 + TILE_CHUNK).min(self.display_width()),
            (y0 + TILE_CHUNK).min(self.display_height()),
        )
    }
}

/// Display chunks whose cells may change when the terrain cells of a
/// `width x height` map change to `cells`: every painted world cell can only
/// affect display cells `(x..=x+1, y..=y+1)`.
fn affected_display_chunks(width: u32, height: u32, cells: &[u16]) -> BTreeSet<u32> {
    if width == 0 || height == 0 {
        return BTreeSet::new();
    }
    let geometry = DisplayGeometry::new(width, height);
    let mut flags = vec![false; geometry.chunk_count() as usize];
    for (index, &cell) in cells.iter().enumerate() {
        if cell == 0 {
            continue;
        }
        let x = (index as u32) % width;
        let y = (index as u32) / width;
        if x >= width || y >= height {
            continue;
        }
        for (vx, vy) in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
            let chunk = geometry.chunk_of(vx, vy) as usize;
            if let Some(flag) = flags.get_mut(chunk) {
                *flag = true;
            }
        }
    }
    flags
        .iter()
        .enumerate()
        .filter(|(_, flag)| **flag)
        .map(|(index, _)| index as u32)
        .collect()
}

/// World-space axis-aligned box of one display chunk's cells. Display cell
/// `(vx, vy)` has its centre at `(vx - 0.5, vy - 0.5)` tiles and spans
/// `(vx - 1 ..= vx, vy - 1 ..= vy)` tiles.
fn display_chunk_bounds(
    geometry: &DisplayGeometry,
    chunk_index: u32,
    origin: Vec2,
    linear: Mat2,
    tile: f32,
) -> [f32; 4] {
    let (vx0, vy0, vx1, vy1) = geometry.bounds(chunk_index);
    let corners = [
        Vec2::new(vx0 as f32 - 1.0, vy0 as f32 - 1.0),
        Vec2::new(vx1 as f32 - 1.0, vy0 as f32 - 1.0),
        Vec2::new(vx0 as f32 - 1.0, vy1 as f32 - 1.0),
        Vec2::new(vx1 as f32 - 1.0, vy1 as f32 - 1.0),
    ];
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for corner in corners {
        let world = origin + linear * (corner * tile);
        min = min.min(world);
        max = max.max(world);
    }
    [min.x, min.y, max.x, max.y]
}

/// Sort key of one terrain level sublayer: the layer's key with a `+k` offset
/// on `z` (k = zero-based ascending level index).
fn terrain_sublayer_key(
    order: RenderOrder,
    global_y: f32,
    serial: OrderSerial,
    sublayer: u16,
) -> RenderKey {
    let shifted = RenderOrder {
        z: order.z.saturating_add(i32::from(sublayer)),
        ..order
    };
    RenderKey::for_row(shifted, global_y, serial)
}

struct ChunkGeometry {
    width: u32,
    height: u32,
    chunks_x: u32,
    chunks_y: u32,
}

impl ChunkGeometry {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            chunks_x: width.div_ceil(TILE_CHUNK),
            chunks_y: height.div_ceil(TILE_CHUNK),
        }
    }

    fn chunk_count(&self) -> u32 {
        self.chunks_x * self.chunks_y
    }

    /// `(x0, y0, x1, y1)` half-open cell bounds of one chunk.
    fn bounds(&self, chunk_index: u32) -> (u32, u32, u32, u32) {
        let cx = chunk_index % self.chunks_x;
        let cy = chunk_index / self.chunks_x;
        let x0 = cx * TILE_CHUNK;
        let y0 = cy * TILE_CHUNK;
        (
            x0,
            y0,
            (x0 + TILE_CHUNK).min(self.width),
            (y0 + TILE_CHUNK).min(self.height),
        )
    }

    fn cells_differ(&self, left: &[u32], right: &[u32], chunk_index: u32) -> bool {
        let (x0, y0, x1, y1) = self.bounds(chunk_index);
        let (x0, x1) = (x0 as usize, x1 as usize);
        for y in y0..y1 {
            let row = y as usize * self.width as usize;
            if left[row + x0..row + x1] != right[row + x0..row + x1] {
                return true;
            }
        }
        false
    }

    fn copy_cells(&self, source: &[u32], target: &mut [u32], chunk_index: u32) {
        let (x0, y0, x1, y1) = self.bounds(chunk_index);
        let (x0, x1) = (x0 as usize, x1 as usize);
        for y in y0..y1 {
            let row = y as usize * self.width as usize;
            target[row + x0..row + x1].copy_from_slice(&source[row + x0..row + x1]);
        }
    }
}

pub(crate) struct ResolvedSource {
    binding: TextureBinding,
    slot: u32,
    columns: u32,
    rows: u32,
    regions: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct FastSource {
    columns: u32,
    rows: u32,
    regions: u32,
}

pub(crate) struct TileKeyChecker<'a> {
    entry: &'a TileSetEntry,
    resolved: Vec<Result<ResolvedSource, String>>,
    fast: Vec<FastSource>,
}

impl<'a> TileKeyChecker<'a> {
    pub(crate) fn new(entry: &'a TileSetEntry, textures: Option<&'a TextureSlots>) -> Self {
        let mut resolved = Vec::with_capacity(entry.sources.len());
        let mut fast = Vec::with_capacity(entry.sources.len());
        for (index, source) in entry.sources.iter().enumerate() {
            let result = resolve_source(index, *source, textures);
            fast.push(match &result {
                Ok(resolved) => FastSource {
                    columns: resolved.columns,
                    rows: resolved.rows,
                    regions: u32::try_from(resolved.regions).unwrap_or(u32::MAX),
                },
                Err(_) => FastSource {
                    columns: 0,
                    rows: 0,
                    regions: 0,
                },
            });
            resolved.push(result);
        }
        Self {
            entry,
            resolved,
            fast,
        }
    }

    /// The cheap validity check used while scanning a layer's cells; an
    /// invalid key takes the slow path that builds the English reason.
    #[inline(always)]
    fn fast_valid(&self, key: u32) -> bool {
        if key > MAX_TILE_KEY {
            return false;
        }
        let packed = key - 1;
        let source = ((packed >> 16) & 0xff) as usize;
        let Some(fast) = self.fast.get(source) else {
            return false;
        };
        let row = (packed >> 8) & 0xff;
        let col = packed & 0xff;
        if row >= fast.rows || col >= fast.columns {
            return false;
        }
        let region = row * fast.columns + col;
        if fast.regions == 0 {
            region == 0
        } else {
            region < fast.regions
        }
    }

    /// Check one nonzero tile key against the tileset sources and grid, or
    /// answer the English reason the layer degrades.
    #[inline]
    pub(crate) fn check_key(&self, key: u32) -> Result<(), String> {
        if key == 0 {
            return Ok(());
        }
        if key > MAX_TILE_KEY {
            return Err(format!(
                "tile key {key} is above the maximum {MAX_TILE_KEY}"
            ));
        }
        let packed = key - 1;
        let source = (packed >> 16) & 0xff;
        let Some(result) = self.resolved.get(source as usize) else {
            return Err(format!(
                "tile key {key} names source {source}, but the tileset has {} source(s)",
                self.entry.sources.len()
            ));
        };
        let resolved = match result {
            Ok(resolved) => resolved,
            Err(reason) => return Err(reason.clone()),
        };
        let row = (packed >> 8) & 0xff;
        let col = packed & 0xff;
        if row >= resolved.rows || col >= resolved.columns {
            return Err(format!(
                "tile key {key} names ({col}, {row}) outside the {}x{} source grid",
                resolved.columns, resolved.rows
            ));
        }
        let region = row * resolved.columns + col;
        if resolved.regions == 0 {
            if region != 0 {
                return Err(format!(
                    "tile key {key} names region {region}, but the source texture has no sliced regions"
                ));
            }
        } else if region as usize >= resolved.regions {
            return Err(format!(
                "tile key {key} names region {region} outside the source texture's {} region(s)",
                resolved.regions
            ));
        }
        Ok(())
    }

    /// Decode and resolve one tile key to `(texture slot, atlas UV rectangle)`.
    fn resolve_key(&mut self, key: u32) -> Result<(u32, [f32; 4]), String> {
        debug_assert!(key != 0, "empty cells are skipped before resolve_key");
        self.check_key(key)?;
        let packed = key - 1;
        let source = ((packed >> 16) & 0xff) as usize;
        let row = (packed >> 8) & 0xff;
        let col = packed & 0xff;
        let resolved = match self.resolved.get(source).expect("checked source index") {
            Ok(resolved) => resolved,
            Err(reason) => return Err(reason.clone()),
        };
        let region = row * resolved.columns + col;
        let uv = if resolved.regions == 0 {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            resolved.binding.uv(region)
        };
        Ok((resolved.slot, uv))
    }

    fn validate_all(
        &mut self,
        geometry: &ChunkGeometry,
        cells: &[u32],
    ) -> Result<Vec<u32>, String> {
        let mut nonempty = Vec::new();
        for chunk_index in 0..geometry.chunk_count() {
            let (x0, y0, x1, y1) = geometry.bounds(chunk_index);
            let mut any = false;
            for y in y0..y1 {
                let start = y as usize * geometry.width as usize + x0 as usize;
                let end = y as usize * geometry.width as usize + x1 as usize;
                for &key in &cells[start..end] {
                    if key == 0 {
                        continue;
                    }
                    if !self.fast_valid(key) {
                        self.check_key(key)?;
                    }
                    any = true;
                }
            }
            if any {
                nonempty.push(chunk_index);
            }
        }
        Ok(nonempty)
    }

    fn validate_chunk(
        &mut self,
        geometry: &ChunkGeometry,
        cells: &[u32],
        chunk_index: u32,
    ) -> Result<(), String> {
        let (x0, y0, x1, y1) = geometry.bounds(chunk_index);
        for y in y0..y1 {
            let start = y as usize * geometry.width as usize + x0 as usize;
            let end = y as usize * geometry.width as usize + x1 as usize;
            for &key in &cells[start..end] {
                if key != 0 && !self.fast_valid(key) {
                    self.check_key(key)?;
                }
            }
        }
        Ok(())
    }
}

/// Check every non-zero key of a whole cell slice against one tile set and
/// its loaded texture bindings, answering the English reason of the first key
/// the plane would refuse to bake. `set_layer_cells` shares this checker so a
/// key it accepts can never degrade the layer a frame later.
pub(crate) fn check_tile_keys(
    entry: &TileSetEntry,
    textures: Option<&TextureSlots>,
    cells: &[u32],
) -> Result<(), String> {
    let checker = TileKeyChecker::new(entry, textures);
    for &key in cells {
        if key != 0 {
            checker.check_key(key)?;
        }
    }
    Ok(())
}

/// The affine from cell-space coordinates to world space: a cell point `c`
/// lands at `origin + linear * (tile * c)`.
fn cell_space_transform(origin: Vec2, linear: Mat2, tile: f32) -> Affine2 {
    Affine2::from_mat2_translation(linear * tile, origin)
}

/// Axis-aligned world box of a chunk's four cell-space corners under the
/// Tilemap transform.
fn chunk_bounds(
    geometry: &ChunkGeometry,
    chunk_index: u32,
    origin: Vec2,
    linear: Mat2,
    tile: f32,
) -> [f32; 4] {
    let (x0, y0, x1, y1) = geometry.bounds(chunk_index);
    let corners = [
        Vec2::new(x0 as f32, y0 as f32),
        Vec2::new(x1 as f32, y0 as f32),
        Vec2::new(x0 as f32, y1 as f32),
        Vec2::new(x1 as f32, y1 as f32),
    ];
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for corner in corners {
        let world = origin + linear * (corner * tile);
        min = min.min(world);
        max = max.max(world);
    }
    [min.x, min.y, max.x, max.y]
}

fn bake_chunk(
    checker: &mut TileKeyChecker<'_>,
    geometry: &ChunkGeometry,
    cells: &[u32],
    origin: Vec2,
    linear: Mat2,
    tile: f32,
    chunk_index: u32,
) -> Result<(Vec<TileQuad>, [f32; 4]), String> {
    let (x0, y0, x1, y1) = geometry.bounds(chunk_index);
    let mut quads = Vec::new();
    for y in y0..y1 {
        let row = y as usize * geometry.width as usize;
        for x in x0..x1 {
            let key = cells[row + x as usize];
            if key == 0 {
                continue;
            }
            let (slot, uv) = checker.resolve_key(key)?;
            let world =
                origin + linear * Vec2::new((x as f32 + 0.5) * tile, (y as f32 + 0.5) * tile);
            quads.push(TileQuad {
                x: world.x,
                y: world.y,
                size: tile,
                texture: slot,
                uv,
            });
        }
    }
    let bounds = chunk_bounds(geometry, chunk_index, origin, linear, tile);
    Ok((quads, bounds))
}

#[allow(clippy::too_many_arguments)]
fn bake_terrain_chunk(
    checker: &mut TileKeyChecker<'_>,
    geometry: &DisplayGeometry,
    width: u32,
    height: u32,
    cells: &[u16],
    terrains: &[TerrainEntry],
    origin: Vec2,
    linear: Mat2,
    tile: f32,
    chunk_index: u32,
) -> Result<Vec<(u16, Vec<TileQuad>)>, String> {
    let index = TerrainIndex::new(terrains);
    let (x0, y0, x1, y1) = geometry.bounds(chunk_index);
    let mut rows = Vec::with_capacity(index.ordered().len());
    for (k, terrain) in index.ordered().iter().enumerate() {
        let sublayer = u16::try_from(k).unwrap_or(u16::MAX);
        let mut quads = Vec::new();
        for vy in y0..y1 {
            for vx in x0..x1 {
                let code = index.corner_mask(width, height, cells, vx, vy, terrain.level) as usize;
                if code == 0 {
                    continue;
                }
                let Some(tile_ref) = terrain.tiles.get(code).copied().flatten() else {
                    continue;
                };
                let (slot, uv) = checker.resolve_key(tile_ref.tile_key())?;
                let world =
                    origin + linear * Vec2::new((vx as f32 - 0.5) * tile, (vy as f32 - 0.5) * tile);
                quads.push(TileQuad {
                    x: world.x,
                    y: world.y,
                    size: tile,
                    texture: slot,
                    uv,
                });
            }
        }
        rows.push((sublayer, quads));
    }
    Ok(rows)
}

pub(crate) fn resolve_source(
    index: usize,
    source: TileSetSourceEntry,
    textures: Option<&TextureSlots>,
) -> Result<ResolvedSource, String> {
    let binding = textures
        .and_then(|slots| slots.get(source.texture))
        .ok_or_else(|| {
            format!(
                "tileset source {index} texture {} is not loaded in the texture slots",
                source.texture
            )
        })?
        .clone();
    let (columns, rows) = source_grid(source, &binding).ok_or_else(|| {
        format!(
            "tileset source {index} texture {} atlas grid cannot be resolved",
            source.texture
        )
    })?;
    let slot = binding.slot;
    let regions = binding.region_count();
    Ok(ResolvedSource {
        binding,
        slot,
        columns,
        rows,
        regions,
    })
}

/// The source's atlas grid: the declared grid when known, otherwise derived
/// from the row-major region UVs of the loaded texture.
pub(crate) fn source_grid(
    source: TileSetSourceEntry,
    binding: &TextureBinding,
) -> Option<(u32, u32)> {
    if source.columns > 0 && source.rows > 0 {
        return Some((source.columns, source.rows));
    }
    let count = binding.region_count();
    if count == 0 || count == 1 {
        return Some((1, 1));
    }
    let mut u0s: Vec<u32> = (0..count)
        .map(|region| binding.uv(region as u32)[0].to_bits())
        .collect();
    u0s.sort_unstable();
    u0s.dedup();
    let columns = u0s.len() as u32;
    if columns == 0 || !count.is_multiple_of(columns as usize) {
        return None;
    }
    let rows = (count / columns as usize) as u32;
    let mut v0s: Vec<u32> = (0..count)
        .map(|region| binding.uv(region as u32)[1].to_bits())
        .collect();
    v0s.sort_unstable();
    v0s.dedup();
    if v0s.len() as u32 != rows {
        return None;
    }
    Some((columns, rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::TextureBinding;
    use crate::data::{TileSetEntry, TileSetSourceEntry};
    use crate::identity::{AssetGuid, EntityHandle};
    use crate::ordering::RenderOrder;
    use crate::pick::resolve_handle;
    use crate::scene_runtime::SceneNodeMeta;
    use crate::transform::LocalTransform;
    use crate::world::EngineWorld;

    const TILESET_GUID: &str = "0193c0de-0000-7000-8000-0000000000a1";
    const TEXTURE_GUID: &str = "0193c0de-0000-7000-8000-0000000000b1";

    fn grid_uvs(columns: u32, rows: u32) -> Vec<[f32; 4]> {
        let mut uvs = Vec::new();
        for row in 0..rows {
            for col in 0..columns {
                uvs.push([
                    col as f32 / columns as f32,
                    row as f32 / rows as f32,
                    (col + 1) as f32 / columns as f32,
                    (row + 1) as f32 / rows as f32,
                ]);
            }
        }
        uvs
    }

    fn tileset_store(columns: u32, rows: u32) -> TileSetStore {
        let sources = vec![TileSetSourceEntry {
            texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
            columns,
            rows,
        }];
        let entry = TileSetEntry {
            tile_size: [16, 16],
            solid: BTreeSet::new(),
            sources,
            terrains: Vec::new(),
        };
        let mut entries = BTreeMap::new();
        entries.insert(
            AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
            std::sync::Arc::new(entry),
        );
        TileSetStore::new(entries)
    }

    fn texture_slots(columns: u32, rows: u32) -> TextureSlots {
        let mut slots = TextureSlots::new();
        slots.set_binding(
            AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
            TextureBinding::with_regions(1, grid_uvs(columns, rows)),
        );
        slots
    }

    fn meta(source_id: u32, name: &str, order: u32) -> SceneNodeMeta {
        SceneNodeMeta {
            source_id,
            source_asset: AssetGuid::nil(),
            local_id: source_id,
            name: name.to_owned(),
            order,
            visible: true,
            locked: false,
            hidden: false,
            instance_of: None,
        }
    }

    struct Fixture {
        world: EngineWorld,
        map: Entity,
        layer: Entity,
    }

    fn fixture(width: u32, height: u32, cells: Vec<u32>, tileset: &str) -> Fixture {
        let mut world = EngineWorld::new();
        world.world_mut().insert_resource(tileset_store(4, 4));
        world.world_mut().insert_resource(texture_slots(4, 4));
        let map_local = LocalTransform::from_translation(Vec2::new(10.0, 20.0));
        let map = world
            .world_mut()
            .spawn((
                Tilemap {
                    width,
                    height,
                    tile_size: 16,
                },
                map_local,
                GlobalTransform::from_local(map_local),
                RenderOrder {
                    layer: 0,
                    z: 0,
                    y_sort: false,
                },
                OrderSerial(1),
                meta(1, "Map", 0),
            ))
            .id();
        let layer_local = LocalTransform::default();
        let layer = world
            .world_mut()
            .spawn((
                TileLayer {
                    tileset: tileset.to_owned(),
                    collision: false,
                },
                TileCells(cells),
                layer_local,
                GlobalTransform::from_local(layer_local),
                RenderOrder {
                    layer: 0,
                    z: 0,
                    y_sort: false,
                },
                OrderSerial(2),
                meta(2, "Ground", 0),
                ChildOf(map),
            ))
            .id();
        Fixture { world, map, layer }
    }

    fn snapshot_bytes(tiles: &TileSoa) -> Vec<u8> {
        let mut bytes = Vec::new();
        for row in &tiles.rows {
            bytes.extend_from_slice(&row.chunk_index.to_le_bytes());
            bytes.extend_from_slice(&row.first_quad.to_le_bytes());
            bytes.extend_from_slice(&row.quad_count.to_le_bytes());
            for value in row.bounds {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for value in row.linear.to_cols_array() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        for quad in &tiles.quads {
            bytes.extend_from_slice(&quad.x.to_le_bytes());
            bytes.extend_from_slice(&quad.y.to_le_bytes());
            bytes.extend_from_slice(&quad.size.to_le_bytes());
            bytes.extend_from_slice(&quad.texture.to_le_bytes());
            for value in quad.uv {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        for value in &tiles.draw_index {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn chunk_split_is_stable_across_builds() {
        let cells: Vec<u32> = (0..80)
            .map(|index| if index % 3 == 0 { 1 } else { 0 })
            .collect();
        let mut first = fixture(16, 5, cells.clone(), TILESET_GUID);
        let mut second = fixture(16, 5, cells, TILESET_GUID);
        first.world.refresh_tiles();
        second.world.refresh_tiles();
        let first_bytes = snapshot_bytes(first.world.tiles().expect("tile plane"));
        let second_bytes = snapshot_bytes(second.world.tiles().expect("tile plane"));
        assert!(!first_bytes.is_empty());
        assert_eq!(first_bytes, second_bytes, "same input keeps the same bytes");
        let tiles = first.world.tiles().expect("tile plane");
        assert_eq!(tiles.rows()[0].chunk_index, 0);
        assert_eq!(tiles.rows()[0].first_quad, 0);
        assert!(!tiles.quads().is_empty());
        assert!(tiles
            .draw_index()
            .iter()
            .any(|entry| entry & TILE_ROW_FLAG != 0));
    }

    #[test]
    fn dirty_budget_rebuilds_ten_chunks_in_three_frames() {
        let empty = vec![0u32; 80 * 32];
        let mut setup = fixture(80, 32, empty, TILESET_GUID);
        setup.world.refresh_tiles();
        assert!(
            setup.world.tiles().expect("tile plane").is_empty(),
            "an empty layer bakes nothing"
        );

        let mut cells = vec![0u32; 80 * 32];
        for cy in 0..2u32 {
            for cx in 0..5u32 {
                let x = cx * 16 + 3;
                let y = cy * 16 + 4;
                cells[(y * 80 + x) as usize] = 1;
            }
        }
        setup
            .world
            .world_mut()
            .entity_mut(setup.layer)
            .get_mut::<TileCells>()
            .expect("layer cells")
            .0 = cells;

        setup.world.refresh_tiles();
        {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.rows().len(), 4, "the first frame bakes four chunks");
            assert_eq!(tiles.pending_dirty(), 6);
            assert_eq!(tiles.meters().dirty, 4);
            assert_eq!(tiles.meters().chunks, 4);
        }
        setup.world.refresh_tiles();
        {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.rows().len(), 8, "the second frame bakes four more");
            assert_eq!(tiles.pending_dirty(), 2);
            assert_eq!(tiles.meters().dirty, 4);
        }
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(
            tiles.rows().len(),
            10,
            "the last two land on the third frame"
        );
        assert_eq!(tiles.pending_dirty(), 0);
        assert_eq!(tiles.meters().dirty, 2);
        assert_eq!(tiles.quad_count(), 10);
    }

    #[test]
    fn one_change_dirties_only_its_chunk() {
        let mut cells = vec![0u32; 32 * 32];
        for cy in 0..2u32 {
            for cx in 0..2u32 {
                cells[(cy * 16 * 32 + cx * 16) as usize] = 1;
            }
        }
        let mut setup = fixture(32, 32, cells, TILESET_GUID);
        setup.world.refresh_tiles();
        let before = {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.rows().len(), 4, "one row per non-empty chunk");
            assert_eq!(tiles.quad_count(), 4);
            assert_eq!(tiles.pending_dirty(), 0);
            tiles.quads().to_vec()
        };

        setup
            .world
            .world_mut()
            .entity_mut(setup.layer)
            .get_mut::<TileCells>()
            .expect("layer cells")
            .0[0] = 2;
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.meters().dirty, 1, "only the touched chunk rebuilds");
        assert_eq!(tiles.pending_dirty(), 0);
        assert_eq!(tiles.rows().len(), 4);
        assert_eq!(tiles.quad_count(), 4);
        let changed_row = tiles
            .rows()
            .iter()
            .position(|row| row.chunk_index == 0)
            .expect("chunk 0 has a row");
        let changed_quad = tiles.quads()[tiles.rows()[changed_row].first_quad as usize];
        assert_eq!(
            changed_quad.uv,
            grid_uvs(4, 4)[1],
            "the edited cell samples the new atlas region"
        );
        for (index, row) in tiles.rows().iter().enumerate() {
            if index == changed_row {
                continue;
            }
            let quad = tiles.quads()[row.first_quad as usize];
            assert_eq!(
                quad, before[row.first_quad as usize],
                "a chunk outside the edit is not rebuilt"
            );
        }
    }

    #[test]
    fn degraded_layers_bake_zero_instances_and_warn_once() {
        let cells: Vec<u32> = vec![1; 4];
        // Unbound layer: a neutral skipped state, no warning.
        let unbound_tileset = AssetGuid::nil().to_string();
        let mut unbound = fixture(2, 2, cells.clone(), &unbound_tileset);
        unbound.world.refresh_tiles();
        unbound.world.refresh_tiles();
        assert!(
            unbound
                .world
                .tiles()
                .expect("tile plane")
                .quads()
                .is_empty(),
            "an unbound layer bakes zero instances"
        );
        let warnings = unbound.world.drain_script_warnings();
        assert!(
            warnings.is_empty(),
            "an unbound layer is skipped without a warning: {warnings:?}"
        );

        // Length mismatch.
        let mut mismatch = fixture(2, 2, vec![1; 3], TILESET_GUID);
        mismatch.world.refresh_tiles();
        assert!(mismatch.world.tiles().expect("tile plane").is_empty());
        let warnings = mismatch.world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Ground"), "{warnings:?}");

        // Unloaded tileset.
        let mut unloaded = fixture(2, 2, cells.clone(), "0193c0de-0000-7000-8000-0000000000c1");
        unloaded.world.refresh_tiles();
        assert!(unloaded.world.tiles().expect("tile plane").is_empty());
        let warnings = unloaded.world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Ground"), "{warnings:?}");

        // A key naming no source (source 1 while the tileset has one source).
        let bad_key = 1 + (1u32 << 16);
        let mut bad_source = fixture(2, 2, vec![bad_key; 4], TILESET_GUID);
        bad_source.world.refresh_tiles();
        assert!(bad_source.world.tiles().expect("tile plane").is_empty());
        let warnings = bad_source.world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Ground"), "{warnings:?}");
    }

    #[test]
    fn first_fill_512_full_map_respects_budget() {
        let cells = vec![1u32; 512 * 512];
        let mut setup = fixture(512, 512, cells, TILESET_GUID);
        let mut frames = 0u32;
        loop {
            setup.world.refresh_tiles();
            frames += 1;
            if setup.world.tiles().expect("tile plane").pending_dirty() == 0 {
                break;
            }
        }
        assert_eq!(
            frames,
            32 * 32 / TILE_CHUNK_BUDGET as u32,
            "the first fill respects the per-frame chunk budget"
        );
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 32 * 32, "every 16x16 chunk has a row");
        assert_eq!(tiles.quad_count(), 512 * 512, "every cell bakes a quad");
    }

    #[test]
    fn hidden_layer_drops_its_rows_the_same_frame() {
        let mut setup = fixture(32, 32, vec![1; 32 * 32], TILESET_GUID);
        setup.world.refresh_tiles();
        {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.len(), 4, "the layer bakes its chunks first");
            assert_eq!(tiles.quad_count(), 4 * 256);
        }
        setup
            .world
            .world_mut()
            .entity_mut(setup.layer)
            .get_mut::<SceneNodeMeta>()
            .expect("layer meta")
            .hidden = true;
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(
            tiles.len(),
            0,
            "a hidden layer drops its rows the same frame"
        );
        assert_eq!(tiles.quad_count(), 0);
        assert_eq!(tiles.pending_dirty(), 0);
        assert!(tiles.draw_index().is_empty());
    }

    #[test]
    fn origin_move_keeps_all_rows_and_lands_quads_at_new_origin_the_same_frame() {
        // 48 x 32 is six chunks, more than one budgeted frame can rebuild.
        let mut setup = fixture(48, 32, vec![1; 48 * 32], TILESET_GUID);
        setup.world.refresh_tiles();
        setup.world.refresh_tiles();
        let (before_rows, before_quads) = {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.len(), 6);
            assert_eq!(tiles.pending_dirty(), 0);
            (tiles.rows().to_vec(), tiles.quads().to_vec())
        };
        let moved = LocalTransform::from_translation(Vec2::new(26.0, 20.0));
        setup
            .world
            .world_mut()
            .entity_mut(setup.map)
            .insert(GlobalTransform::from_local(moved));
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 6, "an origin move keeps every row");
        assert_eq!(
            tiles.pending_dirty(),
            0,
            "a transform-only change does not queue a rebake"
        );
        assert_eq!(tiles.meters().dirty, 0);
        for (index, (after, before)) in tiles.quads().iter().zip(&before_quads).enumerate() {
            assert_eq!(
                after.x,
                before.x + 16.0,
                "quad {index} lands at the new origin the same frame"
            );
            assert_eq!(after.y, before.y, "quad {index} keeps its row");
            assert_eq!(after.size, before.size);
            assert_eq!(after.texture, before.texture);
            assert_eq!(after.uv, before.uv);
        }
        for (after, before) in tiles.rows().iter().zip(&before_rows) {
            assert_eq!(after.chunk_index, before.chunk_index);
            assert_eq!(after.quad_count, before.quad_count);
            assert_eq!(
                after.bounds,
                [
                    before.bounds[0] + 16.0,
                    before.bounds[1],
                    before.bounds[2] + 16.0,
                    before.bounds[3],
                ],
                "chunk bounds follow the origin"
            );
        }
    }

    #[test]
    fn tile_size_change_keeps_all_rows_and_rescales_quads_the_same_frame() {
        let mut setup = fixture(48, 32, vec![1; 48 * 32], TILESET_GUID);
        setup.world.refresh_tiles();
        setup.world.refresh_tiles();
        let before_quads = setup.world.tiles().expect("tile plane").quads().to_vec();
        setup
            .world
            .world_mut()
            .entity_mut(setup.map)
            .get_mut::<Tilemap>()
            .expect("tilemap")
            .tile_size = 32;
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 6, "a tile size change keeps every row");
        assert_eq!(tiles.pending_dirty(), 2);
        for (after, before) in tiles.quads().iter().zip(&before_quads) {
            assert_eq!(after.x, 10.0 + (before.x - 10.0) * 2.0);
            assert_eq!(after.y, 20.0 + (before.y - 20.0) * 2.0);
            assert_eq!(after.size, 32.0, "quads take the new tile size");
        }
    }

    #[test]
    fn rotated_tilemap_places_cell_zero_center_and_row_linear_by_the_transform() {
        let mut setup = fixture(2, 2, vec![1; 4], TILESET_GUID);
        let local = LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: std::f32::consts::FRAC_PI_2,
            scale: Vec2::ONE,
        };
        let global = GlobalTransform::from_local(local);
        setup.world.world_mut().entity_mut(setup.map).insert(global);
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.rows().len(), 1, "the layer bakes one chunk row");
        let row = tiles.rows()[0];
        assert_eq!(row.linear, global.linear(), "the row carries the rotation");
        assert!(
            (row.linear.x_axis - Vec2::new(0.0, 1.0)).length() < 1e-4,
            "the x axis turns clockwise: {:?}",
            row.linear.x_axis
        );
        assert!(
            (row.linear.y_axis - Vec2::new(-1.0, 0.0)).length() < 1e-4,
            "the y axis turns clockwise: {:?}",
            row.linear.y_axis
        );
        let quad = tiles.quads()[0];
        let expected = global.transform_point(Vec2::new(8.0, 8.0));
        assert!(
            (quad.x - expected.x).abs() < 1e-3,
            "cell (0, 0) centre x {} vs {}",
            quad.x,
            expected.x
        );
        assert!(
            (quad.y - expected.y).abs() < 1e-3,
            "cell (0, 0) centre y {} vs {}",
            quad.y,
            expected.y
        );
        assert!(
            (quad.x - 2.0).abs() < 1e-3 && (quad.y - 28.0).abs() < 1e-3,
            "cell (0, 0) lands on the rotated side: ({}, {})",
            quad.x,
            quad.y
        );
        assert_eq!(quad.size, 16.0);
    }

    #[test]
    fn mirrored_tilemap_gives_a_negative_determinant() {
        let mut setup = fixture(2, 2, vec![1; 4], TILESET_GUID);
        let local = LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: 0.0,
            scale: Vec2::new(-1.0, 1.0),
        };
        let global = GlobalTransform::from_local(local);
        setup.world.world_mut().entity_mut(setup.map).insert(global);
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.rows().len(), 1);
        let row = tiles.rows()[0];
        assert_eq!(row.linear, global.linear());
        assert!(
            row.linear.determinant() < 0.0,
            "a mirrored map has a negative determinant: {}",
            row.linear.determinant()
        );
        assert_eq!(row.linear.determinant(), -1.0);
        let quad = tiles.quads()[0];
        assert!(
            (quad.x - 2.0).abs() < 1e-4 && (quad.y - 28.0).abs() < 1e-4,
            "the mirrored cell centre lands on the flipped side: ({}, {})",
            quad.x,
            quad.y
        );
    }

    #[test]
    fn transform_change_replaces_quads_same_frame_without_dirtying() {
        let mut setup = fixture(32, 32, vec![1; 32 * 32], TILESET_GUID);
        setup.world.refresh_tiles();
        let (before_quads, before_bounds) = {
            let tiles = setup.world.tiles().expect("tile plane");
            assert_eq!(tiles.len(), 4);
            assert_eq!(tiles.pending_dirty(), 0);
            assert_eq!(tiles.quad_count(), 4 * 256);
            (
                tiles.quads().to_vec(),
                tiles
                    .rows()
                    .iter()
                    .map(|row| row.bounds)
                    .collect::<Vec<_>>(),
            )
        };
        let old_space =
            Affine2::from_mat2_translation(Mat2::IDENTITY * 16.0, Vec2::new(10.0, 20.0));
        let local = LocalTransform {
            translation: Vec2::new(26.0, 30.0),
            rotation: std::f32::consts::FRAC_PI_2,
            scale: Vec2::new(2.0, 1.0),
        };
        let global = GlobalTransform::from_local(local);
        setup.world.world_mut().entity_mut(setup.map).insert(global);
        setup.world.refresh_tiles();
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 4, "a transform change keeps every row");
        assert_eq!(
            tiles.pending_dirty(),
            0,
            "a transform-only change does not queue a rebake"
        );
        assert_eq!(tiles.meters().dirty, 0);
        let new_space =
            Affine2::from_mat2_translation(global.linear() * 16.0, global.translation());
        let delta = new_space * old_space.inverse();
        for (after, before) in tiles.quads().iter().zip(&before_quads) {
            let expected = delta.transform_point2(Vec2::new(before.x, before.y));
            assert!(
                (after.x - expected.x).abs() < 1e-3,
                "quad centre x {} vs {}",
                after.x,
                expected.x
            );
            assert!(
                (after.y - expected.y).abs() < 1e-3,
                "quad centre y {} vs {}",
                after.y,
                expected.y
            );
            assert_eq!(after.size, before.size);
            assert_eq!(after.texture, before.texture);
            assert_eq!(after.uv, before.uv);
        }
        let geometry = ChunkGeometry::new(32, 32);
        for (row, before) in tiles.rows().iter().zip(&before_bounds) {
            assert_eq!(
                row.linear,
                global.linear(),
                "the row linear follows the transform"
            );
            let expected = chunk_bounds(
                &geometry,
                row.chunk_index,
                global.translation(),
                global.linear(),
                16.0,
            );
            for (got, want) in row.bounds.iter().zip(expected) {
                assert!((got - want).abs() < 1e-3, "bounds {got} vs {want}");
            }
            assert_ne!(row.bounds, *before, "bounds follow the transform");
        }
    }

    #[test]
    fn singular_or_non_finite_tilemap_linear_bakes_zero_rows_and_warns_once() {
        let cells = vec![1u32; 16];
        let mut singular = fixture(4, 4, cells.clone(), TILESET_GUID);
        singular.world.refresh_tiles();
        assert!(
            !singular.world.tiles().expect("tile plane").is_empty(),
            "the layer bakes under the identity transform first"
        );
        let zero_local = LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: 0.0,
            scale: Vec2::ZERO,
        };
        singular
            .world
            .world_mut()
            .entity_mut(singular.map)
            .insert(GlobalTransform::from_local(zero_local));
        singular.world.refresh_tiles();
        singular.world.refresh_tiles();
        {
            let tiles = singular.world.tiles().expect("tile plane");
            assert!(tiles.is_empty(), "a singular linear bakes zero rows");
            assert_eq!(tiles.quad_count(), 0);
            assert_eq!(tiles.pending_dirty(), 0);
        }
        let warnings = singular.world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Ground"), "{warnings:?}");
        assert!(warnings[0].contains("not invertible"), "{warnings:?}");

        let mut non_finite = fixture(4, 4, cells, TILESET_GUID);
        let nan_local = LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: 0.0,
            scale: Vec2::new(f32::NAN, 1.0),
        };
        non_finite
            .world
            .world_mut()
            .entity_mut(non_finite.map)
            .insert(GlobalTransform::from_local(nan_local));
        non_finite.world.refresh_tiles();
        non_finite.world.refresh_tiles();
        {
            let tiles = non_finite.world.tiles().expect("tile plane");
            assert!(tiles.is_empty(), "a non-finite linear bakes zero rows");
            assert_eq!(tiles.quad_count(), 0);
        }
        let warnings = non_finite.world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Ground"), "{warnings:?}");
        assert!(warnings[0].contains("not finite"), "{warnings:?}");
    }

    #[test]
    fn chunk_rows_and_sprite_rows_share_one_serial_sorted_index() {
        use crate::components::{SpriteColor, Team};
        use crate::layers::VisibilityLayer;

        let mut setup = fixture(2, 2, vec![1; 4], TILESET_GUID);
        // Put the layer on serial 4 so the sprite (serial 3) draws first at the
        // same layer and z: both rows tie-break on the same OrderSerial space.
        setup
            .world
            .world_mut()
            .get_mut::<OrderSerial>(setup.layer)
            .expect("layer serial")
            .0 = 4;
        let sprite_serial = 3;
        let local = LocalTransform::from_translation(Vec2::new(40.0, 40.0));
        let sprite = setup
            .world
            .world_mut()
            .spawn((
                local,
                GlobalTransform::from_local(local),
                Team(0),
                SpriteColor::default(),
                RenderOrder {
                    layer: 0,
                    z: 0,
                    y_sort: false,
                },
                OrderSerial(sprite_serial),
                VisibilityLayer::default(),
                meta(3, "Hero", 1),
            ))
            .id();
        setup.world.refresh_sprites();
        setup.world.refresh_tiles();
        let sprite_row = setup.world.sprites().row_of(sprite).expect("sprite row");
        let tiles = setup.world.tiles().expect("tile plane");
        assert_eq!(tiles.rows().len(), 1, "one chunk row");
        let sprite_pos = tiles
            .draw_index()
            .iter()
            .position(|&entry| entry == sprite_row)
            .expect("sprite in merged index");
        let tile_pos = tiles
            .draw_index()
            .iter()
            .position(|&entry| entry == TILE_ROW_FLAG)
            .expect("chunk in merged index");
        assert!(
            sprite_pos < tile_pos,
            "serial 3 draws before serial 4 across both planes"
        );
    }

    #[test]
    fn tile_fixture_scene_bakes_both_layers_in_z_order() {
        use crate::identity::EntityHandle;
        use crate::pick::resolve_handle;
        use crate::scene::{PrefabLibrary, SceneFile};

        const SCENE: &str = include_str!("../tests/fixtures/tiles.scene");
        const TILESET: &str = include_str!("../tests/fixtures/tiles.tileset");
        const TILESET_META: &str = include_str!("../tests/fixtures/tiles.tileset.meta");
        const TEXTURE_META: &str = include_str!("../tests/fixtures/tiles.png.meta");

        let tileset_json: serde_json::Value =
            serde_json::from_str(TILESET).expect("the fixture tileset is JSON");
        let meta_json: serde_json::Value =
            serde_json::from_str(TEXTURE_META).expect("the texture sidecar is JSON");
        let tileset_meta: serde_json::Value =
            serde_json::from_str(TILESET_META).expect("the tileset sidecar is JSON");
        let texture_guid = AssetGuid::parse(
            tileset_json["sources"][0]["texture"]
                .as_str()
                .expect("the tileset source names a texture"),
        )
        .expect("the texture GUID parses");
        assert_eq!(
            meta_json["guid"]
                .as_str()
                .expect("the texture sidecar GUID"),
            texture_guid.to_string(),
            "the texture sidecar and tileset source name the same asset"
        );
        let columns = meta_json["import"]["atlas"]["columns"]
            .as_u64()
            .expect("atlas columns") as u32;
        let rows = meta_json["import"]["atlas"]["rows"]
            .as_u64()
            .expect("atlas rows") as u32;
        assert_eq!((columns, rows), (4, 4), "the sheet is a 4 x 4 tile grid");
        let tileset_guid = AssetGuid::parse(tileset_meta["guid"].as_str().expect("tileset GUID"))
            .expect("the tileset GUID parses");
        let entry = TileSetEntry {
            tile_size: [16, 16],
            solid: BTreeSet::new(),
            sources: vec![TileSetSourceEntry {
                texture: texture_guid,
                columns,
                rows,
            }],
            terrains: Vec::new(),
        };
        let mut entries = BTreeMap::new();
        entries.insert(tileset_guid, std::sync::Arc::new(entry));

        let file = SceneFile::from_json_str(SCENE).expect("the fixture scene parses");
        let (mut world, report) = EngineWorld::from_scene_document(
            file,
            crate::DEFAULT_SEED,
            u32::MAX,
            &PrefabLibrary::new(),
        )
        .expect("the fixture scene loads");
        assert!(
            report.warnings.is_empty(),
            "the fixture loads without warnings: {:?}",
            report.warnings
        );
        world
            .world_mut()
            .insert_resource(TileSetStore::new(entries));
        world.world_mut().insert_resource(TextureSlots::from_iter([(
            texture_guid,
            TextureBinding::with_regions(1, grid_uvs(columns, rows)),
        )]));
        loop {
            world.refresh_tiles();
            if world.tiles().is_none_or(|tiles| tiles.pending_dirty() == 0) {
                break;
            }
        }
        let tiles = world.tiles().expect("tile plane");
        assert!(!tiles.rows().is_empty(), "the fixture bakes chunk rows");
        assert!(tiles.quad_count() > 0, "the fixture bakes tile quads");
        let ground = resolve_handle(world.world(), EntityHandle::Local(2)).expect("Ground");
        let decor = resolve_handle(world.world(), EntityHandle::Local(3)).expect("Decor");
        let draw_index = tiles.draw_index();
        let position = |layer: Entity| {
            draw_index
                .iter()
                .position(|&entry| {
                    entry & TILE_ROW_FLAG != 0
                        && tiles.rows()[(entry & TILE_ROW_MASK) as usize].layer == layer
                })
                .expect("the layer has a chunk row in the draw index")
        };
        assert!(
            position(ground) < position(decor),
            "the higher z Decor layer draws after Ground"
        );
    }
    fn terrain_tiles() -> [Option<crate::data::TerrainTileRef>; 16] {
        let mut tiles = [None; 16];
        for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
            *slot = Some(crate::data::TerrainTileRef {
                source: 0,
                col: (code % 4) as u8,
                row: (code / 4) as u8,
            });
        }
        tiles
    }

    fn terrain_entry(id: u16, level: u16, blocking: bool) -> crate::data::TerrainEntry {
        crate::data::TerrainEntry {
            id,
            name: format!("Terrain {id}"),
            level,
            blocking,
            tiles: terrain_tiles(),
        }
    }

    fn terrain_tileset_store(terrains: Vec<crate::data::TerrainEntry>) -> TileSetStore {
        let entry = TileSetEntry {
            tile_size: [16, 16],
            solid: BTreeSet::new(),
            sources: vec![TileSetSourceEntry {
                texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
                columns: 4,
                rows: 4,
            }],
            terrains,
        };
        let mut entries = BTreeMap::new();
        entries.insert(
            AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
            std::sync::Arc::new(entry),
        );
        TileSetStore::new(entries)
    }

    fn terrain_fixture(
        width: u32,
        height: u32,
        cells: Vec<u16>,
        terrains: Vec<crate::data::TerrainEntry>,
        translation: Vec2,
        z: i32,
        collision: bool,
    ) -> (EngineWorld, Entity, Entity) {
        let mut world = EngineWorld::new();
        world
            .world_mut()
            .insert_resource(terrain_tileset_store(terrains));
        world.world_mut().insert_resource(texture_slots(4, 4));
        let map_local = LocalTransform::from_translation(translation);
        let map = world
            .world_mut()
            .spawn((
                Tilemap {
                    width,
                    height,
                    tile_size: 16,
                },
                map_local,
                GlobalTransform::from_local(map_local),
                RenderOrder {
                    layer: 0,
                    z: 0,
                    y_sort: false,
                },
                OrderSerial(1),
                meta(1, "Map", 0),
            ))
            .id();
        let layer_local = LocalTransform::default();
        let layer = world
            .world_mut()
            .spawn((
                TerrainLayer {
                    tileset: TILESET_GUID.to_owned(),
                    collision,
                },
                TerrainCells(cells),
                layer_local,
                GlobalTransform::from_local(layer_local),
                RenderOrder {
                    layer: 0,
                    z,
                    y_sort: false,
                },
                OrderSerial(2),
                meta(2, "Ground", 0),
                ChildOf(map),
            ))
            .id();
        (world, map, layer)
    }

    fn settle_terrain(world: &mut EngineWorld) -> u32 {
        let mut frames = 0;
        loop {
            world.refresh_tiles();
            frames += 1;
            if world.tiles().is_none_or(|tiles| tiles.pending_dirty() == 0) {
                return frames;
            }
            assert!(
                frames < 1000,
                "terrain layer settles within a sane frame count"
            );
        }
    }

    #[test]
    fn terrain_display_cells_bake_at_half_cell_offsets_with_their_atlas_regions() {
        let (mut world, _, _) = terrain_fixture(
            1,
            1,
            vec![1],
            vec![terrain_entry(1, 0, false)],
            Vec2::new(10.0, 20.0),
            0,
            false,
        );
        world.refresh_tiles();
        let tiles = world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 1, "one display chunk holds the four corners");
        assert_eq!(tiles.quad_count(), 4);
        let mut quads: Vec<(f32, f32, [f32; 4])> = tiles
            .quads()
            .iter()
            .map(|quad| (quad.x, quad.y, quad.uv))
            .collect();
        quads.sort_by(|a, b| (a.1, a.0).partial_cmp(&(b.1, b.0)).expect("finite"));
        // One painted world cell gives codes 8, 4, 2, 1 at the four display
        // cells; their tile refs select row 2 col 0, row 1 col 0, row 0 col 0.
        assert_eq!(quads[0].0, 2.0);
        assert_eq!(quads[0].1, 12.0);
        assert_eq!(quads[0].2, [0.0, 0.5, 0.25, 0.75]);
        assert_eq!(quads[1].0, 18.0);
        assert_eq!(quads[1].1, 12.0);
        assert_eq!(quads[1].2, [0.0, 0.25, 0.25, 0.5]);
        assert_eq!(quads[2].0, 2.0);
        assert_eq!(quads[2].1, 28.0);
        assert_eq!(quads[2].2, [0.5, 0.0, 0.75, 0.25]);
        assert_eq!(quads[3].0, 18.0);
        assert_eq!(quads[3].1, 28.0);
        assert_eq!(quads[3].2, [0.25, 0.0, 0.5, 0.25]);
    }

    #[test]
    fn terrain_levels_sort_ascending_and_offset_the_layer_z_by_their_index() {
        let terrains = vec![
            terrain_entry(3, 2, false),
            terrain_entry(1, 0, true),
            terrain_entry(2, 1, false),
        ];
        let cells = vec![3, 2, 1];
        let expected = crate::terrain::derive_tiles(3, 1, &cells, &terrains);
        let (mut world, _, layer) =
            terrain_fixture(3, 1, cells, terrains, Vec2::new(10.0, 20.0), 5, false);
        settle_terrain(&mut world);
        let tiles = world.tiles().expect("tile plane");
        assert_eq!(tiles.len(), 3, "one chunk row per terrain level");
        assert_eq!(tiles.quad_count(), expected.len());
        for (quad, derived) in tiles.quads().iter().zip(&expected) {
            assert_eq!(
                quad.x,
                10.0 + (derived.vx as f32 - 0.5) * 16.0,
                "display cell x"
            );
            assert_eq!(
                quad.y,
                20.0 + (derived.vy as f32 - 0.5) * 16.0,
                "display cell y"
            );
        }
        let rows: Vec<(u16, f32)> = tiles
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| row.layer == layer)
            .map(|(index, row)| (row.sublayer, tiles.row_keys()[index].depth))
            .collect();
        assert_eq!(rows, vec![(0, 5.0), (1, 6.0), (2, 7.0)]);
        let order: Vec<u16> = tiles
            .draw_index()
            .iter()
            .filter(|&&entry| entry & TILE_ROW_FLAG != 0)
            .map(|&entry| tiles.rows()[(entry & TILE_ROW_MASK) as usize].sublayer)
            .collect();
        assert_eq!(order, vec![0, 1, 2], "level k draws above level k-1");
    }

    #[test]
    fn terrain_first_layout_spreads_over_the_budget_and_single_changes_touch_adjacent_chunks() {
        let cells = vec![1u16; 32 * 32];
        let (mut world, _, _) = terrain_fixture(
            32,
            32,
            cells,
            vec![terrain_entry(1, 0, false)],
            Vec2::ZERO,
            0,
            false,
        );
        let frames = settle_terrain(&mut world);
        assert_eq!(
            frames, 3,
            "9 display chunks at 4 per frame settle in 3 frames"
        );
        {
            let tiles = world.tiles().expect("tile plane");
            assert_eq!(tiles.len(), 9, "33 x 33 display grid spans 3 x 3 chunks");
            assert_eq!(tiles.quad_count(), 33 * 33);
        }

        let layer = resolve_handle(world.world(), EntityHandle::Local(2)).expect("layer");
        world
            .world_mut()
            .get_mut::<TerrainCells>(layer)
            .expect("terrain cells")
            .0[5 * 32 + 5] = 0;
        world.refresh_tiles();
        {
            let tiles = world.tiles().expect("tile plane");
            assert_eq!(
                tiles.meters().dirty,
                1,
                "an interior cell dirties only its single display chunk"
            );
            assert_eq!(tiles.pending_dirty(), 0);
        }

        world
            .world_mut()
            .get_mut::<TerrainCells>(layer)
            .expect("terrain cells")
            .0[15 * 32 + 15] = 0;
        world.refresh_tiles();
        {
            let tiles = world.tiles().expect("tile plane");
            assert_eq!(
                tiles.meters().dirty,
                4,
                "a chunk-corner cell dirties the four chunks holding (x..=x+1, y..=y+1)"
            );
            assert_eq!(tiles.pending_dirty(), 0);
        }

        world
            .world_mut()
            .get_mut::<TerrainCells>(layer)
            .expect("terrain cells")
            .0[15 * 32 + 15] = 0;
        world.refresh_tiles();
        assert_eq!(
            world.tiles().expect("tile plane").meters().dirty,
            0,
            "rewriting a cell to its current value dirties nothing"
        );
    }

    #[test]
    fn a_degraded_terrain_layer_bakes_nothing_and_warns_once() {
        let (mut world, _, _) = terrain_fixture(
            2,
            1,
            vec![1, 1],
            vec![terrain_entry(1, 0, false)],
            Vec2::ZERO,
            0,
            false,
        );
        world.world_mut().remove_resource::<TileSetStore>();
        world.refresh_tiles();
        let warnings = world.drain_script_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].contains("terrain layer") && warnings[0].contains("Ground"),
            "{warnings:?}"
        );
        assert_eq!(world.tiles().expect("tile plane").quad_count(), 0);
        world.refresh_tiles();
        assert!(
            world.drain_script_warnings().is_empty(),
            "one degraded state warns once"
        );

        world
            .world_mut()
            .insert_resource(terrain_tileset_store(vec![terrain_entry(1, 0, false)]));
        let layer = resolve_handle(world.world(), EntityHandle::Local(2)).expect("layer");
        world.world_mut().entity_mut(layer).remove::<TerrainCells>();
        world.refresh_tiles();
        assert!(
            world.drain_script_warnings().is_empty(),
            "a node without TerrainCells is no longer a terrain layer"
        );
        assert_eq!(world.tiles().expect("tile plane").quad_count(), 0);
    }

    #[test]
    fn tile_layer_info_reports_terrain_kind_cells_and_derived_count() {
        use crate::edit::{set_layer_cells, tile_layer_info};
        use crate::identity::{EntityHandle, EntityId};

        let (mut world, _, layer) = terrain_fixture(
            1,
            1,
            vec![1],
            vec![terrain_entry(1, 0, false)],
            Vec2::ZERO,
            0,
            false,
        );
        settle_terrain(&mut world);
        let handle = EntityHandle::Runtime(EntityId::from_entity(layer));
        let info = tile_layer_info(world.world(), handle).expect("terrain layer info");
        assert_eq!(info.kind, "terrain");
        assert_eq!(info.cells.as_deref(), Some("1"));
        assert_eq!(info.derived, 4);

        set_layer_cells(world.world_mut(), handle, "0").expect("clearing terrain cells");
        for _ in 0..2 {
            world.refresh_tiles();
        }
        let info = tile_layer_info(world.world(), handle).expect("terrain layer info");
        assert_eq!(info.cells.as_deref(), Some("0"));
        assert_eq!(info.derived, 0, "cleared cells bake no derived tiles");
    }

    #[test]
    fn terrain_fixture_scene_bakes_three_levels_in_ascending_order() {
        use crate::data::TerrainTileRef;
        use crate::identity::EntityHandle;
        use crate::pick::resolve_handle;
        use crate::scene::{PrefabLibrary, SceneFile};

        const SCENE: &str = include_str!("../tests/fixtures/terrains.scene");
        const TILESET: &str = include_str!("../tests/fixtures/terrains.tileset");
        const TILESET_META: &str = include_str!("../tests/fixtures/terrains.tileset.meta");
        const TEXTURE_META: &str = include_str!("../tests/fixtures/terrains.png.meta");

        let tileset_json: serde_json::Value =
            serde_json::from_str(TILESET).expect("the terrain tileset is JSON");
        let tileset_meta: serde_json::Value =
            serde_json::from_str(TILESET_META).expect("the terrain tileset sidecar is JSON");
        let texture_meta: serde_json::Value =
            serde_json::from_str(TEXTURE_META).expect("the terrain texture sidecar is JSON");
        let texture_guid = AssetGuid::parse(
            tileset_json["sources"][0]["texture"]
                .as_str()
                .expect("the source names a texture"),
        )
        .expect("texture guid");
        assert_eq!(
            texture_meta["guid"].as_str().expect("texture sidecar guid"),
            texture_guid.to_string()
        );
        let columns = texture_meta["import"]["atlas"]["columns"]
            .as_u64()
            .expect("columns") as u32;
        let rows = texture_meta["import"]["atlas"]["rows"]
            .as_u64()
            .expect("rows") as u32;
        assert_eq!((columns, rows), (4, 12));
        let tileset_guid =
            AssetGuid::parse(tileset_meta["guid"].as_str().expect("tileset sidecar guid"))
                .expect("tileset guid");
        let terrains: Vec<crate::data::TerrainEntry> = tileset_json["terrains"]
            .as_array()
            .expect("terrains array")
            .iter()
            .map(|terrain| {
                let id = terrain["id"].as_u64().expect("id") as u16;
                let band = match id {
                    1 => 0u8,
                    2 => 4,
                    3 => 8,
                    other => panic!("unexpected fixture terrain id {other}"),
                };
                let mut tiles = [None; 16];
                for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
                    *slot = Some(TerrainTileRef {
                        source: 0,
                        col: (code % 4) as u8,
                        row: band + (code / 4) as u8,
                    });
                }
                crate::data::TerrainEntry {
                    id,
                    name: terrain["name"].as_str().expect("name").to_owned(),
                    level: terrain["level"].as_u64().expect("level") as u16,
                    blocking: terrain["blocking"].as_bool().expect("blocking"),
                    tiles,
                }
            })
            .collect();
        let entry = TileSetEntry {
            tile_size: [16, 16],
            solid: BTreeSet::new(),
            sources: vec![TileSetSourceEntry {
                texture: texture_guid,
                columns,
                rows,
            }],
            terrains: terrains.clone(),
        };
        let mut entries = BTreeMap::new();
        entries.insert(tileset_guid, std::sync::Arc::new(entry));

        let file = SceneFile::from_json_str(SCENE).expect("the terrain fixture scene parses");
        let (mut world, report) = EngineWorld::from_scene_document(
            file,
            crate::DEFAULT_SEED,
            u32::MAX,
            &PrefabLibrary::new(),
        )
        .expect("the terrain fixture loads");
        assert!(
            report.warnings.is_empty(),
            "the terrain fixture loads cleanly: {:?}",
            report.warnings
        );
        world
            .world_mut()
            .insert_resource(TileSetStore::new(entries));
        world.world_mut().insert_resource(TextureSlots::from_iter([(
            texture_guid,
            TextureBinding::with_regions(1, grid_uvs(columns, rows)),
        )]));
        let layer_entity = resolve_handle(world.world(), EntityHandle::Local(2)).expect("Ground");
        let cells = world
            .world()
            .get::<TerrainCells>(layer_entity)
            .expect("the fixture carries TerrainCells")
            .0
            .clone();
        assert_eq!(cells.len(), 24);
        let expected = crate::terrain::derive_tiles(6, 4, &cells, &terrains);
        let frames = settle_terrain(&mut world);
        assert!(frames >= 1);
        let tiles = world.tiles().expect("tile plane");
        assert_eq!(tiles.quad_count(), expected.len());
        let mut rows: Vec<(u16, f32)> = tiles
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| row.layer == layer_entity)
            .map(|(index, row)| (row.sublayer, tiles.row_keys()[index].depth))
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).expect("finite keys"));
        assert_eq!(rows, vec![(0, 0.0), (1, 1.0), (2, 2.0)]);
    }
}
