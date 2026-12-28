//! Columnar sprite storage + structure generation (column-store lending channel, stable rows).
//!
//! Contract: bevy ECS is the single source of truth; this column store is a
//! render/lending cache. Every tick it refreshes from the ECS in one pass.
//! Rows are **stable sprite slots**: steady ticks rewrite values in place, and
//! only a `StructureRev` change (observer-counted `Add/Remove<LocalTransform>`)
//! rebuilds the rows and bumps `generation`.
//!
//! Render order is separate from rows: `render_index` is the visible rows in
//! draw order (rows whose visibility-layer slot the mask hides are absent), so
//! sorting and hiding never renumber the simulation columns.
//!
//! Each row also carries `linear`, the linear part of its `GlobalTransform`
//! (rotation, scale, mirror and inherited shear): a sprite corner `c` lies at
//! `(x, y) + linear * c`, the placement the host pick hit-tests. Like
//! `size` / `team` it stays here while x/y are lent.
//!
//! Lending protocol (ownership transfer, lending-channel prototype):
//! - `take_xy` moves the x/y `Vec`s out (→ `ArrayBuffer::from_source`, zero-copy
//!   into the QuickJS GC); while lent, the engine writes x/y through the
//!   caller's slice window (`write_xy`).
//! - A structural change while lent sets `rebuild_pending`; the borrower
//!   detaches the old buffers and calls `rebuild` (generation already bumped).
//! - `prev_x`/`prev_y` keep the previous tick for render interpolation. While
//!   lent, `write_xy` moves them forward inside the same no-JS window: the old
//!   buffer values become the previous tick before the new ones land.
//!
//! x/y are f64 (the Float64Array lending shape); the renderer shrinks to f32.

use bevy_ecs::entity::{Entity, EntityHashMap};
use bevy_ecs::prelude::*;
use glam::Mat2;

use crate::assets::{resolve_sprite_rect, SpriteTexture, TextureSlots};
use crate::color::{sprite_color_linear, team_color_linear};
use crate::components::{SpriteAnchor, SpriteColor, SpriteRect, Team};
use crate::identity::OrderSerial;
use crate::layers::{layer_mask_of, layer_visible, VisibilityLayer};
use crate::ordering::{RenderKey, RenderOrder};
use crate::scene_runtime::SceneNodeMeta;
use crate::transform::{GlobalTransform, LocalTransform};

/// Structure version (observer counter): any add/remove of a sprite transform.
#[derive(Resource, Default, Clone, Copy)]
pub struct StructureRev(pub u64);

/// Structural changes since the last consumed refresh: how many transforms
/// were added and which entities lost one. Observers only record here; a
/// structural refresh consumes and clears it. Display-cache bookkeeping only,
/// never part of the simulation hash, save or snapshot.
#[derive(Resource, Default)]
pub struct StructureDelta {
    added: u64,
    removed: Vec<Entity>,
}

impl StructureDelta {
    fn clear(&mut self) {
        self.added = 0;
        self.removed.clear();
    }
}

pub fn bump_structure_on_add(
    _t: On<Add<LocalTransform>>,
    mut rev: ResMut<StructureRev>,
    delta: Option<ResMut<StructureDelta>>,
) {
    rev.0 += 1;
    if let Some(mut delta) = delta {
        delta.added = delta.added.saturating_add(1);
    }
}

pub fn bump_structure_on_remove(
    trigger: On<Remove<LocalTransform>>,
    mut rev: ResMut<StructureRev>,
    delta: Option<ResMut<StructureDelta>>,
) {
    rev.0 += 1;
    if let Some(mut delta) = delta {
        delta.removed.push(trigger.entity);
    }
}

/// Marker for a sprite binding written outside the engine tick: a script's
/// `engine.anim.play` runs after its tick's column refresh, and a rebound
/// sprite is neither an add nor a remove, so nothing structural announces it.
/// Present until the next column refresh reads it.
#[derive(Resource, Default, Clone, Copy, PartialEq, Eq)]
pub struct BindingsDirty;

/// Read-only view of every column (the lent path supplies x/y from the JS
/// buffer and borrows the rest from here).
#[derive(Clone, Copy)]
pub struct SpriteCols<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub prev_x: &'a [f64],
    pub prev_y: &'a [f64],
    /// Linear part of each row's `GlobalTransform`, in row order.
    pub linear: &'a [Mat2],
    /// Base pixel rectangle per row, before the transform's scale.
    pub width: &'a [f32],
    pub height: &'a [f32],
    pub team: &'a [u8],
    /// Texture slot per row. Slot 0 is the built-in white texture.
    pub texture: &'a [u32],
    /// Texture rectangle per row (`u0`, `v0`, `u1`, `v1`). A missing row means
    /// the full texture.
    pub uv: &'a [[f32; 4]],
    /// Normalized quad anchor per row: the point of the `width` x `height`
    /// quad the entity position sits on, y growing downward like the texture.
    /// A missing row means the centre (`[0.5, 0.5]`).
    pub anchor: &'a [[f32; 2]],
    /// Final linear RGBA tint per row: the authoring color when the entity
    /// carries one, white for a textured row without one, and the team color
    /// for a solid row. A missing row means white.
    pub tint: &'a [[f32; 4]],
    /// White-flash amount per row in `0..=1`, display state the host writes
    /// each frame from its own timers. A missing row means no flash.
    pub flash: &'a [f32],
    pub render_index: &'a [u32],
    pub generation: u64,
    /// How far this frame draws between the previous tick and the current one:
    /// `0` is the previous tick, `1` the current tick. The render host stamps
    /// it from its accumulator; [`SpriteSoa::cols`] reports `1` (no
    /// interpolation) for direct consumers.
    pub alpha: f32,
}

/// Refresh result: steady (generation unchanged) / structural (generation was
/// bumped; a borrower must drop its old views).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    Steady(u64),
    Structural(u64),
}

/// Column-store work meters for the host's statistics page.
///
/// `sorts` and `structural` accumulate since the last [`SpriteSoa::take_meters`];
/// `rows` is the latest row count and survives a take. Display data only:
/// never part of the state digest, a save or a play snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpriteMeters {
    /// Latest row count of the column store.
    pub rows: u32,
    /// `sort_render_index` calls since the last take; the addition fast path's
    /// linear merge is not a sort and does not count.
    pub sorts: u64,
    /// Structural refreshes since the last take.
    pub structural: u64,
}

impl Refresh {
    pub fn generation(&self) -> u64 {
        match self {
            Refresh::Steady(g) | Refresh::Structural(g) => *g,
        }
    }
}

/// The default sprite anchor, the centre: what a sprite without the component
/// carries.
const CENTER_ANCHOR: [f32; 2] = [0.5, 0.5];

/// The default texture rectangle and tint of a column row: the whole texture,
/// untinted. A solid row (slot 0) paints the team color instead of the white
/// tint; a missing flash column reads as no flash.
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE_TINT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// Resolve one row's texture binding and final linear tint: the slot and the
/// region rectangle come from the host's table via the entity's asset
/// identity, an unmapped (or absent) GUID draws slot 0 with the whole image,
/// and the tint is the entity's [`SpriteColor`] when present, white for a
/// textured row without one, the team color for a solid one.
fn resolve_texture(
    slots: Option<&TextureSlots>,
    texture: Option<&SpriteTexture>,
    color: Option<&SpriteColor>,
    team: u8,
) -> (u32, [f32; 4], [f32; 4]) {
    let (slot, uv) = match texture.and_then(|texture| {
        slots
            .and_then(|slots| slots.get(texture.guid))
            .map(|binding| (binding, texture.region))
    }) {
        Some((binding, region)) => (binding.slot, binding.uv(region)),
        None => (0, FULL_UV),
    };
    let tint = match color {
        Some(color) => sprite_color_linear(*color),
        None if slot == 0 => {
            let (r, g, b) = team_color_linear(team);
            [r, g, b, 1.0]
        }
        None => WHITE_TINT,
    };
    (slot, uv, tint)
}

/// One row's values gathered from the ECS before a structural rebuild.
#[derive(Clone, Copy)]
struct RowEntry {
    entity: Entity,
    x: f64,
    y: f64,
    linear: Mat2,
    width: f32,
    height: f32,
    team: u8,
    texture: u32,
    uv: [f32; 4],
    anchor: [f32; 2],
    tint: [f32; 4],
    flash: f32,
    visibility: VisibilityLayer,
    order: RenderOrder,
    serial: OrderSerial,
    global_y: f32,
}

/// Resolve one entity's row values from its sprite components. Shared by the
/// full collect and the addition fast path so both resolve rows identically.
#[allow(clippy::too_many_arguments)]
fn resolve_row(
    entity: Entity,
    global: &GlobalTransform,
    rect: Option<&SpriteRect>,
    team: &Team,
    order: &RenderOrder,
    serial: &OrderSerial,
    visibility: Option<&VisibilityLayer>,
    texture: Option<&SpriteTexture>,
    anchor: Option<&SpriteAnchor>,
    color: Option<&SpriteColor>,
    slots: Option<&TextureSlots>,
) -> RowEntry {
    let translation = global.translation();
    let base = resolve_sprite_rect(texture, rect, slots);
    let (texture, uv, tint) = resolve_texture(slots, texture, color, team.0);
    RowEntry {
        entity,
        x: translation.x as f64,
        y: translation.y as f64,
        linear: global.linear(),
        width: base.width,
        height: base.height,
        team: team.0,
        texture,
        uv,
        anchor: anchor.map_or(CENTER_ANCHOR, |anchor| anchor.0.to_array()),
        tint,
        flash: 0.0,
        visibility: visibility.copied().unwrap_or_default(),
        order: *order,
        serial: *serial,
        global_y: translation.y,
    }
}

pub struct SpriteSoa {
    x: Vec<f64>,
    y: Vec<f64>,
    prev_x: Vec<f64>,
    prev_y: Vec<f64>,
    linear: Vec<Mat2>,
    width: Vec<f32>,
    height: Vec<f32>,
    team: Vec<u8>,
    texture: Vec<u32>,
    uv: Vec<[f32; 4]>,
    anchor: Vec<[f32; 2]>,
    tint: Vec<[f32; 4]>,
    flash: Vec<f32>,
    visibility: Vec<VisibilityLayer>,
    render_index: Vec<u32>,
    order: Vec<RenderOrder>,
    serial: Vec<OrderSerial>,
    global_y: Vec<f32>,
    entity_of: Vec<Entity>,
    row_of: EntityHashMap<u32>,
    generation: u64,
    last_rev: u64,
    lent: bool,
    /// Structural change not yet applied (waiting for the borrower's `rebuild`).
    rebuild_pending: bool,
    /// `sort_render_index` calls since the last meter take (display only).
    sorts: u64,
    /// Structural refreshes since the last meter take (display only).
    structural: u64,
    /// Visibility mask the current `render_index` was sorted under.
    sort_mask: u32,
    /// A sort key, row visibility or the mask changed since the last sort.
    sort_dirty: bool,
}

impl Default for SpriteSoa {
    fn default() -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            prev_x: Vec::new(),
            prev_y: Vec::new(),
            linear: Vec::new(),
            width: Vec::new(),
            height: Vec::new(),
            team: Vec::new(),
            texture: Vec::new(),
            uv: Vec::new(),
            anchor: Vec::new(),
            tint: Vec::new(),
            flash: Vec::new(),
            visibility: Vec::new(),
            render_index: Vec::new(),
            order: Vec::new(),
            serial: Vec::new(),
            global_y: Vec::new(),
            entity_of: Vec::new(),
            row_of: EntityHashMap::default(),
            generation: 0,
            last_rev: 0,
            lent: false,
            rebuild_pending: false,
            sorts: 0,
            structural: 0,
            sort_mask: 0,
            sort_dirty: true,
        }
    }
}

impl SpriteSoa {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn len(&self) -> usize {
        self.width.len()
    }

    pub fn is_empty(&self) -> bool {
        self.width.is_empty()
    }

    pub fn lent(&self) -> bool {
        self.lent
    }

    /// Whether the rows are behind the ECS structure revision `rev`: the
    /// comparison `refresh` makes to tell a structural frame from a steady one.
    pub fn is_behind(&self, rev: u64) -> bool {
        self.last_rev != rev
    }

    /// Full column view. While lent x/y are empty (they live in the JS buffer);
    /// render consumers must go through the binding's `with_sprite_columns`.
    pub fn cols(&self) -> SpriteCols<'_> {
        SpriteCols {
            x: &self.x,
            y: &self.y,
            prev_x: &self.prev_x,
            prev_y: &self.prev_y,
            linear: &self.linear,
            width: &self.width,
            height: &self.height,
            team: &self.team,
            texture: &self.texture,
            uv: &self.uv,
            anchor: &self.anchor,
            tint: &self.tint,
            flash: &self.flash,
            render_index: &self.render_index,
            generation: self.generation,
            alpha: 1.0,
        }
    }

    /// Refresh once per tick. Steady frames rewrite values in place (no row
    /// renumbering); structural frames rebuild rows and bump the generation.
    /// Rows are filtered out of `render_index` by the world's visibility mask
    /// (a missing component belongs to the default slot; a missing mask hides
    /// nothing).
    pub fn refresh(&mut self, world: &mut World, rev: u64) -> Refresh {
        let structural = rev != self.last_rev;
        let mask = layer_mask_of(world);
        // Texture uploads do not bump `StructureRev`; the slot table is read
        // again on every refresh (cloned: one buffer) so a finished load
        // reaches steady rows without a structural rebuild.
        let slots = world.get_resource::<TextureSlots>().cloned();
        if structural {
            self.last_rev = rev;
            self.generation += 1;
            self.rebuild_pending = self.lent;
            self.structural = self.structural.saturating_add(1);
        }
        if self.lent {
            if !self.rebuild_pending {
                self.refresh_columns_only(world, mask, slots.as_ref());
            }
        } else if structural {
            let delta = world
                .get_resource_mut::<StructureDelta>()
                .map(|mut delta| std::mem::take(&mut *delta));
            let delta = delta.as_ref();
            if !self.refresh_removed(world, mask, slots.as_ref(), delta)
                && !self.refresh_added(world, mask, slots.as_ref(), delta)
            {
                let entries = Self::collect(world, slots.as_ref());
                self.rebuild_rows(&entries, mask);
            }
        } else {
            self.refresh_steady(world, mask, slots.as_ref());
        }
        if structural {
            Refresh::Structural(self.generation)
        } else {
            Refresh::Steady(self.generation)
        }
    }

    /// Removal-only structural fast path: surviving rows are refreshed in
    /// place by the steady query and then compacted in old survivor row order,
    /// matching the full collect + rebuild rows item for item. Returns `false`
    /// when the full path must run instead (first build, empty or unknown
    /// delta, additions, hidden rows, or any mismatch between the delta and
    /// the ECS).
    fn refresh_removed(
        &mut self,
        world: &mut World,
        mask: u32,
        slots: Option<&TextureSlots>,
        delta: Option<&StructureDelta>,
    ) -> bool {
        let Some(delta) = delta else {
            return false;
        };
        if delta.added != 0 || delta.removed.is_empty() || self.is_empty() {
            return false;
        }
        let mut removed_rows: Vec<usize> = Vec::with_capacity(delta.removed.len());
        for entity in &delta.removed {
            if let Some(row) = self.row_of.get(entity).copied() {
                removed_rows.push(row as usize);
            }
        }
        removed_rows.sort_unstable();
        removed_rows.dedup();
        if removed_rows.is_empty() {
            return false;
        }
        // The full rebuild drops every hidden node; a hidden node that still
        // owns a row means a visibility change the removal delta cannot see.
        {
            let mut query = world.query::<(Entity, &SceneNodeMeta)>();
            if query
                .iter(world)
                .any(|(entity, meta)| meta.hidden && self.row_of.contains_key(&entity))
            {
                return false;
            }
        }
        let old_len = self.len();
        let survivor_count = old_len - removed_rows.len();
        let mut matched = 0usize;
        let mut dirty = false;
        {
            let mut query = world.query::<(
                Entity,
                &GlobalTransform,
                Option<&SpriteRect>,
                &Team,
                &RenderOrder,
                &OrderSerial,
                Option<&VisibilityLayer>,
                Option<&SpriteTexture>,
                Option<&SpriteAnchor>,
                Option<&SpriteColor>,
            )>();
            for (entity, global, rect, team, order, serial, visibility, texture, anchor, color) in
                query.iter(world)
            {
                let Some(row) = self.row_of.get(&entity).copied() else {
                    // A visible entity without a row is an addition the full
                    // rebuild would append; hidden nodes are filtered there.
                    if !world
                        .get::<SceneNodeMeta>(entity)
                        .is_some_and(|meta| meta.hidden)
                    {
                        return false;
                    }
                    continue;
                };
                let row = row as usize;
                if removed_rows.binary_search(&row).is_ok() {
                    // Still matching the row query after losing its local
                    // transform: the full rebuild keeps the row.
                    return false;
                }
                matched += 1;
                let translation = global.translation();
                self.x[row] = translation.x as f64;
                self.y[row] = translation.y as f64;
                self.linear[row] = global.linear();
                let base = resolve_sprite_rect(texture, rect, slots);
                self.width[row] = base.width;
                self.height[row] = base.height;
                self.team[row] = team.0;
                let (texture, uv, tint) = resolve_texture(slots, texture, color, team.0);
                self.texture[row] = texture;
                self.uv[row] = uv;
                self.anchor[row] = anchor.map_or(CENTER_ANCHOR, |anchor| anchor.0.to_array());
                self.tint[row] = tint;
                let visibility = visibility.copied().unwrap_or_default();
                if self.visibility[row] != visibility {
                    self.visibility[row] = visibility;
                    dirty = true;
                }
                if self.order[row] != *order {
                    self.order[row] = *order;
                    dirty = true;
                }
                if order.y_sort {
                    dirty = true;
                }
                if self.serial[row] != *serial {
                    self.serial[row] = *serial;
                    dirty = true;
                }
                self.global_y[row] = translation.y;
            }
        }
        if matched != survivor_count {
            return false;
        }
        for &row in &removed_rows {
            if let Some(entity) = self.entity_of.get(row).copied() {
                self.row_of.remove(&entity);
            }
        }
        // Each gap between removed rows is one contiguous segment; bulk-move
        // the survivors of every column with `copy_within` instead of a
        // per-row scalar copy.
        let mut segments: Vec<(usize, usize, usize)> = Vec::with_capacity(removed_rows.len());
        let mut start = 0usize;
        let mut removed_before = 0usize;
        for &row in &removed_rows {
            if start < row && removed_before > 0 {
                segments.push((start, row, start - removed_before));
            }
            removed_before += 1;
            start = row + 1;
        }
        if start < old_len && removed_before > 0 {
            segments.push((start, old_len, start - removed_before));
        }
        macro_rules! compact_column {
            ($column:ident) => {{
                for &(start, end, dest) in &segments {
                    self.$column.copy_within(start..end, dest);
                }
                self.$column.truncate(survivor_count);
            }};
        }
        compact_column!(x);
        compact_column!(y);
        compact_column!(linear);
        compact_column!(width);
        compact_column!(height);
        compact_column!(team);
        compact_column!(texture);
        compact_column!(uv);
        compact_column!(anchor);
        compact_column!(tint);
        compact_column!(visibility);
        compact_column!(order);
        compact_column!(serial);
        compact_column!(global_y);
        compact_column!(entity_of);
        self.flash.truncate(survivor_count);
        self.flash.fill(0.0);
        // Surviving rows shift down by the removed rows before them; update
        // the table in place instead of re-hashing every entity.
        let first_removed = removed_rows[0];
        for (_, row) in self.row_of.iter_mut() {
            let old = *row as usize;
            if old <= first_removed {
                continue;
            }
            let shift = removed_rows.partition_point(|&removed| removed < old);
            *row = (old - shift) as u32;
        }
        self.prev_x.resize(survivor_count, 0.0);
        self.prev_x.copy_from_slice(&self.x);
        self.prev_y.resize(survivor_count, 0.0);
        self.prev_y.copy_from_slice(&self.y);
        if dirty || self.sort_dirty || mask != self.sort_mask {
            self.sort_render_index(mask);
        } else {
            self.remap_removed_render_index(&removed_rows);
        }
        true
    }

    /// Removal frame with no key, visibility or mask change: surviving rows
    /// keep their keys and relative row order, so map every old row to its
    /// compacted row, drop the removed ones from the old draw order and shift
    /// the rest down.
    fn remap_removed_render_index(&mut self, removed_rows: &[usize]) {
        let old_len = self.len() + removed_rows.len();
        let mut remap: Vec<u32> = Vec::with_capacity(old_len);
        let mut next_removed = 0usize;
        for old in 0..old_len {
            if removed_rows.get(next_removed) == Some(&old) {
                remap.push(u32::MAX);
                next_removed += 1;
            } else {
                remap.push((old - next_removed) as u32);
            }
        }
        let mut filtered: Vec<u32> = Vec::with_capacity(self.render_index.len());
        for &row in &self.render_index {
            let mapped = remap[row as usize];
            if mapped != u32::MAX {
                filtered.push(mapped);
            }
        }
        self.render_index = filtered;
    }

    /// Addition-only structural fast path: existing rows are refreshed in place
    /// by the steady query and entities without a row are appended at the tail
    /// in `(OrderSerial, entity bits)` order, matching the full collect +
    /// rebuild rows item for item. Returns `false` when the full path must run
    /// instead (missing or non-addition delta, lent store, hidden row, or any
    /// mismatch between the delta and the ECS).
    fn refresh_added(
        &mut self,
        world: &mut World,
        mask: u32,
        slots: Option<&TextureSlots>,
        delta: Option<&StructureDelta>,
    ) -> bool {
        let Some(delta) = delta else {
            return false;
        };
        if self.lent || delta.added == 0 || !delta.removed.is_empty() {
            return false;
        }
        let old_len = self.len();
        let mut matched = 0usize;
        let mut added: Vec<RowEntry> = Vec::new();
        let mut dirty = false;
        {
            let mut query = world.query::<(
                Entity,
                &GlobalTransform,
                Option<&SpriteRect>,
                &Team,
                &RenderOrder,
                &OrderSerial,
                Option<&VisibilityLayer>,
                Option<&SpriteTexture>,
                Option<&SpriteAnchor>,
                Option<&SpriteColor>,
                Option<&SceneNodeMeta>,
            )>();
            for (
                entity,
                global,
                rect,
                team,
                order,
                serial,
                visibility,
                texture,
                anchor,
                color,
                meta,
            ) in query.iter(world)
            {
                let hidden = meta.is_some_and(|meta| meta.hidden);
                let Some(row) = self.row_of.get(&entity).copied() else {
                    if !hidden {
                        added.push(resolve_row(
                            entity, global, rect, team, order, serial, visibility, texture, anchor,
                            color, slots,
                        ));
                    }
                    continue;
                };
                if hidden {
                    // The full rebuild drops hidden nodes; a hidden node that
                    // still owns a row is a visibility change the delta cannot
                    // see.
                    return false;
                }
                let row = row as usize;
                if row >= old_len || self.entity_of.get(row) != Some(&entity) {
                    return false;
                }
                matched += 1;
                let entry = resolve_row(
                    entity, global, rect, team, order, serial, visibility, texture, anchor, color,
                    slots,
                );
                self.x[row] = entry.x;
                self.y[row] = entry.y;
                self.linear[row] = entry.linear;
                self.width[row] = entry.width;
                self.height[row] = entry.height;
                self.team[row] = entry.team;
                self.texture[row] = entry.texture;
                self.uv[row] = entry.uv;
                self.anchor[row] = entry.anchor;
                self.tint[row] = entry.tint;
                if self.visibility[row] != entry.visibility {
                    self.visibility[row] = entry.visibility;
                    dirty = true;
                }
                if self.order[row] != entry.order {
                    self.order[row] = entry.order;
                    dirty = true;
                }
                if entry.order.y_sort {
                    dirty = true;
                }
                if self.serial[row] != entry.serial {
                    self.serial[row] = entry.serial;
                    dirty = true;
                }
                self.global_y[row] = entry.global_y;
            }
        }
        // An existing row whose entity no longer matches the row query means a
        // component change the addition delta cannot see: let the full path
        // drop it like a rebuild would.
        if matched != old_len {
            return false;
        }
        added.sort_by_key(|entry| (entry.serial, entry.entity.to_bits()));
        let new_start = old_len;
        for (offset, entry) in added.iter().enumerate() {
            let row = new_start + offset;
            self.x.push(entry.x);
            self.y.push(entry.y);
            self.linear.push(entry.linear);
            self.width.push(entry.width);
            self.height.push(entry.height);
            self.team.push(entry.team);
            self.texture.push(entry.texture);
            self.uv.push(entry.uv);
            self.anchor.push(entry.anchor);
            self.tint.push(entry.tint);
            self.flash.push(entry.flash);
            self.visibility.push(entry.visibility);
            self.order.push(entry.order);
            self.serial.push(entry.serial);
            self.global_y.push(entry.global_y);
            self.entity_of.push(entry.entity);
            self.row_of.insert(entry.entity, row as u32);
        }
        // Structural frames start with prev = current and no flash, for every
        // row including the appended ones.
        self.flash.fill(0.0);
        let new_len = self.len();
        self.prev_x.resize(new_len, 0.0);
        self.prev_x.copy_from_slice(&self.x);
        self.prev_y.resize(new_len, 0.0);
        self.prev_y.copy_from_slice(&self.y);
        if dirty || self.sort_dirty || mask != self.sort_mask {
            self.sort_render_index(mask);
        } else {
            self.merge_added_render_index(new_start, mask);
        }
        true
    }

    /// Addition frame with an intact draw order: sort only the newly appended
    /// visible rows by their render keys and merge them linearly into the old
    /// `render_index`. Equal keys keep the row order a full stable sort gives:
    /// older rows precede appended rows, and appended rows are already in row
    /// order.
    fn merge_added_render_index(&mut self, new_start: usize, mask: u32) {
        let len = self.len();
        let mut added: Vec<(u32, RenderKey)> = Vec::new();
        for row in new_start..len {
            if !layer_visible(self.visibility[row].0, mask) {
                continue;
            }
            added.push((
                row as u32,
                RenderKey::for_row(self.order[row], self.global_y[row], self.serial[row]),
            ));
        }
        added.sort_by(|a, b| a.1.cmp_total(&b.1));
        let previous = std::mem::take(&mut self.render_index);
        let mut merged: Vec<u32> = Vec::with_capacity(previous.len() + added.len());
        let mut added_iter = added.into_iter().peekable();
        for &row in &previous {
            let key = RenderKey::for_row(
                self.order[row as usize],
                self.global_y[row as usize],
                self.serial[row as usize],
            );
            while let Some(&(new_row, new_key)) = added_iter.peek() {
                if new_key.cmp_total(&key) != std::cmp::Ordering::Less {
                    break;
                }
                merged.push(new_row);
                added_iter.next();
            }
            merged.push(row);
        }
        merged.extend(added_iter.map(|(row, _)| row));
        self.render_index = merged;
        self.sort_mask = mask;
        self.sort_dirty = false;
    }

    fn collect(world: &mut World, slots: Option<&TextureSlots>) -> Vec<RowEntry> {
        let mut query = world.query::<(
            Entity,
            &GlobalTransform,
            Option<&SpriteRect>,
            &Team,
            &RenderOrder,
            &OrderSerial,
            Option<&VisibilityLayer>,
            Option<&SpriteTexture>,
            Option<&SpriteAnchor>,
            Option<&SpriteColor>,
            Option<&SceneNodeMeta>,
        )>();
        query
            .iter(world)
            .filter(|(_, _, _, _, _, _, _, _, _, _, meta)| !meta.is_some_and(|meta| meta.hidden))
            .map(
                |(
                    entity,
                    global,
                    rect,
                    team,
                    order,
                    serial,
                    visibility,
                    texture,
                    anchor,
                    color,
                    _,
                )| {
                    resolve_row(
                        entity, global, rect, team, order, serial, visibility, texture, anchor,
                        color, slots,
                    )
                },
            )
            .collect()
    }

    /// Rebuild rows: surviving entities keep their old row order, new entities
    /// are appended in `(OrderSerial, entity bits)` order. Structural frames
    /// start with `prev = current` (no interpolation across a rebuild).
    fn rebuild_rows(&mut self, entries: &[RowEntry], mask: u32) {
        self.sort_dirty = true;
        let mut index_of: EntityHashMap<u32> = EntityHashMap::default();
        for (index, entry) in entries.iter().enumerate() {
            index_of.insert(entry.entity, index as u32);
        }
        let mut kept = vec![false; entries.len()];
        let mut order: Vec<u32> = Vec::with_capacity(entries.len());
        for entity in &self.entity_of {
            if let Some(&index) = index_of.get(entity) {
                let index = index as usize;
                if !kept[index] {
                    kept[index] = true;
                    order.push(index as u32);
                }
            }
        }
        let mut fresh: Vec<u32> = (0..entries.len() as u32)
            .filter(|index| !kept[*index as usize])
            .collect();
        fresh.sort_by_key(|index| {
            let entry = &entries[*index as usize];
            (entry.serial, entry.entity.to_bits())
        });
        order.extend_from_slice(&fresh);
        self.apply_rows(entries, &order, mask);
    }

    fn apply_rows(&mut self, entries: &[RowEntry], order: &[u32], mask: u32) {
        self.x.clear();
        self.y.clear();
        self.linear.clear();
        self.width.clear();
        self.height.clear();
        self.team.clear();
        self.texture.clear();
        self.uv.clear();
        self.anchor.clear();
        self.tint.clear();
        self.flash.clear();
        self.visibility.clear();
        self.order.clear();
        self.serial.clear();
        self.global_y.clear();
        self.entity_of.clear();
        self.row_of.clear();
        for (row, &index) in order.iter().enumerate() {
            let entry = &entries[index as usize];
            self.x.push(entry.x);
            self.y.push(entry.y);
            self.linear.push(entry.linear);
            self.width.push(entry.width);
            self.height.push(entry.height);
            self.team.push(entry.team);
            self.texture.push(entry.texture);
            self.uv.push(entry.uv);
            self.anchor.push(entry.anchor);
            self.tint.push(entry.tint);
            self.flash.push(entry.flash);
            self.visibility.push(entry.visibility);
            self.order.push(entry.order);
            self.serial.push(entry.serial);
            self.global_y.push(entry.global_y);
            self.entity_of.push(entry.entity);
            self.row_of.insert(entry.entity, row as u32);
        }
        self.prev_x.clear();
        self.prev_x.extend_from_slice(&self.x);
        self.prev_y.clear();
        self.prev_y.extend_from_slice(&self.y);
        self.sort_render_index(mask);
    }

    /// Steady frame: prev = old current (`mem::swap`, O(1)), then current is
    /// rewritten by stable row.
    fn refresh_steady(&mut self, world: &mut World, mask: u32, slots: Option<&TextureSlots>) {
        let len = self.len();
        std::mem::swap(&mut self.x, &mut self.prev_x);
        std::mem::swap(&mut self.y, &mut self.prev_y);
        if self.x.len() != len {
            self.x.resize(len, 0.0);
        }
        if self.y.len() != len {
            self.y.resize(len, 0.0);
        }
        let mut query = world.query::<(
            Entity,
            &GlobalTransform,
            Option<&SpriteRect>,
            &Team,
            &RenderOrder,
            &OrderSerial,
            Option<&VisibilityLayer>,
            Option<&SpriteTexture>,
            Option<&SpriteAnchor>,
            Option<&SpriteColor>,
        )>();
        let mut dirty = false;
        for (entity, global, rect, team, order, serial, visibility, texture, anchor, color) in
            query.iter(world)
        {
            let Some(row) = self.row_of.get(&entity).copied() else {
                continue;
            };
            let row = row as usize;
            let translation = global.translation();
            self.x[row] = translation.x as f64;
            self.y[row] = translation.y as f64;
            self.linear[row] = global.linear();
            let base = resolve_sprite_rect(texture, rect, slots);
            self.width[row] = base.width;
            self.height[row] = base.height;
            self.team[row] = team.0;
            let (texture, uv, tint) = resolve_texture(slots, texture, color, team.0);
            self.texture[row] = texture;
            self.uv[row] = uv;
            self.anchor[row] = anchor.map_or(CENTER_ANCHOR, |anchor| anchor.0.to_array());
            self.tint[row] = tint;
            let visibility = visibility.copied().unwrap_or_default();
            if self.visibility[row] != visibility {
                self.visibility[row] = visibility;
                dirty = true;
            }
            if self.order[row] != *order {
                self.order[row] = *order;
                dirty = true;
            }
            if order.y_sort {
                dirty = true;
            }
            if self.serial[row] != *serial {
                self.serial[row] = *serial;
                dirty = true;
            }
            self.global_y[row] = translation.y;
        }
        // Missing history (first frame after a lend/restore) means no
        // interpolation: prev := current instead of exposing zeros.
        if self.prev_x.len() != len {
            self.prev_x.clone_from(&self.x);
        }
        if self.prev_y.len() != len {
            self.prev_y.clone_from(&self.y);
        }
        self.refresh_render_index(mask, dirty);
    }

    /// Lent steady frame: x/y own memory is out; refresh the owning columns and
    /// the sort index only.
    fn refresh_columns_only(&mut self, world: &mut World, mask: u32, slots: Option<&TextureSlots>) {
        let mut query = world.query::<(
            Entity,
            &GlobalTransform,
            Option<&SpriteRect>,
            &Team,
            &RenderOrder,
            &OrderSerial,
            Option<&VisibilityLayer>,
            Option<&SpriteTexture>,
            Option<&SpriteAnchor>,
            Option<&SpriteColor>,
        )>();
        let mut dirty = false;
        for (entity, global, rect, team, order, serial, visibility, texture, anchor, color) in
            query.iter(world)
        {
            let Some(row) = self.row_of.get(&entity).copied() else {
                continue;
            };
            let row = row as usize;
            self.linear[row] = global.linear();
            let base = resolve_sprite_rect(texture, rect, slots);
            self.width[row] = base.width;
            self.height[row] = base.height;
            self.team[row] = team.0;
            let (texture, uv, tint) = resolve_texture(slots, texture, color, team.0);
            self.texture[row] = texture;
            self.uv[row] = uv;
            self.anchor[row] = anchor.map_or(CENTER_ANCHOR, |anchor| anchor.0.to_array());
            self.tint[row] = tint;
            let visibility = visibility.copied().unwrap_or_default();
            if self.visibility[row] != visibility {
                self.visibility[row] = visibility;
                dirty = true;
            }
            if self.order[row] != *order {
                self.order[row] = *order;
                dirty = true;
            }
            if order.y_sort {
                dirty = true;
            }
            if self.serial[row] != *serial {
                self.serial[row] = *serial;
                dirty = true;
            }
            self.global_y[row] = global.translation().y;
        }
        self.refresh_render_index(mask, dirty);
    }

    /// Recompute the render permutation from row columns (rows never move):
    /// only rows whose visibility-layer slot the mask keeps visible enter
    /// `render_index`, in draw order. Keys come from `RenderKey::for_row`; the
    /// stable sort keeps rows with equal keys in row order. This is the full
    /// sort path; a refresh skips it while keys, visibility and mask hold.
    fn sort_render_index(&mut self, mask: u32) {
        self.sorts = self.sorts.saturating_add(1);
        let len = self.len();
        let mut visible: Vec<(u32, RenderKey)> = Vec::with_capacity(len);
        for row in 0..len {
            if !layer_visible(self.visibility[row].0, mask) {
                continue;
            }
            visible.push((
                row as u32,
                RenderKey::for_row(self.order[row], self.global_y[row], self.serial[row]),
            ));
        }
        visible.sort_by(|a, b| a.1.cmp_total(&b.1));
        self.render_index.clear();
        self.render_index
            .extend(visible.into_iter().map(|(row, _)| row));
        self.sort_mask = mask;
        self.sort_dirty = false;
    }

    /// Sort only when the keys, a row's visibility slot or the mask changed
    /// since the last sort; otherwise the previous permutation still holds.
    fn refresh_render_index(&mut self, mask: u32, dirty: bool) {
        if dirty || self.sort_dirty || mask != self.sort_mask {
            self.sort_render_index(mask);
        }
    }

    /// Lent-state x/y write: ECS values go into the borrower-provided slices by
    /// stable row (`row_of`), never by query order. Too-small slices or a row
    /// desync return `Err(needed)` (red text, no panic, no silent truncation).
    ///
    /// The buffer still holds the previous tick when the window opens, so its
    /// old values move into `prev_x`/`prev_y` before the new ones land; that
    /// is what keeps render interpolation continuous on the lent path.
    pub fn write_xy(
        &mut self,
        world: &mut World,
        x: &mut [f64],
        y: &mut [f64],
    ) -> Result<usize, usize> {
        let len = self.len();
        if x.len() < len || y.len() < len {
            return Err(len);
        }
        // Missing history (first window after a lend/shape change): start from
        // the buffer's own values instead of drawing from zeros.
        if self.prev_x.len() != len {
            self.prev_x.clear();
            self.prev_x.extend_from_slice(&x[..len]);
        }
        if self.prev_y.len() != len {
            self.prev_y.clear();
            self.prev_y.extend_from_slice(&y[..len]);
        }
        let mut query = world.query::<(Entity, &GlobalTransform)>();
        for (entity, global) in query.iter(world) {
            // A transform with no sprite row (a marker node, an authored
            // non-sprite) has no column to update: skip it. Query order is not
            // stable across world construction, so treating it as an error
            // would make the whole window depend on which entity was visited
            // first.
            let Some(row) = self.row_of.get(&entity).copied() else {
                continue;
            };
            let row = row as usize;
            if row >= len {
                return Err(len);
            }
            self.prev_x[row] = x[row];
            self.prev_y[row] = y[row];
            let translation = global.translation();
            x[row] = translation.x as f64;
            y[row] = translation.y as f64;
        }
        Ok(len)
    }

    /// Render sort key of one row (`(layer, y|z, OrderSerial)`); `None` for a
    /// row outside the table. The tile plane merges its chunk rows into the
    /// same draw index with the same keys.
    pub(crate) fn row_key(&self, row: u32) -> Option<RenderKey> {
        let row = row as usize;
        Some(RenderKey::for_row(
            *self.order.get(row)?,
            *self.global_y.get(row)?,
            *self.serial.get(row)?,
        ))
    }

    /// Structural rebuild requested by the borrower after detaching old
    /// buffers. Uses the same survivor-row logic as `refresh`; the generation
    /// was already bumped by the structural refresh (not repeated here).
    pub fn rebuild(&mut self, world: &mut World) -> u64 {
        let mask = layer_mask_of(world);
        let slots = world.get_resource::<TextureSlots>().cloned();
        if let Some(mut delta) = world.get_resource_mut::<StructureDelta>() {
            delta.clear();
        }
        let entries = Self::collect(world, slots.as_ref());
        self.rebuild_rows(&entries, mask);
        self.lent = false;
        self.rebuild_pending = false;
        self.generation
    }

    /// Lend: x/y column ownership moves out (zero-copy JS ArrayBuffer source).
    /// linear/size/team/prev/order stay here (render upload needs them, and they have
    /// no JS shape constraint).
    pub fn take_xy(&mut self) -> (Vec<f64>, Vec<f64>) {
        self.lent = true;
        (std::mem::take(&mut self.x), std::mem::take(&mut self.y))
    }

    /// Return lent x/y (tests / rollback path); lengths align to `size`.
    pub fn restore_xy(&mut self, mut x: Vec<f64>, mut y: Vec<f64>) {
        x.truncate(self.len());
        y.truncate(self.len());
        self.x = x;
        self.y = y;
        self.lent = false;
        self.rebuild_pending = false;
    }

    /// Take the column-store work meters, resetting `sorts` and `structural`;
    /// `rows` keeps the latest row count.
    pub fn take_meters(&mut self) -> SpriteMeters {
        let meters = SpriteMeters {
            rows: u32::try_from(self.len()).unwrap_or(u32::MAX),
            sorts: self.sorts,
            structural: self.structural,
        };
        self.sorts = 0;
        self.structural = 0;
        meters
    }

    /// Visible rows in draw order (`Vec<u32>` of SoA row numbers); an empty
    /// slice means no sprite is drawn.
    pub fn render_index(&self) -> &[u32] {
        &self.render_index
    }

    /// Previous-tick x column for render interpolation.
    pub fn prev_x(&self) -> &[f64] {
        &self.prev_x
    }

    /// Previous-tick y column for render interpolation.
    pub fn prev_y(&self) -> &[f64] {
        &self.prev_y
    }

    /// Stable SoA row of an entity; `None` once it left the sprite set.
    pub fn row_of(&self, entity: Entity) -> Option<u32> {
        self.row_of.get(&entity).copied()
    }

    /// Write one row's white-flash amount: presentation state the host derives
    /// from its own timers, never simulation state. Rows are stable between
    /// structure rebuilds; a row outside the table is ignored and the amount
    /// clamps to `0..=1` (a non-finite value reads as no flash).
    pub fn set_flash(&mut self, row: u32, amount: f32) {
        let Some(slot) = self.flash.get_mut(row as usize) else {
            return;
        };
        *slot = if amount.is_finite() {
            amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::AssetGuid;
    use crate::layers::{layer_visible, LayerMask, LAYER_MASK_ALL};
    use crate::ordering::RenderKey;
    use crate::world::EngineWorld;
    use glam::Vec2;

    #[derive(Debug, PartialEq)]
    struct Snapshot {
        x: Vec<f64>,
        y: Vec<f64>,
        prev_x: Vec<f64>,
        prev_y: Vec<f64>,
        linear: Vec<Mat2>,
        width: Vec<f32>,
        height: Vec<f32>,
        team: Vec<u8>,
        texture: Vec<u32>,
        uv: Vec<[f32; 4]>,
        anchor: Vec<[f32; 2]>,
        tint: Vec<[f32; 4]>,
        flash: Vec<f32>,
        visibility: Vec<VisibilityLayer>,
        order: Vec<RenderOrder>,
        serial: Vec<OrderSerial>,
        global_y: Vec<f32>,
        entity_of: Vec<Entity>,
        row_of: Vec<(u64, u32)>,
        render_index: Vec<u32>,
        generation: u64,
        last_rev: u64,
        lent: bool,
        rebuild_pending: bool,
    }

    fn snapshot(sprites: &SpriteSoa) -> Snapshot {
        let mut row_of: Vec<(u64, u32)> = sprites
            .row_of
            .iter()
            .map(|(entity, row)| (entity.to_bits(), *row))
            .collect();
        row_of.sort_unstable();
        Snapshot {
            x: sprites.x.clone(),
            y: sprites.y.clone(),
            prev_x: sprites.prev_x.clone(),
            prev_y: sprites.prev_y.clone(),
            linear: sprites.linear.clone(),
            width: sprites.width.clone(),
            height: sprites.height.clone(),
            team: sprites.team.clone(),
            texture: sprites.texture.clone(),
            uv: sprites.uv.clone(),
            anchor: sprites.anchor.clone(),
            tint: sprites.tint.clone(),
            flash: sprites.flash.clone(),
            visibility: sprites.visibility.clone(),
            order: sprites.order.clone(),
            serial: sprites.serial.clone(),
            global_y: sprites.global_y.clone(),
            entity_of: sprites.entity_of.clone(),
            row_of,
            render_index: sprites.render_index.clone(),
            generation: sprites.generation,
            last_rev: sprites.last_rev,
            lent: sprites.lent,
            rebuild_pending: sprites.rebuild_pending,
        }
    }

    fn snapshot_row(snap: &Snapshot, entity: Entity) -> Option<u32> {
        snap.row_of
            .iter()
            .find(|(bits, _)| *bits == entity.to_bits())
            .map(|(_, row)| *row)
    }

    /// Run the structural refresh and then compare the resulting state with a
    /// full `collect + rebuild_rows` pass over the same world.
    fn refresh_and_compare_full(world: &mut EngineWorld) -> Snapshot {
        let before = world.sprites().generation();
        let refresh = world.refresh_sprites();
        assert_eq!(refresh, Refresh::Structural(before + 1));
        let state = snapshot(world.sprites());
        let generation = world.sprites_rebuild();
        assert_eq!(generation, state.generation);
        assert_eq!(
            snapshot(world.sprites()),
            state,
            "refresh state diverged from the full rebuild"
        );
        state
    }

    fn spawn_scene_sprite(
        world: &mut EngineWorld,
        x: f32,
        y: f32,
        serial: u64,
        hidden: bool,
    ) -> Entity {
        let local = LocalTransform::from_translation(Vec2::new(x, y));
        let meta = SceneNodeMeta {
            source_id: serial as u32,
            source_asset: AssetGuid::nil(),
            local_id: serial as u32,
            name: format!("node {serial}"),
            order: serial as u32,
            visible: !hidden,
            locked: false,
            hidden,
            instance_of: None,
        };
        world
            .world_mut()
            .spawn((
                local,
                GlobalTransform::from_local(local),
                Team(1),
                RenderOrder::default(),
                OrderSerial(serial),
                VisibilityLayer::default(),
                meta,
            ))
            .id()
    }

    #[test]
    fn removal_fast_path_matches_full_rebuild_across_single_chain_and_partial_removals() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..8)
            .map(|i| world.spawn_monster(i as f32 * 10.0, i as f32 * 5.0))
            .collect();
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        let _ = world.tick(1.0 / 60.0);
        let _ = world.tick(1.0 / 60.0);
        let before = snapshot(world.sprites());
        assert!(
            before
                .x
                .iter()
                .zip(before.prev_x.iter())
                .any(|(x, prev)| x != prev),
            "a steady tick leaves previous positions behind"
        );
        let flashed = entities[5];
        let flashed_row = world.sprites().row_of(flashed).expect("row");
        world.sprites_mut().set_flash(flashed_row, 0.75);

        // Single removal.
        world.world_mut().entity_mut(entities[2]).despawn();
        {
            let delta = world.world().resource::<StructureDelta>();
            assert_eq!(delta.added, 0);
            assert!(delta.removed.contains(&entities[2]));
        }
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 7);
        assert!(snapshot_row(&fast, entities[2]).is_none());
        let old_flashed_row = snapshot_row(&before, flashed).expect("old row");
        let removed_old_row = snapshot_row(&before, entities[2]).expect("removed row");
        let expected_flashed_row = if old_flashed_row > removed_old_row {
            old_flashed_row - 1
        } else {
            old_flashed_row
        };
        assert_eq!(
            snapshot_row(&fast, flashed),
            Some(expected_flashed_row),
            "surviving rows keep their old order"
        );
        assert_eq!(world.sprites().row_of(flashed), Some(expected_flashed_row));
        assert!(
            fast.flash.iter().all(|amount| *amount == 0.0),
            "a structural refresh resets flash"
        );
        assert_eq!(
            fast.prev_x, fast.x,
            "a structural refresh starts with prev = current"
        );
        assert_eq!(fast.prev_y, fast.y);
        assert_eq!(fast.render_index.len(), 7);
        {
            let delta = world.world().resource::<StructureDelta>();
            assert_eq!(delta.added, 0);
            assert!(delta.removed.is_empty(), "the consumed delta is cleared");
        }

        // Chain: remove three consecutive rows.
        let survivors = snapshot(world.sprites()).entity_of;
        for entity in &survivors[1..4] {
            world.world_mut().entity_mut(*entity).despawn();
        }
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 4);
        assert_eq!(fast.prev_x, fast.x);
        assert_eq!(fast.prev_y, fast.y);
        assert!(fast.flash.iter().all(|amount| *amount == 0.0));

        // Partial: remove the first and last surviving rows.
        let survivors = snapshot(world.sprites()).entity_of;
        world
            .world_mut()
            .entity_mut(*survivors.first().expect("first row"))
            .despawn();
        world
            .world_mut()
            .entity_mut(*survivors.last().expect("last row"))
            .despawn();
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 2);
        assert_eq!(fast.prev_x, fast.x);
        assert_eq!(fast.prev_y, fast.y);
        assert!(fast.flash.iter().all(|amount| *amount == 0.0));
    }

    #[test]
    fn removal_then_addition_takes_the_full_path_and_matches_rebuild() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..5)
            .map(|i| world.spawn_monster(i as f32 * 10.0, 0.0))
            .collect();
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        let old_order = snapshot(world.sprites()).entity_of;
        world.world_mut().entity_mut(entities[1]).despawn();
        let added = world.spawn_monster(200.0, 300.0);
        {
            let delta = world.world().resource::<StructureDelta>();
            assert!(delta.added > 0, "a spawn records an addition");
            assert!(delta.removed.contains(&entities[1]));
        }
        let state = refresh_and_compare_full(&mut world);
        assert_eq!(state.x.len(), 5);
        let expected_survivors: Vec<Entity> = old_order
            .iter()
            .copied()
            .filter(|entity| *entity != entities[1])
            .collect();
        assert_eq!(
            state.entity_of[..4],
            expected_survivors[..],
            "surviving rows keep their old order"
        );
        assert_eq!(
            state.entity_of[4], added,
            "a new row appends after survivors"
        );
        assert!(world.sprites().row_of(entities[1]).is_none());
        assert_eq!(world.sprites().row_of(added), Some(4));
    }

    #[test]
    fn hidden_scene_nodes_match_full_rebuild_around_removals() {
        let mut world = EngineWorld::new();
        let visible = spawn_scene_sprite(&mut world, 10.0, 10.0, 1, false);
        let hidden = spawn_scene_sprite(&mut world, 20.0, 20.0, 2, true);
        let removable = spawn_scene_sprite(&mut world, 30.0, 30.0, 3, false);
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        assert_eq!(world.sprites().len(), 2);
        assert!(world.sprites().row_of(hidden).is_none());

        // A hidden scene node without a row does not block the fast path.
        world.world_mut().entity_mut(removable).despawn();
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 1);
        assert_eq!(snapshot_row(&fast, visible), Some(0));
        assert!(snapshot_row(&fast, hidden).is_none());

        // A row that became hidden without a structural rev forces the full
        // path so the hidden row leaves like it does in a full rebuild.
        let other = spawn_scene_sprite(&mut world, 40.0, 40.0, 4, false);
        let _ = world.refresh_sprites();
        assert_eq!(world.sprites().len(), 2);
        world
            .world_mut()
            .get_mut::<SceneNodeMeta>(visible)
            .expect("scene node meta")
            .hidden = true;
        world.world_mut().entity_mut(other).despawn();
        let fast = refresh_and_compare_full(&mut world);
        assert!(fast.x.is_empty(), "hidden and removed rows both leave");
        assert!(world.sprites().row_of(visible).is_none());
        assert!(world.sprites().row_of(other).is_none());
    }

    #[test]
    fn empty_single_and_duplicate_removals_match_full_rebuild() {
        let mut world = EngineWorld::new();
        let plain = world.world_mut().spawn(LocalTransform::default()).id();
        let refresh = world.refresh_sprites();
        assert!(matches!(refresh, Refresh::Structural(_)));
        assert!(world.sprites().is_empty());

        // Empty row table with a removal delta falls back to the full path.
        world.world_mut().entity_mut(plain).despawn();
        let state = refresh_and_compare_full(&mut world);
        assert!(state.x.is_empty());

        // Single row removed to empty.
        let single = world.spawn_monster(5.0, 6.0);
        let _ = world.refresh_sprites();
        assert_eq!(world.sprites().len(), 1);
        world.world_mut().entity_mut(single).despawn();
        let fast = refresh_and_compare_full(&mut world);
        assert!(fast.x.is_empty());
        assert!(fast.render_index.is_empty());
        assert!(fast.row_of.is_empty());

        // Duplicate removed ids remove the row once.
        let kept = world.spawn_monster(10.0, 20.0);
        let removed = world.spawn_monster(30.0, 40.0);
        let _ = world.refresh_sprites();
        assert_eq!(world.sprites().len(), 2);
        world.world_mut().entity_mut(removed).despawn();
        {
            let mut delta = world.world_mut().resource_mut::<StructureDelta>();
            delta.removed.push(removed);
            delta.removed.push(removed);
        }
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 1);
        assert_eq!(snapshot_row(&fast, kept), Some(0));
        assert!(snapshot_row(&fast, removed).is_none());
    }

    #[test]
    fn removal_fast_path_applies_directly_on_a_bare_world() {
        let mut world = World::new();
        let mut sprites = SpriteSoa::default();
        let mut entities = Vec::new();
        for i in 0..4u64 {
            let local = LocalTransform::from_translation(Vec2::new(i as f32 * 10.0, i as f32));
            let entity = world
                .spawn((
                    local,
                    GlobalTransform::from_local(local),
                    Team(1),
                    RenderOrder::default(),
                    OrderSerial(i),
                ))
                .id();
            entities.push(entity);
        }
        assert!(matches!(
            sprites.refresh(&mut world, 1),
            Refresh::Structural(1)
        ));
        assert_eq!(sprites.len(), 4);
        world.entity_mut(entities[1]).despawn();
        let delta = StructureDelta {
            added: 0,
            removed: vec![entities[1], entities[1]],
        };
        let applied = sprites.refresh_removed(&mut world, LAYER_MASK_ALL, None, Some(&delta));
        assert!(applied, "a removal-only delta takes the fast path");
        let fast = snapshot(&sprites);
        assert_eq!(fast.x.len(), 3);
        assert!(sprites.row_of(entities[1]).is_none());
        assert_eq!(sprites.row_of(entities[0]), Some(0));
        assert_eq!(sprites.row_of(entities[2]), Some(1));
        assert_eq!(sprites.row_of(entities[3]), Some(2));
        sprites.rebuild(&mut world);
        assert_eq!(snapshot(&sprites), fast);
    }

    #[test]
    fn missing_delta_resource_falls_back_to_the_full_path() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..3)
            .map(|i| world.spawn_monster(i as f32 * 10.0, 0.0))
            .collect();
        let _ = world.refresh_sprites();
        world.world_mut().remove_resource::<StructureDelta>();
        world.world_mut().entity_mut(entities[0]).despawn();
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 2);
        assert!(snapshot_row(&fast, entities[0]).is_none());
    }

    #[test]
    fn removal_while_lent_waits_for_the_borrower_rebuild_and_keeps_the_delta() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..3)
            .map(|i| world.spawn_monster(i as f32 * 10.0, 0.0))
            .collect();
        let _ = world.refresh_sprites();
        let _buffers = world.sprites_mut().take_xy();
        let removed = entities[1];
        world.world_mut().entity_mut(removed).despawn();
        let before = world.sprites().generation();
        let refresh = world.refresh_sprites();
        assert_eq!(refresh, Refresh::Structural(before + 1));
        assert!(world.sprites().lent());
        {
            let delta = world.world().resource::<StructureDelta>();
            assert_eq!(delta.added, 0);
            assert!(delta.removed.contains(&removed));
        }
        let generation = world.sprites_rebuild();
        assert_eq!(generation, before + 1);
        assert!(!world.sprites().lent());
        assert_eq!(world.sprites().len(), 2);
        assert!(world.sprites().row_of(removed).is_none());
        {
            let delta = world.world().resource::<StructureDelta>();
            assert_eq!(delta.added, 0);
            assert!(
                delta.removed.is_empty(),
                "the full rebuild consumes the delta"
            );
        }
        let state = snapshot(world.sprites());
        let _ = world.sprites_rebuild();
        assert_eq!(snapshot(world.sprites()), state);
    }

    #[test]
    fn removal_fast_path_matches_full_rebuild_on_a_large_mixed_removal_set() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..512)
            .map(|i| world.spawn_monster(i as f32 * 3.0, (i % 17) as f32 * 5.0))
            .collect();
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        let _ = world.tick(1.0 / 60.0);
        let order = snapshot(world.sprites()).entity_of;
        let mut remove_indices = vec![0usize, 1, 2, 100, 255, 256, 511];
        remove_indices.extend((10..500).step_by(17));
        remove_indices.sort_unstable();
        remove_indices.dedup();
        for &index in &remove_indices {
            world.world_mut().entity_mut(entities[index]).despawn();
        }
        let fast = refresh_and_compare_full(&mut world);
        assert_eq!(fast.x.len(), 512 - remove_indices.len());
        assert_eq!(fast.prev_x, fast.x);
        assert_eq!(fast.prev_y, fast.y);
        assert!(fast.flash.iter().all(|amount| *amount == 0.0));
        assert_eq!(fast.row_of.len(), fast.entity_of.len());
        for (row, &entity) in fast.entity_of.iter().enumerate() {
            assert_eq!(snapshot_row(&fast, entity), Some(row as u32));
        }
        for &index in &remove_indices {
            assert!(snapshot_row(&fast, entities[index]).is_none());
            assert!(snapshot_row(&fast, order[index]).is_none());
        }
    }

    #[test]
    fn addition_fast_path_matches_full_rebuild_across_batches_and_masks() {
        let mut world = EngineWorld::new();
        world
            .world_mut()
            .insert_resource(LayerMask(LAYER_MASK_ALL & !(1u32 << 1)));
        for i in 0..6 {
            world.spawn_monster(i as f32 * 10.0, i as f32 * 3.0);
        }
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        let _ = world.tick(1.0 / 60.0);
        let before = snapshot(world.sprites());
        assert!(
            before
                .x
                .iter()
                .zip(before.prev_x.iter())
                .any(|(x, prev)| x != prev),
            "a steady tick leaves previous positions behind"
        );
        let flashed_row = world.sprites().row_of(before.entity_of[0]).expect("row");
        world.sprites_mut().set_flash(flashed_row, 0.75);

        // Batch 1: new rows with different layers, z and y-sort, one row hidden
        // by the mask and one hidden scene node (not a row at all).
        let layered = spawn_scene_sprite(&mut world, 100.0, 50.0, 40, false);
        let deep = spawn_scene_sprite(&mut world, 120.0, 10.0, 20, false);
        let ys = spawn_scene_sprite(&mut world, 140.0, 90.0, 30, false);
        let masked = spawn_scene_sprite(&mut world, 160.0, 30.0, 10, false);
        let hidden_node = spawn_scene_sprite(&mut world, 180.0, 70.0, 5, true);
        world
            .world_mut()
            .get_mut::<RenderOrder>(layered)
            .expect("render order")
            .layer = -2;
        world
            .world_mut()
            .get_mut::<RenderOrder>(deep)
            .expect("render order")
            .z = 7;
        {
            let mut order = world
                .world_mut()
                .get_mut::<RenderOrder>(ys)
                .expect("render order");
            order.z = -3;
            order.y_sort = true;
        }
        world
            .world_mut()
            .entity_mut(masked)
            .insert(VisibilityLayer(1));
        {
            let delta = world.world().resource::<StructureDelta>();
            assert!(delta.added > 0, "spawns record additions");
            assert!(delta.removed.is_empty());
        }
        let state = refresh_and_compare_full(&mut world);
        assert_eq!(state.x.len(), 10);
        assert!(snapshot_row(&state, hidden_node).is_none());
        let masked_row = snapshot_row(&state, masked).expect("masked row");
        assert!(
            !state.render_index.contains(&masked_row),
            "a masked new row stays out of the draw order"
        );
        assert_eq!(
            state.entity_of[6..].to_vec(),
            vec![masked, deep, ys, layered],
            "new rows append in serial order"
        );
        assert_eq!(state.prev_x, state.x);
        assert_eq!(state.prev_y, state.y);
        assert!(
            state.flash.iter().all(|amount| *amount == 0.0),
            "a structural refresh resets flash on every row"
        );

        // Batch 2: an existing row changes its key in the same frame as new
        // rows arrive, forcing a full re-sort (still an append refresh).
        world
            .world_mut()
            .get_mut::<RenderOrder>(deep)
            .expect("render order")
            .layer = 3;
        let late_a = spawn_scene_sprite(&mut world, 200.0, 10.0, 80, false);
        let late_b = spawn_scene_sprite(&mut world, 210.0, 20.0, 60, false);
        let state = refresh_and_compare_full(&mut world);
        assert_eq!(state.x.len(), 12);
        assert_eq!(state.entity_of[10..].to_vec(), vec![late_b, late_a]);
        assert_eq!(state.prev_x, state.x);
        assert_eq!(state.prev_y, state.y);
        assert!(state.flash.iter().all(|amount| *amount == 0.0));

        // Batch 3+: successive addition frames keep matching a full rebuild.
        for batch in 0..3u64 {
            world.spawn_monster(300.0 + batch as f32 * 10.0, batch as f32 * 7.0);
            let state = refresh_and_compare_full(&mut world);
            assert_eq!(state.x.len(), 13 + batch as usize);
            assert_eq!(state.prev_x, state.x);
            assert_eq!(state.prev_y, state.y);
            assert!(state.flash.iter().all(|amount| *amount == 0.0));
        }
    }

    #[test]
    fn addition_fallback_matches_the_full_path_when_rows_leave_the_query_or_hide() {
        // An existing row's entity stops matching the row query (Team removed):
        // the matched count differs from the row count, so the full path runs.
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..3)
            .map(|i| world.spawn_monster(i as f32 * 10.0, 0.0))
            .collect();
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        world.world_mut().entity_mut(entities[1]).remove::<Team>();
        let added = world.spawn_monster(50.0, 20.0);
        {
            let delta = world.world().resource::<StructureDelta>();
            assert!(delta.added > 0 && delta.removed.is_empty());
        }
        let state = refresh_and_compare_full(&mut world);
        assert_eq!(state.x.len(), 3);
        assert!(snapshot_row(&state, entities[1]).is_none());
        assert_eq!(snapshot_row(&state, added), Some(2));
        assert_eq!(state.prev_x, state.x);
        assert_eq!(state.prev_y, state.y);

        // A hidden scene node that still owns a row forces the full path too.
        let mut world = EngineWorld::new();
        let visible = spawn_scene_sprite(&mut world, 10.0, 10.0, 1, false);
        let to_hide = spawn_scene_sprite(&mut world, 20.0, 20.0, 2, false);
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        assert_eq!(world.sprites().len(), 2);
        world
            .world_mut()
            .get_mut::<SceneNodeMeta>(to_hide)
            .expect("scene node meta")
            .hidden = true;
        let fresh = spawn_scene_sprite(&mut world, 30.0, 30.0, 3, false);
        {
            let delta = world.world().resource::<StructureDelta>();
            assert!(delta.added > 0 && delta.removed.is_empty());
        }
        let state = refresh_and_compare_full(&mut world);
        assert_eq!(state.x.len(), 2);
        assert!(snapshot_row(&state, to_hide).is_none());
        assert_eq!(snapshot_row(&state, visible), Some(0));
        assert_eq!(snapshot_row(&state, fresh), Some(1));
    }

    #[test]
    fn addition_fast_path_declines_mismatched_and_non_addition_deltas() {
        let mut world = World::new();
        let mut sprites = SpriteSoa::default();
        let mut entities = Vec::new();
        for i in 0..3u64 {
            let local = LocalTransform::from_translation(Vec2::new(i as f32 * 10.0, 0.0));
            entities.push(
                world
                    .spawn((
                        local,
                        GlobalTransform::from_local(local),
                        Team(1),
                        RenderOrder::default(),
                        OrderSerial(i),
                    ))
                    .id(),
            );
        }
        assert!(matches!(
            sprites.refresh(&mut world, 1),
            Refresh::Structural(1)
        ));
        let mut fresh = Vec::new();
        for i in 3..6u64 {
            let local = LocalTransform::from_translation(Vec2::new(i as f32 * 10.0, i as f32));
            fresh.push(
                world
                    .spawn((
                        local,
                        GlobalTransform::from_local(local),
                        Team(1),
                        RenderOrder::default(),
                        OrderSerial(i),
                    ))
                    .id(),
            );
        }
        let addition = StructureDelta {
            added: 3,
            removed: Vec::new(),
        };
        assert!(sprites.refresh_added(&mut world, LAYER_MASK_ALL, None, Some(&addition)));
        let fast = snapshot(&sprites);
        assert_eq!(fast.x.len(), 6);
        assert_eq!(fast.prev_x, fast.x);
        assert_eq!(fast.prev_y, fast.y);
        assert!(fast.flash.iter().all(|amount| *amount == 0.0));
        sprites.rebuild(&mut world);
        assert_eq!(snapshot(&sprites), fast);

        // Non-addition and missing deltas decline.
        assert!(!sprites.refresh_added(
            &mut world,
            LAYER_MASK_ALL,
            None,
            Some(&StructureDelta::default())
        ));
        assert!(!sprites.refresh_added(
            &mut world,
            LAYER_MASK_ALL,
            None,
            Some(&StructureDelta {
                added: 1,
                removed: vec![fresh[0]],
            })
        ));
        assert!(!sprites.refresh_added(&mut world, LAYER_MASK_ALL, None, None));

        // A row whose entity left the query declines and lets the full path
        // rebuild it away.
        let local = LocalTransform::from_translation(Vec2::new(70.0, 70.0));
        let extra = world
            .spawn((
                local,
                GlobalTransform::from_local(local),
                Team(1),
                RenderOrder::default(),
                OrderSerial(6),
            ))
            .id();
        world.entity_mut(entities[0]).remove::<Team>();
        let addition = StructureDelta {
            added: 1,
            removed: Vec::new(),
        };
        assert!(!sprites.refresh_added(&mut world, LAYER_MASK_ALL, None, Some(&addition)));
        sprites.rebuild(&mut world);
        let full = snapshot(&sprites);
        assert_eq!(full.x.len(), 6);
        assert!(sprites.row_of(entities[0]).is_none());
        assert_eq!(sprites.row_of(extra), Some(5));
    }

    #[test]
    fn sprite_meters_count_rows_sorts_and_structural_refreshes() {
        let mut world = EngineWorld::new();
        let _ = world.spawn_monster(0.0, 0.0);
        let _ = world.spawn_monster(10.0, 0.0);
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        assert_eq!(
            world.sprites_mut().take_meters(),
            SpriteMeters {
                rows: 2,
                sorts: 1,
                structural: 1,
            }
        );
        assert_eq!(
            world.sprites_mut().take_meters(),
            SpriteMeters {
                rows: 2,
                sorts: 0,
                structural: 0,
            },
            "the take resets counters and keeps the latest row count"
        );
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(
            world.sprites_mut().take_meters(),
            SpriteMeters {
                rows: 2,
                sorts: 0,
                structural: 0,
            },
            "a steady tick without y-sort leaves the render index unchanged"
        );
        let _ = world.spawn_monster(20.0, 0.0);
        assert!(matches!(world.refresh_sprites(), Refresh::Structural(_)));
        assert_eq!(
            world.sprites_mut().take_meters(),
            SpriteMeters {
                rows: 3,
                sorts: 0,
                structural: 1,
            },
            "an addition-only refresh appends and merges without sorting"
        );
    }

    fn expected_render_index(sprites: &SpriteSoa, mask: u32) -> Vec<u32> {
        let mut visible: Vec<(u32, RenderKey)> = Vec::with_capacity(sprites.len());
        for row in 0..sprites.len() {
            if !layer_visible(sprites.visibility[row].0, mask) {
                continue;
            }
            visible.push((
                row as u32,
                RenderKey::for_row(
                    sprites.order[row],
                    sprites.global_y[row],
                    sprites.serial[row],
                ),
            ));
        }
        visible.sort_by(|a, b| a.1.cmp_total(&b.1));
        visible.into_iter().map(|(row, _)| row).collect()
    }

    #[test]
    fn steady_frames_without_y_sort_skip_the_sort_and_match_a_full_sort() {
        let mut world = EngineWorld::new();
        for i in 0..16 {
            world.spawn_monster(i as f32 * 13.0, (i % 5) as f32 * 9.0);
        }
        let _ = world.tick(1.0 / 60.0);
        let _ = world.sprites_mut().take_meters();
        for _ in 0..12 {
            let _ = world.tick(1.0 / 60.0);
            let meters = world.sprites_mut().take_meters();
            assert_eq!(
                meters.sorts, 0,
                "a steady tick without y-sort must not sort"
            );
            assert_eq!(meters.structural, 0);
            let sprites = world.sprites();
            let expected = expected_render_index(sprites, world.layer_mask());
            assert_eq!(sprites.render_index(), expected.as_slice());
        }
    }

    #[test]
    fn a_render_order_or_visibility_mask_change_resorts_on_the_next_refresh() {
        let mut world = EngineWorld::new();
        let a = world.spawn_monster(10.0, 10.0);
        let b = world.spawn_monster(20.0, 20.0);
        let _ = world.tick(1.0 / 60.0);
        let _ = world.sprites_mut().take_meters();
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(world.sprites_mut().take_meters().sorts, 0);

        world
            .world_mut()
            .get_mut::<RenderOrder>(b)
            .expect("render order")
            .layer = -1;
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(world.sprites_mut().take_meters().sorts, 1);
        let row_a = world.sprites().row_of(a).expect("row a");
        let row_b = world.sprites().row_of(b).expect("row b");
        assert_eq!(world.sprites().render_index(), [row_b, row_a].as_slice());
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(world.sprites_mut().take_meters().sorts, 0);

        world.world_mut().entity_mut(b).insert(VisibilityLayer(1));
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(
            world.sprites_mut().take_meters().sorts,
            1,
            "a visibility layer edit re-sorts"
        );
        assert_eq!(world.sprites().render_index(), [row_b, row_a].as_slice());
        world
            .world_mut()
            .insert_resource(LayerMask(LAYER_MASK_ALL & !(1u32 << 1)));
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(
            world.sprites_mut().take_meters().sorts,
            1,
            "a mask change re-sorts"
        );
        assert_eq!(world.sprites().render_index(), [row_a].as_slice());
        let _ = world.tick(1.0 / 60.0);
        assert_eq!(world.sprites_mut().take_meters().sorts, 0);
    }

    #[test]
    fn removal_frames_remap_the_render_index_without_sorting_and_match_a_full_sort() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..24)
            .map(|i| world.spawn_monster(i as f32 * 17.0, (i % 5) as f32 * 9.0))
            .collect();
        for (i, &entity) in entities.iter().enumerate() {
            let z = ((i * 7) % 11) as i32 - 5;
            world
                .world_mut()
                .get_mut::<RenderOrder>(entity)
                .expect("render order")
                .z = z;
        }
        world
            .world_mut()
            .entity_mut(entities[3])
            .insert(VisibilityLayer(1));
        world
            .world_mut()
            .entity_mut(entities[9])
            .insert(VisibilityLayer(1));
        world
            .world_mut()
            .insert_resource(LayerMask(LAYER_MASK_ALL & !(1u32 << 1)));
        let _ = world.refresh_sprites();
        let _ = world.sprites_mut().take_meters();

        for index in [0usize, 3, 4, 11, 23, 2, 17] {
            world.world_mut().entity_mut(entities[index]).despawn();
            let before_generation = world.sprites().generation();
            let refresh = world.refresh_sprites();
            assert_eq!(refresh, Refresh::Structural(before_generation + 1));
            let meters = world.sprites_mut().take_meters();
            assert_eq!(meters.sorts, 0, "a removal frame remaps without sorting");
            assert_eq!(meters.structural, 1);
            let state = snapshot(world.sprites());
            let expected = expected_render_index(world.sprites(), world.layer_mask());
            assert_eq!(state.render_index, expected);
            let generation = world.sprites_rebuild();
            assert_eq!(generation, state.generation);
            assert_eq!(
                snapshot(world.sprites()),
                state,
                "a removal frame diverged from the full rebuild"
            );
            let _ = world.sprites_mut().take_meters();
        }
    }

    #[test]
    fn steady_frames_with_a_y_sorted_row_keep_sorting() {
        let mut world = EngineWorld::new();
        let entity = world.spawn_monster(10.0, 10.0);
        let _ = world.spawn_monster(20.0, 20.0);
        world
            .world_mut()
            .get_mut::<RenderOrder>(entity)
            .expect("render order")
            .y_sort = true;
        let _ = world.tick(1.0 / 60.0);
        let _ = world.sprites_mut().take_meters();
        for _ in 0..6 {
            let _ = world.tick(1.0 / 60.0);
            let meters = world.sprites_mut().take_meters();
            assert_eq!(meters.sorts, 1, "a y-sorted row must still sort every tick");
            assert_eq!(meters.structural, 0);
            let sprites = world.sprites();
            let expected = expected_render_index(sprites, world.layer_mask());
            assert_eq!(sprites.render_index(), expected.as_slice());
        }
    }
}
