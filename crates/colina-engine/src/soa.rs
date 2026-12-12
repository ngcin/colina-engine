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

pub fn bump_structure_on_add(_t: On<Add<LocalTransform>>, mut rev: ResMut<StructureRev>) {
    rev.0 += 1;
}

pub fn bump_structure_on_remove(_t: On<Remove<LocalTransform>>, mut rev: ResMut<StructureRev>) {
    rev.0 += 1;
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

#[derive(Default)]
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
        }
        if self.lent {
            if !self.rebuild_pending {
                self.refresh_columns_only(world, mask, slots.as_ref());
            }
        } else if structural {
            let entries = Self::collect(world, slots.as_ref());
            self.rebuild_rows(&entries, mask);
        } else {
            self.refresh_steady(world, mask, slots.as_ref());
        }
        if structural {
            Refresh::Structural(self.generation)
        } else {
            Refresh::Steady(self.generation)
        }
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
                },
            )
            .collect()
    }

    /// Rebuild rows: surviving entities keep their old row order, new entities
    /// are appended in `(OrderSerial, entity bits)` order. Structural frames
    /// start with `prev = current` (no interpolation across a rebuild).
    fn rebuild_rows(&mut self, entries: &[RowEntry], mask: u32) {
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
            self.visibility[row] = visibility.copied().unwrap_or_default();
            self.order[row] = *order;
            self.serial[row] = *serial;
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
        self.sort_render_index(mask);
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
            self.visibility[row] = visibility.copied().unwrap_or_default();
            self.order[row] = *order;
            self.serial[row] = *serial;
            self.global_y[row] = global.translation().y;
        }
        self.sort_render_index(mask);
    }

    /// Recompute the render permutation from row columns (rows never move):
    /// only rows whose visibility-layer slot the mask keeps visible enter
    /// `render_index`, in draw order. Keys come from `RenderKey::for_row`; the
    /// stable sort keeps rows with equal keys in row order.
    fn sort_render_index(&mut self, mask: u32) {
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

    /// Structural rebuild requested by the borrower after detaching old
    /// buffers. Uses the same survivor-row logic as `refresh`; the generation
    /// was already bumped by the structural refresh (not repeated here).
    pub fn rebuild(&mut self, world: &mut World) -> u64 {
        let mask = layer_mask_of(world);
        let slots = world.get_resource::<TextureSlots>().cloned();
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
