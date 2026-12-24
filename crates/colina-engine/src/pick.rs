//! Host picking: hit-test sprites in world space and snapshot one entity for a
//! host details panel.
//!
//! A click selects the sprite that is drawn on top at that point. The winner
//! is decided by the same key the renderer sorts with, so picking and drawing
//! never disagree about what "on top" means. Real scene queries (spatial hash,
//! hitboxes, GPU picking) come later.

use std::cmp::Ordering;

use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::assets::{resolve_sprite_rect, SpriteTexture, TextureSlots};
use crate::components::*;
use crate::identity::{AssetGuid, EntityHandle, EntityId, OrderSerial};
use crate::layers::{layer_mask_of, layer_visible, VisibilityLayer};
use crate::ordering::{RenderKey, RenderOrder};
use crate::scene_runtime::{SceneAsset, SceneNodeMeta};
use crate::transform::{self, GlobalTransform, LocalTransform};

/// The world-space quad of one sprite, in the shape a host overlay draws with:
/// the centre and the two half-axis vectors (the base pixel rectangle carried
/// by the global transform's linear part, anchored like the renderer draws it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpriteQuad {
    pub cx: f32,
    pub cy: f32,
    pub half_x: Vec2,
    pub half_y: Vec2,
}

/// Everything a host details panel shows for one entity.
#[derive(Clone, Debug, PartialEq)]
pub struct EntitySnapshot {
    pub handle: EntityHandle,
    /// Scene-file node name; a generated entity reports `None`.
    pub name: Option<String>,
    pub kind: &'static str,
    pub x: f32,
    pub y: f32,
    /// Base pixel rectangle before `Transform.scale`; `0` on both axes when
    /// the entity has no sprite.
    pub width: f32,
    pub height: f32,
    pub team: u8,
    pub hp: f32,
    pub hp_max: f32,
    pub children: usize,
    /// The drawn sprite quad, anchor and transform included; `None` for an
    /// entity without a sprite.
    pub quad: Option<SpriteQuad>,
}

/// The sprite drawn on top at a world-space point.
///
/// A sprite is pickable when it has a shape, a global transform, a place in
/// the draw order (`RenderOrder` + `OrderSerial`) and a visibility-layer slot
/// the mask keeps visible: the same mask that filters `render_index` applies
/// here, so a click on a hidden slot passes through to whatever is visible
/// below it. An entity without `VisibilityLayer` belongs to the default slot.
/// A node whose [`SceneNodeMeta`] says `hidden` or `locked` is skipped too:
/// the eye removes it from the picture and the lock keeps it from being picked.
/// Anything else is not drawn and cannot be clicked. A sprite contains the
/// point when the point, taken into its local space through the inverse global
/// transform and shifted off the anchor, lies in its base pixel rectangle, so
/// rotation, scale (own and inherited, mirrors included), non-uniform scale
/// and shear all shape the hit area. The rectangle is the texture region's
/// baked size (an explicit [`SpriteRect`] wins), the same source the renderer
/// draws from. A sprite without [`SpriteAnchor`] sits on the quad's centre;
/// any other anchor places the entity position on that normalized point, the
/// same rule the renderer draws with. Among the sprites under the point the
/// largest render key wins, so the answer never depends on query order.
/// Identical keys (a duplicated serial) fall back to the order the sprite
/// columns lay out fresh rows: the larger entity bits are drawn later.
///
/// Team is what marks a node as a sprite: the columns and the pick read the
/// same set.
pub fn pick(world: &mut World, x: f32, y: f32) -> Option<Entity> {
    let point = Vec2::new(x, y);
    let mask = layer_mask_of(world);
    let slots = world.get_resource::<TextureSlots>().cloned();
    let mut query = world.query::<(
        Entity,
        &GlobalTransform,
        &Team,
        &RenderOrder,
        &OrderSerial,
        Option<&SpriteRect>,
        Option<&SpriteTexture>,
        Option<&VisibilityLayer>,
        Option<&SpriteAnchor>,
        Option<&SceneNodeMeta>,
    )>();
    let mut best: Option<(RenderKey, Entity)> = None;

    for (entity, global, _, order, serial, rect, texture, visibility, anchor, meta) in
        query.iter(world)
    {
        if meta.is_some_and(|meta| meta.hidden || meta.locked) {
            continue;
        }
        if !layer_visible(visibility.copied().unwrap_or_default().0, mask) {
            continue;
        }
        let anchor = anchor.copied().unwrap_or_default();
        let rect = resolve_sprite_rect(texture, rect, slots.as_ref());
        if !contains(global, rect, anchor, point) {
            continue;
        }
        let key = RenderKey::for_row(*order, global.translation().y, *serial);
        if best.is_none_or(|(best_key, best_entity)| {
            key.cmp_total(&best_key)
                .then_with(|| entity.to_bits().cmp(&best_entity.to_bits()))
                == Ordering::Greater
        }) {
            best = Some((key, entity));
        }
    }

    best.map(|(_, entity)| entity)
}

/// Local-space hit test: the sprite quad is the base rectangle wide and tall
/// and sits with its `anchor` point on the node origin, so the point is inside
/// when its inverse-transformed local coordinates, shifted by the anchor
/// offset, lie in the closed rectangle around the quad's centre.
///
/// Written as the closed-interval comparison it is, never as a `>` early-out:
/// a non-finite point fails every comparison and misses instead of sneaking
/// through. A transform without an inverse (zero scale, non-finite entries)
/// has no hit area and misses too.
fn contains(global: &GlobalTransform, rect: SpriteRect, anchor: SpriteAnchor, point: Vec2) -> bool {
    let Some(inverse) = transform::try_invert(global.affine()) else {
        return false;
    };
    let local = inverse.transform_point2(point);
    let size = Vec2::new(rect.width, rect.height);
    let half = size * 0.5;
    let offset = (Vec2::splat(0.5) - anchor.0) * size;
    let x = local.x - offset.x;
    let y = local.y - offset.y;
    x.abs() <= half.x && y.abs() <= half.y
}

/// Pickable kind of one entity, shared by snapshots and node tables.
pub fn entity_kind(world: &World, entity: Entity) -> &'static str {
    if world.get::<Player>(entity).is_some() {
        "player"
    } else if world.get::<Monster>(entity).is_some() {
        "monster"
    } else if world.get::<Hitbox>(entity).is_some() {
        "hitbox"
    } else {
        "other"
    }
}

/// Authoring handle of one live entity: a node declared by the open scene
/// answers with its file-local id, a prefab-internal node or generated entity
/// with its generational id (prefab nodes carry their prefab's GUID, not the
/// scene asset). Node tables, entity snapshots and per-entity digests share
/// this rule.
pub fn handle_of(world: &World, entity: Entity) -> EntityHandle {
    let scene_asset = world
        .get_resource::<SceneAsset>()
        .map_or(AssetGuid::nil(), |asset| asset.0);
    match world.get::<SceneNodeMeta>(entity) {
        Some(meta) if meta.source_asset == scene_asset => EntityHandle::Local(meta.source_id),
        Some(_) | None => EntityHandle::Runtime(EntityId::from_entity(entity)),
    }
}

/// Read one entity into a plain struct (no borrows escape to the caller).
///
/// `None` only when the entity no longer exists. Transform-less entities (a
/// Hitbox child) report the origin, so every live row can be selected.
pub fn snapshot(world: &World, entity: Entity) -> Option<EntitySnapshot> {
    let entity_ref = world.get_entity(entity).ok()?;
    let position = world
        .get::<GlobalTransform>(entity)
        .map(|global| global.translation())
        .or_else(|| {
            world
                .get::<LocalTransform>(entity)
                .map(|local| local.translation)
        })
        .unwrap_or_default();
    let team = world.get::<Team>(entity).map(|t| t.0).unwrap_or(0);
    // Team marks a sprite, the same rule the columns and the pick use.
    let (width, height, quad) = match world.get::<Team>(entity) {
        Some(_) => {
            let rect = sprite_rect_of(world, entity);
            (rect.width, rect.height, sprite_quad(world, entity, rect))
        }
        None => (0.0, 0.0, None),
    };
    let (hp, hp_max) = world
        .get::<Health>(entity)
        .map(|h| (h.0, h.1))
        .unwrap_or((0.0, 0.0));
    let children = world.get::<Children>(entity).map(|c| c.len()).unwrap_or(0);

    // Authoring metadata names the scene node and supplies its stable handle;
    // an entity spawned by a script or prefab has neither.
    let name = entity_ref
        .get::<SceneNodeMeta>()
        .map(|meta| meta.name.clone());

    Some(EntitySnapshot {
        handle: handle_of(world, entity),
        name,
        kind: entity_kind(world, entity),
        x: position.x,
        y: position.y,
        width,
        height,
        team,
        hp,
        hp_max,
        children,
        quad,
    })
}

/// Base pixel rectangle of one live sprite, resolved like the renderer's
/// column refresh: explicit [`SpriteRect`], then the bound texture region's
/// baked size, then the 16 x 16 square.
fn sprite_rect_of(world: &World, entity: Entity) -> SpriteRect {
    let texture = world.get::<SpriteTexture>(entity);
    let rect = world.get::<SpriteRect>(entity);
    let slots = world.get_resource::<TextureSlots>();
    resolve_sprite_rect(texture, rect, slots)
}

/// World-space quad of one sprite, placed like the renderer places it:
/// `centre = position + linear * ((0.5 - anchor) * size)` and each half axis is
/// the corresponding linear column scaled by `size / 2`, with `size` the base
/// rectangle. A missing global transform falls back to the local one, the same
/// rule [`snapshot`] uses. A zero, negative or non-finite rectangle has no
/// drawable quad.
fn sprite_quad(world: &World, entity: Entity, rect: SpriteRect) -> Option<SpriteQuad> {
    let size = Vec2::new(rect.width, rect.height);
    if !size.is_finite() || size.x <= 0.0 || size.y <= 0.0 {
        return None;
    }
    let global = world.get::<GlobalTransform>(entity).copied().or_else(|| {
        world
            .get::<LocalTransform>(entity)
            .map(|local| GlobalTransform::from_local(*local))
    })?;
    let linear = global.linear();
    let anchor = world
        .get::<SpriteAnchor>(entity)
        .copied()
        .unwrap_or_default()
        .0;
    let offset = linear * ((Vec2::splat(0.5) - anchor) * size);
    let translation = global.translation();
    Some(SpriteQuad {
        cx: translation.x + offset.x,
        cy: translation.y + offset.y,
        half_x: linear.x_axis * (size.x * 0.5),
        half_y: linear.y_axis * (size.y * 0.5),
    })
}

/// The live entity behind a saved handle; `None` once it is gone.
///
/// `Local` resolves through the authoring metadata. Several entities can claim
/// the same source id (one prefab instantiated twice); such a handle is
/// ambiguous and resolves to nothing, so every caller reports "no live entity"
/// instead of touching an arbitrary instance.
pub fn resolve_handle(world: &World, handle: EntityHandle) -> Option<Entity> {
    resolve_local(world, handle, None)
}

/// [`resolve_handle`] for a caller that knows which file a `Local` handle
/// belongs to: only a node declared by `asset` matches, so a row whose id is
/// also held by a prefab-internal node cannot be confused for it. An id still
/// claimed twice inside the same file stays ambiguous and resolves to nothing.
pub fn resolve_handle_in(world: &World, asset: AssetGuid, handle: EntityHandle) -> Option<Entity> {
    resolve_local(world, handle, Some(asset))
}

fn resolve_local(world: &World, handle: EntityHandle, asset: Option<AssetGuid>) -> Option<Entity> {
    match handle {
        EntityHandle::Local(source_id) => {
            // A caller without a file context resolves against the open scene
            // asset when the world carries one; an internal prefab node holds
            // its prefab's GUID and is never mistaken for a scene row.
            let filter = asset.or_else(|| {
                world
                    .get_resource::<SceneAsset>()
                    .map(|scene_asset| scene_asset.0)
            });
            let mut matched: Option<Entity> = None;
            // `World::query` needs `&mut World`; the read-only constructor keeps
            // the signature immutable.
            if let Some(query) = QueryState::<(Entity, &SceneNodeMeta)>::try_new(world) {
                for (entity, meta) in query.iter_manual(world) {
                    if meta.source_id != source_id {
                        continue;
                    }
                    if filter.is_some_and(|asset| meta.source_asset != asset) {
                        continue;
                    }
                    if matched.is_some() {
                        // Two live nodes claim the same row: refusing is the
                        // only answer that never edits the wrong one.
                        return None;
                    }
                    matched = Some(entity);
                }
            }
            matched
        }
        EntityHandle::Runtime(entity_id) => {
            let entity = entity_id.to_entity()?;
            world.get_entity(entity).ok().map(|_| entity)
        }
    }
}
