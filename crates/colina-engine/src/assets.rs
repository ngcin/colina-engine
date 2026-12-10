//! Asset bindings for sprites.
//!
//! Authoring data names a texture by its stable [`AssetGuid`] and, for a
//! sliced atlas, a stable region number; the runtime renders through a slot
//! number the host hands out when it uploads the baked pixels. The component
//! carries the identity, the resource carries the identity-to-slot map and the
//! region rectangles, and the column store resolves one into the other on
//! every refresh (an upload does not change the world's structure).

use std::sync::Arc;

use bevy_ecs::prelude::*;

use crate::components::SpriteRect;
use crate::identity::AssetGuid;

/// Texture an entity draws, by asset identity.
///
/// A sprite without this component keeps its team colour. A GUID with no
/// registered slot (texture still loading, load failed, asset missing) draws
/// the built-in white texture, so the sprite stays visible and pickable.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpriteTexture {
    pub guid: AssetGuid,
    /// Region index of a sliced texture, row-major; `0` on an unsliced texture
    /// (and on an unknown index) covers the whole image.
    pub region: u32,
}

impl SpriteTexture {
    pub fn new(guid: AssetGuid) -> Self {
        Self { guid, region: 0 }
    }
}

impl Default for SpriteTexture {
    fn default() -> Self {
        Self::new(AssetGuid::nil())
    }
}

/// One uploaded texture: its renderer slot, the UV rectangles of the regions
/// the bake declared (empty = the whole image) and the source pixel size of
/// every region.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureBinding {
    pub slot: u32,
    regions: Arc<[[f32; 4]]>,
    region_sizes: Arc<[[f32; 2]]>,
}

/// The whole image, the fallback of an unsliced texture or an unknown region.
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

impl TextureBinding {
    pub fn new(slot: u32) -> Self {
        Self {
            slot,
            regions: Arc::from(Vec::new()),
            region_sizes: Arc::from(Vec::new()),
        }
    }

    pub fn with_regions(slot: u32, regions: Vec<[f32; 4]>) -> Self {
        Self {
            slot,
            regions: Arc::from(regions),
            region_sizes: Arc::from(Vec::new()),
        }
    }

    /// A binding with both the region UVs and the baked source pixel size of
    /// each region, in the same row-major order.
    pub fn with_regions_and_sizes(
        slot: u32,
        regions: Vec<[f32; 4]>,
        region_sizes: Vec<[f32; 2]>,
    ) -> Self {
        Self {
            slot,
            regions: Arc::from(regions),
            region_sizes: Arc::from(region_sizes),
        }
    }

    /// UV rectangle of one region; the whole image when the texture is not
    /// sliced or the index is outside the region table.
    pub fn uv(&self, region: u32) -> [f32; 4] {
        self.regions
            .get(region as usize)
            .copied()
            .unwrap_or(FULL_UV)
    }

    /// Pixel size of one region: the source rectangle the bake declared, not
    /// the packed atlas area. `None` when the binding carries no size table
    /// (a plain slot binding) or the index is outside it.
    pub fn region_size(&self, region: u32) -> Option<(f32, f32)> {
        self.region_sizes
            .get(region as usize)
            .map(|size| (size[0], size[1]))
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }
}

/// The base pixel rectangle of one sprite: an explicit [`SpriteRect`] wins,
/// then the texture region's baked size, then the 16 x 16 square a solid
/// sprite has always drawn. A missing or not-yet-loaded texture never becomes
/// a zero-sized sprite.
pub fn resolve_sprite_rect(
    texture: Option<&SpriteTexture>,
    rect: Option<&SpriteRect>,
    slots: Option<&TextureSlots>,
) -> SpriteRect {
    if let Some(rect) = rect {
        if rect.width.is_finite()
            && rect.height.is_finite()
            && rect.width > 0.0
            && rect.height > 0.0
        {
            return *rect;
        }
    }
    if let Some(texture) = texture {
        if let Some((width, height)) = slots
            .and_then(|slots| slots.get(texture.guid))
            .and_then(|binding| binding.region_size(texture.region))
        {
            if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 {
                return SpriteRect { width, height };
            }
        }
    }
    SpriteRect::DEFAULT
}

/// Runtime slot table: asset GUID -> renderer texture slot + region UVs.
///
/// The host registers a binding after the renderer accepts the upload; the
/// table is host-owned and survives play sessions and world swaps, so the host
/// reinstalls it into whichever world is active.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct TextureSlots {
    /// Sorted by GUID: lookups are binary searches and a clone copies one
    /// buffer (the column store clones it per refresh to keep the world borrow
    /// free while columns are written); the region table travels behind an
    /// `Arc`, so a clone never copies it.
    entries: Vec<(AssetGuid, TextureBinding)>,
}

impl TextureSlots {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, guid: AssetGuid, slot: u32) {
        self.set_binding(guid, TextureBinding::new(slot));
    }

    pub fn set_binding(&mut self, guid: AssetGuid, binding: TextureBinding) {
        match self.entries.binary_search_by(|(known, _)| known.cmp(&guid)) {
            Ok(index) => self.entries[index].1 = binding,
            Err(index) => self.entries.insert(index, (guid, binding)),
        }
    }

    pub fn get(&self, guid: AssetGuid) -> Option<&TextureBinding> {
        self.entries
            .binary_search_by(|(known, _)| known.cmp(&guid))
            .ok()
            .map(|index| &self.entries[index].1)
    }

    pub fn remove(&mut self, guid: AssetGuid) -> Option<TextureBinding> {
        self.entries
            .binary_search_by(|(known, _)| known.cmp(&guid))
            .ok()
            .map(|index| self.entries.remove(index).1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (AssetGuid, &TextureBinding)> + '_ {
        self.entries.iter().map(|(guid, binding)| (*guid, binding))
    }
}

impl FromIterator<(AssetGuid, u32)> for TextureSlots {
    fn from_iter<I: IntoIterator<Item = (AssetGuid, u32)>>(iter: I) -> Self {
        let mut slots = Self::default();
        for (guid, slot) in iter {
            slots.set(guid, slot);
        }
        slots
    }
}

impl FromIterator<(AssetGuid, TextureBinding)> for TextureSlots {
    fn from_iter<I: IntoIterator<Item = (AssetGuid, TextureBinding)>>(iter: I) -> Self {
        let mut slots = Self::default();
        for (guid, binding) in iter {
            slots.set_binding(guid, binding);
        }
        slots
    }
}
