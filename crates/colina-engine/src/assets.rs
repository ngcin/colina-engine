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

use crate::anim::KeyedTable;
use crate::components::SpriteRect;
use crate::identity::AssetGuid;

/// Longest accepted project-relative sprite path, in bytes.
pub const MAX_SPRITE_PATH_BYTES: usize = 240;

/// Longest accepted sprite region name, in bytes.
pub const MAX_SPRITE_REGION_BYTES: usize = 64;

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
    ///
    /// Region UVs carry no half-texel inset, so Linear filtering samples
    /// across the edge and bleeds neighbouring regions into the seam of a
    /// packed atlas. A packed atlas should be sampled with Nearest.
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

/// One sheet's script keys: how many row-major cells its importer grid has
/// (`1` for an unsliced image) and the names of the cells that carry one.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SpriteKeys {
    cells: u32,
    names: Vec<String>,
}

/// Runtime sprite key table: a texture path maps to a GUID and a region name
/// to a row-major cell, exactly as the `.meta` sidecars a host scanned
/// declared them.
///
/// Host-owned like [`TextureSlots`]: it derives from the asset index, enters
/// no digest, snapshot or save, and the host reinstalls it into whichever
/// world is active. A world without the table refuses every
/// [`crate::world::EngineWorld::spawn_sprite`] call.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct SpriteKeyTable(KeyedTable<SpriteKeys>);

impl SpriteKeyTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace one sheet, keyed by its project-relative `path`, under
    /// the same one-partner rule as [`crate::ClipTable::insert`].
    pub fn insert(
        &mut self,
        guid: AssetGuid,
        path: impl Into<String>,
        cells: u32,
        names: Vec<String>,
    ) {
        self.0.insert(guid, path, SpriteKeys { cells, names });
    }

    /// Drop one sheet and its path key; `false` when the table did not have it.
    pub fn remove(&mut self, guid: AssetGuid) -> bool {
        self.0.remove(guid)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// The sprite a project-relative `path` and region name address: the
    /// sheet's GUID and the row-major cell number.
    ///
    /// An empty region names the whole image and is accepted only on an
    /// unsliced sheet; on a grid it is refused, because cell 0 is the
    /// top-left tile and not the image. A non-empty name matches one entry of
    /// the sheet's name list exactly and answers its position in that list.
    /// Every refusal is an English reason and never a partial result.
    pub fn resolve(&self, path: &str, region: &str) -> Result<SpriteTexture, String> {
        if path.is_empty() {
            return Err("the texture path is empty".to_owned());
        }
        if path.len() > MAX_SPRITE_PATH_BYTES {
            return Err(format!(
                "the texture path is {} bytes (limit {MAX_SPRITE_PATH_BYTES})",
                path.len()
            ));
        }
        if region.len() > MAX_SPRITE_REGION_BYTES {
            return Err(format!(
                "the region name is {} bytes (limit {MAX_SPRITE_REGION_BYTES})",
                region.len()
            ));
        }
        let guid = self
            .0
            .guid_of(path)
            .ok_or_else(|| format!("{path:?} is not a texture in this project"))?;
        let Some(keys) = self.0.get(guid) else {
            return Err(format!("{path:?} has no key entry"));
        };
        let region = if region.is_empty() {
            if keys.cells > 1 {
                return Err(format!(
                    "{path:?} is sliced into {} cells, so an empty region names no image",
                    keys.cells
                ));
            }
            0
        } else {
            keys.names
                .iter()
                .position(|name| !name.is_empty() && name == region)
                .ok_or_else(|| format!("{path:?} has no region named {region:?}"))?
                as u32
        };
        Ok(SpriteTexture { guid, region })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guid(value: u128) -> AssetGuid {
        AssetGuid::from_u128(value)
    }

    fn table() -> SpriteKeyTable {
        let mut table = SpriteKeyTable::new();
        table.insert(guid(1), "assets/plain.png", 1, Vec::new());
        table.insert(
            guid(2),
            "assets/items.png",
            4,
            vec!["gem".to_owned(), String::new(), "coin".to_owned()],
        );
        table
    }

    #[test]
    fn resolve_names_a_sheet_and_a_row_major_cell() {
        let table = table();
        assert_eq!(
            table.resolve("assets/items.png", "coin").unwrap(),
            SpriteTexture {
                guid: guid(2),
                region: 2
            }
        );
        assert_eq!(
            table.resolve("assets/items.png", "gem").unwrap(),
            SpriteTexture {
                guid: guid(2),
                region: 0
            }
        );
        assert_eq!(
            table.resolve("assets/plain.png", "").unwrap(),
            SpriteTexture {
                guid: guid(1),
                region: 0
            }
        );
    }

    #[test]
    fn resolve_refuses_an_empty_region_on_a_grid_and_unknown_names() {
        let table = table();
        let sliced = table.resolve("assets/items.png", "").unwrap_err();
        assert!(sliced.contains("sliced into 4 cells"), "{sliced}");
        let unknown = table.resolve("assets/items.png", "jump").unwrap_err();
        assert!(unknown.contains("no region named \"jump\""), "{unknown}");
    }

    #[test]
    fn resolve_refuses_an_unknown_path_and_oversized_arguments() {
        let table = table();
        let missing = table.resolve("assets/none.png", "gem").unwrap_err();
        assert!(missing.contains("assets/none.png"), "{missing}");
        assert!(table.resolve("", "gem").is_err());

        let long_path = "a".repeat(MAX_SPRITE_PATH_BYTES + 1);
        let reason = table.resolve(&long_path, "gem").unwrap_err();
        assert!(
            reason.contains(&format!("{} bytes", MAX_SPRITE_PATH_BYTES + 1))
                && reason.contains(&format!("limit {MAX_SPRITE_PATH_BYTES}")),
            "{reason}"
        );
        assert!(
            !reason.contains(&long_path),
            "an oversized path is never echoed"
        );

        let long_region = "r".repeat(MAX_SPRITE_REGION_BYTES + 1);
        let reason = table.resolve("assets/items.png", &long_region).unwrap_err();
        assert!(
            reason.contains(&format!("{} bytes", MAX_SPRITE_REGION_BYTES + 1))
                && reason.contains(&format!("limit {MAX_SPRITE_REGION_BYTES}")),
            "{reason}"
        );
        assert!(
            !reason.contains(&long_region),
            "an oversized region name is never echoed"
        );
    }

    #[test]
    fn the_table_drops_a_sheet_and_clears() {
        let mut table = table();
        assert!(!table.is_empty());
        assert!(table.remove(guid(2)));
        assert!(!table.remove(guid(2)));
        assert!(table.resolve("assets/items.png", "gem").is_err());
        assert_eq!(table.len(), 1);
        table.clear();
        assert!(table.is_empty());
    }
}
