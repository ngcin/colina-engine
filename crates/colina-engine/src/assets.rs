//! Asset bindings for sprites.
//!
//! Authoring data names a texture by its stable [`AssetGuid`]; the runtime
//! renders through a slot number the host hands out when it uploads the baked
//! pixels. The component carries the identity, the resource carries the
//! identity-to-slot map, and the column store resolves one into the other on
//! every refresh (an upload does not change the world's structure).

use bevy_ecs::prelude::*;

use crate::identity::AssetGuid;

/// Texture an entity draws, by asset identity.
///
/// A sprite without this component keeps its team colour. A GUID with no
/// registered slot (texture still loading, load failed, asset missing) draws
/// the built-in white texture, so the sprite stays visible and pickable.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpriteTexture {
    pub guid: AssetGuid,
}

/// Runtime slot table: asset GUID -> renderer texture slot.
///
/// The host registers a slot after the renderer accepts the upload; the table
/// is host-owned and survives play sessions and world swaps, so the host
/// reinstalls it into whichever world is active.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct TextureSlots {
    /// Sorted by GUID: lookups are binary searches and a clone copies one
    /// buffer (the column store clones it per refresh to keep the world borrow
    /// free while columns are written).
    entries: Vec<(AssetGuid, u32)>,
}

impl TextureSlots {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, guid: AssetGuid, slot: u32) {
        match self.entries.binary_search_by(|(known, _)| known.cmp(&guid)) {
            Ok(index) => self.entries[index].1 = slot,
            Err(index) => self.entries.insert(index, (guid, slot)),
        }
    }

    pub fn get(&self, guid: AssetGuid) -> Option<u32> {
        self.entries
            .binary_search_by(|(known, _)| known.cmp(&guid))
            .ok()
            .map(|index| self.entries[index].1)
    }

    pub fn remove(&mut self, guid: AssetGuid) -> Option<u32> {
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

    pub fn iter(&self) -> impl Iterator<Item = (AssetGuid, u32)> + '_ {
        self.entries.iter().copied()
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
