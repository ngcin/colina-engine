//! Non-blocking baked-texture loader.
//!
//! The host owns the IO (a promise, a worker thread, a scene switch) and
//! drives one asset through [`TextureLibrary`]: `begin` marks the first
//! request, `reload` marks a refresh of a texture that is already bound,
//! `finish` hands over the baked bytes that arrived, `fail` reports the read
//! that never produced any. Nothing here blocks, and every failure of a first
//! load lands in the `Failed` state with English text and a slot-less entry, so
//! a missing or corrupt texture shows the default white sprite instead of
//! stopping a frame. A failed *reload* keeps the previous pixels and slot and
//! records the reason, so an editor watching a file does not blink to white
//! while a half-written bake is on disk.

use std::collections::{BTreeMap, BTreeSet};

use colina_engine::AssetGuid;

use crate::baked::{decode_baked, BakedTexture, TextureRegion, MAX_PACK_PARTS};

/// Renderer texture-slot table size (`colina-render` rejects slot numbers at
/// or above this bound); the loader hands out slots from 1 because slot 0 is
/// the built-in white texture.
pub const MAX_SLOTS: u32 = 1 << 12;

/// State machine of one texture asset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadState {
    #[default]
    Unloaded,
    Importing,
    Ready,
    Failed,
}

impl LoadState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Importing => "importing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

/// A ready asset's renderer binding: slot, region UV rectangles and region
/// source pixel rectangles (all in row-major region order).
pub type BindingRef<'a> = (u32, &'a [[f32; 4]], &'a [[u32; 4]]);

#[derive(Clone, Debug, Default)]
struct Entry {
    state: LoadState,
    slot: Option<u32>,
    /// Region UV rectangles of the last good bake, row-major; empty = whole.
    regions: Vec<[f32; 4]>,
    /// Pixel rectangles (`x`, `y`, `width`, `height`) of the last good bake,
    /// row-major; an unsliced image is one whole-image rectangle.
    region_pixels: Vec<[u32; 4]>,
    error: Option<String>,
}

/// Per-asset load states and the GUID-to-slot table the renderer is bound to.
pub struct TextureLibrary {
    entries: BTreeMap<AssetGuid, Entry>,
    next_slot: u32,
    /// Slot numbers an unload or a refused upload handed back; the next first
    /// load takes the smallest one before allocating a fresh number.
    free_slots: BTreeSet<u32>,
}

impl Default for TextureLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureLibrary {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            next_slot: 1,
            free_slots: BTreeSet::new(),
        }
    }

    pub fn state(&self, guid: AssetGuid) -> LoadState {
        self.entries
            .get(&guid)
            .map_or(LoadState::Unloaded, |entry| entry.state)
    }

    pub fn slot(&self, guid: AssetGuid) -> Option<u32> {
        self.entries.get(&guid).and_then(|entry| entry.slot)
    }

    /// Where a ready asset draws from — its slot, the region rectangles its
    /// bake declared and their source pixel rectangles — for a caller that
    /// resolves an image every frame.
    pub fn binding(&self, guid: AssetGuid) -> Option<BindingRef<'_>> {
        self.entries.get(&guid).and_then(|entry| {
            entry.slot.map(|slot| {
                (
                    slot,
                    entry.regions.as_slice(),
                    entry.region_pixels.as_slice(),
                )
            })
        })
    }

    pub fn error(&self, guid: AssetGuid) -> Option<&str> {
        self.entries
            .get(&guid)
            .and_then(|entry| entry.error.as_deref())
    }

    pub fn region_count(&self, guid: AssetGuid) -> usize {
        self.entries
            .get(&guid)
            .map_or(0, |entry| entry.regions.len())
    }

    /// Pixel width and height of one region of a ready texture. A texture
    /// loaded without an atlas grid is one whole-image region, index 0. An
    /// unknown GUID, a texture that is not ready and a region index outside
    /// the bake are English text errors, never a panic.
    pub fn region_size(&self, guid: AssetGuid, region: u32) -> Result<(u32, u32), String> {
        let entry = self
            .entries
            .get(&guid)
            .ok_or_else(|| format!("texture {guid} is not tracked"))?;
        if entry.state != LoadState::Ready {
            return Err(format!(
                "texture {guid} is {}, load it before asking for a region size",
                entry.state.as_str()
            ));
        }
        let rect = entry.region_pixels.get(region as usize).ok_or_else(|| {
            format!(
                "texture {guid} has {} region(s), got region {region}",
                entry.region_pixels.len()
            )
        })?;
        Ok((rect[2], rect[3]))
    }

    /// Renderer slots currently holding a texture: a successful first upload
    /// binds one; a failed first load or read, and an unload, give it back. A
    /// pending load holds none; a reload keeps its slot throughout. Only distinct
    /// slots count: every GUID of a packed atlas shares one upload, so the
    /// number matches the GPU's texture count, which is what the host's play
    /// accounting shifts by.
    pub fn bound_count(&self) -> u32 {
        let slots: std::collections::BTreeSet<u32> = self
            .entries
            .values()
            .filter_map(|entry| entry.slot)
            .collect();
        // Slots are capped by MAX_SLOTS, so the count fits a u32.
        u32::try_from(slots.len()).unwrap_or(u32::MAX)
    }

    /// Start the first load of one asset. `Unloaded` and `Failed` may start; a
    /// load in flight or a ready texture refuses (a bound texture reloads).
    pub fn begin(&mut self, guid: AssetGuid) -> Result<(), String> {
        match self.state(guid) {
            LoadState::Unloaded | LoadState::Failed => {
                let entry = self.entries.entry(guid).or_default();
                entry.state = LoadState::Importing;
                entry.slot = None;
                entry.regions.clear();
                entry.region_pixels.clear();
                entry.error = None;
                Ok(())
            }
            LoadState::Importing => Err(format!("texture {guid} is already loading")),
            LoadState::Ready => Err(format!("texture {guid} is already loaded")),
        }
    }

    /// Start refreshing a bound texture. The slot and the previous regions
    /// stay in place until `finish` succeeds; a failed reload keeps them. A
    /// texture that shares its slot with pack members is refused: a single
    /// upload would overwrite the upload the pack draws from.
    pub fn reload(&mut self, guid: AssetGuid) -> Result<(), String> {
        match self.state(guid) {
            LoadState::Ready => {
                if let Some(slot) = self.entries.get(&guid).and_then(|entry| entry.slot) {
                    if let Some(other) = self.shared_slot_owner(guid, slot) {
                        return Err(format!(
                            "texture {guid} is a pack member sharing slot {slot} with {other}; \
                             reload the pack with reload_pack"
                        ));
                    }
                }
                let entry = self.entries.entry(guid).or_default();
                entry.state = LoadState::Importing;
                entry.error = None;
                Ok(())
            }
            LoadState::Importing => Err(format!("texture {guid} is already loading")),
            other => Err(format!(
                "texture {guid} is {}, load it before reloading",
                other.as_str()
            )),
        }
    }

    /// Hand over the baked bytes a pending request produced. Decoding or the
    /// upload failing moves a first load to `Failed` and returns the reason; a
    /// reload failure leaves the previous pixels and slot bound and records the
    /// reason instead.
    pub fn finish<F>(&mut self, guid: AssetGuid, baked: &[u8], upload: F) -> Result<u32, String>
    where
        F: FnOnce(&BakedTexture, u32) -> Result<(), String>,
    {
        if self.state(guid) != LoadState::Importing {
            return Err(format!(
                "texture {guid} is {}, call begin or reload first",
                self.state(guid).as_str()
            ));
        }
        let previous_slot = self.entries.get(&guid).and_then(|entry| entry.slot);
        if let Some(slot) = previous_slot {
            if let Some(other) = self.shared_slot_owner(guid, slot) {
                let reason = format!(
                    "texture {guid} is a pack member sharing slot {slot} with {other}; \
                     finish the pack with finish_pack"
                );
                self.fail_after(guid, previous_slot, reason.clone());
                return Err(reason);
            }
        }
        let texture = match decode_baked(baked) {
            Ok(texture) => texture,
            Err(err) => {
                let reason = err.to_string();
                self.fail_after(guid, previous_slot, reason.clone());
                return Err(reason);
            }
        };
        if !texture.parts.is_empty() {
            let reason =
                format!("texture {guid} is a packed atlas; load it with the pack entry points");
            self.fail_after(guid, previous_slot, reason.clone());
            return Err(reason);
        }
        let slot = match previous_slot {
            Some(slot) => slot,
            None => match self.alloc_slot() {
                Ok(slot) => slot,
                Err(reason) => {
                    self.fail_after(guid, None, reason.clone());
                    return Err(reason);
                }
            },
        };
        if let Err(reason) = upload(&texture, slot) {
            if previous_slot.is_none() {
                // The freshly allocated number was never bound; hand it back
                // so a retry loop cannot exhaust the table.
                self.release_slot(slot);
            }
            self.fail_after(guid, previous_slot, reason.clone());
            return Err(reason);
        }
        let entry = self.entries.entry(guid).or_default();
        entry.state = LoadState::Ready;
        entry.slot = Some(slot);
        entry.regions = region_uvs(&texture);
        entry.region_pixels = region_pixels(&texture, &texture.regions);
        entry.error = None;
        Ok(slot)
    }

    /// Start the first load of a packed atlas. One request covers every GUID
    /// the pack carries; all members must be unloaded or failed, and none may
    /// already hold a slot of its own.
    pub fn begin_pack(&mut self, guids: &[AssetGuid]) -> Result<(), String> {
        check_pack(guids)?;
        for guid in guids {
            match self.state(*guid) {
                LoadState::Unloaded | LoadState::Failed => {}
                LoadState::Importing => return Err(format!("texture {guid} is already loading")),
                LoadState::Ready => return Err(format!("texture {guid} is already loaded")),
            }
        }
        for guid in guids {
            let entry = self.entries.entry(*guid).or_default();
            entry.state = LoadState::Importing;
            entry.slot = None;
            entry.regions.clear();
            entry.region_pixels.clear();
            entry.error = None;
        }
        Ok(())
    }

    /// Refresh a bound packed atlas. Every member must be ready on one shared
    /// slot; the slot and the previous regions stay until `finish_pack`
    /// succeeds.
    pub fn reload_pack(&mut self, guids: &[AssetGuid]) -> Result<(), String> {
        check_pack(guids)?;
        let mut slot = None;
        for guid in guids {
            if self.state(*guid) != LoadState::Ready {
                return Err(format!(
                    "texture {guid} is {}, load it before reloading",
                    self.state(*guid).as_str()
                ));
            }
            let member = self.entries.get(guid).and_then(|entry| entry.slot);
            match (slot, member) {
                (None, Some(member)) => slot = Some(member),
                (Some(shared), Some(member)) if shared == member => {}
                _ => {
                    return Err(format!(
                        "pack members are not bound to one texture slot ({guid})"
                    ))
                }
            }
        }
        for guid in guids {
            let entry = self.entries.entry(*guid).or_default();
            entry.state = LoadState::Importing;
            entry.error = None;
        }
        Ok(())
    }

    /// Hand over the baked atlas a pending pack request produced. Decoding,
    /// the part check or the upload failing moves a first load to `Failed` and
    /// returns the reason; a reload failure keeps the previous pixels, slot
    /// and regions bound. The upload runs once for the whole pack.
    pub fn finish_pack<F>(
        &mut self,
        guids: &[AssetGuid],
        baked: &[u8],
        upload: F,
    ) -> Result<u32, String>
    where
        F: FnOnce(&BakedTexture, u32) -> Result<(), String>,
    {
        check_pack(guids)?;
        for guid in guids {
            if self.state(*guid) != LoadState::Importing {
                return Err(format!(
                    "texture {guid} is {}, call begin_pack or reload_pack first",
                    self.state(*guid).as_str()
                ));
            }
        }
        let previous_slot = self.entries.get(&guids[0]).and_then(|entry| entry.slot);
        if let Some(shared) = previous_slot {
            for guid in guids {
                if self.entries.get(guid).and_then(|entry| entry.slot) != Some(shared) {
                    let reason = format!(
                        "pack members are not bound to one texture slot before loading ({guid})"
                    );
                    self.fail_pack(guids, reason.clone());
                    return Err(reason);
                }
            }
        }

        let texture = match decode_baked(baked) {
            Ok(texture) => texture,
            Err(err) => {
                let reason = err.to_string();
                self.fail_pack(guids, reason.clone());
                return Err(reason);
            }
        };
        if texture.parts.is_empty() {
            let reason = "this bake carries no pack parts; load it as a single texture".to_owned();
            self.fail_pack(guids, reason.clone());
            return Err(reason);
        }
        let mut missing = None;
        for guid in guids {
            match texture.part(*guid) {
                Some(part) if texture.part_regions(part).is_some() => {}
                _ => {
                    missing = Some(*guid);
                    break;
                }
            }
        }
        if let Some(guid) = missing {
            let reason = format!("the bake carries no usable part for GUID {guid}");
            self.fail_pack(guids, reason.clone());
            return Err(reason);
        }
        if let Some(extra) = texture
            .parts
            .iter()
            .find(|part| !guids.contains(&part.guid))
        {
            let reason = format!(
                "the bake carries a part for GUID {} that the request did not name",
                extra.guid
            );
            self.fail_pack(guids, reason.clone());
            return Err(reason);
        }

        let slot = match previous_slot {
            Some(slot) => slot,
            None => match self.alloc_slot() {
                Ok(slot) => slot,
                Err(reason) => {
                    self.fail_pack(guids, reason.clone());
                    return Err(reason);
                }
            },
        };
        if let Err(reason) = upload(&texture, slot) {
            if previous_slot.is_none() {
                self.release_slot(slot);
            }
            self.fail_pack(guids, reason.clone());
            return Err(reason);
        }
        for guid in guids {
            // The part and its slice were checked above and by decode.
            let (regions, pixels) = texture
                .part(*guid)
                .and_then(|part| texture.part_regions(part))
                .map(|rects| {
                    (
                        region_uvs_of(&texture, rects),
                        region_pixels(&texture, rects),
                    )
                })
                .unwrap_or_default();
            let entry = self.entries.entry(*guid).or_default();
            entry.state = LoadState::Ready;
            entry.slot = Some(slot);
            entry.regions = regions;
            entry.region_pixels = pixels;
            entry.error = None;
        }
        Ok(slot)
    }

    /// Report a read that will produce no bytes for a packed atlas. A failed
    /// first load drops every member to `Failed`; a failed refresh keeps the
    /// last good bake for every member.
    pub fn fail_pack(&mut self, guids: &[AssetGuid], reason: impl Into<String>) {
        let reason = reason.into();
        for guid in guids {
            let previous_slot = self.entries.get(guid).and_then(|entry| entry.slot);
            self.fail_after(*guid, previous_slot, reason.clone());
        }
    }

    /// Report a read that will produce no bytes (missing file, lost access).
    pub fn fail(&mut self, guid: AssetGuid, reason: impl Into<String>) {
        let previous_slot = self.entries.get(&guid).and_then(|entry| entry.slot);
        self.fail_after(guid, previous_slot, reason.into());
    }

    /// Unload one rendered texture: a single source, or every member of a
    /// packed atlas, which shares one slot.
    ///
    /// The list must name every asset that draws from the slot: non-empty,
    /// duplicate-free, every member ready on that one slot, and no entry
    /// outside the list still bound to it. Any error leaves every entry
    /// untouched. On success the members become `Unloaded` with no slot,
    /// regions or error, the number returns to the free table, and the caller
    /// releases it in the renderer before the next load can reuse it.
    pub fn unload(&mut self, guids: &[AssetGuid]) -> Result<u32, String> {
        check_pack(guids)?;
        let mut slot = None;
        for guid in guids {
            if self.state(*guid) != LoadState::Ready {
                return Err(format!(
                    "texture {guid} is {}, load it before unloading",
                    self.state(*guid).as_str()
                ));
            }
            let member = self.entries.get(guid).and_then(|entry| entry.slot);
            match (slot, member) {
                (None, Some(member)) => slot = Some(member),
                (Some(shared), Some(member)) if shared == member => {}
                _ => {
                    return Err(format!(
                        "pack members are not bound to one texture slot ({guid})"
                    ))
                }
            }
        }
        let slot =
            slot.ok_or_else(|| format!("texture {} is ready but holds no slot", guids[0]))?;
        for (other, entry) in &self.entries {
            if entry.slot == Some(slot) && !guids.contains(other) {
                return Err(format!(
                    "texture {other} still draws from slot {slot}; unload it in the same call"
                ));
            }
        }
        for guid in guids {
            let entry = self.entries.entry(*guid).or_default();
            entry.state = LoadState::Unloaded;
            entry.slot = None;
            entry.regions.clear();
            entry.region_pixels.clear();
            entry.error = None;
        }
        self.release_slot(slot);
        Ok(slot)
    }

    /// A failed refresh keeps the last good bake; a failed first load drops to
    /// `Failed` without a slot.
    fn fail_after(&mut self, guid: AssetGuid, previous_slot: Option<u32>, reason: String) {
        let entry = self.entries.entry(guid).or_default();
        match previous_slot {
            Some(slot) => {
                entry.state = LoadState::Ready;
                entry.slot = Some(slot);
            }
            None => {
                entry.state = LoadState::Failed;
                entry.slot = None;
                entry.regions.clear();
                entry.region_pixels.clear();
            }
        }
        entry.error = Some(reason);
    }

    /// Another tracked asset that draws from `slot`, if any: the GUID proves
    /// the slot is a shared pack upload a single-texture call must not touch.
    fn shared_slot_owner(&self, guid: AssetGuid, slot: u32) -> Option<AssetGuid> {
        self.entries
            .iter()
            .find(|(other, entry)| **other != guid && entry.slot == Some(slot))
            .map(|(other, _)| *other)
    }

    fn alloc_slot(&mut self) -> Result<u32, String> {
        if let Some(slot) = self.free_slots.pop_first() {
            return Ok(slot);
        }
        if self.next_slot >= MAX_SLOTS {
            return Err(format!("texture slot table is full ({MAX_SLOTS} slots)"));
        }
        let slot = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        Ok(slot)
    }

    /// Hand a slot number back after its texture left the renderer. The tail
    /// of the sequence shrinks so the next allocation can take it back
    /// directly; any other number joins the free table.
    fn release_slot(&mut self, slot: u32) {
        if slot.checked_add(1) == Some(self.next_slot) {
            self.next_slot = slot;
        } else {
            self.free_slots.insert(slot);
        }
    }

    /// Every tracked asset in GUID order: `(guid, state, slot, regions, error)`.
    pub fn entries(
        &self,
    ) -> impl Iterator<Item = (AssetGuid, LoadState, Option<u32>, usize, Option<&str>)> {
        self.entries.iter().map(|(guid, entry)| {
            (
                *guid,
                entry.state,
                entry.slot,
                entry.regions.len(),
                entry.error.as_deref(),
            )
        })
    }

    /// The GUID-to-slot table ready assets contribute to the renderer binding,
    /// with the region UV rectangles and source pixel sizes that came with
    /// each bake.
    pub fn bindings(
        &self,
    ) -> impl Iterator<Item = (AssetGuid, u32, Vec<[f32; 4]>, Vec<[f32; 2]>)> + '_ {
        self.entries.iter().filter_map(|(guid, entry)| {
            entry.slot.map(|slot| {
                let sizes = entry
                    .region_pixels
                    .iter()
                    .map(|rect| [rect[2] as f32, rect[3] as f32])
                    .collect();
                (*guid, slot, entry.regions.clone(), sizes)
            })
        })
    }

    pub fn errors(&self) -> Vec<(AssetGuid, String)> {
        self.entries
            .iter()
            .filter_map(|(guid, entry)| entry.error.as_ref().map(|error| (*guid, error.clone())))
            .collect()
    }
}

/// A pack request is a non-empty list of distinct GUIDs, one per source.
fn check_pack(guids: &[AssetGuid]) -> Result<(), String> {
    if guids.is_empty() {
        return Err("a pack needs at least one GUID".to_owned());
    }
    if guids.len() > MAX_PACK_PARTS {
        return Err(format!(
            "{} GUIDs are above the {MAX_PACK_PARTS}-part limit",
            guids.len()
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for guid in guids {
        if !seen.insert(*guid) {
            return Err(format!("GUID {guid} appears twice in one pack"));
        }
    }
    Ok(())
}

/// UV rectangle of every region in texture space (0..1, top-left origin).
fn region_uvs(texture: &BakedTexture) -> Vec<[f32; 4]> {
    region_uvs_of(texture, &texture.regions)
}

/// Pixel rectangles (`x`, `y`, `width`, `height`) of a bake's regions; a bake
/// without a grid is one whole-image rectangle.
fn region_pixels(texture: &BakedTexture, regions: &[TextureRegion]) -> Vec<[u32; 4]> {
    if regions.is_empty() {
        return vec![[0, 0, texture.width, texture.height]];
    }
    regions
        .iter()
        .map(|region| [region.x, region.y, region.width, region.height])
        .collect()
}

/// UV rectangles of one part's regions in the atlas.
fn region_uvs_of(texture: &BakedTexture, regions: &[TextureRegion]) -> Vec<[f32; 4]> {
    let width = texture.width.max(1) as f32;
    let height = texture.height.max(1) as f32;
    regions
        .iter()
        .map(|region| {
            [
                region.x as f32 / width,
                region.y as f32 / height,
                (region.x + region.width) as f32 / width,
                (region.y + region.height) as f32 / height,
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baked::{encode_baked, TextureRegion};
    use crate::meta::TextureFilterSetting;

    fn guid(n: u128) -> AssetGuid {
        AssetGuid::from_u128(n)
    }

    fn baked() -> Vec<u8> {
        encode_baked(&BakedTexture {
            width: 1,
            height: 1,
            filter: TextureFilterSetting::Nearest,
            rgba: vec![1, 2, 3, 255],
            regions: Vec::new(),
            parts: Vec::new(),
        })
        .expect("encode")
    }

    fn sliced() -> Vec<u8> {
        encode_baked(&BakedTexture {
            width: 2,
            height: 2,
            filter: TextureFilterSetting::Nearest,
            rgba: vec![0; 16],
            regions: vec![
                TextureRegion {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                TextureRegion {
                    x: 1,
                    y: 0,
                    width: 1,
                    height: 1,
                },
            ],
            parts: Vec::new(),
        })
        .expect("encode")
    }

    fn upload(_texture: &BakedTexture, _slot: u32) -> Result<(), String> {
        Ok(())
    }

    /// Two differently sized regions on a 4x2 atlas.
    fn uneven_slices() -> Vec<u8> {
        encode_baked(&BakedTexture {
            width: 4,
            height: 2,
            filter: TextureFilterSetting::Nearest,
            rgba: vec![0; 32],
            regions: vec![
                TextureRegion {
                    x: 1,
                    y: 0,
                    width: 2,
                    height: 1,
                },
                TextureRegion {
                    x: 0,
                    y: 1,
                    width: 3,
                    height: 1,
                },
            ],
            parts: Vec::new(),
        })
        .expect("encode")
    }

    #[test]
    fn region_sizes_follow_the_bake() {
        let mut library = TextureLibrary::new();
        let whole = guid(1);
        library.begin(whole).expect("begin");
        library.finish(whole, &baked(), upload).expect("finish");
        assert_eq!(
            library.region_size(whole, 0),
            Ok((1, 1)),
            "an unsliced image is one whole-image region"
        );
        assert!(
            library.region_size(whole, 1).is_err(),
            "an image without a grid has no second region"
        );

        let sliced = guid(2);
        library.begin(sliced).expect("begin");
        library
            .finish(sliced, &uneven_slices(), upload)
            .expect("finish");
        assert_eq!(library.region_size(sliced, 0), Ok((2, 1)));
        assert_eq!(library.region_size(sliced, 1), Ok((3, 1)));
        assert!(library.region_size(sliced, 2).is_err());

        let pending = guid(3);
        library.begin(pending).expect("begin");
        assert!(
            library.region_size(pending, 0).is_err(),
            "a texture in flight has no region size yet"
        );
        assert!(library.region_size(guid(9), 0).is_err(), "unknown GUID");
    }

    #[test]
    fn a_failed_reload_keeps_the_last_good_region_sizes() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        library.begin(a).expect("begin");
        library.finish(a, &uneven_slices(), upload).expect("finish");
        library.reload(a).expect("reload");
        assert!(library.finish(a, b"not baked", upload).is_err());
        assert_eq!(library.region_size(a, 0), Ok((2, 1)));
        assert_eq!(library.region_size(a, 1), Ok((3, 1)));
    }

    #[test]
    fn a_pack_region_size_reads_its_part_rectangle() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin_pack(&[a, b]).expect("begin");
        library
            .finish_pack(&[a, b], &pack_bake(a, b), upload)
            .expect("finish");
        assert_eq!(library.region_size(a, 0), Ok((2, 2)));
        assert_eq!(library.region_size(b, 0), Ok((2, 2)));
        assert!(library.region_size(a, 1).is_err());
    }

    #[test]
    fn lifecycle_reaches_ready_with_a_slot() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        assert_eq!(library.state(a), LoadState::Unloaded);
        library.begin(a).expect("begin");
        assert_eq!(library.state(a), LoadState::Importing);
        assert_eq!(library.finish(a, &baked(), upload), Ok(1));
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(1));
        assert_eq!(
            library.bindings().collect::<Vec<_>>(),
            vec![(a, 1, Vec::new(), vec![[1.0, 1.0]])]
        );
        assert!(
            library.begin(a).is_err(),
            "a ready texture refuses a second first-load"
        );
        assert!(library.reload(a).is_ok(), "a ready texture may reload");
        assert!(library.errors().is_empty());
    }

    #[test]
    fn multiple_assets_take_distinct_stable_slots() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin(a).expect("begin a");
        library.begin(b).expect("begin b");
        let slot_a = library.finish(a, &baked(), upload).expect("finish a");
        let slot_b = library.finish(b, &baked(), upload).expect("finish b");
        assert_ne!(slot_a, slot_b);
        assert_eq!(library.bindings().count(), 2);

        // Reloading one asset keeps its slot and leaves the other alone.
        library.reload(a).expect("reload a");
        assert_eq!(library.finish(a, &sliced(), upload), Ok(slot_a));
        assert_eq!(library.slot(a), Some(slot_a));
        assert_eq!(library.slot(b), Some(slot_b));
        assert_eq!(library.region_count(a), 2);
        assert_eq!(library.region_count(b), 0);
    }

    #[test]
    fn reload_uvs_follow_the_new_region_table() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        library.begin(a).expect("begin");
        let slot = library.finish(a, &sliced(), upload).expect("finish");
        let regions = library
            .bindings()
            .find(|(guid, _, _, _)| *guid == a)
            .map(|(_, _, regions, _)| regions)
            .expect("binding");
        assert_eq!(regions, vec![[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]]);
        assert_eq!(library.slot(a), Some(slot));
    }

    #[test]
    fn failed_reload_keeps_the_last_good_pixels() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        library.begin(a).expect("begin");
        let slot = library.finish(a, &sliced(), upload).expect("finish");
        library.reload(a).expect("reload");
        let refused = library.finish(a, b"not baked", upload);
        assert!(refused.is_err());
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(slot));
        assert_eq!(library.region_count(a), 2, "the old regions stay bound");
        assert!(library.error(a).is_some(), "the reason is reported");

        // A failing upload during a reload also leaves the old pixels.
        library.reload(a).expect("reload again");
        let refused = library.finish(a, &baked(), |_, _| Err("device lost".to_owned()));
        assert_eq!(refused, Err("device lost".to_owned()));
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(slot));

        // And a read that produced nothing keeps it too.
        library.reload(a).expect("reload again");
        library.fail(a, "baked file not found");
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(slot));
        assert_eq!(library.error(a), Some("baked file not found"));
    }

    #[test]
    fn bad_bytes_and_failed_uploads_land_in_failed_on_first_load() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        library.begin(a).expect("begin");
        assert!(library.finish(a, b"not baked", upload).is_err());
        assert_eq!(library.state(a), LoadState::Failed);
        assert_eq!(library.slot(a), None);
        assert_eq!(library.errors().len(), 1);

        // A failed asset may start again with good bytes.
        library.begin(a).expect("retry after failure");
        assert_eq!(library.finish(a, &baked(), upload), Ok(1));

        let b = guid(2);
        library.begin(b).expect("begin");
        let refused = library.finish(b, &baked(), |_, _| Err("device lost".to_owned()));
        assert_eq!(refused, Err("device lost".to_owned()));
        assert_eq!(library.state(b), LoadState::Failed);
        assert_eq!(library.error(b), Some("device lost"));
        assert_eq!(library.slot(b), None);
    }

    #[test]
    fn upload_failures_do_not_burn_slot_numbers() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        library.begin(a).expect("begin");
        assert!(library
            .finish(a, &baked(), |_, _| Err("no device".to_owned()))
            .is_err());
        // The refused number is handed back; the next first load reuses it.
        let b = guid(2);
        library.begin(b).expect("begin");
        assert_eq!(library.finish(b, &baked(), upload), Ok(1));
    }

    #[test]
    fn missing_reads_fail_soft() {
        let mut library = TextureLibrary::new();
        let a = guid(9);
        library.begin(a).expect("begin");
        library.fail(a, "baked file not found");
        assert_eq!(library.state(a), LoadState::Failed);
        assert_eq!(library.error(a), Some("baked file not found"));
        assert_eq!(
            library.entries().collect::<Vec<_>>(),
            vec![(a, LoadState::Failed, None, 0, Some("baked file not found"))]
        );
    }

    #[test]
    fn bound_count_follows_begin_finish_fail_and_reload() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        let b = guid(2);
        assert_eq!(library.bound_count(), 0, "a new library holds no slot");

        library.begin(a).expect("begin");
        assert_eq!(library.bound_count(), 0, "a load in flight holds no slot");
        library.finish(a, &baked(), upload).expect("finish");
        assert_eq!(library.bound_count(), 1);

        library.reload(a).expect("reload");
        assert_eq!(library.bound_count(), 1, "a reload keeps its slot");
        library.finish(a, &baked(), upload).expect("finish reload");
        assert_eq!(library.bound_count(), 1);

        library.begin(b).expect("begin b");
        assert!(library
            .finish(b, &baked(), |_, _| Err("device lost".to_owned()))
            .is_err());
        assert_eq!(
            library.bound_count(),
            1,
            "a failed first upload gives the slot back"
        );

        let c = guid(3);
        library.begin(c).expect("begin c");
        library.fail(c, "baked file not found");
        assert_eq!(library.bound_count(), 1, "a failed first read holds none");

        library.reload(a).expect("reload a");
        library.fail(a, "baked file not found");
        assert_eq!(
            library.bound_count(),
            1,
            "a failed reload keeps the last good slot"
        );
    }

    fn pack_bake(a: AssetGuid, b: AssetGuid) -> Vec<u8> {
        use crate::pack::{pack_textures, PackSource};
        use crate::texture::TextureImage;
        let image = |seed: u8| TextureImage {
            width: 2,
            height: 2,
            rgba: vec![seed; 16],
        };
        let sources = [
            PackSource {
                guid: a,
                filter: TextureFilterSetting::Nearest,
                image: image(1),
                grid: None,
            },
            PackSource {
                guid: b,
                filter: TextureFilterSetting::Nearest,
                image: image(2),
                grid: None,
            },
        ];
        encode_baked(&pack_textures(&sources).expect("pack")).expect("encode")
    }

    #[test]
    fn a_pack_binds_every_part_to_one_slot() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        let baked = pack_bake(a, b);
        library.begin_pack(&[a, b]).expect("begin");
        assert_eq!(library.state(a), LoadState::Importing);
        assert_eq!(library.finish_pack(&[a, b], &baked, upload), Ok(1));
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.state(b), LoadState::Ready);
        assert_eq!(library.slot(a), Some(1));
        assert_eq!(library.slot(b), Some(1));
        assert_eq!(library.bound_count(), 1, "one upload for the whole pack");
        assert_eq!(library.region_count(a), 1);
        assert_eq!(library.region_count(b), 1);
        let bindings: Vec<_> = library.bindings().collect();
        assert_eq!(bindings.len(), 2);
        assert!(bindings.iter().all(|(_, slot, regions, sizes)| *slot == 1
            && regions.len() == 1
            && sizes.len() == 1
            && regions[0] != [0.0, 0.0, 1.0, 1.0]));
        assert_ne!(
            bindings[0].2, bindings[1].2,
            "each part keeps its own UV rectangle"
        );
    }

    #[test]
    fn a_pack_reload_keeps_its_slot_and_last_good_pixels() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin_pack(&[a, b]).expect("begin");
        library
            .finish_pack(&[a, b], &pack_bake(a, b), upload)
            .expect("finish");
        let before = library.bindings().collect::<Vec<_>>();

        library.reload_pack(&[a, b]).expect("reload");
        assert_eq!(library.state(a), LoadState::Importing);
        library.fail_pack(&[a, b], "baked file not found");
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(1));
        assert_eq!(library.bindings().collect::<Vec<_>>(), before);

        library.reload_pack(&[a, b]).expect("reload again");
        assert!(library.finish_pack(&[a, b], b"not baked", upload).is_err());
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.state(b), LoadState::Ready);
        assert_eq!(library.bindings().collect::<Vec<_>>(), before);
        assert!(library.error(a).is_some());
    }

    #[test]
    fn a_pack_member_cannot_start_a_single_reload_or_finish() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin_pack(&[a, b]).expect("begin");
        library
            .finish_pack(&[a, b], &pack_bake(a, b), upload)
            .expect("finish");
        let slot = library.slot(a).expect("slot");
        assert_eq!(library.slot(b), Some(slot), "the pack shares one slot");

        let refused = library.reload(a);
        assert!(
            matches!(&refused, Err(reason) if reason.contains("pack member")
                && reason.contains("reload_pack")),
            "{refused:?}"
        );
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.state(b), LoadState::Ready);
        assert_eq!(library.slot(a), Some(slot));
        assert_eq!(library.slot(b), Some(slot));

        // A single `finish` during an in-flight pack refresh is refused before
        // the upload, so one sibling's pixels cannot overwrite the shared slot.
        library.reload_pack(&[a, b]).expect("reload pack");
        let refused = library.finish(a, &baked(), upload);
        assert!(
            matches!(&refused, Err(reason) if reason.contains("pack member")
                && reason.contains("finish_pack")),
            "{refused:?}"
        );
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(slot));
        assert_eq!(library.slot(b), Some(slot));

        // The pack still unloads whole.
        library.fail_pack(&[a, b], "abandoned refresh");
        assert_eq!(library.unload(&[a, b]), Ok(slot));
        assert_eq!(library.state(a), LoadState::Unloaded);
        assert_eq!(library.state(b), LoadState::Unloaded);
    }

    #[test]
    fn a_failed_pack_first_load_returns_the_slot() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin_pack(&[a, b]).expect("begin");
        assert!(library
            .finish_pack(
                &[a, b],
                &pack_bake(a, b),
                |_, _| Err("no device".to_owned())
            )
            .is_err());
        assert_eq!(library.state(a), LoadState::Failed);
        assert_eq!(library.state(b), LoadState::Failed);
        assert_eq!(library.slot(a), None);
        assert_eq!(library.bound_count(), 0);

        // The refused number is handed back; the next first load reuses it.
        library.begin(a).expect("retry as a single texture");
        assert_eq!(library.finish(a, &baked(), upload), Ok(1));
    }

    #[test]
    fn unload_frees_a_slot_for_the_next_first_load() {
        let mut library = TextureLibrary::new();
        let (a, b, c) = (guid(1), guid(2), guid(3));
        library.begin(a).expect("begin a");
        library.begin(b).expect("begin b");
        assert_eq!(library.finish(a, &baked(), upload), Ok(1));
        assert_eq!(library.finish(b, &baked(), upload), Ok(2));

        assert_eq!(library.unload(&[a]), Ok(1));
        assert_eq!(library.state(a), LoadState::Unloaded);
        assert_eq!(library.slot(a), None);
        assert_eq!(library.error(a), None);
        assert_eq!(library.bound_count(), 1);

        // The freed number is reused before the next unused one, and the
        // other texture keeps its slot.
        library.begin(c).expect("begin c");
        assert_eq!(library.finish(c, &baked(), upload), Ok(1));
        assert_eq!(library.slot(b), Some(2));
    }

    #[test]
    fn a_pack_unloads_whole_and_returns_its_one_slot() {
        let mut library = TextureLibrary::new();
        let (a, b) = (guid(1), guid(2));
        library.begin_pack(&[a, b]).expect("begin");
        library
            .finish_pack(&[a, b], &pack_bake(a, b), upload)
            .expect("finish");
        assert_eq!(library.bound_count(), 1);

        assert_eq!(library.unload(&[a, b]), Ok(1));
        assert_eq!(library.state(a), LoadState::Unloaded);
        assert_eq!(library.state(b), LoadState::Unloaded);
        assert_eq!(library.slot(a), None);
        assert_eq!(library.slot(b), None);
        assert_eq!(library.region_count(a), 0);
        assert_eq!(library.bound_count(), 0);

        // A first load can take the freed number again.
        library.begin(a).expect("begin a");
        assert_eq!(library.finish(a, &baked(), upload), Ok(1));
    }

    #[test]
    fn unload_refuses_a_partial_list_or_a_foreign_owner() {
        let (a, b, c) = (guid(1), guid(2), guid(3));
        let mut library = TextureLibrary::new();
        library.begin_pack(&[a, b]).expect("begin pack");
        library
            .finish_pack(&[a, b], &pack_bake(a, b), upload)
            .expect("finish pack");

        // Naming one member leaves the other drawing from the slot.
        let refused = library.unload(&[a]);
        assert!(
            matches!(&refused, Err(reason) if reason.contains("still draws from slot 1")),
            "{refused:?}"
        );
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.slot(a), Some(1));
        assert_eq!(library.state(b), LoadState::Ready);
        assert_eq!(library.slot(b), Some(1));

        // A GUID that is not ready refuses too, and changes nothing.
        let refused = library.unload(&[a, b, c]);
        assert!(refused.is_err());
        assert_eq!(library.state(c), LoadState::Unloaded);
        assert_eq!(library.slot(a), Some(1));
        assert_eq!(library.slot(b), Some(1));

        // An unknown GUID is not ready, so it refuses before any change.
        let d = guid(4);
        let mut library = TextureLibrary::new();
        library.begin(d).expect("begin d");
        assert_eq!(library.finish(d, &baked(), upload), Ok(1));
        assert!(library.unload(&[guid(5)]).is_err());
        assert_eq!(library.slot(d), Some(1));
        assert_eq!(library.bound_count(), 1);
    }

    #[test]
    fn finish_refuses_a_packed_atlas() {
        let mut library = TextureLibrary::new();
        let a = guid(1);
        let baked = pack_bake(a, guid(2));
        library.begin(a).expect("begin");
        let refused = library.finish(a, &baked, upload);
        assert!(
            matches!(&refused, Err(reason) if reason.contains("packed atlas")),
            "{refused:?}"
        );
        assert_eq!(library.state(a), LoadState::Failed);
    }

    #[test]
    fn a_pack_request_must_match_the_bake() {
        let (a, b, c) = (guid(1), guid(2), guid(3));

        // The bake carries a part the request did not name.
        let mut library = TextureLibrary::new();
        library.begin_pack(&[a]).expect("begin");
        let refused = library.finish_pack(&[a], &pack_bake(a, b), upload);
        assert!(
            matches!(&refused, Err(reason) if reason.contains(&b.to_string())),
            "{refused:?}"
        );
        assert_eq!(library.state(a), LoadState::Failed);

        // The bake misses a requested part.
        let mut library = TextureLibrary::new();
        library.begin_pack(&[a, c]).expect("begin");
        assert!(library
            .finish_pack(&[a, c], &pack_bake(a, b), upload)
            .is_err());
        assert_eq!(library.state(a), LoadState::Failed);
        assert_eq!(library.state(c), LoadState::Failed);

        // A single-image bake cannot serve a pack request.
        let mut library = TextureLibrary::new();
        library.begin_pack(&[a, b]).expect("begin");
        assert!(library.finish_pack(&[a, b], &baked(), upload).is_err());
        assert_eq!(library.state(a), LoadState::Failed);
    }

    #[test]
    fn begin_and_reload_packs_require_consistent_members() {
        let (a, b) = (guid(1), guid(2));
        let mut library = TextureLibrary::new();
        library.begin(a).expect("begin a");
        assert!(
            library.begin_pack(&[a, b]).is_err(),
            "a pending member cannot join a pack"
        );

        library.finish(a, &baked(), upload).expect("finish a");
        assert!(
            library.begin_pack(&[a, b]).is_err(),
            "a bound member cannot join a pack"
        );
        assert!(
            library.reload_pack(&[a, b]).is_err(),
            "a pack reload needs every member ready"
        );
        assert_eq!(library.state(a), LoadState::Ready);
        assert_eq!(library.state(b), LoadState::Unloaded);
    }

    #[test]
    fn finish_requires_a_pending_request() {
        let mut library = TextureLibrary::new();
        assert!(library.finish(guid(1), &baked(), upload).is_err());
        library.begin(guid(1)).expect("begin");
        assert!(library.finish(guid(1), &baked(), upload).is_ok());
        library.reload(guid(1)).expect("ready may reload");
        assert!(library.finish(guid(1), &baked(), upload).is_ok());
    }
}
