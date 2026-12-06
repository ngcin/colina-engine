//! Non-blocking baked-texture loader.
//!
//! The host owns the IO (a promise, a worker thread, a scene switch) and
//! drives one asset through [`TextureLibrary`]: `begin` marks the request,
//! `finish` hands over the baked bytes that arrived, `fail` reports the read
//! that never produced any. Nothing here blocks, and every failure lands in
//! the `Failed` state with English text and a slot-less entry, so a missing or
//! corrupt texture shows the default white sprite instead of stopping a frame.

use std::collections::BTreeMap;

use colina_engine::AssetGuid;

use crate::baked::{decode_baked, BakedTexture};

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

#[derive(Clone, Debug, Default)]
struct Entry {
    state: LoadState,
    slot: Option<u32>,
    error: Option<String>,
}

/// Per-asset load states and the GUID-to-slot table the renderer is bound to.
pub struct TextureLibrary {
    entries: BTreeMap<AssetGuid, Entry>,
    next_slot: u32,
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

    pub fn error(&self, guid: AssetGuid) -> Option<&str> {
        self.entries
            .get(&guid)
            .and_then(|entry| entry.error.as_deref())
    }

    /// Start loading one asset. `Unloaded` and `Failed` may start; a load in
    /// flight or a ready texture refuses (a reload path is a later batch).
    pub fn begin(&mut self, guid: AssetGuid) -> Result<(), String> {
        match self.state(guid) {
            LoadState::Unloaded | LoadState::Failed => {
                let entry = self.entries.entry(guid).or_default();
                entry.state = LoadState::Importing;
                entry.slot = None;
                entry.error = None;
                Ok(())
            }
            LoadState::Importing => Err(format!("texture {guid} is already loading")),
            LoadState::Ready => Err(format!("texture {guid} is already loaded")),
        }
    }

    /// Hand over the baked bytes a pending request produced. Decoding or the
    /// upload failing moves the asset to `Failed` and returns the reason.
    pub fn finish<F>(&mut self, guid: AssetGuid, baked: &[u8], upload: F) -> Result<u32, String>
    where
        F: FnOnce(&BakedTexture, u32) -> Result<(), String>,
    {
        if self.state(guid) != LoadState::Importing {
            return Err(format!(
                "texture {guid} is {}, call begin first",
                self.state(guid).as_str()
            ));
        }
        let texture = match decode_baked(baked) {
            Ok(texture) => texture,
            Err(err) => {
                let reason = err.to_string();
                self.set_failed(guid, reason.clone());
                return Err(reason);
            }
        };
        let slot = match self.alloc_slot() {
            Ok(slot) => slot,
            Err(reason) => {
                self.set_failed(guid, reason.clone());
                return Err(reason);
            }
        };
        if let Err(reason) = upload(&texture, slot) {
            self.set_failed(guid, reason.clone());
            return Err(reason);
        }
        let entry = self.entries.entry(guid).or_default();
        entry.state = LoadState::Ready;
        entry.slot = Some(slot);
        entry.error = None;
        Ok(slot)
    }

    /// Report a read that will produce no bytes (missing file, lost access).
    pub fn fail(&mut self, guid: AssetGuid, reason: impl Into<String>) {
        self.set_failed(guid, reason.into());
    }

    fn set_failed(&mut self, guid: AssetGuid, reason: String) {
        let entry = self.entries.entry(guid).or_default();
        entry.state = LoadState::Failed;
        entry.slot = None;
        entry.error = Some(reason);
    }

    fn alloc_slot(&mut self) -> Result<u32, String> {
        if self.next_slot >= MAX_SLOTS {
            return Err(format!("texture slot table is full ({MAX_SLOTS} slots)"));
        }
        let slot = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        Ok(slot)
    }

    /// Every tracked asset in GUID order: `(guid, state, slot, error)`.
    pub fn entries(
        &self,
    ) -> impl Iterator<Item = (AssetGuid, LoadState, Option<u32>, Option<&str>)> {
        self.entries
            .iter()
            .map(|(guid, entry)| (*guid, entry.state, entry.slot, entry.error.as_deref()))
    }

    /// The GUID-to-slot table ready assets contribute to the renderer binding.
    pub fn slots(&self) -> impl Iterator<Item = (AssetGuid, u32)> + '_ {
        self.entries
            .iter()
            .filter_map(|(guid, entry)| entry.slot.map(|slot| (*guid, slot)))
    }

    pub fn errors(&self) -> Vec<(AssetGuid, String)> {
        self.entries
            .iter()
            .filter_map(|(guid, entry)| entry.error.as_ref().map(|error| (*guid, error.clone())))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baked::encode_baked;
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
        })
        .expect("encode")
    }

    fn upload(_texture: &BakedTexture, _slot: u32) -> Result<(), String> {
        Ok(())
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
        assert_eq!(library.slots().collect::<Vec<_>>(), vec![(a, 1)]);
        assert!(
            library.begin(a).is_err(),
            "a ready texture refuses a second load"
        );
        assert!(library.errors().is_empty());
    }

    #[test]
    fn bad_bytes_and_failed_uploads_land_in_failed() {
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
    fn missing_reads_fail_soft() {
        let mut library = TextureLibrary::new();
        let a = guid(9);
        library.begin(a).expect("begin");
        library.fail(a, "baked file not found");
        assert_eq!(library.state(a), LoadState::Failed);
        assert_eq!(library.error(a), Some("baked file not found"));
        assert_eq!(
            library.entries().collect::<Vec<_>>(),
            vec![(a, LoadState::Failed, None, Some("baked file not found"))]
        );
    }

    #[test]
    fn finish_requires_a_pending_request() {
        let mut library = TextureLibrary::new();
        assert!(library.finish(guid(1), &baked(), upload).is_err());
    }
}
