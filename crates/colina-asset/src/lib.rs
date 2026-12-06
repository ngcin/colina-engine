//! colina asset pipeline: file identity, sidecar metadata, the generated
//! index, the PNG importer and the baked-texture loader.
//!
//! The crate is IO-free by design: a host scans directories, reads and writes
//! files and feeds bytes in. Every entry point is a pure transform, and
//! malformed external data (a bad `.meta`, a corrupt PNG, a truncated
//! `.baked`) is reported as an error value — never a panic.

use colina_engine::AssetGuid;

pub mod baked;
pub mod index;
pub mod loader;
pub mod meta;
pub mod project;
pub mod texture;

pub use baked::{decode_baked, encode_baked, BakedError, BakedTexture, TextureRegion, MAX_REGIONS};
pub use index::{AssetIndex, IndexRebuild, IndexedAsset};
pub use loader::{LoadState, TextureLibrary};
pub use meta::{
    meta_path, parse_meta, write_meta, AssetMeta, AtlasGrid, MetaError, TextureFilterSetting,
    TextureImportSettings, KIND_TEXTURE, META_FORMAT, META_SUFFIX, META_VERSION,
};
pub use project::{
    parse_project, write_project, ProjectError, ProjectManifest, PROJECT_FILE, PROJECT_FORMAT,
    PROJECT_VERSION,
};
pub use texture::{
    atlas_regions, import_png, ImportError, TextureImage, MAX_TEXTURE_DIM, MAX_TEXTURE_PIXELS,
};

/// A fresh asset identity: UUID v7 (millisecond timestamp first, random tail).
pub fn new_guid() -> AssetGuid {
    AssetGuid(uuid::Uuid::now_v7())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_guids_are_unique_v7() {
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..256 {
            let guid = new_guid();
            assert_eq!(
                guid.as_uuid().get_version_num(),
                7,
                "{guid} is not version 7"
            );
            assert!(seen.insert(guid), "{guid} repeated");
        }
    }
}
