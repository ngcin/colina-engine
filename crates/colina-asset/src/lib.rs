//! colina asset pipeline: file identity, sidecar metadata, the generated
//! index, the PNG importer, multi-image atlas packing and the baked-texture
//! loader.
//!
//! The crate is IO-free by design: a host scans directories, reads and writes
//! files and feeds bytes in. Every entry point is a pure transform, and
//! malformed external data (a bad `.meta`, a corrupt PNG, a truncated
//! `.baked`) is reported as an error value — never a panic.

use colina_engine::AssetGuid;

pub mod ani;
pub mod bake;
pub mod baked;
pub mod clip;
pub mod index;
pub mod loader;
pub mod meta;
pub mod pack;
pub mod project;
pub mod table;
pub mod texture;
pub mod tileset;

pub use ani::{
    parse_set, write_set, AnimSet, SetEntry, SetError, SetLibrary, SetSegment, SetStatus,
    MAX_SET_PATH, MAX_SET_SEGMENTS, MAX_SET_TEXT_BYTES, SET_FORMAT, SET_VERSION,
};
pub use bake::{bake_pack_from, bake_texture, PackMemberInput};
pub use baked::{
    decode_baked, encode_baked, BakedError, BakedTexture, TexturePart, TextureRegion,
    BLOCK_VERSION, MAX_PACK_PARTS, MAX_REGIONS, SINGLE_VERSION,
};
pub use clip::{
    loop_as_str, parse_clip, resolve_clip, write_clip, Clip, ClipEntry, ClipError, ClipFrame,
    ClipLibrary, ClipStatus, CLIP_FORMAT, CLIP_VERSION, MAX_CLIP_FPS, MAX_CLIP_FRAMES,
    MAX_CLIP_PATH, MAX_CLIP_TEXT_BYTES,
};
pub use index::{
    rebuild_index_report, AssetIndex, IndexEntryInput, IndexRebuild, IndexReport, IndexedAsset,
    MAX_LOAD_BYTES, MAX_LOAD_ROWS,
};
pub use loader::{LoadState, TextureLibrary};
pub use meta::{
    meta_path, parse_meta, validate_pack_name, validate_region_names, write_meta, AssetMeta,
    AtlasGrid, AtlasSettings, MetaError, TextureFilterSetting, TextureImportSettings, KIND_ANI,
    KIND_AUDIO, KIND_CLIP, KIND_TABLE, KIND_TEXTURE, KIND_TILESET, MAX_META_TEXT_BYTES,
    MAX_PACK_NAME, MAX_REGION_NAME, META_FORMAT, META_SUFFIX, META_VERSION,
};
pub use pack::{
    bake_pack, pack_textures, PackError, PackPng, PackSource, MAX_PACK_SOURCES, MAX_SOURCE_DIM,
    PADDING,
};
pub use project::{
    parse_project, write_project, ProjectError, ProjectManifest, MAX_PROJECT_TEXT_BYTES,
    PROJECT_FILE, PROJECT_FORMAT, PROJECT_VERSION,
};
pub use table::{
    parse_table, validate_table_path, write_table, TableEntry, TableError, TableLibrary,
    TableStatus, MAX_TABLE_COLUMNS, MAX_TABLE_NAME_BYTES, MAX_TABLE_PATH, MAX_TABLE_ROWS,
    MAX_TABLE_STRING_BYTES, MAX_TABLE_TEXT_BYTES, TABLE_FORMAT, TABLE_VERSION,
};
pub use texture::{
    atlas_regions, import_png, ImportError, TextureImage, MAX_TEXTURE_DIM, MAX_TEXTURE_PIXELS,
};
pub use tileset::{
    parse_tileset, TileSet, TileSetError, TileSetSource, MAX_TILESET_COORD, MAX_TILESET_SOLID,
    MAX_TILESET_SOURCES, MAX_TILESET_TEXT_BYTES, MAX_TILESET_TILE_SIZE, MIN_TILESET_TILE_SIZE,
    TILESET_FORMAT, TILESET_KIND, TILESET_VERSION,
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
