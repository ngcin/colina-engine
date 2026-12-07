//! Decode-side limits of the baked container: the texture-specific
//! decompressed-size cap, the largest product it must still admit, and the
//! explicit block-version gate.

use colina_asset::baked::{BLOCK_TYPE, BLOCK_VERSION};
use colina_asset::{
    atlas_regions, decode_baked, encode_baked, AtlasGrid, BakedError, BakedTexture,
    TextureFilterSetting, MAX_REGIONS, MAX_TEXTURE_DIM,
};
use colina_save::DecodeError;

/// A baked texture's decompressed container is capped at 20 MiB: the largest
/// legal pixels (16 MiB) plus a full region table (1.25 MiB) and headers, with
/// a small margin. A body of exactly this size puts the container just past
/// the cap.
const TEXTURE_CONTAINER_CAP: usize = 20 * 1024 * 1024;

#[test]
fn a_container_past_the_texture_cap_is_refused() {
    let body = vec![0u8; TEXTURE_CONTAINER_CAP];
    let block = colina_save::block(BLOCK_TYPE, BLOCK_VERSION, &body).expect("block");
    let bytes = colina_save::encode(&[block], 3).expect("encode");
    assert!(
        matches!(
            decode_baked(&bytes),
            Err(BakedError::Decode(DecodeError::TooLarge { .. }))
        ),
        "an oversized container must be refused before a block is materialized"
    );
}

#[test]
fn the_largest_legal_texture_still_round_trips() {
    // 2048x2048 pixels (16 MiB) under a full 256x256 grid: about 16.4 MiB of
    // container. The cap must never refuse a product the importer may write.
    let side = MAX_TEXTURE_DIM;
    let texture = BakedTexture {
        width: side,
        height: side,
        filter: TextureFilterSetting::Linear,
        rgba: vec![0; side as usize * side as usize * 4],
        regions: atlas_regions(
            side,
            side,
            AtlasGrid {
                columns: AtlasGrid::MAX_AXIS,
                rows: AtlasGrid::MAX_AXIS,
            },
        )
        .expect("the grid divides the image"),
        parts: Vec::new(),
    };
    assert_eq!(texture.regions.len(), MAX_REGIONS);
    let bytes = encode_baked(&texture).expect("encode");
    assert_eq!(decode_baked(&bytes), Ok(texture));
}
