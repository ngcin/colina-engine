//! `.baked`: the runtime texture product the importer writes.
//!
//! The bytes are a `colina-save` container (`CLN1`, one zstd frame with a
//! content checksum) holding one `TEX0` block: width, height, the filter the
//! importer chose and the tight RGBA8 pixels. Baked files are external data —
//! every decode problem is an error value, never a panic.

use serde::{Deserialize, Serialize};

use crate::meta::TextureFilterSetting;
use crate::texture::{MAX_TEXTURE_DIM, MAX_TEXTURE_PIXELS};

/// Block tag, `TEX0` little-endian.
pub const BLOCK_TYPE: u32 = u32::from_le_bytes(*b"TEX0");
/// Block schema version (v2 added the region table).
pub const BLOCK_VERSION: u16 = 2;
/// zstd level for baked textures (same bytes in, same bytes out).
const ZSTD_LEVEL: i32 = 3;
/// Region-table cap; a 256x256 grid is already 65,536 regions.
pub const MAX_REGIONS: usize = 65_536;
/// Decompressed-container cap for baked textures. The largest legal product is
/// 2048x2048 RGBA8 (16 MiB) plus a full region table (65,536 rows x 4 varint
/// fields x 5 bytes = 1.25 MiB) plus the container and block headers; 20 MiB
/// keeps a small margin while staying far below the generic 256 MiB cap, so a
/// hostile frame cannot materialize unrelated bulk before the shape gate.
const MAX_BAKED_BYTES: usize = 20 * 1024 * 1024;

/// One slice of a texture in pixels, row-major from the top-left corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Serialize, Deserialize)]
struct BakedBlock {
    width: u32,
    height: u32,
    /// 0 = nearest, 1 = linear.
    filter: u8,
    rgba: Vec<u8>,
    /// Empty = the whole image is the only region.
    #[serde(with = "region_table")]
    regions: RegionTable,
}

/// A decoded region table that never holds more than [`MAX_REGIONS`] rows.
///
/// postcard's default `Vec` visitor collects every declared row before the
/// shape check can run, so a hostile block can turn a small body into a large
/// allocation. This visitor keeps the first [`MAX_REGIONS`] rows and stops at
/// the next one; the block body may keep bytes unread, and `overflow` records
/// that the declared table was over the cap.
#[derive(Debug)]
struct RegionTable {
    regions: Vec<TextureRegion>,
    overflow: bool,
}

/// Serialization leaves the wire shape unchanged: a plain sequence of regions.
mod region_table {
    use super::{RegionTable, TextureRegion, MAX_REGIONS};
    use serde::de::{SeqAccess, Visitor};
    use serde::ser::SerializeSeq;
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        table: &RegionTable,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(table.regions.len()))?;
        for region in &table.regions {
            seq.serialize_element(region)?;
        }
        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RegionTable, D::Error> {
        deserializer.deserialize_seq(RegionVisitor)
    }

    struct RegionVisitor;

    impl<'de> Visitor<'de> for RegionVisitor {
        type Value = RegionTable;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a baked texture region table")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut table = RegionTable {
                regions: Vec::new(),
                overflow: false,
            };
            while let Some(region) = seq.next_element::<TextureRegion>()? {
                if table.regions.len() >= MAX_REGIONS {
                    table.overflow = true;
                    break;
                }
                table.regions.push(region);
            }
            Ok(table)
        }
    }
}

/// One decoded baked texture, ready for `upload_texture`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakedTexture {
    pub width: u32,
    pub height: u32,
    pub filter: TextureFilterSetting,
    /// `width * height * 4` bytes, RGBA8 sRGB.
    pub rgba: Vec<u8>,
    /// Sliced regions, row-major; empty means the whole image.
    pub regions: Vec<TextureRegion>,
}

/// Why a baked texture could not be built or read.
#[derive(Debug, PartialEq, Eq)]
pub enum BakedError {
    Encode(String),
    Decode(colina_save::DecodeError),
    MissingBlock,
    BadBody(String),
    BadShape(String),
}

impl std::fmt::Display for BakedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Encode(err) => write!(f, "bake encoding failed: {err}"),
            Self::Decode(err) => write!(f, "baked container is unreadable: {err}"),
            Self::MissingBlock => write!(f, "baked container has no texture block"),
            Self::BadBody(err) => write!(f, "texture block body is malformed: {err}"),
            Self::BadShape(what) => write!(f, "texture shape is invalid: {what}"),
        }
    }
}

impl std::error::Error for BakedError {}

fn filter_byte(filter: TextureFilterSetting) -> u8 {
    match filter {
        TextureFilterSetting::Nearest => 0,
        TextureFilterSetting::Linear => 1,
    }
}

fn filter_from_byte(byte: u8) -> Option<TextureFilterSetting> {
    match byte {
        0 => Some(TextureFilterSetting::Nearest),
        1 => Some(TextureFilterSetting::Linear),
        _ => None,
    }
}

/// Check dimensions against the import limits and the pixel buffer length.
fn check_shape(width: u32, height: u32, bytes: usize) -> Result<(), BakedError> {
    if width == 0 || height == 0 {
        return Err(BakedError::BadShape(format!("{width}x{height}")));
    }
    if width > MAX_TEXTURE_DIM
        || height > MAX_TEXTURE_DIM
        || u64::from(width) * u64::from(height) > MAX_TEXTURE_PIXELS
    {
        return Err(BakedError::BadShape(format!(
            "{width}x{height} is above the {MAX_TEXTURE_DIM}-side limit"
        )));
    }
    let expected = u64::from(width) * u64::from(height) * 4;
    if u64::try_from(bytes).ok() != Some(expected) {
        return Err(BakedError::BadShape(format!(
            "{bytes} bytes do not match {width}x{height} RGBA8"
        )));
    }
    Ok(())
}

/// Every region must lie inside the image with a non-zero size.
fn check_regions(width: u32, height: u32, regions: &[TextureRegion]) -> Result<(), BakedError> {
    if regions.len() > MAX_REGIONS {
        return Err(BakedError::BadShape(format!(
            "{} regions are above the {MAX_REGIONS} limit",
            regions.len()
        )));
    }
    for (index, region) in regions.iter().enumerate() {
        if region.width == 0 || region.height == 0 {
            return Err(BakedError::BadShape(format!(
                "region {index} is empty ({}x{})",
                region.width, region.height
            )));
        }
        if u64::from(region.x) + u64::from(region.width) > u64::from(width)
            || u64::from(region.y) + u64::from(region.height) > u64::from(height)
        {
            return Err(BakedError::BadShape(format!(
                "region {index} at ({}, {}) {}x{} leaves the {width}x{height} image",
                region.x, region.y, region.width, region.height
            )));
        }
    }
    Ok(())
}

/// Encode one texture into baked bytes.
pub fn encode_baked(texture: &BakedTexture) -> Result<Vec<u8>, BakedError> {
    check_shape(texture.width, texture.height, texture.rgba.len())?;
    check_regions(texture.width, texture.height, &texture.regions)?;
    let body = BakedBlock {
        width: texture.width,
        height: texture.height,
        filter: filter_byte(texture.filter),
        rgba: texture.rgba.clone(),
        regions: RegionTable {
            regions: texture.regions.clone(),
            overflow: false,
        },
    };
    let block = colina_save::block(BLOCK_TYPE, BLOCK_VERSION, &body)
        .map_err(|err| BakedError::Encode(err.to_string()))?;
    colina_save::encode(&[block], ZSTD_LEVEL).map_err(|err| BakedError::Encode(err.to_string()))
}

/// Decode baked bytes back into the texture the renderer uploads.
pub fn decode_baked(bytes: &[u8]) -> Result<BakedTexture, BakedError> {
    // Every TEX0 version is accepted by the container so the version gate
    // below can name the wrong schema; a newer version is an error here, not
    // an unknown block to skip.
    let blocks = colina_save::decode_with_limit(bytes, MAX_BAKED_BYTES, |block_type| {
        (block_type == BLOCK_TYPE).then_some(u16::MAX)
    })
    .map_err(BakedError::Decode)?;
    let block = blocks
        .iter()
        .find(|block| block.block_type == BLOCK_TYPE)
        .ok_or(BakedError::MissingBlock)?;
    if block.version != BLOCK_VERSION {
        return Err(BakedError::BadBody(format!(
            "texture block version {} is not supported (expected {})",
            block.version, BLOCK_VERSION
        )));
    }
    let body: BakedBlock =
        colina_save::decode_typed(block).map_err(|err| BakedError::BadBody(err.to_string()))?;
    if body.regions.overflow {
        return Err(BakedError::BadShape(format!(
            "region table is above the {MAX_REGIONS}-region limit"
        )));
    }
    let filter = filter_from_byte(body.filter)
        .ok_or_else(|| BakedError::BadBody(format!("unknown filter {}", body.filter)))?;
    check_shape(body.width, body.height, body.rgba.len())?;
    check_regions(body.width, body.height, &body.regions.regions)?;
    Ok(BakedTexture {
        width: body.width,
        height: body.height,
        filter,
        rgba: body.rgba,
        regions: body.regions.regions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_by_two() -> BakedTexture {
        BakedTexture {
            width: 2,
            height: 2,
            filter: TextureFilterSetting::Linear,
            rgba: vec![
                54, 138, 221, 255, 226, 75, 74, 255, 255, 211, 61, 255, 0, 0, 0, 0,
            ],
            regions: Vec::new(),
        }
    }

    #[test]
    fn baked_round_trips() {
        let texture = two_by_two();
        let bytes = encode_baked(&texture).expect("encode");
        // The container rides inside one zstd frame; the CLN1 preamble is
        // compressed rather than visible on the wire.
        assert_eq!(&bytes[..4], &[0x28, 0xB5, 0x2F, 0xFD]);
        assert_eq!(decode_baked(&bytes), Ok(texture));
    }

    #[test]
    fn region_tables_round_trip() {
        let mut texture = two_by_two();
        texture.regions = vec![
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
            TextureRegion {
                x: 0,
                y: 1,
                width: 1,
                height: 1,
            },
            TextureRegion {
                x: 1,
                y: 1,
                width: 1,
                height: 1,
            },
        ];
        let bytes = encode_baked(&texture).expect("encode");
        assert_eq!(decode_baked(&bytes), Ok(texture));
    }

    #[test]
    fn regions_outside_the_image_are_refused() {
        let mut texture = two_by_two();
        texture.regions = vec![TextureRegion {
            x: 1,
            y: 1,
            width: 2,
            height: 1,
        }];
        assert!(matches!(
            encode_baked(&texture),
            Err(BakedError::BadShape(_))
        ));

        texture.regions = vec![TextureRegion {
            x: 0,
            y: 0,
            width: 0,
            height: 1,
        }];
        assert!(matches!(
            encode_baked(&texture),
            Err(BakedError::BadShape(_))
        ));
    }

    #[test]
    fn older_block_versions_are_refused() {
        // The v1 body shape: no region table at all.
        #[derive(Serialize)]
        struct V1Body {
            width: u32,
            height: u32,
            filter: u8,
            rgba: Vec<u8>,
        }
        let body = V1Body {
            width: 1,
            height: 1,
            filter: 0,
            rgba: vec![1, 2, 3, 255],
        };
        let block = colina_save::block(BLOCK_TYPE, 1, &body).expect("block");
        let bytes = colina_save::encode(&[block], ZSTD_LEVEL).expect("encode");
        match decode_baked(&bytes) {
            Err(BakedError::BadBody(text)) => {
                assert!(text.contains("version 1"), "{text}");
                assert!(text.contains(&BLOCK_VERSION.to_string()), "{text}");
            }
            other => panic!("a v1 block must be refused, got {other:?}"),
        }
    }

    #[test]
    fn broken_baked_bytes_are_errors() {
        let bytes = encode_baked(&two_by_two()).expect("encode");
        assert!(matches!(
            decode_baked(&bytes[..8]),
            Err(BakedError::Decode(_))
        ));
        assert!(matches!(
            decode_baked(b"not a container"),
            Err(BakedError::Decode(_))
        ));

        // A valid container without a texture block.
        let other = colina_save::block(0xABCD_1234, 1, &7u32).expect("block");
        let container = colina_save::encode(&[other], 3).expect("encode");
        assert_eq!(decode_baked(&container), Err(BakedError::MissingBlock));
    }

    #[test]
    fn inconsistent_shapes_are_refused() {
        let mut texture = two_by_two();
        texture.rgba.pop();
        assert!(matches!(
            encode_baked(&texture),
            Err(BakedError::BadShape(_))
        ));

        let mut texture = two_by_two();
        texture.width = MAX_TEXTURE_DIM + 1;
        assert!(matches!(
            encode_baked(&texture),
            Err(BakedError::BadShape(_))
        ));

        let mut texture = two_by_two();
        texture.width = 0;
        assert!(matches!(
            encode_baked(&texture),
            Err(BakedError::BadShape(_))
        ));
    }
}
