//! `.baked`: the runtime texture product the importer writes.
//!
//! The bytes are a `colina-save` container (`CLN1`, one zstd frame with a
//! content checksum) holding one `TEX0` block: width, height, the filter the
//! importer chose, the tight RGBA8 pixels and the region table. A packed atlas
//! (v3) adds a parts table naming the source GUID that owns each slice of the
//! region table; a single-image bake keeps the v2 body byte for byte. Baked
//! files are external data — every decode problem is an error value, never a
//! panic.

use serde::{Deserialize, Serialize};

use colina_engine::AssetGuid;

use crate::meta::TextureFilterSetting;
use crate::texture::{MAX_TEXTURE_DIM, MAX_TEXTURE_PIXELS};

/// Block tag, `TEX0` little-endian.
pub const BLOCK_TYPE: u32 = u32::from_le_bytes(*b"TEX0");
/// Block schema version of a packed atlas (v2 body + the parts table).
pub const BLOCK_VERSION: u16 = 3;
/// Block schema version of a single-image bake (no parts table).
pub const SINGLE_VERSION: u16 = 2;
/// zstd level for baked textures (same bytes in, same bytes out).
const ZSTD_LEVEL: i32 = 3;
/// Region-table cap; a 256x256 grid is already 65,536 regions.
pub const MAX_REGIONS: usize = 65_536;
/// Packed-atlas parts cap: one row per source image.
pub const MAX_PACK_PARTS: usize = 1024;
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

/// One source image of a packed atlas: its GUID and the slice of the flat
/// region table it owns. A single-image bake carries no parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TexturePart {
    pub guid: AssetGuid,
    /// Index of the part's first region in [`BakedTexture::regions`].
    pub first: u32,
    /// How many regions the part owns; never zero.
    pub count: u32,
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

/// The v3 body: the v2 body plus one row per packed source image.
#[derive(Serialize, Deserialize)]
struct BakedBlockV3 {
    width: u32,
    height: u32,
    filter: u8,
    rgba: Vec<u8>,
    #[serde(with = "region_table")]
    regions: RegionTable,
    #[serde(with = "part_table")]
    parts: PartTable,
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

/// A decoded parts table that never holds more than [`MAX_PACK_PARTS`] rows.
///
/// Same hardening as the region table: postcard's `Vec` visitor would collect
/// every declared row before the shape check, so a hostile block could turn a
/// small body into a large allocation. This visitor keeps the first
/// [`MAX_PACK_PARTS`] rows and stops at the next one.
#[derive(Debug)]
struct PartTable {
    parts: Vec<TexturePart>,
    overflow: bool,
}

/// Serialization leaves the wire shape unchanged: a plain sequence of parts.
mod part_table {
    use super::{PartTable, TexturePart, MAX_PACK_PARTS};
    use serde::de::{SeqAccess, Visitor};
    use serde::ser::SerializeSeq;
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        table: &PartTable,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(table.parts.len()))?;
        for part in &table.parts {
            seq.serialize_element(part)?;
        }
        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<PartTable, D::Error> {
        deserializer.deserialize_seq(PartVisitor)
    }

    struct PartVisitor;

    impl<'de> Visitor<'de> for PartVisitor {
        type Value = PartTable;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a baked texture parts table")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut table = PartTable {
                parts: Vec::new(),
                overflow: false,
            };
            while let Some(part) = seq.next_element::<TexturePart>()? {
                if table.parts.len() >= MAX_PACK_PARTS {
                    table.overflow = true;
                    break;
                }
                table.parts.push(part);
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
    /// Packed-atlas parts; empty for a single-image bake.
    pub parts: Vec<TexturePart>,
}

impl BakedTexture {
    /// The part of one GUID, when this is a packed atlas carrying it.
    pub fn part(&self, guid: AssetGuid) -> Option<&TexturePart> {
        self.parts.iter().find(|part| part.guid == guid)
    }

    /// The region rects a part owns. `None` for a part that does not belong to
    /// this texture or carries an out-of-range slice (neither survives decode
    /// or encode; the check keeps a hand-built value from panicking).
    pub fn part_regions(&self, part: &TexturePart) -> Option<&[TextureRegion]> {
        let first = usize::try_from(part.first).ok()?;
        let count = usize::try_from(part.count).ok()?;
        self.regions.get(first..first.checked_add(count)?)
    }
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

/// A parts table must cover the flat region table exactly once: every part
/// non-empty and inside the table, GUIDs unique, no slice claimed twice, and no
/// region left unreachable.
fn check_parts(regions: usize, parts: &[TexturePart]) -> Result<(), BakedError> {
    if parts.len() > MAX_PACK_PARTS {
        return Err(BakedError::BadShape(format!(
            "{} parts are above the {MAX_PACK_PARTS}-part limit",
            parts.len()
        )));
    }
    let mut guids = std::collections::BTreeSet::new();
    let mut claimed = vec![false; regions];
    for (index, part) in parts.iter().enumerate() {
        if !guids.insert(part.guid) {
            return Err(BakedError::BadShape(format!(
                "part {index} repeats GUID {}",
                part.guid
            )));
        }
        let first = usize::try_from(part.first).map_err(|_| {
            BakedError::BadShape(format!("part {index} starts past the region table"))
        })?;
        let count = usize::try_from(part.count)
            .map_err(|_| BakedError::BadShape(format!("part {index} has an invalid count")))?;
        if count == 0 {
            return Err(BakedError::BadShape(format!("part {index} has no regions")));
        }
        let end = first.checked_add(count).ok_or_else(|| {
            BakedError::BadShape(format!("part {index} overflows the region table"))
        })?;
        let slice = claimed.get_mut(first..end).ok_or_else(|| {
            BakedError::BadShape(format!(
                "part {index} claims regions {first}..{end} of {regions}"
            ))
        })?;
        for slot in slice {
            if *slot {
                return Err(BakedError::BadShape(format!(
                    "part {index} overlaps another part"
                )));
            }
            *slot = true;
        }
    }
    if let Some(unclaimed) = claimed.iter().position(|claimed| !claimed) {
        return Err(BakedError::BadShape(format!(
            "region {unclaimed} belongs to no part"
        )));
    }
    Ok(())
}

/// Encode one texture into baked bytes. A texture without parts keeps the v2
/// single-image body byte for byte; a packed atlas writes the v3 body.
pub fn encode_baked(texture: &BakedTexture) -> Result<Vec<u8>, BakedError> {
    check_shape(texture.width, texture.height, texture.rgba.len())?;
    check_regions(texture.width, texture.height, &texture.regions)?;
    if texture.parts.is_empty() {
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
        let block = colina_save::block(BLOCK_TYPE, SINGLE_VERSION, &body)
            .map_err(|err| BakedError::Encode(err.to_string()))?;
        return colina_save::encode(&[block], ZSTD_LEVEL)
            .map_err(|err| BakedError::Encode(err.to_string()));
    }
    check_parts(texture.regions.len(), &texture.parts)?;
    let body = BakedBlockV3 {
        width: texture.width,
        height: texture.height,
        filter: filter_byte(texture.filter),
        rgba: texture.rgba.clone(),
        regions: RegionTable {
            regions: texture.regions.clone(),
            overflow: false,
        },
        parts: PartTable {
            parts: texture.parts.clone(),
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
    match block.version {
        SINGLE_VERSION => {
            let body: BakedBlock = colina_save::decode_typed(block)
                .map_err(|err| BakedError::BadBody(err.to_string()))?;
            decode_body(body.width, body.height, body.filter, body.rgba, body.regions, Vec::new())
        }
        BLOCK_VERSION => {
            let body: BakedBlockV3 = colina_save::decode_typed(block)
                .map_err(|err| BakedError::BadBody(err.to_string()))?;
            if body.parts.overflow {
                return Err(BakedError::BadShape(format!(
                    "parts table is above the {MAX_PACK_PARTS}-part limit"
                )));
            }
            if body.parts.parts.is_empty() {
                return Err(BakedError::BadShape(
                    "a packed-atlas body carries no parts".to_owned(),
                ));
            }
            decode_body(
                body.width,
                body.height,
                body.filter,
                body.rgba,
                body.regions,
                body.parts.parts,
            )
        }
        other => Err(BakedError::BadBody(format!(
            "texture block version {other} is not supported (expected {SINGLE_VERSION} or {BLOCK_VERSION})"
        ))),
    }
}

/// Validate and assemble one decoded body, whatever its schema version.
fn decode_body(
    width: u32,
    height: u32,
    filter: u8,
    rgba: Vec<u8>,
    regions: RegionTable,
    parts: Vec<TexturePart>,
) -> Result<BakedTexture, BakedError> {
    if regions.overflow {
        return Err(BakedError::BadShape(format!(
            "region table is above the {MAX_REGIONS}-region limit"
        )));
    }
    let filter = filter_from_byte(filter)
        .ok_or_else(|| BakedError::BadBody(format!("unknown filter {filter}")))?;
    check_shape(width, height, rgba.len())?;
    check_regions(width, height, &regions.regions)?;
    if !parts.is_empty() {
        check_parts(regions.regions.len(), &parts)?;
    }
    Ok(BakedTexture {
        width,
        height,
        filter,
        rgba,
        regions: regions.regions,
        parts,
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
            parts: Vec::new(),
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
    fn a_packed_atlas_round_trips() {
        let mut texture = BakedTexture {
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
            parts: vec![
                TexturePart {
                    guid: AssetGuid::from_u128(1),
                    first: 0,
                    count: 1,
                },
                TexturePart {
                    guid: AssetGuid::from_u128(2),
                    first: 1,
                    count: 1,
                },
            ],
        };
        let bytes = encode_baked(&texture).expect("encode");
        assert_eq!(decode_baked(&bytes), Ok(texture.clone()));
        assert_eq!(
            texture
                .part(AssetGuid::from_u128(2))
                .and_then(|part| texture.part_regions(part)),
            Some(
                &[TextureRegion {
                    x: 1,
                    y: 0,
                    width: 1,
                    height: 1,
                }][..]
            )
        );

        // A single-image bake keeps the v2 body.
        texture.parts.clear();
        let bytes = encode_baked(&texture).expect("encode");
        let blocks = colina_save::decode_with_limit(&bytes, 1 << 20, |kind| {
            (kind == BLOCK_TYPE).then_some(u16::MAX)
        })
        .expect("decode container");
        assert_eq!(blocks[0].version, SINGLE_VERSION);
    }

    #[test]
    fn a_v2_body_still_decodes() {
        let body = BakedBlock {
            width: 1,
            height: 1,
            filter: 0,
            rgba: vec![1, 2, 3, 255],
            regions: RegionTable {
                regions: Vec::new(),
                overflow: false,
            },
        };
        let block = colina_save::block(BLOCK_TYPE, SINGLE_VERSION, &body).expect("block");
        let bytes = colina_save::encode(&[block], ZSTD_LEVEL).expect("encode");
        let texture = decode_baked(&bytes).expect("a v2 bake still loads");
        assert!(texture.parts.is_empty());
        assert_eq!(texture.rgba, vec![1, 2, 3, 255]);
    }

    #[test]
    fn parts_must_cover_the_region_table() {
        let mut texture = BakedTexture {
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
            parts: vec![TexturePart {
                guid: AssetGuid::from_u128(1),
                first: 0,
                count: 2,
            }],
        };
        assert!(encode_baked(&texture).is_ok());

        let cases = [
            // A region no part owns.
            vec![TexturePart {
                guid: AssetGuid::from_u128(1),
                first: 0,
                count: 1,
            }],
            // Overlapping slices.
            vec![
                TexturePart {
                    guid: AssetGuid::from_u128(1),
                    first: 0,
                    count: 2,
                },
                TexturePart {
                    guid: AssetGuid::from_u128(2),
                    first: 1,
                    count: 1,
                },
            ],
            // A repeated GUID.
            vec![
                TexturePart {
                    guid: AssetGuid::from_u128(1),
                    first: 0,
                    count: 1,
                },
                TexturePart {
                    guid: AssetGuid::from_u128(1),
                    first: 1,
                    count: 1,
                },
            ],
            // Empty and out-of-range slices.
            vec![TexturePart {
                guid: AssetGuid::from_u128(1),
                first: 0,
                count: 0,
            }],
            vec![TexturePart {
                guid: AssetGuid::from_u128(1),
                first: 1,
                count: 2,
            }],
        ];
        for parts in cases {
            texture.parts = parts.clone();
            assert!(
                matches!(encode_baked(&texture), Err(BakedError::BadShape(_))),
                "{parts:?} must be refused"
            );
        }
    }

    #[test]
    fn a_hostile_parts_table_is_capped_before_it_grows() {
        let parts = (0..(MAX_PACK_PARTS + 1) as u128)
            .map(|index| TexturePart {
                guid: AssetGuid::from_u128(index + 1),
                first: 0,
                count: 1,
            })
            .collect();
        let body = BakedBlockV3 {
            width: 1,
            height: 1,
            filter: 0,
            rgba: vec![1, 2, 3, 255],
            regions: RegionTable {
                regions: Vec::new(),
                overflow: false,
            },
            parts: PartTable {
                parts,
                overflow: false,
            },
        };
        let block = colina_save::block(BLOCK_TYPE, BLOCK_VERSION, &body).expect("block");
        let bytes = colina_save::encode(&[block], ZSTD_LEVEL).expect("encode");
        match decode_baked(&bytes) {
            Err(BakedError::BadShape(text)) => {
                assert!(text.contains("parts table"), "{text}");
            }
            other => panic!("a 1025-part table must be refused, got {other:?}"),
        }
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
