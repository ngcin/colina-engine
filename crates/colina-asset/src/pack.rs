//! Multi-image atlas packing: several decoded source images into one texture.
//!
//! The importer decodes PNGs ([`crate::texture::import_png`]); this module
//! arranges the results and writes the parts table the loader later splits by
//! GUID. The layout is a pure function of the input order, so a host that
//! sorts its sources by path gets the same atlas bytes on every run.
//!
//! Space: every image is allocated with one pixel of padding on its right and
//! bottom sides, filled by copying the edge pixel. Neighbours therefore never
//! touch, and linear filtering samples real colour at the border. A source
//! wider or taller than [`MAX_SOURCE_DIM`] cannot be packed at all; it keeps
//! its whole-file bake instead.
//!
//! Fail-soft: an empty pack, disagreeing filters, a duplicate GUID, an
//! invalid grid, a zero-sized or oversized image, and a pack that does not fit
//! the largest atlas are all error values — none panic.

use std::collections::BTreeSet;

use colina_engine::AssetGuid;
use guillotiere::{size2, AtlasAllocator};

use crate::baked::{
    encode_baked, BakedTexture, TexturePart, TextureRegion, MAX_PACK_PARTS, MAX_REGIONS,
};
use crate::meta::{AtlasGrid, TextureFilterSetting};
use crate::texture::{
    atlas_regions, import_png, TextureImage, MAX_TEXTURE_DIM, MAX_TEXTURE_PIXELS,
};

/// Sources one pack may hold (the parts table limit).
pub const MAX_PACK_SOURCES: usize = MAX_PACK_PARTS;
/// Padding on the right and bottom of every packed image, in pixels.
pub const PADDING: u32 = 1;
/// Largest source that still carries its right/bottom padding inside a
/// [`MAX_TEXTURE_DIM`]-side atlas.
pub const MAX_SOURCE_DIM: u32 = MAX_TEXTURE_DIM - PADDING;
/// Smallest atlas side tried; always a power of two.
const MIN_ATLAS: u32 = 16;

/// One source image of a pack.
pub struct PackSource {
    pub guid: AssetGuid,
    /// The image's sampling filter; every member of a pack must agree, because
    /// one uploaded texture has one sampler.
    pub filter: TextureFilterSetting,
    pub image: TextureImage,
    /// Grid slicing; every cell becomes one region of this part.
    pub grid: Option<AtlasGrid>,
}

/// One source of a pack as a host received it: still-encoded PNG bytes plus
/// the identity and importer settings its sidecar declared. [`bake_pack`]
/// decodes it; [`PackSource`] is the decoded form.
pub struct PackPng<'a> {
    pub guid: AssetGuid,
    pub png: &'a [u8],
    pub filter: TextureFilterSetting,
    pub grid: Option<AtlasGrid>,
}

/// Why a pack could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    Empty,
    TooManySources(usize),
    DuplicateGuid(AssetGuid),
    ZeroImage(AssetGuid),
    BadImage(AssetGuid),
    OversizedSource(AssetGuid, u32, u32),
    FilterMismatch,
    TooManyPixels { pixels: u64 },
    TooManyRegions { regions: usize },
    Atlas(String),
    DoesNotFit,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "a pack needs at least one source image"),
            Self::TooManySources(count) => write!(
                f,
                "{count} sources are above the {MAX_PACK_SOURCES}-source limit"
            ),
            Self::DuplicateGuid(guid) => write!(f, "GUID {guid} appears twice in one pack"),
            Self::ZeroImage(guid) => write!(f, "source {guid} has a zero-sized image"),
            Self::BadImage(guid) => write!(f, "source {guid} does not carry RGBA8 pixels"),
            Self::OversizedSource(guid, width, height) => write!(
                f,
                "source {guid} is {width}x{height}, above the {MAX_SOURCE_DIM}-side pack limit"
            ),
            Self::FilterMismatch => {
                write!(f, "pack sources disagree on the sampling filter")
            }
            Self::TooManyPixels { pixels } => write!(
                f,
                "pack sources need {pixels} pixels with padding, above the {MAX_TEXTURE_PIXELS}-pixel atlas limit"
            ),
            Self::TooManyRegions { regions } => write!(
                f,
                "{regions} regions are above the {MAX_REGIONS}-region limit"
            ),
            Self::Atlas(err) => write!(f, "pack source slicing failed: {err}"),
            Self::DoesNotFit => write!(
                f,
                "the pack does not fit a {MAX_TEXTURE_DIM}x{MAX_TEXTURE_DIM} atlas"
            ),
        }
    }
}

impl std::error::Error for PackError {}

/// Pack the sources into the smallest power-of-two square atlas they fit, in
/// input order. The result carries the flat region table and one part per
/// source; encode it with [`crate::encode_baked`] to write the `.baked` file.
pub fn pack_textures(sources: &[PackSource]) -> Result<BakedTexture, PackError> {
    if sources.is_empty() {
        return Err(PackError::Empty);
    }
    if sources.len() > MAX_PACK_SOURCES {
        return Err(PackError::TooManySources(sources.len()));
    }
    let filter = sources[0].filter;
    let mut guids = BTreeSet::new();
    let mut padded_pixels = 0u64;
    let mut cells = Vec::with_capacity(sources.len());
    let mut total_regions = 0usize;
    for source in sources {
        if source.filter != filter {
            return Err(PackError::FilterMismatch);
        }
        if !guids.insert(source.guid) {
            return Err(PackError::DuplicateGuid(source.guid));
        }
        let width = source.image.width;
        let height = source.image.height;
        if width == 0 || height == 0 {
            return Err(PackError::ZeroImage(source.guid));
        }
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4));
        if expected != u64::try_from(source.image.rgba.len()).ok() {
            return Err(PackError::BadImage(source.guid));
        }
        if width > MAX_SOURCE_DIM || height > MAX_SOURCE_DIM {
            return Err(PackError::OversizedSource(source.guid, width, height));
        }
        padded_pixels += u64::from(width + PADDING) * u64::from(height + PADDING);
        if padded_pixels > MAX_TEXTURE_PIXELS {
            return Err(PackError::TooManyPixels {
                pixels: padded_pixels,
            });
        }
        let rects = match source.grid {
            None => vec![TextureRegion {
                x: 0,
                y: 0,
                width,
                height,
            }],
            Some(grid) => atlas_regions(width, height, grid)
                .map_err(|error| PackError::Atlas(error.to_string()))?,
        };
        total_regions += rects.len();
        if total_regions > MAX_REGIONS {
            return Err(PackError::TooManyRegions {
                regions: total_regions,
            });
        }
        cells.push(rects);
    }

    let mut side = MIN_ATLAS;
    while side <= MAX_TEXTURE_DIM {
        if u64::from(side) * u64::from(side) >= padded_pixels {
            if let Some(texture) = try_pack(side, filter, sources, &cells) {
                return Ok(texture);
            }
        }
        side *= 2;
    }
    Err(PackError::DoesNotFit)
}

/// Decode and pack source PNGs into the bytes of one `<pack>.baked` file, in
/// input order. Every decode counts the padded pixels of the image it just
/// produced, so a list that exceeds the atlas budget stops decoding at that
/// image instead of holding the whole set first. A PNG that does not decode
/// is reported with the GUID of its source.
pub fn bake_pack(sources: &[PackPng<'_>]) -> Result<Vec<u8>, String> {
    if sources.is_empty() {
        return Err(PackError::Empty.to_string());
    }
    if sources.len() > MAX_PACK_SOURCES {
        return Err(PackError::TooManySources(sources.len()).to_string());
    }
    let mut guids = BTreeSet::new();
    for source in sources {
        if !guids.insert(source.guid) {
            return Err(PackError::DuplicateGuid(source.guid).to_string());
        }
    }
    let mut decoded = Vec::with_capacity(sources.len());
    let mut padded_pixels = 0u64;
    for source in sources {
        let image =
            import_png(source.png).map_err(|error| format!("source {}: {error}", source.guid))?;
        padded_pixels += u64::from(image.width + PADDING) * u64::from(image.height + PADDING);
        if padded_pixels > MAX_TEXTURE_PIXELS {
            return Err(PackError::TooManyPixels {
                pixels: padded_pixels,
            }
            .to_string());
        }
        decoded.push(PackSource {
            guid: source.guid,
            filter: source.filter,
            image,
            grid: source.grid,
        });
    }
    let texture = pack_textures(&decoded).map_err(|error| error.to_string())?;
    encode_baked(&texture).map_err(|error| error.to_string())
}

/// One atlas side. `None` when a source does not fit at this size; the caller
/// then tries the next power of two.
fn try_pack(
    side: u32,
    filter: TextureFilterSetting,
    sources: &[PackSource],
    cells: &[Vec<TextureRegion>],
) -> Option<BakedTexture> {
    let mut allocator = AtlasAllocator::new(size2(side as i32, side as i32));
    let mut placements = Vec::with_capacity(sources.len());
    for source in sources {
        let requested = size2(
            (source.image.width + PADDING) as i32,
            (source.image.height + PADDING) as i32,
        );
        let allocation = allocator.allocate(requested)?;
        placements.push((
            allocation.rectangle.min.x as u32,
            allocation.rectangle.min.y as u32,
        ));
    }

    let mut rgba = vec![0u8; side as usize * side as usize * 4];
    for (source, (x, y)) in sources.iter().zip(&placements) {
        blit_with_padding(&mut rgba, side, *x, *y, &source.image);
    }

    let mut regions = Vec::new();
    let mut parts = Vec::with_capacity(sources.len());
    for ((source, (x, y)), part_cells) in sources.iter().zip(&placements).zip(cells) {
        let first = u32::try_from(regions.len()).ok()?;
        for rect in part_cells {
            regions.push(TextureRegion {
                x: x + rect.x,
                y: y + rect.y,
                width: rect.width,
                height: rect.height,
            });
        }
        parts.push(TexturePart {
            guid: source.guid,
            first,
            count: u32::try_from(part_cells.len()).ok()?,
        });
    }

    Some(BakedTexture {
        width: side,
        height: side,
        filter,
        rgba,
        regions,
        parts,
    })
}

/// Copy one image into the atlas at `(x, y)` and fill its right column and
/// bottom row with copies of the edge pixel. The allocation reserved the
/// padding, so both stay inside the atlas.
fn blit_with_padding(atlas: &mut [u8], side: u32, x: u32, y: u32, image: &TextureImage) {
    let stride = side as usize * 4;
    let width = image.width as usize;
    let height = image.height as usize;
    let left = x as usize * 4;
    let top = y as usize;
    for row in 0..height {
        let src = row * width * 4;
        let dst = (top + row) * stride + left;
        atlas[dst..dst + width * 4].copy_from_slice(&image.rgba[src..src + width * 4]);
    }
    // Right column: the inner right edge of every row, including the last.
    for row in 0..height {
        let src = (top + row) * stride + left + (width - 1) * 4;
        let dst = (top + row) * stride + left + width * 4;
        atlas.copy_within(src..src + 4, dst);
    }
    // Bottom row: the last inner row plus its right padding (the corner).
    let src = (top + height - 1) * stride + left;
    let dst = (top + height) * stride + left;
    atlas.copy_within(src..src + (width + 1) * 4, dst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode_baked, encode_baked};

    fn image(width: u32, height: u32, pixels: &[[u8; 4]]) -> TextureImage {
        assert_eq!(pixels.len(), (width * height) as usize);
        TextureImage {
            width,
            height,
            rgba: pixels.iter().flatten().copied().collect(),
        }
    }

    fn source(guid: u128, image: TextureImage, grid: Option<AtlasGrid>) -> PackSource {
        PackSource {
            guid: AssetGuid::from_u128(guid),
            filter: TextureFilterSetting::Nearest,
            image,
            grid,
        }
    }

    fn pixel(texture: &BakedTexture, x: u32, y: u32) -> [u8; 4] {
        let offset = ((y as usize) * texture.width as usize + x as usize) * 4;
        texture.rgba[offset..offset + 4]
            .try_into()
            .expect("four channels")
    }

    fn four_colours() -> TextureImage {
        image(
            2,
            2,
            &[
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ],
        )
    }

    /// Encode one RGBA8 test PNG filled with `pixel`.
    fn png(width: u32, height: u32, pixel: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("write header");
            let data = pixel.repeat((width * height) as usize);
            writer.write_image_data(&data).expect("write pixels");
            writer.finish().expect("finish PNG");
        }
        out
    }

    #[test]
    fn two_images_share_one_atlas_with_their_pixels_and_padding() {
        let mut other = four_colours();
        for pixel in other.rgba.chunks_mut(4) {
            pixel.copy_from_slice(&[9, 8, 7, 255]);
        }
        let sources = [source(1, four_colours(), None), source(2, other, None)];
        let texture = pack_textures(&sources).expect("pack");
        assert_eq!(texture.parts.len(), 2);
        assert!(texture.width.is_power_of_two());
        assert!(texture.width <= MAX_TEXTURE_DIM);

        let expected = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        for (index, part) in texture.parts.iter().enumerate() {
            let regions = texture.part_regions(part).expect("part regions");
            assert_eq!(regions.len(), 1);
            let region = regions[0];
            for row in 0..2u32 {
                for col in 0..2u32 {
                    let want = if index == 0 {
                        expected[(row * 2 + col) as usize]
                    } else {
                        [9, 8, 7, 255]
                    };
                    assert_eq!(pixel(&texture, region.x + col, region.y + row), want);
                }
            }
            // Right and bottom padding repeat the edge pixel; the corner does
            // too. Linear sampling around the region never reads a neighbour.
            let (top_right, bottom_left, bottom_right) = if index == 0 {
                (expected[1], expected[2], expected[3])
            } else {
                ([9, 8, 7, 255], [9, 8, 7, 255], [9, 8, 7, 255])
            };
            assert_eq!(
                pixel(&texture, region.x + region.width, region.y),
                top_right
            );
            assert_eq!(
                pixel(&texture, region.x, region.y + region.height),
                bottom_left
            );
            assert_eq!(
                pixel(&texture, region.x + region.width, region.y + region.height),
                bottom_right
            );
        }
    }

    #[test]
    fn grid_sources_keep_one_region_per_cell() {
        let image = image(
            4,
            2,
            &[
                [1, 0, 0, 255],
                [2, 0, 0, 255],
                [3, 0, 0, 255],
                [4, 0, 0, 255],
                [5, 0, 0, 255],
                [6, 0, 0, 255],
                [7, 0, 0, 255],
                [8, 0, 0, 255],
            ],
        );
        let texture = pack_textures(&[source(
            3,
            image,
            Some(AtlasGrid {
                columns: 2,
                rows: 1,
            }),
        )])
        .expect("pack");
        let part = &texture.parts[0];
        let regions = texture.part_regions(part).expect("regions");
        assert_eq!(regions.len(), 2);
        assert_eq!(pixel(&texture, regions[0].x, regions[0].y), [1, 0, 0, 255]);
        assert_eq!(pixel(&texture, regions[1].x, regions[1].y), [3, 0, 0, 255]);
    }

    #[test]
    fn the_same_input_encodes_to_the_same_bytes() {
        let sources = [
            source(1, four_colours(), None),
            source(2, four_colours(), None),
        ];
        let first = encode_baked(&pack_textures(&sources).expect("pack")).expect("encode");
        let second = encode_baked(&pack_textures(&sources).expect("pack")).expect("encode");
        assert_eq!(first, second);
        assert_eq!(decode_baked(&first).expect("decode").parts.len(), 2);
    }

    #[test]
    fn bake_pack_decodes_pngs_into_one_loadable_atlas() {
        use crate::loader::TextureLibrary;

        let (a, b) = (AssetGuid::from_u128(20), AssetGuid::from_u128(21));
        let red = png(2, 2, [255, 0, 0, 255]);
        let green = png(2, 2, [0, 255, 0, 255]);
        let sources = [
            PackPng {
                guid: a,
                png: &red,
                filter: TextureFilterSetting::Nearest,
                grid: None,
            },
            PackPng {
                guid: b,
                png: &green,
                filter: TextureFilterSetting::Nearest,
                grid: Some(AtlasGrid {
                    columns: 2,
                    rows: 1,
                }),
            },
        ];
        let baked = bake_pack(&sources).expect("bake");
        let texture = decode_baked(&baked).expect("decode");
        assert_eq!(texture.parts.len(), 2);

        let mut library = TextureLibrary::new();
        library.begin_pack(&[a, b]).expect("begin");
        let slot = library
            .finish_pack(&[a, b], &baked, |_, _| Ok(()))
            .expect("finish");
        assert_eq!(library.slot(a), Some(slot));
        assert_eq!(library.slot(b), Some(slot));
        // Each member draws from its own rectangle of the shared atlas: the
        // first source lands at the origin of the 16x16 page, the second
        // keeps to its own grid cells away from it.
        assert_eq!(
            library.binding(a).map(|(_, regions, _)| regions.to_vec()),
            Some(vec![[0.0, 0.0, 0.125, 0.125]])
        );
        let (_, cells, _) = library.binding(b).expect("b is bound");
        assert_eq!(cells.len(), 2);
        assert!(cells.iter().all(|cell| cell[0] >= 0.125), "{cells:?}");
    }

    #[test]
    fn bake_pack_names_the_source_that_did_not_decode() {
        assert_eq!(bake_pack(&[]), Err(PackError::Empty.to_string()));

        let good = png(1, 1, [1, 2, 3, 255]);
        let bad = AssetGuid::from_u128(33);
        let sources = [
            PackPng {
                guid: AssetGuid::from_u128(32),
                png: &good,
                filter: TextureFilterSetting::Nearest,
                grid: None,
            },
            PackPng {
                guid: bad,
                png: b"not a png",
                filter: TextureFilterSetting::Nearest,
                grid: None,
            },
        ];
        let error = bake_pack(&sources).expect_err("a bad PNG is an error");
        assert!(error.contains(&bad.to_string()), "{error}");
    }

    #[test]
    fn bake_pack_refuses_bad_source_lists_before_decoding() {
        // Both PNGs are garbage: if either check ran after decoding, the error
        // would name the first source that did not decode instead.
        let twin = AssetGuid::from_u128(34);
        let duplicate = [
            PackPng {
                guid: twin,
                png: b"not a png",
                filter: TextureFilterSetting::Nearest,
                grid: None,
            },
            PackPng {
                guid: twin,
                png: b"not a png",
                filter: TextureFilterSetting::Nearest,
                grid: None,
            },
        ];
        assert_eq!(
            bake_pack(&duplicate),
            Err(PackError::DuplicateGuid(twin).to_string())
        );

        let too_many: Vec<PackPng<'_>> = (0..=MAX_PACK_SOURCES)
            .map(|_| PackPng {
                guid: AssetGuid::from_u128(35),
                png: b"not a png",
                filter: TextureFilterSetting::Nearest,
                grid: None,
            })
            .collect();
        assert_eq!(
            bake_pack(&too_many),
            Err(PackError::TooManySources(MAX_PACK_SOURCES + 1).to_string()),
            "the source cap is checked before any PNG decode"
        );
    }

    #[test]
    fn bad_packs_are_errors() {
        assert_eq!(pack_textures(&[]), Err(PackError::Empty));
        assert!(matches!(
            pack_textures(&[
                source(1, four_colours(), None),
                source(1, four_colours(), None)
            ]),
            Err(PackError::DuplicateGuid(_))
        ));

        let mut linear = source(2, four_colours(), None);
        linear.filter = TextureFilterSetting::Linear;
        assert!(matches!(
            pack_textures(&[source(1, four_colours(), None), linear]),
            Err(PackError::FilterMismatch)
        ));

        assert!(matches!(
            pack_textures(&[source(
                3,
                image(2, 2, &[[0; 4]; 4]),
                Some(AtlasGrid {
                    columns: 3,
                    rows: 1,
                })
            )]),
            Err(PackError::Atlas(_))
        ));

        // A zero-sized or inconsistent image never reaches the allocator.
        assert!(matches!(
            pack_textures(&[source(4, image(0, 1, &[]), None)]),
            Err(PackError::ZeroImage(_))
        ));
        assert!(matches!(
            pack_textures(&[source(
                5,
                TextureImage {
                    width: 2,
                    height: 2,
                    rgba: vec![0; 3],
                },
                None
            )]),
            Err(PackError::BadImage(_))
        ));

        // A full 2048-wide source cannot carry the right-side padding.
        let wide = TextureImage {
            width: MAX_TEXTURE_DIM,
            height: 1,
            rgba: vec![0; MAX_TEXTURE_DIM as usize * 4],
        };
        assert!(matches!(
            pack_textures(&[source(6, wide, None)]),
            Err(PackError::OversizedSource(..))
        ));
    }

    #[test]
    fn the_pixel_budget_is_checked_before_a_pack_is_built() {
        let big = || TextureImage {
            width: 1200,
            height: 1200,
            rgba: vec![0; 1200 * 1200 * 4],
        };
        let sources = [
            source(1, big(), None),
            source(2, big(), None),
            source(3, big(), None),
        ];
        assert!(matches!(
            pack_textures(&sources),
            Err(PackError::TooManyPixels { .. })
        ));
    }
}
