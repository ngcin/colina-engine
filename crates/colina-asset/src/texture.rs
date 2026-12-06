//! PNG import: source bytes to the RGBA8 sRGB pixels the renderer uploads.
//!
//! A PNG is external data. A corrupt file, an unsupported layout and an
//! oversized image are all error values; the limits are checked from the
//! header before any full-size allocation. Grid slicing into atlas regions is
//! validated here too: a grid that does not divide the image evenly is an
//! import error, never a silent partial bake.

use crate::baked::TextureRegion;
use crate::meta::AtlasGrid;

/// Per-side limit. The WebGL2 floor (`downlevel_webgl2_defaults`) is 2048, so
/// anything larger could not be uploaded by every backend anyway.
pub const MAX_TEXTURE_DIM: u32 = 2048;
/// Total pixel limit (2048 x 2048).
pub const MAX_TEXTURE_PIXELS: u64 = MAX_TEXTURE_DIM as u64 * MAX_TEXTURE_DIM as u64;

/// One decoded texture, tightly packed RGBA8 sRGB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// Why a PNG could not be imported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportError {
    Png(String),
    Unsupported(String),
    TooLarge { width: u32, height: u32 },
    Atlas(String),
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Png(err) => write!(f, "PNG decode failed: {err}"),
            Self::Unsupported(what) => write!(f, "unsupported PNG: {what}"),
            Self::TooLarge { width, height } => write!(
                f,
                "texture is {width}x{height}, above the {MAX_TEXTURE_DIM}-side limit"
            ),
            Self::Atlas(err) => write!(f, "atlas slicing failed: {err}"),
        }
    }
}

impl std::error::Error for ImportError {}

/// Decode one PNG into RGBA8, expanding palette, grayscale and sub-byte
/// layouts. 16-bit samples are stripped to 8 bits without gamma conversion;
/// the bytes are treated as sRGB like the renderer's texture format.
pub fn import_png(bytes: &[u8]) -> Result<TextureImage, ImportError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| ImportError::Png(err.to_string()))?;

    let (width, height) = {
        let info = reader.info();
        (info.width, info.height)
    };
    if width > MAX_TEXTURE_DIM
        || height > MAX_TEXTURE_DIM
        || u64::from(width) * u64::from(height) > MAX_TEXTURE_PIXELS
    {
        return Err(ImportError::TooLarge { width, height });
    }

    let size = reader.output_buffer_size().ok_or_else(|| {
        ImportError::Unsupported("decoded size exceeds the decoder limits".into())
    })?;
    let mut pixels = vec![0u8; size];
    let info = reader
        .next_frame(&mut pixels)
        .map_err(|err| ImportError::Png(err.to_string()))?;
    pixels.truncate(info.buffer_size());

    let pixels = to_rgba(info.color_type, width, height, &pixels).ok_or_else(|| {
        ImportError::Unsupported(format!(
            "{:?} {:?} pixels ({} bytes) do not expand to RGBA8",
            info.color_type,
            info.bit_depth,
            pixels.len()
        ))
    })?;
    Ok(TextureImage {
        width,
        height,
        rgba: pixels,
    })
}

/// Row-major region rectangles of a grid-sliced image. An empty grid or one
/// that does not divide the image evenly is an error, so a bake never carries
/// partial edge cells.
pub fn atlas_regions(
    width: u32,
    height: u32,
    grid: AtlasGrid,
) -> Result<Vec<TextureRegion>, ImportError> {
    grid.validate(width, height).map_err(ImportError::Atlas)?;
    let cell_w = width / grid.columns;
    let cell_h = height / grid.rows;
    let mut regions = Vec::with_capacity((grid.columns * grid.rows) as usize);
    for row in 0..grid.rows {
        for col in 0..grid.columns {
            regions.push(TextureRegion {
                x: col * cell_w,
                y: row * cell_h,
                width: cell_w,
                height: cell_h,
            });
        }
    }
    Ok(regions)
}

/// Expand one decoded 8-bit layout to RGBA8; `None` when the buffer does not
/// match the layout or the layout is not an 8-bit one.
fn to_rgba(color: png::ColorType, width: u32, height: u32, pixels: &[u8]) -> Option<Vec<u8>> {
    let texels = usize::try_from(u64::from(width) * u64::from(height)).ok()?;
    let mut out = Vec::with_capacity(texels.checked_mul(4)?);
    match color {
        png::ColorType::Rgba => (pixels.len() == texels.checked_mul(4)?).then(|| pixels.to_vec()),
        png::ColorType::Rgb => {
            if pixels.len() != texels.checked_mul(3)? {
                return None;
            }
            let (rows, _) = pixels.as_chunks::<3>();
            for rgb in rows {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            Some(out)
        }
        png::ColorType::Grayscale => {
            if pixels.len() != texels {
                return None;
            }
            for &gray in pixels {
                out.extend_from_slice(&[gray, gray, gray, 255]);
            }
            Some(out)
        }
        png::ColorType::GrayscaleAlpha => {
            if pixels.len() != texels.checked_mul(2)? {
                return None;
            }
            let (texels, _) = pixels.as_chunks::<2>();
            for ga in texels {
                out.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            Some(out)
        }
        // EXPAND turns palette images into RGB(A); an indexed output would
        // mean the decoder ignored the transform.
        png::ColorType::Indexed => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode one test PNG; `data` is row-major in `color`'s channel order.
    fn encode(
        width: u32,
        height: u32,
        color: png::ColorType,
        depth: png::BitDepth,
        data: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(color);
            encoder.set_depth(depth);
            let mut writer = encoder.write_header().expect("write header");
            writer.write_image_data(data).expect("write pixels");
            writer.finish().expect("finish PNG");
        }
        out
    }

    fn two_by_two_png() -> Vec<u8> {
        encode(
            2,
            2,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            &[
                54, 138, 221, 255, // blue
                226, 75, 74, 255, // red
                255, 211, 61, 255, // yellow
                0, 0, 0, 0, // transparent
            ],
        )
    }

    #[test]
    fn imported_rgba_is_byte_exact() {
        let image = import_png(&two_by_two_png()).expect("2x2 imports");
        assert_eq!(image.width, 2);
        assert_eq!(image.height, 2);
        assert_eq!(
            image.rgba,
            vec![54, 138, 221, 255, 226, 75, 74, 255, 255, 211, 61, 255, 0, 0, 0, 0,]
        );
    }

    #[test]
    fn rgb_and_grayscale_expand_to_rgba() {
        let rgb = encode(
            1,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &[10, 20, 30],
        );
        let image = import_png(&rgb).expect("rgb imports");
        assert_eq!(image.rgba, vec![10, 20, 30, 255]);

        let gray = encode(1, 1, png::ColorType::Grayscale, png::BitDepth::Eight, &[77]);
        let image = import_png(&gray).expect("grayscale imports");
        assert_eq!(image.rgba, vec![77, 77, 77, 255]);
    }

    #[test]
    fn bad_png_and_oversized_png_are_errors() {
        assert!(matches!(import_png(b"not a png"), Err(ImportError::Png(_))));
        let truncated = &two_by_two_png()[..20];
        assert!(matches!(import_png(truncated), Err(ImportError::Png(_))));

        // 2049 columns is one past the per-side limit; the header check
        // rejects it before any full-size allocation.
        let wide = encode(
            MAX_TEXTURE_DIM + 1,
            1,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            &vec![0u8; (MAX_TEXTURE_DIM as usize + 1) * 4],
        );
        assert!(matches!(
            import_png(&wide),
            Err(ImportError::TooLarge { width, height: 1 }) if width == MAX_TEXTURE_DIM + 1
        ));
    }

    #[test]
    fn atlas_grids_slice_row_major() {
        let regions = atlas_regions(
            2,
            2,
            AtlasGrid {
                columns: 2,
                rows: 2,
            },
        )
        .expect("2x2 grid");
        assert_eq!(
            regions,
            vec![
                TextureRegion {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1
                },
                TextureRegion {
                    x: 1,
                    y: 0,
                    width: 1,
                    height: 1
                },
                TextureRegion {
                    x: 0,
                    y: 1,
                    width: 1,
                    height: 1
                },
                TextureRegion {
                    x: 1,
                    y: 1,
                    width: 1,
                    height: 1
                },
            ]
        );
        let grid = atlas_regions(
            4,
            2,
            AtlasGrid {
                columns: 2,
                rows: 1,
            },
        )
        .expect("2x1 grid");
        assert_eq!(grid.len(), 2);
        assert_eq!(
            grid[1],
            TextureRegion {
                x: 2,
                y: 0,
                width: 2,
                height: 2
            }
        );
    }

    #[test]
    fn atlas_grids_that_do_not_divide_are_errors() {
        for grid in [
            AtlasGrid {
                columns: 0,
                rows: 1,
            },
            AtlasGrid {
                columns: 3,
                rows: 1,
            },
            AtlasGrid {
                columns: 1,
                rows: 3,
            },
            AtlasGrid {
                columns: AtlasGrid::MAX_AXIS + 1,
                rows: 1,
            },
        ] {
            assert!(
                matches!(atlas_regions(2, 2, grid), Err(ImportError::Atlas(_))),
                "{grid:?} should be refused"
            );
        }
    }
}
