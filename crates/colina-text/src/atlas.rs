//! One RGBA8 glyph page.
//!
//! Glyphs are rasterized on demand at the size shaping asked for, quantized
//! to the same subpixel bins the text stack uses (the cache key includes
//! them), and packed into an integer grid: left to right, one pixel of
//! spacing, new shelf when the row is full. The page grows by powers of two up
//! to [`MAX_PAGE`]; a glyph that still does not fit is skipped and counted, so
//! a hostile or enormous text never stops a frame.
//!
//! Pixels are white with the rasterized alpha in the fourth channel, so the
//! renderer's tint multiplies into a glyph's coverage.

use std::collections::BTreeMap;

use cosmic_text::{CacheKey, SwashCache, SwashContent};

use crate::faces::Faces;

/// Largest page edge. WebGL2 guarantees 2048 for a 2D texture.
pub const MAX_PAGE: u32 = 2048;
/// The page a new atlas starts with.
const START_PAGE: u32 = 256;
/// Empty pixels kept between glyphs on both axes.
const PADDING: u32 = 1;

/// Where one glyph sits: its rectangle in the page, in pixels, and the offset
/// of its bitmap from the pen position (`left`) and from the baseline (`top`),
/// in pixels. The bitmap's top-left corner is at `pen + left`,
/// `baseline - top`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasSlot {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub left: i32,
    pub top: i32,
}

impl AtlasSlot {
    /// The slot as a texel rectangle (`x0`, `y0`, `x1`, `y1`), top-left
    /// origin. Texels, not a normalized rectangle: a grown page changes its
    /// size, and the renderer normalizes with the page it actually holds.
    pub fn rect(&self) -> [f32; 4] {
        [
            self.x as f32,
            self.y as f32,
            (self.x + self.width) as f32,
            (self.y + self.height) as f32,
        ]
    }
}

/// What one shaped glyph became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlyphDraw {
    /// The glyph has ink: its bitmap is in the page.
    Bitmap(AtlasSlot),
    /// The glyph is legitimately blank (a space, a combining mark with no
    /// ink): nothing to draw, and not a skip.
    Blank,
    /// The glyph has ink the page cannot hold (missing face, color bitmap,
    /// truncated raster, full page).
    Skipped,
}

/// The glyph page and its cache.
pub struct GlyphAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    /// Every glyph ever asked for. Cached so a bad glyph is not re-rasterized
    /// every frame.
    slots: BTreeMap<CacheKey, GlyphDraw>,
    rasterizer: SwashCache,
    shelf_y: u32,
    shelf_height: u32,
    cursor_x: u32,
    /// Largest edge growth may reach: [`MAX_PAGE`] unless a host capped it.
    max_page: u32,
    dirty: bool,
    rasterized: u64,
    skipped: u64,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    /// A blank page. It is dirty from the start, so the first upload hands the
    /// renderer a page even before any glyph is drawn.
    pub fn new() -> Self {
        Self::with_page(MAX_PAGE)
    }

    /// A blank page that never grows past `max_page` (clamped to 16..=2048,
    /// rounded down to a power of two so growth never steps over it): a host
    /// with a memory budget, and tests that fill a page on purpose.
    pub fn with_page(max_page: u32) -> Self {
        let max_page = max_page.clamp(16, MAX_PAGE);
        let max_page = 1 << max_page.ilog2();
        let edge = START_PAGE.min(max_page);
        Self {
            width: edge,
            height: edge,
            pixels: vec![0; (edge * edge * 4) as usize],
            slots: BTreeMap::new(),
            rasterizer: SwashCache::new(),
            shelf_y: 0,
            shelf_height: 0,
            cursor_x: 0,
            max_page,
            dirty: true,
            rasterized: 0,
            skipped: 0,
        }
    }

    /// Page size in texels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The whole page as tightly packed RGBA8 (`width * height * 4` bytes).
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Whether the pixels changed since the last [`Self::clear_dirty`].
    pub fn dirty(&self) -> bool {
        self.dirty
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Glyphs that made it into the page.
    pub fn rasterized(&self) -> u64 {
        self.rasterized
    }

    /// Glyphs asked for that no bitmap was placed for.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Rasterize one shaped glyph on first use.
    ///
    /// The key comes from the text stack's own `PhysicalGlyph`, so it carries
    /// the font, glyph, size and subpixel position the bitmap is rendered at.
    pub fn glyph(&mut self, faces: &mut Faces, key: CacheKey) -> GlyphDraw {
        if let Some(cached) = self.slots.get(&key) {
            return *cached;
        }
        let draw = self.rasterize(faces, key);
        match draw {
            GlyphDraw::Bitmap(_) => self.rasterized += 1,
            GlyphDraw::Blank => {}
            GlyphDraw::Skipped => self.skipped += 1,
        }
        self.slots.insert(key, draw);
        draw
    }

    fn rasterize(&mut self, faces: &mut Faces, key: CacheKey) -> GlyphDraw {
        let size = f32::from_bits(key.font_size_bits);
        if !(size.is_finite() && size > 0.0) {
            return GlyphDraw::Skipped;
        }
        let Some(image) = self.rasterizer.get_image_uncached(faces.system_mut(), key) else {
            return GlyphDraw::Skipped;
        };
        let (width, height) = (image.placement.width, image.placement.height);
        if width == 0 || height == 0 {
            return GlyphDraw::Blank;
        }
        if image.content != SwashContent::Mask {
            return GlyphDraw::Skipped;
        }
        let Some((x, y)) = self.place(width, height) else {
            return GlyphDraw::Skipped;
        };
        let expected = (width as usize) * (height as usize);
        if image.data.len() < expected {
            // Fail-soft: a truncated raster is skipped, never indexed out of range.
            return GlyphDraw::Skipped;
        }
        for row in 0..height {
            for col in 0..width {
                let alpha = image.data[(row * width + col) as usize];
                let offset = (((y + row) * self.width + x + col) * 4) as usize;
                self.pixels[offset] = 255;
                self.pixels[offset + 1] = 255;
                self.pixels[offset + 2] = 255;
                self.pixels[offset + 3] = alpha;
            }
        }
        self.dirty = true;
        GlyphDraw::Bitmap(AtlasSlot {
            x,
            y,
            width,
            height,
            left: image.placement.left,
            top: image.placement.top,
        })
    }

    /// Place a `width` x `height` bitmap in the grid, growing the page when the
    /// remaining space is too small. `None` when even the largest page cannot
    /// hold it.
    fn place(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width > self.max_page || height > self.max_page {
            return None;
        }
        loop {
            let shelf_bottom = self.shelf_y + self.shelf_height.max(height);
            if self.cursor_x + width <= self.width && shelf_bottom <= self.height {
                let at = (self.cursor_x, self.shelf_y);
                self.cursor_x += width + PADDING;
                self.shelf_height = self.shelf_height.max(height);
                return Some(at);
            }
            let next_shelf = self.shelf_y + self.shelf_height + PADDING;
            if width <= self.width && next_shelf + height <= self.height {
                self.shelf_y = next_shelf;
                self.shelf_height = height;
                self.cursor_x = width + PADDING;
                return Some((0, next_shelf));
            }
            if !self.grow() {
                return None;
            }
        }
    }

    /// Double the width until the page is [`MAX_PAGE`] wide, then the height.
    /// Existing pixels keep their coordinates; their UVs change with the page
    /// size and are recomputed from the stored rectangles.
    fn grow(&mut self) -> bool {
        let (width, height) = (self.width, self.height);
        let (new_width, new_height) = if width < self.max_page {
            (width * 2, height)
        } else if height < self.max_page {
            (width, height * 2)
        } else {
            return false;
        };
        let row_bytes = (width * 4) as usize;
        let mut pixels = vec![0u8; (new_width * new_height * 4) as usize];
        for row in 0..height as usize {
            let source = row * row_bytes;
            let target = row * (new_width * 4) as usize;
            pixels[target..target + row_bytes]
                .copy_from_slice(&self.pixels[source..source + row_bytes]);
        }
        self.width = new_width;
        self.height = new_height;
        self.pixels = pixels;
        self.dirty = true;
        true
    }
}
