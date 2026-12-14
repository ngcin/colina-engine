//! Bounded multipage RGBA8 glyph atlas.
//!
//! Glyphs are rasterized on demand at the size shaping asked for, quantized
//! to the same subpixel bins the text stack uses (the cache key includes
//! them), and packed into integer grids: left to right, one pixel of spacing,
//! new shelf when a row is full. Every page grows by powers of two up to
//! [`MAX_PAGE`]. When a page is full a new one opens, up to [`MAX_PAGES`]; past
//! that the page used least recently is cleared and reused (page-level LRU).
//! A page used in the current frame is never cleared, so quads already laid
//! out this frame keep pointing at live texels.
//!
//! Pixels are white with the rasterized alpha in the fourth channel, so the
//! renderer's tint multiplies into a glyph's coverage.

use std::collections::{BTreeMap, BTreeSet};

use cosmic_text::{CacheKey, SwashCache, SwashContent};

use crate::faces::Faces;

/// Largest page edge. WebGL2 guarantees 2048 for a 2D texture.
pub const MAX_PAGE: u32 = 2048;
/// Largest glyph edge in pixels: the page edge. A larger glyph can never fit
/// a page (`TooLarge`), and its size would overflow the rasterizer's
/// fixed-point arithmetic long before placement refused it, so glyphs past
/// this cap are refused before they are rasterized.
pub const MAX_GLYPH_PX: f32 = 2048.0;
/// Most pages one atlas may hold. At 2048x2048 RGBA8 this bounds the page
/// pixels at 64 MiB.
pub const MAX_PAGES: usize = 4;
/// Hard cap on cached glyph outcomes (bitmaps, blanks and permanent skips).
/// A page eviction drops the blank and skipped outcomes together with the
/// recycled page's bitmaps, since both are cheap to recompute. If insertion
/// still pushes the table past this cap, blanks and skips are dropped first;
/// when bitmap entries alone exceed it, the whole table is cleared and live
/// glyphs rasterize again on demand (fail-soft: no page is touched).
pub const MAX_SLOT_ENTRIES: usize = 1 << 16;
/// The edge a new (or recycled) page starts with.
const START_PAGE: u32 = 256;
/// Empty pixels kept between glyphs on both axes.
const PADDING: u32 = 1;

/// Where one glyph sits: the page it belongs to, its rectangle in that page
/// in pixels, and the offset of its bitmap from the pen position (`left`) and
/// from the baseline (`top`), in pixels. The bitmap's top-left corner is at
/// `pen + left`, `baseline - top`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasSlot {
    /// Index into the atlas pages; the renderer samples that page.
    pub page: u32,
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
    /// The glyph has ink: its bitmap is in a page.
    Bitmap(AtlasSlot),
    /// The glyph is legitimately blank (a space, a combining mark with no
    /// ink): nothing to draw, and not a skip.
    Blank,
    /// The glyph has no usable bitmap (missing face, color bitmap, truncated
    /// raster) or no page could hold it this frame.
    Skipped,
}

/// What rasterizing one cache key produced. `Full` is transient (retry when
/// the capacity changes); the other outcomes are cached forever.
enum Rasterized {
    Bitmap(AtlasSlot),
    Blank,
    Permanent,
    Full,
}

/// What placing one bitmap produced. `TooLarge` can never fit any page.
enum Placement {
    Slot(AtlasSlot),
    Full,
    TooLarge,
}

/// One packed page: its pixels, the shelf cursor and the frame it last served.
struct Page {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    dirty: bool,
    shelf_y: u32,
    shelf_height: u32,
    cursor_x: u32,
    /// Frame number of the last glyph placed here or read from its cache;
    /// the eviction order is `(last_used, page index)`.
    last_used: u64,
}

impl Page {
    fn new(edge: u32) -> Self {
        Self {
            width: edge,
            height: edge,
            pixels: vec![0; (edge * edge * 4) as usize],
            dirty: true,
            shelf_y: 0,
            shelf_height: 0,
            cursor_x: 0,
            last_used: 0,
        }
    }

    /// Place a `width` x `height` bitmap in the grid, growing the page when the
    /// remaining space is too small. `None` when even the capped page cannot
    /// hold it.
    fn place(&mut self, width: u32, height: u32, max_page: u32) -> Option<(u32, u32)> {
        if width > max_page || height > max_page {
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
            if !self.grow(max_page) {
                return None;
            }
        }
    }

    /// Double the width until the page is `max_page` wide, then the height.
    /// Existing pixels keep their coordinates; their UVs change with the page
    /// size and are recomputed from the stored rectangles.
    fn grow(&mut self, max_page: u32) -> bool {
        let (width, height) = (self.width, self.height);
        let (new_width, new_height) = if width < max_page {
            (width * 2, height)
        } else if height < max_page {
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

/// The pages and the glyph cache, bounded in both dimensions.
pub struct GlyphAtlas {
    pages: Vec<Page>,
    /// Placed glyphs and permanent outcomes, keyed by the rasterization
    /// inputs, bounded by [`MAX_SLOT_ENTRIES`]. Recycling a page drops its
    /// bitmaps plus every blank and skipped outcome (they have no page and
    /// are cheap to recompute); the cap drops those two first as well.
    slots: BTreeMap<CacheKey, GlyphDraw>,
    /// Glyphs that did not fit at the current capacity. Cleared whenever the
    /// capacity changes, so a transient skip is retried after growth, a new
    /// page or an eviction.
    space_skips: BTreeSet<CacheKey>,
    rasterizer: SwashCache,
    max_page: u32,
    max_pages: usize,
    frame: u64,
    rasterized: u64,
    skipped: u64,
    evictions: u64,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    /// A blank atlas: [`MAX_PAGES`] pages, each growing to [`MAX_PAGE`]. The
    /// first page is dirty from the start, so the first upload hands the
    /// renderer a page even before any glyph is drawn.
    pub fn new() -> Self {
        Self::with_pages(MAX_PAGES, MAX_PAGE)
    }

    /// A single-page atlas whose page never grows past `max_page` (clamped to
    /// 16..=2048, rounded down to a power of two so growth never steps over
    /// it): the old single-page budget, kept for tests that fill a page on
    /// purpose.
    pub fn with_page(max_page: u32) -> Self {
        Self::with_pages(1, max_page)
    }

    /// An atlas with at most `max_pages` pages (clamped to 1..=[`MAX_PAGES`]),
    /// each capped at `max_page`. The first page always exists.
    pub fn with_pages(max_pages: usize, max_page: u32) -> Self {
        let max_page = max_page.clamp(16, MAX_PAGE);
        let max_page = 1 << max_page.ilog2();
        let max_pages = max_pages.clamp(1, MAX_PAGES);
        let edge = START_PAGE.min(max_page);
        Self {
            pages: vec![Page::new(edge)],
            slots: BTreeMap::new(),
            space_skips: BTreeSet::new(),
            rasterizer: SwashCache::new(),
            max_page,
            max_pages,
            frame: 0,
            rasterized: 0,
            skipped: 0,
            evictions: 0,
        }
    }

    /// Advance the frame counter. A host calls this once before laying out a
    /// frame; pages touched after the call are safe from eviction until the
    /// next call.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.saturating_add(1);
    }

    /// Whether a glyph was placed on any page since the last
    /// [`Self::begin_frame`]: a renderer that holds no page yet needs one
    /// only once something draws from it.
    pub fn touched(&self) -> bool {
        self.pages.iter().any(|page| page.last_used >= self.frame)
    }

    /// Page 0's size in texels. Kept as the single-page accessor; use
    /// [`Self::page_size`] for any page.
    pub fn size(&self) -> (u32, u32) {
        (self.pages[0].width, self.pages[0].height)
    }

    /// Page 0's pixels as tightly packed RGBA8. Use [`Self::page_pixels`] for
    /// any page.
    pub fn pixels(&self) -> &[u8] {
        &self.pages[0].pixels
    }

    /// Whether page 0's pixels changed since the last [`Self::clear_dirty`].
    pub fn dirty(&self) -> bool {
        self.pages[0].dirty
    }

    /// Clear page 0's dirty bit.
    pub fn clear_dirty(&mut self) {
        self.pages[0].dirty = false;
    }

    /// How many pages the atlas holds now; a host uploads each one.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// One page's size in texels, `None` past [`Self::page_count`].
    pub fn page_size(&self, page: usize) -> Option<(u32, u32)> {
        self.pages.get(page).map(|page| (page.width, page.height))
    }

    /// One page's tightly packed RGBA8 pixels, `None` past the page count.
    pub fn page_pixels(&self, page: usize) -> Option<&[u8]> {
        self.pages.get(page).map(|page| page.pixels.as_slice())
    }

    /// Whether one page changed since its last [`Self::clear_page_dirty`].
    pub fn page_dirty(&self, page: usize) -> bool {
        self.pages.get(page).is_some_and(|page| page.dirty)
    }

    /// Clear one page's dirty bit; an out-of-range page is a no-op.
    pub fn clear_page_dirty(&mut self, page: usize) {
        if let Some(page) = self.pages.get_mut(page) {
            page.dirty = false;
        }
    }

    /// Glyph bitmaps placed so far. A glyph re-rasterized after its page was
    /// recycled counts again.
    pub fn rasterized(&self) -> u64 {
        self.rasterized
    }

    /// Glyphs asked for that no bitmap was placed for, including transient
    /// capacity skips (counted once per glyph per capacity).
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Pages recycled (cleared and reused) so far: one increment per evicted
    /// page. A generation counter for caches that hold atlas texel slots.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Rasterize one shaped glyph on first use.
    ///
    /// The key comes from the text stack's own `PhysicalGlyph`, so it carries
    /// the font, glyph, size and subpixel position the bitmap is rendered at.
    pub fn glyph(&mut self, faces: &mut Faces, key: CacheKey) -> GlyphDraw {
        if let Some(cached) = self.slots.get(&key).copied() {
            if let GlyphDraw::Bitmap(slot) = cached {
                self.touch(slot.page);
            }
            return cached;
        }
        // A glyph that failed at this capacity is retried only after the
        // capacity changes; until then it stays skipped without re-rasterizing.
        if self.space_skips.contains(&key) {
            return GlyphDraw::Skipped;
        }
        match self.rasterize(faces, key) {
            Rasterized::Bitmap(slot) => {
                self.rasterized += 1;
                self.cache(key, GlyphDraw::Bitmap(slot));
                GlyphDraw::Bitmap(slot)
            }
            Rasterized::Blank => {
                self.cache(key, GlyphDraw::Blank);
                GlyphDraw::Blank
            }
            Rasterized::Permanent => {
                self.skipped += 1;
                self.cache(key, GlyphDraw::Skipped);
                GlyphDraw::Skipped
            }
            Rasterized::Full => {
                self.skipped += 1;
                self.space_skips.insert(key);
                GlyphDraw::Skipped
            }
        }
    }

    /// Insert one outcome and enforce [`MAX_SLOT_ENTRIES`]. Blank and skipped
    /// outcomes are recomputed cheaply, so they go first; if the bitmap
    /// entries alone still exceed the cap the table is dropped and every
    /// live glyph rasterizes again on demand.
    fn cache(&mut self, key: CacheKey, draw: GlyphDraw) {
        self.slots.insert(key, draw);
        if self.slots.len() > MAX_SLOT_ENTRIES {
            self.slots
                .retain(|_, draw| matches!(draw, GlyphDraw::Bitmap(_)));
            if self.slots.len() > MAX_SLOT_ENTRIES {
                self.slots.clear();
            }
        }
    }

    fn touch(&mut self, page: u32) {
        if let Some(page) = self.pages.get_mut(page as usize) {
            page.last_used = self.frame;
        }
    }

    fn rasterize(&mut self, faces: &mut Faces, key: CacheKey) -> Rasterized {
        let size = f32::from_bits(key.font_size_bits);
        if !(size.is_finite() && size > 0.0) {
            return Rasterized::Permanent;
        }
        // No page can hold it, and rasterizing first would overflow the
        // rasterizer's arithmetic: refuse the key before the render.
        if size > MAX_GLYPH_PX {
            return Rasterized::Permanent;
        }
        let Some(image) = self.rasterizer.get_image_uncached(faces.system_mut(), key) else {
            return Rasterized::Permanent;
        };
        let (width, height) = (image.placement.width, image.placement.height);
        if width == 0 || height == 0 {
            return Rasterized::Blank;
        }
        if image.content != SwashContent::Mask {
            return Rasterized::Permanent;
        }
        let expected = (width as usize) * (height as usize);
        if image.data.len() < expected {
            // Fail-soft: a truncated raster is skipped, never indexed out of range.
            return Rasterized::Permanent;
        }
        let mut slot = match self.place(width, height) {
            Placement::Slot(slot) => slot,
            Placement::Full => return Rasterized::Full,
            Placement::TooLarge => return Rasterized::Permanent,
        };
        slot.left = image.placement.left;
        slot.top = image.placement.top;
        let page = &mut self.pages[slot.page as usize];
        for row in 0..height {
            for col in 0..width {
                let alpha = image.data[(row * width + col) as usize];
                let offset = (((slot.y + row) * page.width + slot.x + col) * 4) as usize;
                page.pixels[offset] = 255;
                page.pixels[offset + 1] = 255;
                page.pixels[offset + 2] = 255;
                page.pixels[offset + 3] = alpha;
            }
        }
        page.dirty = true;
        Rasterized::Bitmap(slot)
    }

    /// Find a page for a bitmap: the first page that can hold it (growing as
    /// needed), then a new page, then the least recently used page that was
    /// not touched this frame.
    fn place(&mut self, width: u32, height: u32) -> Placement {
        if width > self.max_page || height > self.max_page {
            return Placement::TooLarge;
        }
        for index in 0..self.pages.len() {
            let before = (self.pages[index].width, self.pages[index].height);
            if let Some((x, y)) = self.pages[index].place(width, height, self.max_page) {
                if (self.pages[index].width, self.pages[index].height) != before {
                    // A taller page has room the last skip did not see.
                    self.space_skips.clear();
                }
                self.pages[index].last_used = self.frame;
                return Placement::Slot(AtlasSlot {
                    page: index as u32,
                    x,
                    y,
                    width,
                    height,
                    left: 0,
                    top: 0,
                });
            }
        }
        if self.pages.len() < self.max_pages {
            let edge = START_PAGE.min(self.max_page);
            self.pages.push(Page::new(edge));
            let index = self.pages.len() - 1;
            // A blank page at the capped edge always holds a bitmap no larger
            // than the cap, so this cannot fail.
            let Some((x, y)) = self.pages[index].place(width, height, self.max_page) else {
                return Placement::Full;
            };
            self.space_skips.clear();
            self.pages[index].last_used = self.frame;
            return Placement::Slot(AtlasSlot {
                page: index as u32,
                x,
                y,
                width,
                height,
                left: 0,
                top: 0,
            });
        }
        let Some(victim) = self.evict_candidate() else {
            return Placement::Full;
        };
        // Recycling a page frees room for every glyph that was skipped while
        // the atlas was full. Blank and skipped outcomes have no page and are
        // cheap to recompute, so they go with the victim's bitmaps.
        self.pages[victim] = Page::new(START_PAGE.min(self.max_page));
        self.evictions += 1;
        self.slots.retain(
            |_, draw| matches!(draw, GlyphDraw::Bitmap(slot) if slot.page as usize != victim),
        );
        self.space_skips.clear();
        let Some((x, y)) = self.pages[victim].place(width, height, self.max_page) else {
            return Placement::Full;
        };
        self.pages[victim].last_used = self.frame;
        Placement::Slot(AtlasSlot {
            page: victim as u32,
            x,
            y,
            width,
            height,
            left: 0,
            top: 0,
        })
    }

    /// The page used least recently, skipping every page touched this frame:
    /// clearing one of those would invalidate quads already emitted.
    fn evict_candidate(&self) -> Option<usize> {
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, page)| page.last_used < self.frame)
            .min_by_key(|(index, page)| (page.last_used, *index))
            .map(|(index, _)| index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::layout_line;

    const FONT: &[u8] = include_bytes!("../tests/fonts/Latin-subset.ttf");

    /// The cache keys one real layout of `text` produced at 16 px.
    fn keys_of(faces: &mut Faces, atlas: &mut GlyphAtlas, text: &str) -> Vec<CacheKey> {
        let face = faces.add_face(FONT).expect("the fixture font loads");
        layout_line(faces, atlas, face, text, 16.0, [1.0; 4], (0.0, 0.0))
            .expect("the fixture shapes");
        atlas.slots.keys().copied().collect()
    }

    #[test]
    fn page_eviction_drops_page_less_outcomes_and_keeps_the_cache_bounded() {
        let mut faces = Faces::new();
        let mut atlas = GlyphAtlas::with_page(32);
        // "H " caches one bitmap and one outcome with no page (the space).
        let keys = keys_of(&mut faces, &mut atlas, "H ");
        assert_eq!(atlas.slots.len(), 2, "one bitmap and one page-less outcome");
        assert!(
            keys.len() == 2 && atlas.slots.values().any(|draw| *draw == GlyphDraw::Blank),
            "the space is cached as blank"
        );
        // Ten thousand distinct size bit patterns for the same two glyphs: a
        // long session where sizes drift by a fraction of a pixel each frame.
        // The bitmap fills and recycles the small page; the page-less outcome
        // must be dropped with it instead of accumulating.
        let base = 16.0f32.to_bits();
        for step in 1..=10_000u32 {
            atlas.begin_frame();
            for key in &keys {
                let mut key = *key;
                key.font_size_bits = base + step;
                atlas.glyph(&mut faces, key);
            }
        }
        assert!(
            atlas.slots.len() < 64,
            "the cache stays bounded across evictions: {} entries",
            atlas.slots.len()
        );
    }

    #[test]
    fn evictions_counts_each_recycled_page() {
        let mut faces = Faces::new();
        let mut atlas = GlyphAtlas::with_page(32);
        let keys = keys_of(&mut faces, &mut atlas, "H ");
        assert_eq!(atlas.evictions(), 0, "a fresh atlas recycled nothing");
        let base = 16.0f32.to_bits();
        for step in 1..=10_000u32 {
            if atlas.evictions() >= 2 {
                break;
            }
            atlas.begin_frame();
            for key in &keys {
                let mut key = *key;
                key.font_size_bits = base + step;
                let before = atlas.evictions();
                atlas.glyph(&mut faces, key);
                let delta = atlas.evictions() - before;
                assert!(delta <= 1, "one glyph recycles at most one page");
            }
        }
        assert!(
            atlas.evictions() >= 2,
            "each recycled page counts again: {}",
            atlas.evictions()
        );
    }

    #[test]
    fn the_hard_cap_bounds_blank_outcomes_without_any_eviction() {
        let mut faces = Faces::new();
        let mut atlas = GlyphAtlas::new();
        // A space rasterizes blank at every size and never fills a page, so
        // only the hard cap can bound its cache entries.
        let blank = keys_of(&mut faces, &mut atlas, " ")
            .into_iter()
            .next()
            .expect("the space is cached");
        assert_eq!(atlas.slots[&blank], GlyphDraw::Blank);
        let base = blank.font_size_bits;
        for step in 1..=MAX_SLOT_ENTRIES as u32 + 8 {
            let mut key = blank;
            key.font_size_bits = base + step;
            assert_eq!(atlas.glyph(&mut faces, key), GlyphDraw::Blank);
        }
        assert!(
            atlas.slots.len() <= MAX_SLOT_ENTRIES,
            "the hard cap bounds the cache: {} entries",
            atlas.slots.len()
        );
    }
}
