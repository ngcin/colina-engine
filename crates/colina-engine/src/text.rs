//! Text quads: what one laid-out glyph needs to be drawn.
//!
//! A text run is display data a host lays out — a text crate shapes and
//! rasterizes, and hands back one quad per glyph. This type carries no font or
//! GPU knowledge: the quad is a world-space rectangle, the rectangle of the
//! host's glyph page it samples, and a linear tint. The renderer draws the
//! quads through the same instanced pipeline as sprites, after them.
//!
//! The atlas rectangle is in texels, not normalized: a page that grows only
//! changes its size, so the renderer normalizes with the page it actually
//! holds and no quad can go stale.

/// One glyph quad in world units. `atlas` is the glyph's rectangle in the
/// host's glyph page in texels (`x0`, `y0`, `x1`, `y1`, top-left origin); the
/// renderer divides it by the page size. `color` is the linear RGBA tint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextQuad {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub atlas: [f32; 4],
    pub color: [f32; 4],
}

/// One frame's text quads, in draw order (later quads on top). An empty slice
/// draws no text; the atlas itself is uploaded through the renderer.
#[derive(Clone, Copy)]
pub struct TextCols<'a> {
    pub quads: &'a [TextQuad],
}
