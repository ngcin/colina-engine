//! What one frame of the tree asks the host to draw.

/// Which texture a quad samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PaintTexture {
    /// The host's white texture: the quad is its fill and border colours.
    White,
    /// A host texture slot and the normalized rectangle it samples.
    Image { slot: u32, uv: [f32; 4] },
    /// A host glyph page and the glyph's rectangle in it, in texels (`x0`,
    /// `y0`, `x1`, `y1`). Texels and not normalized: the host divides by the
    /// page size it holds when it draws.
    Glyph { page: u32, texels: [f32; 4] },
}

/// One quad to draw, in surface pixels (top-left origin, y down), in the
/// order it was pushed: later quads cover earlier ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaintQuad {
    /// The quad on the surface: `x0, y0, x1, y1`.
    pub rect: [f32; 4],
    /// Pixels outside this rectangle are not drawn: `x0, y0, x1, y1`.
    pub clip: [f32; 4],
    /// Linear RGBA: the fill inside the border of a solid quad, the tint of
    /// an image or glyph quad.
    pub fill: [f32; 4],
    /// Linear RGBA border colour.
    pub border: [f32; 4],
    /// Corner radius in pixels; negative skips the rounded-corner mask.
    pub radius: f32,
    /// Border width in pixels; zero draws no border.
    pub border_width: f32,
    pub texture: PaintTexture,
}

/// Where the host found an image: a texture slot, the rectangle of it to
/// sample, normalized, and the source pixel size of that rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiImageRef {
    pub slot: u32,
    pub uv: [f32; 4],
    /// Pixel width and height of the sampled source region. A sliced image
    /// needs them to turn its four slice lines into geometry; a plain image
    /// ignores them.
    pub region_pixels: [f32; 2],
}
