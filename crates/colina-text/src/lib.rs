//! Text: font bytes in, drawable glyph quads out.
//!
//! The crate is the engine's one text stack, split into three layers that can
//! be tested without a GPU:
//!
//! - [`Faces`]: faces admitted from bytes a host hands in (fonts are project
//!   data; none are compiled in and no system font directory is scanned), so
//!   shaping is the same on every machine and on wasm.
//! - [`GlyphAtlas`]: bounded RGBA8 pages, glyphs rasterized on demand at a
//!   pixel size and packed into integer grids with one pixel of spacing. Each
//!   page grows by powers of two up to [`MAX_PAGE`]; a full page opens another
//!   one, up to [`MAX_PAGES`], and past that the least recently used page is
//!   recycled. A glyph that still does not fit is skipped and counted.
//! - [`layout_line`]: one string shaped through the text stack into
//!   [`colina_engine::TextQuad`]s, each carrying its world rectangle, the atlas
//!   rectangle it samples and the tint.
//!
//! Fail-soft: malformed font bytes are an `Err` and leave the font table
//! unchanged, missing glyphs are skipped and counted, and no data-driven path
//! panics. Admission parses the face with an OpenType parser and refuses the
//! damage that would panic the stack later: a table directory out of tag
//! order (the metric reader finds tables by binary search), a face without
//! horizontal metrics, a glyph record shaped like one that trips the outline
//! reader, and a glyph outline beyond 8 ems (the rasterizer works in fixed
//! point and would overflow). This is not immunity to every kind of damage:
//! the two parsers can disagree about a corrupt glyph, and the checks cover
//! the shapes seen, not a proof.

mod atlas;
mod faces;
mod layout;

pub use atlas::{GlyphAtlas, GlyphDraw, MAX_PAGE, MAX_PAGES};
pub use faces::{FaceId, Faces};
pub use layout::{layout_line, LineLayout};

pub use cosmic_text::fontdb;
