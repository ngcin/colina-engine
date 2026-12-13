//! One string shaped into drawable quads.
//!
//! Shaping goes through the text stack with `Shaping::Basic`: the face the
//! host loaded and no cross-face fallback beyond what that face covers, which
//! is what "this label uses this font" means for a game UI. Every paragraph
//! separator starts a new line at a fixed line step; there is no wrapping,
//! alignment or bidi paragraphs in this path.

use colina_engine::TextQuad;
use cosmic_text::{Align, Attrs, AttrsList, Family, Hinting, ShapeLine, Shaping, Wrap};

use crate::atlas::{GlyphAtlas, GlyphDraw};
use crate::faces::{FaceId, Faces};

/// Line step as a multiple of the pixel size: ascender to descender plus air,
/// fixed so a line's position never depends on which glyphs it holds.
const LINE_STEP: f32 = 1.2;

/// Tab stop width in spaces. The text stack divides by it, so zero would turn
/// every pen position after a tab into NaN.
const TAB_WIDTH: u16 = 8;

/// Whether `c` separates paragraphs (Unicode Bidi class B). The text stack
/// asserts a single paragraph direction per shaped line, so each one is
/// shaped on its own line. Rich labels share the predicate and turn each
/// separator into a space instead.
pub(crate) fn is_paragraph_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2029}')
}

/// Split at every paragraph separator without allocating; `\r\n` is one break.
fn split_lines(text: &str) -> impl Iterator<Item = &str> + '_ {
    let mut rest = Some(text);
    std::iter::from_fn(move || {
        let line = rest?;
        let mut end = line.len();
        let mut next_start = None;
        for (at, c) in line.char_indices() {
            if is_paragraph_break(c) {
                end = at;
                let mut after = at + c.len_utf8();
                if c == '\r' && line[after..].starts_with('\n') {
                    after += 1;
                }
                next_start = Some(after);
                break;
            }
        }
        rest = next_start
            .filter(|&after| after < line.len())
            .map(|after| &line[after..]);
        Some(&line[..end])
    })
}

/// Record the code points of `text[start..end]` a glyph could not carry.
///
/// A `.notdef` glyph is the face saying it has nothing for the cluster, so
/// every code point of that cluster is witnessable text. Whitespace and
/// control characters are not: they ask for an advance, not a glyph. A range
/// that does not land on UTF-8 boundaries is dropped rather than guessed at.
pub(crate) fn note_missing(text: &str, start: usize, end: usize, missing: &mut Vec<u32>) {
    let Some(cluster) = text.get(start..end) else {
        return;
    };
    for c in cluster.chars() {
        if !c.is_whitespace() && !c.is_control() {
            missing.push(c as u32);
        }
    }
}

/// The quads one string produced, plus what did not make it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineLayout {
    pub quads: Vec<TextQuad>,
    /// Shaped glyphs in the string (spaces included).
    pub glyphs: usize,
    /// Glyphs dropped: no `.notdef` coverage, no usable bitmap, or page full.
    pub skipped: usize,
    /// Code points shaped to glyph 0, in appearance order; whitespace and
    /// control characters are not listed.
    pub missing: Vec<u32>,
}

/// Lay out one string with `face` at `px` pixels per world unit, tinted, with
/// its first line's top-left at `origin`.
///
/// Errors are the caller's arguments (an unknown face, a size outside
/// 1..=512, a non-finite origin); a well-formed request with missing glyphs
/// still returns quads and counts the skips.
pub fn layout_line(
    faces: &mut Faces,
    atlas: &mut GlyphAtlas,
    face: FaceId,
    text: &str,
    px: f32,
    color: [f32; 4],
    origin: (f32, f32),
) -> Result<LineLayout, String> {
    if faces.is_empty() {
        return Err("no font face is loaded".to_owned());
    }
    let face = faces
        .face(face)
        .ok_or_else(|| format!("no font face {}", face.index()))?;
    let family = face.family.to_owned();
    if !(px.is_finite() && (1.0..=512.0).contains(&px)) {
        return Err(format!(
            "text size must be 1..=512 pixels per unit, got {px}"
        ));
    }
    if !origin.0.is_finite() || !origin.1.is_finite() {
        return Err("text origin must be finite".to_owned());
    }

    // The selection attributes carry the face's own weight, style and
    // stretch, so several faces of one family shape with the right one.
    let attrs = Attrs::new()
        .family(Family::Name(&family))
        .weight(face.weight)
        .style(face.style)
        .stretch(face.stretch);
    let attrs_list = AttrsList::new(&attrs);
    let line_step = px * LINE_STEP;
    let mut layout = LineLayout::default();

    for (line_index, line_text) in split_lines(text).enumerate() {
        if line_text.is_empty() {
            continue;
        }
        let shaped = ShapeLine::new(
            faces.system_mut(),
            line_text,
            &attrs_list,
            Shaping::Basic,
            TAB_WIDTH,
        );
        let lines = shaped.layout(
            px,
            None,
            Wrap::None,
            Some(Align::Left),
            None,
            Hinting::Disabled,
        );
        let line_top = origin.1 + line_index as f32 * line_step;
        for line in &lines {
            // `LayoutGlyph::y` is relative to the line top; the bitmap hangs
            // off the baseline, one ascent below it.
            let baseline = line_top + line.max_ascent;
            for glyph in &line.glyphs {
                layout.glyphs += 1;
                if glyph.glyph_id == 0 {
                    note_missing(line_text, glyph.start, glyph.end, &mut layout.missing);
                    layout.skipped += 1;
                    continue;
                }
                let physical = glyph.physical((0.0, 0.0), 1.0);
                let slot = match atlas.glyph(faces, physical.cache_key) {
                    GlyphDraw::Bitmap(slot) => slot,
                    GlyphDraw::Blank => continue,
                    GlyphDraw::Skipped => {
                        layout.skipped += 1;
                        continue;
                    }
                };
                let x0 = origin.0 + physical.x as f32 + slot.left as f32;
                let y0 = baseline + physical.y as f32 - slot.top as f32;
                layout.quads.push(TextQuad {
                    x0,
                    y0,
                    x1: x0 + slot.width as f32,
                    y1: y0 + slot.height as f32,
                    page: slot.page,
                    atlas: slot.rect(),
                    color,
                });
            }
        }
    }
    Ok(layout)
}
