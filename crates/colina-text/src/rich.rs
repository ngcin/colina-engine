//! Rich text: styled spans shaped into glyph quads, with room left on the
//! line for inline icons.
//!
//! [`layout_line`](crate::layout_line) is one string in one style on as many
//! lines as there are paragraph breaks. This module is the other path: one
//! paragraph whose spans each carry a size and a tint, wrapped to a width,
//! aligned, and measured before it is drawn — what a UI label needs. The
//! two share the faces, the glyph atlas and the shaping stack; they share
//! no output, so nothing here moves a world label.
//!
//! An inline icon is a span that reserves a blank square on the line: the
//! text engine shapes it as one character of a built-in placeholder face
//! whose glyphs are 1 em wide and empty, breaks lines around it like any
//! other character, and the layout reports where the square went. No glyph
//! of the placeholder face is ever rasterized.

use std::ops::Range;

use colina_engine::{TextQuad, MAX_LABEL_TEXT_BYTES};
use cosmic_text::{
    Align as CosmicAlign, Attrs, Buffer, Color as CosmicColor, Family, Metrics, Shaping, Stretch,
    Style, Weight, Wrap,
};

use crate::atlas::{GlyphAtlas, GlyphDraw, MAX_GLYPH_PX};
use crate::faces::{FaceId, Faces, PLACEHOLDER_FAMILY};
use crate::layout::{is_paragraph_break, note_missing};

/// Inline icons one label may hold: each takes one character of the
/// placeholder face.
pub const MAX_INLINE_ICONS: usize = 16;

/// First code point of the placeholder face: icon span `i` is shaped as
/// `U+E000 + i`.
const ICON_FIRST: u32 = 0xE000;

/// Of an icon's square, this much sits above the line's baseline and the
/// rest below it.
const ICON_ABOVE: f32 = 0.8;
const ICON_BELOW: f32 = 0.2;

/// One run of a rich label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RichSpan<'a> {
    /// Text at `px` logical pixels in a linear tint.
    Text {
        text: &'a str,
        px: f32,
        color: [f32; 4],
    },
    /// A blank square of `size` logical pixels that the caller paints an
    /// icon into.
    Icon { size: f32 },
}

/// Where a label's lines sit in its box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Start,
    Center,
    End,
}

/// What the spans of one label share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RichStyle {
    /// Line height as a multiple of each span's own font size; a line is as
    /// tall as its tallest span.
    pub line_height: f32,
    pub align: Align,
}

/// The size of a laid-out label, in logical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RichSize {
    pub width: f32,
    pub height: f32,
}

/// The square the text left for an icon: `x0, y0, x1, y1` in the units of
/// the call that reports it, and the span it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IconBox {
    pub rect: [f32; 4],
    pub span: usize,
}

/// What one layout produced. A caller reuses the value between frames; every
/// call clears it first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RichLayout {
    /// One quad per inked glyph, with its span's tint.
    pub glyphs: Vec<TextQuad>,
    /// One box per place an icon span landed.
    pub icons: Vec<IconBox>,
    pub lines: usize,
    /// Glyphs dropped: not in any face, or the page was full.
    pub skipped: usize,
    /// Code points in the paragraph text shaped to glyph 0, in appearance
    /// order; whitespace, control characters and icon placeholders are not
    /// listed.
    pub missing: Vec<u32>,
}

/// An icon as the paragraph's byte ranges describe it.
#[derive(Clone, Copy, Debug)]
struct IconSpan {
    /// Index of the icon's [`RichSpan`] in the caller's slice.
    span: usize,
    /// Side length in the units the buffer was shaped in.
    size: f32,
}

/// Where one span's characters sit in the paragraph handed to the shaper.
struct ParagraphSpan {
    /// Byte range in the shaped paragraph text.
    range: Range<usize>,
    color: [f32; 4],
    icon: Option<IconSpan>,
}

/// A shaped paragraph and the span map that explains its byte ranges.
struct Paragraph {
    buffer: Buffer,
    spans: Vec<ParagraphSpan>,
    /// The paragraph text the buffer was shaped from; a glyph's byte range
    /// indexes into it.
    text: String,
}

/// One span's size must be a drawable pixel size.
fn check_size(value: f32, what: &str) -> Result<(), String> {
    if value.is_finite() && (1.0..=512.0).contains(&value) {
        Ok(())
    } else {
        Err(format!("{what} must be 1..=512 pixels, got {value}"))
    }
}

/// Check the caller's arguments and return the largest logical size the
/// label names, which seeds the paragraph's default line metrics.
fn check_label(
    spans: &[RichSpan<'_>],
    style: &RichStyle,
    max_width: Option<f32>,
) -> Result<f32, String> {
    if spans.is_empty() {
        return Err("a rich label needs at least one span".to_owned());
    }
    if !style.line_height.is_finite() || style.line_height <= 0.0 {
        return Err(format!(
            "line height must be positive and finite, got {}",
            style.line_height
        ));
    }
    if let Some(width) = max_width {
        if !width.is_finite() || width <= 0.0 {
            return Err(format!(
                "label width must be positive and finite, got {width}"
            ));
        }
    }
    let mut icons = 0usize;
    let mut largest = 0.0_f32;
    let mut text_bytes = 0usize;
    for (index, span) in spans.iter().enumerate() {
        match *span {
            RichSpan::Text { text, px, color } => {
                check_size(px, &format!("span {index} text size"))?;
                if color.iter().any(|channel| !channel.is_finite()) {
                    return Err(format!("span {index} color must be finite"));
                }
                text_bytes = text_bytes.saturating_add(text.len());
                largest = largest.max(px);
            }
            RichSpan::Icon { size } => {
                check_size(size, &format!("span {index} icon size"))?;
                icons += 1;
                largest = largest.max(size);
            }
        }
    }
    if text_bytes > MAX_LABEL_TEXT_BYTES {
        return Err(format!(
            "a rich label holds at most {MAX_LABEL_TEXT_BYTES} bytes of text, got {text_bytes}"
        ));
    }
    if icons > MAX_INLINE_ICONS {
        return Err(format!(
            "a rich label holds at most {MAX_INLINE_ICONS} inline icons, got {icons}"
        ));
    }
    Ok(largest)
}

/// One paragraph: every paragraph separator and tab in the spans becomes a
/// space, so the shaper sees one line of prose.
fn normalized(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c == '\t' || is_paragraph_break(c) {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// A linear tint as the text stack's 8-bit color: only the shaping attributes
/// use it; the quads carry the caller's exact tint.
fn quantized(color: [f32; 4]) -> CosmicColor {
    let channel = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    CosmicColor::rgba(
        channel(color[0]),
        channel(color[1]),
        channel(color[2]),
        channel(color[3]),
    )
}

/// Attributes that select one admitted face at a size and line height.
fn text_attrs<'a>(
    family: &'a str,
    weight: Weight,
    style: Style,
    stretch: Stretch,
    px: f32,
    line_height: f32,
    color: [f32; 4],
) -> Attrs<'a> {
    Attrs::new()
        .family(Family::Name(family))
        .weight(weight)
        .style(style)
        .stretch(stretch)
        .metrics(Metrics::relative(px, line_height))
        .color(quantized(color))
}

/// Shape one styled paragraph at `scale`. Every size is multiplied by
/// `scale`, so measuring shapes at 1 and laying out shapes at the caller's
/// scale from the same code.
fn shape_label(
    faces: &mut Faces,
    face: FaceId,
    spans: &[RichSpan<'_>],
    style: &RichStyle,
    max_width: Option<f32>,
    scale: f32,
) -> Result<Paragraph, String> {
    let base_px = check_label(spans, style, max_width)?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "text scale must be positive and finite, got {scale}"
        ));
    }
    let Some(face_ref) = faces.face(face) else {
        return Err(format!("no font face {}", face.index()));
    };
    if spans
        .iter()
        .any(|span| matches!(span, RichSpan::Icon { .. }))
        && !faces.has_placeholder()
    {
        return Err("the placeholder font is not loaded".to_owned());
    }
    let family = face_ref.family.to_owned();
    let (weight, font_style, stretch) = (face_ref.weight, face_ref.style, face_ref.stretch);

    let base_size = base_px * scale;
    let base_line = base_size * style.line_height;
    if !base_size.is_finite()
        || base_size > MAX_GLYPH_PX
        || !base_line.is_finite()
        || base_line <= 0.0
    {
        return Err(format!(
            "label size {base_px} at scale {scale} is out of range"
        ));
    }
    let width = match max_width {
        Some(width) => {
            let physical = width * scale;
            if !physical.is_finite() {
                return Err(format!(
                    "label width {width} at scale {scale} is out of range"
                ));
            }
            Some(physical)
        }
        None => None,
    };

    let mut built: Vec<(String, Attrs<'_>)> = Vec::with_capacity(spans.len());
    let mut paragraph_spans: Vec<ParagraphSpan> = Vec::with_capacity(spans.len());
    let mut offset = 0usize;
    let mut icon_count = 0usize;
    for (span_index, span) in spans.iter().enumerate() {
        match *span {
            RichSpan::Text { text, px, color } => {
                let text = normalized(text);
                if text.is_empty() {
                    continue;
                }
                let px = px * scale;
                let line = px * style.line_height;
                if !px.is_finite() || px > MAX_GLYPH_PX || !line.is_finite() || line <= 0.0 {
                    return Err(format!(
                        "span {span_index} text size at scale {scale} is out of range"
                    ));
                }
                let range = offset..offset + text.len();
                offset = range.end;
                built.push((
                    text,
                    text_attrs(
                        &family,
                        weight,
                        font_style,
                        stretch,
                        px,
                        style.line_height,
                        color,
                    ),
                ));
                paragraph_spans.push(ParagraphSpan {
                    range,
                    color,
                    icon: None,
                });
            }
            RichSpan::Icon { size } => {
                let Some(ch) = char::from_u32(ICON_FIRST + icon_count as u32) else {
                    return Err("inline icon index is out of range".to_owned());
                };
                let size = size * scale;
                let line = size * style.line_height;
                if !size.is_finite() || size > MAX_GLYPH_PX || !line.is_finite() || line <= 0.0 {
                    return Err(format!(
                        "span {span_index} icon size at scale {scale} is out of range"
                    ));
                }
                let mut text = String::new();
                text.push(ch);
                let range = offset..offset + text.len();
                offset = range.end;
                built.push((
                    text,
                    Attrs::new()
                        .family(Family::Name(PLACEHOLDER_FAMILY))
                        .metrics(Metrics::relative(size, style.line_height))
                        .color(quantized([1.0; 4])),
                ));
                paragraph_spans.push(ParagraphSpan {
                    range,
                    color: [1.0; 4],
                    icon: Some(IconSpan {
                        span: span_index,
                        size,
                    }),
                });
                icon_count += 1;
            }
        }
    }

    let defaults = text_attrs(
        &family,
        weight,
        font_style,
        stretch,
        base_size,
        style.line_height,
        [1.0; 4],
    );
    let mut buffer = Buffer::new_empty(Metrics::relative(base_size, style.line_height));
    buffer.set_wrap(if width.is_some() {
        Wrap::WordOrGlyph
    } else {
        Wrap::None
    });
    buffer.set_size(width, None);
    let align = match style.align {
        Align::Start => CosmicAlign::Left,
        Align::Center => CosmicAlign::Center,
        Align::End => CosmicAlign::Right,
    };
    buffer.set_rich_text(
        built
            .iter()
            .map(|(text, attrs)| (text.as_str(), attrs.clone())),
        &defaults,
        Shaping::Advanced,
        Some(align),
    );
    buffer.shape_until_scroll(faces.system_mut(), false);
    Ok(Paragraph {
        buffer,
        spans: paragraph_spans,
        text: built.iter().map(|(text, _)| text.as_str()).collect(),
    })
}

/// The size of `spans`: their unwrapped width, or the width they wrap to
/// within `max_width`. Logical pixels at the sizes the spans name; nothing
/// is rasterized and no page is touched.
///
/// A label is one paragraph: a paragraph separator in a span is a space.
/// Errors are the caller's arguments (an unknown face, a size outside
/// 1..=512, a non-finite number, more icons than [`MAX_INLINE_ICONS`], more
/// text than [`MAX_LABEL_TEXT_BYTES`], no span at all); a well-formed request
/// with missing glyphs still measures and counts the skips on layout.
pub fn measure_rich(
    faces: &mut Faces,
    face: FaceId,
    spans: &[RichSpan<'_>],
    style: &RichStyle,
    max_width: Option<f32>,
) -> Result<RichSize, String> {
    let paragraph = shape_label(faces, face, spans, style, max_width, 1.0)?;
    let mut size = RichSize::default();
    for run in paragraph.buffer.layout_runs() {
        size.width = size.width.max(run.line_w);
        size.height += run.line_height;
    }
    Ok(size)
}

/// Lay `spans` out and fill `out`. Every size is scaled by `scale` and the
/// first line's top-left lands on `origin`, both in the units the caller
/// draws in — so a glyph is rasterized at exactly the size it is drawn.
///
/// The text wraps to `max_width` (logical pixels, scaled like the rest) when
/// one is given and sits in that width by `style.align`; the same text at
/// the same logical width wraps here as it does in
/// [`measure_rich`]. An icon span's square is `size` on a side, sitting on
/// the line's baseline with four fifths of it above. An icon's square and
/// the glyphs of a line are reported in reading order.
// One flat argument list, like `layout_line`: each value is a different kind
// of input, and a struct per call would only move the names.
#[allow(clippy::too_many_arguments)]
pub fn layout_rich(
    faces: &mut Faces,
    atlas: &mut GlyphAtlas,
    face: FaceId,
    spans: &[RichSpan<'_>],
    style: &RichStyle,
    max_width: Option<f32>,
    origin: (f32, f32),
    scale: f32,
    out: &mut RichLayout,
) -> Result<(), String> {
    *out = RichLayout::default();
    if !origin.0.is_finite() || !origin.1.is_finite() {
        return Err("text origin must be finite".to_owned());
    }
    let paragraph = shape_label(faces, face, spans, style, max_width, scale)?;
    for run in paragraph.buffer.layout_runs() {
        out.lines += 1;
        let baseline = origin.1 + run.line_y;
        for glyph in run.glyphs {
            let Some(span) = paragraph
                .spans
                .iter()
                .find(|span| span.range.contains(&glyph.start))
            else {
                out.skipped += 1;
                continue;
            };
            if let Some(icon) = span.icon {
                if glyph.glyph_id == 0 {
                    out.skipped += 1;
                    continue;
                }
                // The placeholder glyph's advance is exactly one em: the
                // glyph's pen position and width are the square's x span.
                let x0 = origin.0 + glyph.x;
                out.icons.push(IconBox {
                    rect: [
                        x0,
                        baseline - ICON_ABOVE * icon.size,
                        x0 + glyph.w,
                        baseline + ICON_BELOW * icon.size,
                    ],
                    span: icon.span,
                });
                continue;
            }
            if glyph.glyph_id == 0 {
                note_missing(&paragraph.text, glyph.start, glyph.end, &mut out.missing);
                out.skipped += 1;
                continue;
            }
            let physical = glyph.physical((0.0, 0.0), 1.0);
            let slot = match atlas.glyph(faces, physical.cache_key) {
                GlyphDraw::Bitmap(slot) => slot,
                GlyphDraw::Blank => continue,
                GlyphDraw::Skipped => {
                    out.skipped += 1;
                    continue;
                }
            };
            let x0 = origin.0 + physical.x as f32 + slot.left as f32;
            let y0 = baseline + physical.y as f32 - slot.top as f32;
            out.glyphs.push(TextQuad {
                x0,
                y0,
                x1: x0 + slot.width as f32,
                y1: y0 + slot.height as f32,
                page: slot.page,
                atlas: slot.rect(),
                color: span.color,
            });
        }
    }
    Ok(())
}
