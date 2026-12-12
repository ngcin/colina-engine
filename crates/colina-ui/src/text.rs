//! Label content, and what the tree needs from a text stack.

use serde::de::Error as _;
use serde::Deserialize;

use crate::paint::PaintQuad;
use crate::style::{UiColor, UiImage};

/// One run of a label.
///
/// JSON, a text run: `{"t": "…", "px": 18, "color": "#E8C15A"}`. An icon:
/// `{"icon": "<asset>", "size": 16, "region": 0, "uv": [0, 0, 0.25, 0.25],
/// "color": "#FFFFFF"}` — `color` is the icon's tint, and `region` and `uv`
/// mean what they mean on an image node.
#[derive(Clone, Debug, PartialEq)]
pub enum UiSpan {
    /// Text at `px` logical pixels in `color`; each defaults to the label's
    /// own.
    Text {
        text: String,
        px: Option<f32>,
        color: Option<UiColor>,
    },
    /// An inline icon, `size` logical pixels square: the text stack leaves a
    /// blank box for it on the line, and the tree asks the host for the image
    /// to draw there.
    Icon { image: UiImage, size: f32 },
}

/// The JSON of one span, before it is told apart.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SpanInput {
    #[serde(default)]
    t: Option<String>,
    #[serde(default)]
    icon: Option<String>,
    #[serde(default)]
    px: Option<f32>,
    #[serde(default)]
    size: Option<f32>,
    #[serde(default)]
    color: Option<UiColor>,
    #[serde(default)]
    region: Option<u32>,
    #[serde(default)]
    uv: Option<[f32; 4]>,
    /// Parsed so an icon that tries to slice is refused with a reason instead
    /// of as an unknown field; never valid on a span.
    #[serde(default)]
    slice: Option<[f32; 4]>,
}

impl<'de> Deserialize<'de> for UiSpan {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let input = SpanInput::deserialize(deserializer)?;
        match (input.t, input.icon) {
            (Some(text), None) => {
                if input.size.is_some() || input.region.is_some() || input.uv.is_some() {
                    return Err(D::Error::custom(
                        "size, region and uv belong to an icon span",
                    ));
                }
                if input.slice.is_some() {
                    return Err(D::Error::custom("slice belongs to an image node"));
                }
                Ok(Self::Text {
                    text,
                    px: input.px,
                    color: input.color,
                })
            }
            (None, Some(asset)) => {
                if input.px.is_some() {
                    return Err(D::Error::custom(
                        "px belongs to a text span; an icon takes size",
                    ));
                }
                if input.slice.is_some() {
                    return Err(D::Error::custom(
                        "slice belongs to an image node; an icon span cannot be sliced",
                    ));
                }
                let Some(size) = input.size else {
                    return Err(D::Error::custom("an icon span needs size"));
                };
                Ok(Self::Icon {
                    image: UiImage {
                        asset,
                        region: input.region.unwrap_or(0),
                        uv: input.uv,
                        slice: None,
                        tint: input.color.unwrap_or(UiColor::WHITE),
                    },
                    size,
                })
            }
            (Some(_), Some(_)) => Err(D::Error::custom("a span is text or an icon, not both")),
            (None, None) => Err(D::Error::custom("a span needs t or icon")),
        }
    }
}

/// A label's content: one plain string, or styled spans. JSON: a string or
/// an array of spans.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum UiContent {
    Plain(String),
    Spans(Vec<UiSpan>),
}

/// How a label's lines sit in its box. JSON: `"start"`, `"center"` or `"end"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTextAlign {
    #[default]
    Start,
    Center,
    End,
}

/// A label as the text stack sees it, with every default resolved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiTextSpec<'a> {
    pub spans: &'a [UiSpan],
    /// Font size of a text span that sets none, in logical pixels.
    pub px: f32,
    /// Linear colour of a span that sets none.
    pub color: [f32; 4],
    /// Line height as a multiple of the font size.
    pub line_height: f32,
    pub align: UiTextAlign,
}

/// The size of a laid-out label.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiTextSize {
    pub width: f32,
    pub height: f32,
}

/// The box the text stack left for an inline icon: `x0, y0, x1, y1` in the
/// units of the call that reports it, and the span it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IconBox {
    pub rect: [f32; 4],
    pub span: usize,
}

/// Where a paint call leaves what it produced; both lists are appended to.
pub struct UiTextOut<'a> {
    /// One quad per glyph. The caller fills in `clip`.
    pub glyphs: &'a mut Vec<PaintQuad>,
    /// One box per place an icon span landed (more than one only when the
    /// line broke inside it).
    pub icons: &'a mut Vec<IconBox>,
}

/// What the tree needs from a text stack. The host implements it on its own
/// text state; the tree never shapes or rasterizes anything.
pub trait UiText {
    /// The size of `text`: its unwrapped width, or the width it wraps to
    /// within `max_width`. In logical pixels, at the sizes `text` names. It
    /// rasterizes nothing.
    fn measure(
        &mut self,
        text: &UiTextSpec<'_>,
        max_width: Option<f32>,
    ) -> Result<UiTextSize, String>;

    /// Lay `text` out with its top-left at `origin`. `origin` and every
    /// coordinate written to `out` are physical pixels — the sizes in `text`
    /// and `max_width` are logical ones, scaled by `scale` — so a glyph
    /// rasterizes at the size it is drawn.
    fn paint(
        &mut self,
        text: &UiTextSpec<'_>,
        max_width: Option<f32>,
        origin: (f32, f32),
        scale: f32,
        out: UiTextOut<'_>,
    ) -> Result<(), String>;
}
