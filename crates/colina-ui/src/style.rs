//! Style: what a script can set on a node, and the rules that keep it sane.
//!
//! A script writes style as JSON. The shapes are deliberately small: CSS
//! defaults, every box is `border-box`, and only the fields below exist. An
//! unknown field or a wrong type is a deserialize error; an out-of-range
//! number or a field on the wrong kind of node fails
//! [`UiStylePatch::check`]. Nothing a script writes is ignored silently.

use std::fmt;

use libm::powf;
use serde::de::{Error as _, IgnoredAny, MapAccess, Unexpected, Visitor};
use serde::Deserialize;

use crate::text::{UiContent, UiTextAlign};

/// Nodes the tree can hold. A payload says which one it is: text makes a
/// label, an image makes an image node, neither makes a panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiKind {
    /// A container that takes children and paints a fill and a border.
    Panel,
    /// A leaf that paints one run of text.
    Label,
    /// A leaf that paints one image.
    Image,
}

/// Font size a label takes when its style sets none, in logical pixels.
pub const DEFAULT_TEXT_PX: f32 = 14.0;
/// Line height a label takes when its style sets none, as a multiple of the
/// font size.
pub const DEFAULT_LINE_HEIGHT: f32 = 1.2;

/// Largest corner radius, in logical pixels.
pub const MAX_RADIUS: f32 = 256.0;
/// Largest border width, in logical pixels.
pub const MAX_BORDER_WIDTH: f32 = 64.0;
/// Largest pixel length a style may name, in logical pixels (2^20).
///
/// A larger length is refused: summed with a sibling or folded into a
/// scroll maximum it turns into infinity, an infinite or NaN rectangle
/// reaches a paint quad, and the hit test's range comparisons then
/// silently answer false for everything under it.
pub const MAX_LAYOUT_PX: f32 = 1_048_576.0;

/// A length: logical pixels, a percentage of the parent's content box, or the
/// automatic size. JSON: a number (pixels), `"auto"`, or `"50%"`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum UiVal {
    #[default]
    Auto,
    Px(f32),
    Percent(f32),
}

impl<'de> Deserialize<'de> for UiVal {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Length;

        impl<'de> Visitor<'de> for Length {
            type Value = UiVal;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a number of pixels, \"auto\", or a percentage such as \"50%\"")
            }

            fn visit_i64<E>(self, value: i64) -> Result<UiVal, E>
            where
                E: serde::de::Error,
            {
                Ok(UiVal::Px(value as f32))
            }

            fn visit_u64<E>(self, value: u64) -> Result<UiVal, E>
            where
                E: serde::de::Error,
            {
                Ok(UiVal::Px(value as f32))
            }

            fn visit_f64<E>(self, value: f64) -> Result<UiVal, E>
            where
                E: serde::de::Error,
            {
                Ok(UiVal::Px(value as f32))
            }

            fn visit_str<E>(self, value: &str) -> Result<UiVal, E>
            where
                E: serde::de::Error,
            {
                if value == "auto" {
                    return Ok(UiVal::Auto);
                }
                if let Some(percent) = value.strip_suffix('%') {
                    return percent
                        .trim()
                        .parse::<f32>()
                        .map(UiVal::Percent)
                        .map_err(|_| E::invalid_value(Unexpected::Str(value), &self));
                }
                Err(E::invalid_value(Unexpected::Str(value), &self))
            }
        }

        deserializer.deserialize_any(Length)
    }
}

/// The four edges of a box, clockwise from the top: top, right, bottom, left.
/// JSON: one number for all four, or `[top, right, bottom, left]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiEdges(pub [f32; 4]);

#[derive(Deserialize)]
#[serde(untagged)]
enum EdgesInput {
    One(f32),
    Four([f32; 4]),
}

impl<'de> Deserialize<'de> for UiEdges {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match EdgesInput::deserialize(deserializer)? {
            EdgesInput::One(all) => Ok(Self([all; 4])),
            EdgesInput::Four(edges) => Ok(Self(edges)),
        }
    }
}

/// The insets of an absolutely positioned node from its parent's content box,
/// clockwise from the top. JSON: one length for all four, or
/// `[top, right, bottom, left]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiInset(pub [UiVal; 4]);

#[derive(Deserialize)]
#[serde(untagged)]
enum InsetInput {
    One(UiVal),
    Four([UiVal; 4]),
}

impl<'de> Deserialize<'de> for UiInset {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match InsetInput::deserialize(deserializer)? {
            InsetInput::One(all) => Ok(Self([all; 4])),
            InsetInput::Four(inset) => Ok(Self(inset)),
        }
    }
}

/// Linear RGBA. Scripts write sRGB hex — `"#RRGGBB"` or `"#RRGGBBAA"`, with
/// an alpha of `ff` when absent — and it is converted once, here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiColor(pub [f32; 4]);

impl UiColor {
    pub const WHITE: Self = Self([1.0; 4]);
    pub const CLEAR: Self = Self([0.0; 4]);

    /// `#RRGGBB` or `#RRGGBBAA` as linear RGBA; `None` for anything else.
    pub fn srgb_hex(text: &str) -> Option<Self> {
        let hex = text.strip_prefix('#')?;
        // The slices below split at byte offsets, so a non-ASCII byte string
        // is refused before any of them can land inside a character.
        if !hex.is_ascii() {
            return None;
        }
        let is_hex =
            |part: &str| part.len() == 2 && part.bytes().all(|byte| byte.is_ascii_hexdigit());
        let channel = |part: &str| {
            u8::from_str_radix(part, 16)
                .ok()
                .map(|value| f32::from(value) / 255.0)
        };
        let (color, alpha) = match hex.len() {
            6 => (hex, "ff"),
            8 => (&hex[..6], &hex[6..]),
            _ => return None,
        };
        let red = &color[0..2];
        let green = &color[2..4];
        let blue = &color[4..6];
        if ![red, green, blue, alpha].into_iter().all(is_hex) {
            return None;
        }
        Some(Self([
            srgb_to_linear(channel(red)?),
            srgb_to_linear(channel(green)?),
            srgb_to_linear(channel(blue)?),
            channel(alpha)?,
        ]))
    }
}

impl<'de> Deserialize<'de> for UiColor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        UiColor::srgb_hex(&text)
            .ok_or_else(|| D::Error::invalid_value(Unexpected::Str(&text), &"#RRGGBB or #RRGGBBAA"))
    }
}

/// The sRGB transfer function, the one the renderer's palette uses: IEEE
/// operations plus `libm::powf`, so every host converts alike.
fn srgb_to_linear(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        powf((channel + 0.055) / 1.055, 2.4)
    }
}

/// Whether a node takes part in layout. JSON: `"flex"` or `"none"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiDisplay {
    #[default]
    Flex,
    #[serde(rename = "none")]
    Hidden,
}

/// Whether a node sits in the flow or is placed by its insets. JSON:
/// `"relative"` or `"absolute"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiPosition {
    #[default]
    Relative,
    Absolute,
}

/// The main axis of a container. JSON: `"row"` or `"column"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiDirection {
    #[default]
    Row,
    Column,
}

/// How a container spreads its children along its main axis. JSON: `"start"`,
/// `"end"`, `"center"`, `"spaceBetween"` or `"spaceAround"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiJustify {
    #[default]
    Start,
    End,
    Center,
    SpaceBetween,
    SpaceAround,
}

/// How a container places its children on its cross axis. JSON: `"start"`,
/// `"end"`, `"center"` or `"stretch"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiAlign {
    #[default]
    Start,
    End,
    Center,
    Stretch,
}

/// Whether children that outgrow a node's padding box are cut off, and
/// whether the node scrolls them. JSON: `"visible"`, `"hidden"` or
/// `"scroll"` (a panel only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiOverflow {
    #[default]
    Visible,
    Hidden,
    Scroll,
}

/// One image: an asset the host resolves by name, the rectangle of it to
/// sample, and optionally the four source-pixel lines that turn it into a
/// nine-slice.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiImage {
    /// The host's name for the asset — an asset GUID as text. The host maps
    /// it to a texture when it draws.
    pub asset: String,
    /// Index of a region the asset declares (an atlas cell); 0 when absent.
    #[serde(default)]
    pub region: u32,
    /// Normalized `u0, v0, u1, v1` within 0..=1; when set it replaces the
    /// region. Refused together with `slice`, which needs the region's pixel
    /// size to place its lines.
    #[serde(default)]
    pub uv: Option<[f32; 4]>,
    /// Source-pixel distances from the top, right, bottom and left edges. The
    /// four split the image into nine blocks: the corners keep a 1:1 pixel
    /// ratio, the edges stretch along one axis and the centre along both.
    /// Absent or all zero paints one plain quad.
    #[serde(default)]
    pub slice: Option<[f32; 4]>,
    /// Tint multiplied into the image; white when absent.
    #[serde(default = "white_color")]
    pub tint: UiColor,
}

fn white_color() -> UiColor {
    UiColor::WHITE
}

/// Whether an image is usable: a name that is present and short enough, a
/// normalized sampling rectangle, four finite non-negative slice lines that
/// do not fight a `uv`, and a finite tint.
pub(crate) fn check_image(image: &UiImage) -> Result<(), String> {
    if image.asset.is_empty() {
        return Err("image asset: must not be empty".to_owned());
    }
    if image.asset.len() > 256 {
        return Err("image asset: must be at most 256 bytes".to_owned());
    }
    if image.slice.is_some() && image.uv.is_some() {
        return Err("image slice: uv cannot be combined with slice".to_owned());
    }
    if let Some(uv) = image.uv {
        for (index, value) in uv.iter().enumerate() {
            if !value.is_finite() {
                return Err(format!("image uv[{index}]: must be finite"));
            }
            if !(0.0..=1.0).contains(value) {
                return Err(format!("image uv[{index}]: must be between 0 and 1"));
            }
        }
    }
    if let Some(slice) = image.slice {
        for (index, value) in slice.iter().enumerate() {
            if !value.is_finite() {
                return Err(format!("image slice[{index}]: must be finite"));
            }
            if *value < 0.0 {
                return Err(format!("image slice[{index}]: must be zero or greater"));
            }
        }
    }
    if !image.tint.0.iter().all(|channel| channel.is_finite()) {
        return Err("image tint: color channels must be finite".to_owned());
    }
    Ok(())
}

/// Why a script's state patch cannot be used. Kept on the patch and turned
/// into a tree error by [`UiStylePatch::take_invalid_states`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StateStyleProblem {
    LayoutField(&'static str),
    Nested,
}

fn state_problem_reason(problem: StateStyleProblem) -> String {
    match problem {
        StateStyleProblem::LayoutField(field) => {
            format!("{field} belongs to the base style, not a state style")
        }
        StateStyleProblem::Nested => "a state style cannot nest another state style".to_owned(),
    }
}

/// A `hover` or `active` patch: drawing fields only, so applying it never
/// changes layout. `color` is the text colour of a label.
///
/// JSON: an object with `bg`, `border`, `radius` and `color`. A layout field
/// (`borderWidth`, `px`, `lineHeight`) or a nested `hover` / `active` makes
/// the patch unusable; the tree records the reason and ignores that patch
/// alone, keeping the rest of the style.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiStateStyle {
    pub bg: Option<UiColor>,
    pub border: Option<UiColor>,
    pub radius: Option<f32>,
    pub color: Option<UiColor>,
    problem: Option<StateStyleProblem>,
}

impl<'de> Deserialize<'de> for UiStateStyle {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct StateStyle;

        const FIELDS: &[&str] = &["bg", "border", "radius", "color"];

        impl<'de> Visitor<'de> for StateStyle {
            type Value = UiStateStyle;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a state style with bg, border, radius and color")
            }

            fn visit_map<A>(self, mut map: A) -> Result<UiStateStyle, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut out = UiStateStyle::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "bg" => {
                            if out.bg.is_some() {
                                return Err(A::Error::duplicate_field("bg"));
                            }
                            out.bg = Some(map.next_value()?);
                        }
                        "border" => {
                            if out.border.is_some() {
                                return Err(A::Error::duplicate_field("border"));
                            }
                            out.border = Some(map.next_value()?);
                        }
                        "radius" => {
                            if out.radius.is_some() {
                                return Err(A::Error::duplicate_field("radius"));
                            }
                            out.radius = Some(map.next_value()?);
                        }
                        "color" => {
                            if out.color.is_some() {
                                return Err(A::Error::duplicate_field("color"));
                            }
                            out.color = Some(map.next_value()?);
                        }
                        "borderWidth" | "px" | "lineHeight" => {
                            map.next_value::<IgnoredAny>()?;
                            let field = match key.as_str() {
                                "borderWidth" => "borderWidth",
                                "px" => "px",
                                _ => "lineHeight",
                            };
                            out.problem
                                .get_or_insert(StateStyleProblem::LayoutField(field));
                        }
                        "hover" | "active" => {
                            map.next_value::<IgnoredAny>()?;
                            out.problem.get_or_insert(StateStyleProblem::Nested);
                        }
                        other => return Err(A::Error::unknown_field(other, FIELDS)),
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(StateStyle)
    }
}

/// Everything a script can set on one node. An absent field reads as its
/// default, so the same type is a node's whole style and a patch merged into
/// it.
///
/// One name serves two reading depending on the node's kind: `wrap` on a
/// panel wraps its children onto new lines, on a label it wraps its text.
/// Text fields are for labels and container fields for panels; on any other
/// kind [`UiStylePatch::check`] refuses the patch.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[allow(non_snake_case)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiStylePatch {
    pub display: Option<UiDisplay>,
    pub position: Option<UiPosition>,
    /// The container's main axis.
    pub direction: Option<UiDirection>,
    /// Container only, or a label's text.
    pub wrap: Option<bool>,
    pub justify: Option<UiJustify>,
    /// The container's cross-axis alignment of its children; absent leaves
    /// it to the layout engine (stretch).
    pub align: Option<UiAlign>,
    pub alignSelf: Option<UiAlign>,
    pub alignContent: Option<UiAlign>,
    pub gap: Option<f32>,
    pub gapRow: Option<f32>,
    pub gapColumn: Option<f32>,
    pub grow: Option<f32>,
    pub shrink: Option<f32>,
    pub basis: Option<UiVal>,
    pub width: Option<UiVal>,
    pub height: Option<UiVal>,
    pub minWidth: Option<UiVal>,
    pub minHeight: Option<UiVal>,
    pub maxWidth: Option<UiVal>,
    pub maxHeight: Option<UiVal>,
    pub padding: Option<UiEdges>,
    pub margin: Option<UiEdges>,
    /// For an absolutely positioned node.
    pub inset: Option<UiInset>,
    pub overflow: Option<UiOverflow>,
    pub bg: Option<UiColor>,
    pub border: Option<UiColor>,
    /// The same on all four edges, and inside the node's size.
    pub borderWidth: Option<f32>,
    /// Rounds the fill and the border; it never cuts children.
    pub radius: Option<f32>,
    /// Label only: the font size of a span that sets none.
    pub px: Option<f32>,
    /// Label only: the colour of a span that sets none.
    pub color: Option<UiColor>,
    /// Label only: line height as a multiple of the font size.
    pub lineHeight: Option<f32>,
    /// Label only: `"start"`, `"center"` or `"end"`.
    pub textAlign: Option<UiTextAlign>,
    /// Drawing fields applied while the pointer is over the node or one of
    /// its descendants.
    pub hover: Option<UiStateStyle>,
    /// Drawing fields applied while the node or one of its descendants is the
    /// press target; applied after `hover`.
    pub active: Option<UiStateStyle>,
}

/// A node's style: the patches applied to it, merged over the defaults.
pub type UiStyle = UiStylePatch;

impl UiStylePatch {
    /// Merge `patch` over this style: a field the patch sets replaces the old
    /// value, the rest stay.
    pub fn merge(&mut self, patch: &UiStylePatch) {
        macro_rules! take {
            ($($field:ident),* $(,)?) => {
                $(if patch.$field.is_some() {
                    self.$field = patch.$field;
                })*
            };
        }
        take!(
            display,
            position,
            direction,
            wrap,
            justify,
            align,
            alignSelf,
            alignContent,
            gap,
            gapRow,
            gapColumn,
            grow,
            shrink,
            basis,
            width,
            height,
            minWidth,
            minHeight,
            maxWidth,
            maxHeight,
            padding,
            margin,
            inset,
            overflow,
            bg,
            border,
            borderWidth,
            radius,
            px,
            color,
            lineHeight,
            textAlign,
            hover,
            active,
        );
    }

    /// Drop the state patches a script got wrong — a layout field or a nested
    /// state style inside them — and answer why. The rest of the patch keeps
    /// applying.
    pub fn take_invalid_states(&mut self) -> Vec<String> {
        let mut reasons = Vec::new();
        if let Some(problem) = self.hover.and_then(|state| state.problem) {
            reasons.push(format!(
                "hover: {}; the patch was ignored",
                state_problem_reason(problem)
            ));
            self.hover = None;
        }
        if let Some(problem) = self.active.and_then(|state| state.problem) {
            reasons.push(format!(
                "active: {}; the patch was ignored",
                state_problem_reason(problem)
            ));
            self.active = None;
        }
        reasons
    }

    /// Whether this may be a node of `kind`: every number finite and in
    /// range, text fields on a label only, container fields on a panel only.
    pub fn check(&self, kind: UiKind) -> Result<(), String> {
        fn check_finite(value: f32, field: &str) -> Result<(), String> {
            if value.is_finite() {
                Ok(())
            } else {
                Err(format!("{field}: must be finite"))
            }
        }

        fn check_non_negative(value: f32, field: &str) -> Result<(), String> {
            check_finite(value, field)?;
            if value < 0.0 {
                Err(format!("{field}: must be zero or greater"))
            } else {
                Ok(())
            }
        }

        fn check_at_most(value: f32, max: f32, field: &str) -> Result<(), String> {
            check_non_negative(value, field)?;
            if value > max {
                Err(format!("{field}: must be at most {max}"))
            } else {
                Ok(())
            }
        }

        fn check_val(value: UiVal, field: &str) -> Result<(), String> {
            match value {
                UiVal::Auto => Ok(()),
                UiVal::Px(px) => check_at_most(px, MAX_LAYOUT_PX, field),
                UiVal::Percent(percent) => {
                    check_finite(percent, field)?;
                    if !(0.0..=1000.0).contains(&percent) {
                        Err(format!("{field}: a percentage must be between 0 and 1000"))
                    } else {
                        Ok(())
                    }
                }
            }
        }

        fn check_edges(edges: UiEdges, field: &str) -> Result<(), String> {
            edges
                .0
                .iter()
                .try_for_each(|edge| check_non_negative(*edge, field))
        }

        fn check_inset(inset: UiInset, field: &str) -> Result<(), String> {
            inset
                .0
                .iter()
                .try_for_each(|value| check_val(*value, field))
        }

        fn check_color(color: UiColor, field: &str) -> Result<(), String> {
            if color.0.iter().all(|channel| channel.is_finite()) {
                Ok(())
            } else {
                Err(format!("{field}: color channels must be finite"))
            }
        }

        if let Some(basis) = self.basis {
            check_val(basis, "basis")?;
        }
        for (value, field) in [
            (self.width, "width"),
            (self.height, "height"),
            (self.minWidth, "minWidth"),
            (self.minHeight, "minHeight"),
            (self.maxWidth, "maxWidth"),
            (self.maxHeight, "maxHeight"),
        ] {
            if let Some(value) = value {
                check_val(value, field)?;
            }
        }
        if let Some(inset) = self.inset {
            check_inset(inset, "inset")?;
        }
        if let Some(padding) = self.padding {
            check_edges(padding, "padding")?;
        }
        if let Some(margin) = self.margin {
            check_edges(margin, "margin")?;
        }
        for (value, field) in [
            (self.gap, "gap"),
            (self.gapRow, "gapRow"),
            (self.gapColumn, "gapColumn"),
            (self.grow, "grow"),
            (self.shrink, "shrink"),
        ] {
            if let Some(value) = value {
                check_non_negative(value, field)?;
            }
        }
        if let Some(border_width) = self.borderWidth {
            check_at_most(border_width, MAX_BORDER_WIDTH, "borderWidth")?;
        }
        if let Some(radius) = self.radius {
            check_at_most(radius, MAX_RADIUS, "radius")?;
        }
        if let Some(bg) = self.bg {
            check_color(bg, "bg")?;
        }
        if let Some(border) = self.border {
            check_color(border, "border")?;
        }
        if let Some(px) = self.px {
            check_finite(px, "px")?;
            if !(1.0..=512.0).contains(&px) {
                return Err("px: a font size must be between 1 and 512".to_owned());
            }
        }
        if let Some(color) = self.color {
            check_color(color, "color")?;
        }
        if let Some(line_height) = self.lineHeight {
            check_finite(line_height, "lineHeight")?;
            if !(0.5..=4.0).contains(&line_height) {
                return Err("lineHeight: must be between 0.5 and 4".to_owned());
            }
        }
        for (name, state) in [("hover", self.hover), ("active", self.active)] {
            let Some(state) = state else {
                continue;
            };
            // A bad state patch is normally dropped by `take_invalid_states`
            // before this check; one that reaches here is still refused whole.
            if let Some(problem) = state.problem {
                return Err(format!("{name}: {}", state_problem_reason(problem)));
            }
            if let Some(bg) = state.bg {
                check_color(bg, &format!("{name} bg"))?;
            }
            if let Some(border) = state.border {
                check_color(border, &format!("{name} border"))?;
            }
            if let Some(color) = state.color {
                check_color(color, &format!("{name} color"))?;
            }
            if let Some(radius) = state.radius {
                check_at_most(radius, MAX_RADIUS, &format!("{name} radius"))?;
            }
        }

        let has_text_fields = self.px.is_some()
            || self.color.is_some()
            || self.lineHeight.is_some()
            || self.textAlign.is_some();
        let has_container_fields = self.direction.is_some()
            || self.justify.is_some()
            || self.align.is_some()
            || self.alignContent.is_some()
            || self.gap.is_some()
            || self.gapRow.is_some()
            || self.gapColumn.is_some();
        if self.overflow == Some(UiOverflow::Scroll) && kind != UiKind::Panel {
            return Err("overflow: scroll belongs to a panel".to_owned());
        }
        match kind {
            UiKind::Panel => {
                if has_text_fields {
                    return Err("px, color, lineHeight and textAlign belong to a label".to_owned());
                }
            }
            UiKind::Label => {
                if has_container_fields {
                    return Err(
                        "direction, justify, align, alignContent and gap belong to a panel"
                            .to_owned(),
                    );
                }
            }
            UiKind::Image => {
                if has_text_fields {
                    return Err("px, color, lineHeight and textAlign belong to a label".to_owned());
                }
                if has_container_fields {
                    return Err(
                        "direction, justify, align, alignContent and gap belong to a panel"
                            .to_owned(),
                    );
                }
                if self.wrap.is_some() {
                    return Err("wrap belongs to a panel or a label".to_owned());
                }
            }
        }
        Ok(())
    }

    pub fn shown(&self) -> bool {
        self.display.unwrap_or_default() != UiDisplay::Hidden
    }

    pub fn clips_children(&self) -> bool {
        matches!(
            self.overflow.unwrap_or_default(),
            UiOverflow::Hidden | UiOverflow::Scroll
        )
    }

    /// Whether a wheel over this node scrolls its children.
    pub fn scrolls(&self) -> bool {
        self.overflow.unwrap_or_default() == UiOverflow::Scroll
    }

    pub fn bg(&self) -> UiColor {
        self.bg.unwrap_or(UiColor::CLEAR)
    }

    pub fn border_color(&self) -> UiColor {
        self.border.unwrap_or(UiColor::CLEAR)
    }

    pub fn border_width(&self) -> f32 {
        self.borderWidth.unwrap_or(0.0)
    }

    pub fn radius(&self) -> f32 {
        self.radius.unwrap_or(0.0)
    }

    pub fn text_px(&self) -> f32 {
        self.px.unwrap_or(DEFAULT_TEXT_PX)
    }

    pub fn text_color(&self) -> UiColor {
        self.color.unwrap_or(UiColor::WHITE)
    }

    pub fn line_height(&self) -> f32 {
        self.lineHeight.unwrap_or(DEFAULT_LINE_HEIGHT)
    }

    pub fn text_align(&self) -> UiTextAlign {
        self.textAlign.unwrap_or_default()
    }

    pub fn wraps_text(&self) -> bool {
        self.wrap.unwrap_or(false)
    }
}

/// The JSON of one `engine.ui` add: the node's style and what it paints.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiNodeAdd {
    #[serde(default)]
    pub style: UiStylePatch,
    /// Makes the node a label.
    #[serde(default)]
    pub text: Option<UiContent>,
    /// Makes the node an image node.
    #[serde(default)]
    pub image: Option<UiImage>,
}

impl UiNodeAdd {
    /// What the payload asks for; text and an image together ask for nothing.
    pub fn kind(&self) -> Result<UiKind, String> {
        match (&self.text, &self.image) {
            (Some(_), Some(_)) => Err("a node takes text or an image, not both".to_owned()),
            (Some(_), None) => Ok(UiKind::Label),
            (None, Some(_)) => Ok(UiKind::Image),
            (None, None) => Ok(UiKind::Panel),
        }
    }
}
