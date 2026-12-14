//! Host-side text display state: the glyph pages, the labels and their quads.
//!
//! Labels are host display data, not world data: they live beside the
//! simulation (like the selection), survive world swaps and play sessions, and
//! never enter the ECS, the scene file or a state hash.
//!
//! A frame runs in three steps, so the panel layer can sit inside it: every
//! frame marks the pages unused ([`TextState::begin_frame`]), the world labels
//! are laid out ([`TextState::layout_world`]), and — between that and
//! [`TextState::finish`] — the panel layer paints its own labels through
//! [`UiText`] against the same faces and pages. `finish` then uploads every
//! page that changed, so a page is uploaded only when a glyph was added.
//!
//! The first face a host loads is the default: the one a panel-layer label
//! uses when nothing names a font.

use std::collections::BTreeMap;

use colina_engine::{TextCols, TextQuad, MAX_LABEL_TEXT_BYTES};
use colina_fx::{FloatTexts, FLOAT_PX};
use colina_text::{
    layout_line, layout_rich, measure_rich, Align, FaceId, Faces, GlyphAtlas, RichLayout, RichSpan,
    RichStyle,
};
use colina_ui::{
    IconBox, PaintQuad, PaintTexture, UiText, UiTextAlign, UiTextOut, UiTextSize, UiTextSpec,
};

/// One label: its face, text, world origin, pixel size and linear tint.
#[derive(Clone, Debug)]
struct Label {
    face: FaceId,
    text: String,
    x: f32,
    y: f32,
    px: f32,
    tint: [f32; 4],
}

/// Everything the host knows about text, as one value.
pub struct TextState {
    faces: Faces,
    atlas: GlyphAtlas,
    /// The first face admitted: what a panel-layer label uses by default.
    default_face: Option<FaceId>,
    labels: BTreeMap<u32, Label>,
    next_label: u32,
    /// Flattened quads of the last [`Self::layout_world`], reused every frame.
    quads: Vec<TextQuad>,
    /// Which pages the renderer holds. A page that grows or is recycled keeps
    /// its index and is replaced in place.
    uploaded: Vec<bool>,
    /// Last frame's layout errors, newest last, bounded so a broken label
    /// cannot grow the list without bound.
    errors: Vec<String>,
    /// Glyphs the page has skipped since the process started (a cache key it
    /// was asked for and could not place); a running count, not this frame's.
    skipped: u32,
    /// Code points this frame's layouts shaped without a glyph, in appearance
    /// order and without repeats; cleared by [`Self::begin_frame`].
    missing: Vec<u32>,
    /// The last panel-layer label the text stack laid out, reused every call.
    rich: RichLayout,
}

/// Most errors kept for the report; older ones are dropped.
const MAX_ERRORS: usize = 8;

/// Most missing code points kept for the report; later ones are dropped.
const MAX_MISSING_GLYPHS: usize = 16;

impl Default for TextState {
    fn default() -> Self {
        Self::new()
    }
}

impl TextState {
    pub fn new() -> Self {
        Self {
            faces: Faces::new(),
            atlas: GlyphAtlas::new(),
            default_face: None,
            labels: BTreeMap::new(),
            next_label: 1,
            quads: Vec::new(),
            uploaded: Vec::new(),
            errors: Vec::new(),
            skipped: 0,
            missing: Vec::new(),
            rich: RichLayout::default(),
        }
    }

    /// Admit one font's bytes; returns the face number labels name. The first
    /// face admitted is the panel layer's default.
    pub fn load_font(&mut self, bytes: &[u8]) -> Result<u32, String> {
        let face = self
            .faces
            .add_face(bytes)
            .map(|face| face.index())
            .map_err(|error| format!("font rejected: {error}"))?;
        if self.default_face.is_none() {
            self.default_face = Some(FaceId::from_index(face));
        }
        Ok(face)
    }

    /// Add one label; `px` is pixels per world unit.
    pub fn add_label(
        &mut self,
        face: u32,
        text: String,
        x: f32,
        y: f32,
        px: f32,
    ) -> Result<u32, String> {
        check_text(&text)?;
        let face = self.require_face(face)?;
        check_point(x, y)?;
        check_px(px)?;
        let id = self.next_label;
        self.next_label = self.next_label.saturating_add(1);
        self.labels.insert(
            id,
            Label {
                face,
                text,
                x,
                y,
                px,
                tint: [1.0, 1.0, 1.0, 1.0],
            },
        );
        Ok(id)
    }

    /// Replace a label's text. A missing id is an error, not a silent no-op;
    /// text over the project cap is refused and keeps the old text.
    pub fn set_label_text(&mut self, id: u32, text: String) -> Result<(), String> {
        check_text(&text)?;
        self.label_mut(id)?.text = text;
        Ok(())
    }

    /// Move a label's world origin.
    pub fn set_label_position(&mut self, id: u32, x: f32, y: f32) -> Result<(), String> {
        check_point(x, y)?;
        let label = self.label_mut(id)?;
        label.x = x;
        label.y = y;
        Ok(())
    }

    /// Change a label's pixel size (1..=512, like the text stack).
    pub fn set_label_size(&mut self, id: u32, px: f32) -> Result<(), String> {
        let label = self.label_mut(id)?;
        check_px(px)?;
        label.px = px;
        Ok(())
    }

    /// Linear RGBA tint multiplied into the glyph coverage.
    pub fn set_label_tint(&mut self, id: u32, tint: [f32; 4]) -> Result<(), String> {
        if tint.iter().any(|channel| !channel.is_finite()) {
            return Err("text tint must be finite".to_owned());
        }
        self.label_mut(id)?.tint = tint;
        Ok(())
    }

    pub fn remove_label(&mut self, id: u32) -> bool {
        self.labels.remove(&id).is_some()
    }

    pub fn clear_labels(&mut self) {
        self.labels.clear();
    }

    /// Start a frame: drop last frame's world quads and errors, and mark
    /// every glyph page unused — one touched again before the next frame is
    /// safe from recycling.
    pub fn begin_frame(&mut self) {
        self.quads.clear();
        self.errors.clear();
        self.missing.clear();
        self.atlas.begin_frame();
    }

    /// Lay every world label out against the glyph pages. A label that fails
    /// to lay out is reported and skipped; the rest still draw.
    pub fn layout_world(&mut self) {
        self.skipped = 0;
        if self.labels.is_empty() {
            return;
        }
        // Disjoint fields: the page and the shaping state are borrowed mutably
        // while the labels are read, and a panic during layout leaves the
        // labels where they are.
        let Self {
            faces,
            atlas,
            labels,
            quads,
            errors,
            missing,
            ..
        } = self;
        for (&id, label) in labels.iter() {
            match layout_line(
                faces,
                atlas,
                label.face,
                &label.text,
                label.px,
                label.tint,
                (label.x, label.y),
            ) {
                Ok(layout) => {
                    quads.extend_from_slice(&layout.quads);
                    merge_missing(missing, &layout.missing);
                }
                Err(error) => record_error(errors, format!("label {id}: {error}")),
            }
        }
        self.skipped = u32::try_from(self.atlas.skipped()).unwrap_or(u32::MAX);
    }

    /// Lay every pending float out against the glyph pages with the default
    /// face at `FLOAT_PX` from the origin `(0, 0)`. The pool's generation is
    /// stamped from the atlas first, so glyphs cached before a page recycling
    /// count as pending again; without a face nothing is laid out.
    pub fn layout_floats(&mut self, floats: &mut FloatTexts) {
        floats.set_generation(self.atlas.evictions() as u32);
        let Some(face) = self.default_face else {
            return;
        };
        let Self { faces, atlas, .. } = self;
        for index in 0..floats.len() {
            if !floats.needs_layout(index) {
                continue;
            }
            let Some(text) = floats.text_at(index) else {
                continue;
            };
            if let Ok(layout) = layout_line(
                faces,
                atlas,
                face,
                text,
                FLOAT_PX,
                [1.0, 1.0, 1.0, 1.0],
                (0.0, 0.0),
            ) {
                floats.store_layout(index, &layout.quads);
            }
        }
    }

    /// Append the scale layer's float quads after the world labels, so one
    /// [`TextCols`] carries labels first and floats second.
    pub fn append_quads(&mut self, quads: &[TextQuad]) {
        self.quads.extend_from_slice(quads);
    }

    /// Upload every page that changed since the last call. The upload closure
    /// is the host's renderer call, one page at a time; a failed upload is its
    /// error, and the page is retried on the next frame.
    pub fn finish(
        &mut self,
        mut upload: impl FnMut(u32, u32, u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        // Nothing drew a glyph this frame and no page yet: a host that never
        // shows text never pays for a glyph page (and play accounting never
        // sees one appear).
        if !self.has_page() && !self.atlas.touched() {
            return Ok(());
        }
        let pages = self.atlas.page_count();
        if self.uploaded.len() < pages {
            self.uploaded.resize(pages, false);
        }
        for page in 0..pages {
            if self.uploaded[page] && !self.atlas.page_dirty(page) {
                continue;
            }
            let Some((width, height)) = self.atlas.page_size(page) else {
                continue;
            };
            let Some(rgba) = self.atlas.page_pixels(page) else {
                continue;
            };
            upload(page as u32, width, height, rgba)?;
            self.atlas.clear_page_dirty(page);
            self.uploaded[page] = true;
        }
        Ok(())
    }

    /// The quads [`Self::layout_world`] laid out, for the frame's text run.
    pub fn cols(&self) -> Option<TextCols<'_>> {
        (!self.quads.is_empty()).then_some(TextCols { quads: &self.quads })
    }

    /// Whether the renderer holds a page (play exit reconciles GPU counts
    /// against when this turned true).
    pub fn has_page(&self) -> bool {
        self.uploaded.iter().any(|uploaded| *uploaded)
    }

    /// Counts for host UI and the gates; the report shape is the host's.
    pub fn counts(&self) -> TextCounts {
        TextCounts {
            faces: self.faces.len() as u32,
            labels: self.labels.len() as u32,
            quads: self.quads.len() as u32,
            glyphs: u32::try_from(self.atlas.rasterized()).unwrap_or(u32::MAX),
            skipped: self.skipped,
            pages: self.uploaded.iter().filter(|uploaded| **uploaded).count() as u32,
            atlas: self
                .uploaded
                .first()
                .copied()
                .unwrap_or(false)
                .then(|| self.atlas.size()),
            missing: self.missing.clone(),
            errors: self.errors.clone(),
        }
    }

    fn require_face(&self, face: u32) -> Result<FaceId, String> {
        let id = FaceId::from_index(face);
        if self.faces.face(id).is_none() {
            return Err(format!("no font face {face}; load a font first"));
        }
        Ok(id)
    }

    fn label_mut(&mut self, id: u32) -> Result<&mut Label, String> {
        self.labels
            .get_mut(&id)
            .ok_or_else(|| format!("no text label {id}"))
    }
}

impl UiText for TextState {
    fn measure(
        &mut self,
        text: &UiTextSpec<'_>,
        max_width: Option<f32>,
    ) -> Result<UiTextSize, String> {
        let spans = rich_spans(text);
        let style = rich_style(text);
        let face = self.default_face.ok_or_else(no_font)?;
        let size = measure_rich(&mut self.faces, face, &spans, &style, max_width)?;
        Ok(UiTextSize {
            width: size.width,
            height: size.height,
        })
    }

    fn paint(
        &mut self,
        text: &UiTextSpec<'_>,
        max_width: Option<f32>,
        origin: (f32, f32),
        scale: f32,
        out: UiTextOut<'_>,
    ) -> Result<(), String> {
        let spans = rich_spans(text);
        let style = rich_style(text);
        let face = self.default_face.ok_or_else(no_font)?;
        // Disjoint fields: the shaping state and the page are borrowed while
        // the scratch is filled.
        let Self {
            faces,
            atlas,
            rich,
            missing,
            ..
        } = self;
        layout_rich(
            faces, atlas, face, &spans, &style, max_width, origin, scale, rich,
        )?;
        merge_missing(missing, &rich.missing);
        out.glyphs
            .extend(rich.glyphs.drain(..).map(|glyph| PaintQuad {
                rect: [glyph.x0, glyph.y0, glyph.x1, glyph.y1],
                clip: [0.0; 4],
                fill: glyph.color,
                border: [0.0; 4],
                radius: -1.0,
                border_width: 0.0,
                texture: PaintTexture::Glyph {
                    page: glyph.page,
                    texels: glyph.atlas,
                },
            }));
        out.icons.extend(rich.icons.drain(..).map(|icon| IconBox {
            rect: icon.rect,
            span: icon.span,
        }));
        Ok(())
    }
}

fn no_font() -> String {
    "no font face is loaded; load a font first".to_owned()
}

/// The label as the text stack names it: every span with its own size and
/// tint, or the label's.
fn rich_spans<'a>(text: &UiTextSpec<'a>) -> Vec<RichSpan<'a>> {
    text.spans
        .iter()
        .map(|span| match span {
            colina_ui::UiSpan::Text {
                text: run,
                px,
                color,
            } => RichSpan::Text {
                text: run,
                px: px.unwrap_or(text.px),
                color: color.map(|color| color.0).unwrap_or(text.color),
            },
            colina_ui::UiSpan::Icon { size, .. } => RichSpan::Icon { size: *size },
        })
        .collect()
}

fn rich_style(text: &UiTextSpec<'_>) -> RichStyle {
    RichStyle {
        line_height: text.line_height,
        align: match text.align {
            UiTextAlign::Start => Align::Start,
            UiTextAlign::Center => Align::Center,
            UiTextAlign::End => Align::End,
        },
    }
}

/// Keep the first [`MAX_MISSING_GLYPHS`] of `more` in `missing`, in
/// appearance order and without repeats.
fn merge_missing(missing: &mut Vec<u32>, more: &[u32]) {
    for &codepoint in more {
        if missing.len() >= MAX_MISSING_GLYPHS {
            break;
        }
        if !missing.contains(&codepoint) {
            missing.push(codepoint);
        }
    }
}

/// Keep the newest [`MAX_ERRORS`] messages; older ones drop.
fn record_error(errors: &mut Vec<String>, message: String) {
    if errors.len() >= MAX_ERRORS {
        errors.remove(0);
    }
    errors.push(message);
}

/// Refuse display text over the project cap before it can reach the atlas.
fn check_text(text: &str) -> Result<(), String> {
    if text.len() > MAX_LABEL_TEXT_BYTES {
        return Err(format!(
            "label text is {} bytes (limit {MAX_LABEL_TEXT_BYTES})",
            text.len()
        ));
    }
    Ok(())
}

fn check_point(x: f32, y: f32) -> Result<(), String> {
    if !x.is_finite() || !y.is_finite() {
        return Err("text position must be finite".to_owned());
    }
    Ok(())
}

fn check_px(px: f32) -> Result<(), String> {
    if !(px.is_finite() && (1.0..=512.0).contains(&px)) {
        return Err(format!(
            "text size must be 1..=512 pixels per unit, got {px}"
        ));
    }
    Ok(())
}

/// What the host reports about text: counts are JS numbers, `pages` how many
/// glyph pages the renderer holds, `atlas` page 0's size once it is uploaded,
/// `errors` this frame's layout failures, `skipped` the atlas's running skip
/// count, `missing` the code points shaped without a glyph this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextCounts {
    pub faces: u32,
    pub labels: u32,
    pub quads: u32,
    pub glyphs: u32,
    pub skipped: u32,
    pub pages: u32,
    pub atlas: Option<(u32, u32)>,
    pub missing: Vec<u32>,
    pub errors: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_ui::{UiColor, UiImage, UiSpan};

    const FONT: &[u8] = include_bytes!("../../colina-text/tests/fonts/Latin-subset.ttf");

    fn state_with_font() -> (TextState, u32) {
        let mut state = TextState::new();
        let face = state.load_font(FONT).expect("the fixture font loads");
        (state, face)
    }

    /// One frame of world text: the three steps in order, nothing between.
    fn frame(
        state: &mut TextState,
        upload: impl FnMut(u32, u32, u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        state.begin_frame();
        state.layout_world();
        state.finish(upload)
    }

    #[test]
    fn a_font_alone_creates_no_page() {
        let (mut state, _face) = state_with_font();
        let mut uploads = 0;
        frame(&mut state, |_, _, _, _| {
            uploads += 1;
            Ok(())
        })
        .expect("an idle frame is not an error");
        assert_eq!(uploads, 0, "no labels and no page: nothing to upload");
        assert!(!state.has_page());
    }

    #[test]
    fn a_label_uploads_the_page_once_and_a_clean_frame_repeats_nothing() {
        let (mut state, face) = state_with_font();
        state
            .add_label(face, "Hi".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        let mut uploads = 0;
        frame(&mut state, |page, width, height, rgba| {
            uploads += 1;
            assert_eq!(page, 0, "the first page is uploaded first");
            assert_eq!(rgba.len(), (width * height * 4) as usize);
            Ok(())
        })
        .expect("the page uploads");
        assert_eq!(uploads, 1);
        assert!(state.has_page());
        assert_eq!(state.counts().quads, 2, "both letters lay out");
        frame(&mut state, |_, _, _, _| {
            uploads += 1;
            Ok(())
        })
        .expect("an unchanged page needs no upload");
        assert_eq!(uploads, 1, "a clean page is not uploaded again");
    }

    #[test]
    fn a_full_page_opens_another_and_both_upload() {
        let (mut state, face) = state_with_font();
        // A 16-pixel page cannot hold the four distinct glyphs: the second
        // page opens and each page is uploaded once.
        state.atlas = GlyphAtlas::with_pages(2, 16);
        state
            .add_label(face, "Hi42".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        let mut uploads = Vec::new();
        frame(&mut state, |page, width, height, rgba| {
            uploads.push((page, width, height, rgba.len()));
            Ok(())
        })
        .expect("both pages upload");
        assert_eq!(state.counts().pages, 2, "the full page opened a second one");
        assert_eq!(uploads.len(), 2, "one upload per page");
        assert_eq!(uploads[0].0, 0);
        assert_eq!(uploads[1].0, 1);
        for (page, width, height, len) in uploads {
            assert!(page < 2);
            assert_eq!(len, (width * height * 4) as usize);
        }
    }

    #[test]
    fn a_failed_upload_keeps_the_labels_and_retries() {
        let (mut state, face) = state_with_font();
        state
            .add_label(face, "Hi".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        let error = frame(&mut state, |_, _, _, _| Err("no device".to_owned()))
            .expect_err("the upload failure reaches the host");
        assert_eq!(error, "no device");
        assert_eq!(state.counts().labels, 1, "the label survives");
        assert!(!state.has_page());
        let mut uploads = 0;
        frame(&mut state, |_, _, _, _| {
            uploads += 1;
            Ok(())
        })
        .expect("the retry uploads");
        assert_eq!(uploads, 1, "the page is uploaded on the next frame");
        assert!(state.has_page());
    }

    #[test]
    fn label_edits_validate_their_arguments() {
        let (mut state, face) = state_with_font();
        let id = state
            .add_label(face, "Hi".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        assert!(state.set_label_text(id, "Ho".to_owned()).is_ok());
        assert!(state.set_label_position(id, f32::NAN, 0.0).is_err());
        assert!(state.set_label_size(id, 0.0).is_err());
        assert!(state.set_label_size(id, 1024.0).is_err());
        assert!(state
            .set_label_tint(id, [1.0, f32::INFINITY, 0.0, 1.0])
            .is_err());
        assert_eq!(state.counts().labels, 1, "a rejected edit keeps the label");
        assert!(!state.remove_label(999), "an unknown id removes nothing");
        assert!(state.remove_label(id));
        assert_eq!(state.counts().labels, 0);
    }

    #[test]
    fn label_text_over_the_cap_is_refused_and_keeps_the_old_text() {
        let (mut state, face) = state_with_font();
        let at_cap = "x".repeat(MAX_LABEL_TEXT_BYTES);
        let cap_id = state
            .add_label(face, at_cap.clone(), 0.0, 0.0, 16.0)
            .expect("text exactly at the cap is accepted");
        assert!(check_text(&at_cap).is_ok());
        assert!(state.remove_label(cap_id));
        let over = "x".repeat(MAX_LABEL_TEXT_BYTES + 1);
        let error = state
            .add_label(face, over.clone(), 0.0, 0.0, 16.0)
            .expect_err("text over the cap is refused");
        assert!(error.contains("limit"), "{error}");
        assert_eq!(
            state.counts().labels,
            0,
            "a refused add keeps the label table"
        );

        let id = state
            .add_label(face, "Hi".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        assert!(state.set_label_text(id, over).is_err());
        frame(&mut state, |_, _, _, _| Ok(())).expect("the old text still lays out");
        assert_eq!(
            state.counts().quads,
            2,
            "the refused edit kept the old text"
        );
    }

    #[test]
    fn a_bad_face_or_point_is_refused_at_add() {
        let (mut state, _face) = state_with_font();
        assert!(state.add_label(9, "Hi".to_owned(), 0.0, 0.0, 16.0).is_err());
        assert!(state
            .add_label(0, "Hi".to_owned(), 0.0, f32::NAN, 16.0)
            .is_err());
        assert!(state.add_label(0, "Hi".to_owned(), 0.0, 0.0, 0.0).is_err());
        assert_eq!(state.counts().labels, 0);
    }

    #[test]
    fn errors_keep_the_newest_eight_and_clear_each_frame() {
        let mut state = TextState::new();
        let mut errors = Vec::new();
        for index in 0..10 {
            record_error(&mut errors, format!("error {index}"));
        }
        assert_eq!(errors.len(), MAX_ERRORS);
        assert_eq!(errors.first().map(String::as_str), Some("error 2"));
        assert_eq!(errors.last().map(String::as_str), Some("error 9"));
        state.errors = errors;
        frame(&mut state, |_, _, _, _| Ok(())).expect("an idle frame");
        assert!(
            state.counts().errors.is_empty(),
            "a new frame clears the previous frame's errors"
        );
    }

    #[test]
    fn a_world_label_reports_its_missing_code_points() {
        let (mut state, face) = state_with_font();
        state
            .add_label(face, "H中".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        frame(&mut state, |_, _, _, _| Ok(())).expect("the frame runs");
        assert_eq!(
            state.counts().missing,
            vec![0x4E2D],
            "the CJK code point has no glyph in the fixture"
        );
    }

    #[test]
    fn a_panel_label_adds_its_missing_code_points_once() {
        let (mut state, face) = state_with_font();
        state
            .add_label(face, "中".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        state.begin_frame();
        state.layout_world();
        let spans = [UiSpan::Text {
            text: "中".to_owned(),
            px: None,
            color: None,
        }];
        state
            .paint(
                &spec(&spans, 14.0),
                None,
                (0.0, 0.0),
                1.0,
                UiTextOut {
                    glyphs: &mut Vec::new(),
                    icons: &mut Vec::new(),
                },
            )
            .expect("the panel label paints");
        state
            .finish(|_, _, _, _| Ok(()))
            .expect("the frame finishes");
        assert_eq!(
            state.counts().missing,
            vec![0x4E2D],
            "the world and panel misses share one entry"
        );
    }

    #[test]
    fn missing_code_points_are_capped_at_sixteen_and_clear_each_frame() {
        let (mut state, face) = state_with_font();
        let text: String = (0x4E00u32..0x4E14).filter_map(char::from_u32).collect();
        state
            .add_label(face, text, 0.0, 0.0, 16.0)
            .expect("the label is valid");
        frame(&mut state, |_, _, _, _| Ok(())).expect("the frame runs");
        let expected: Vec<u32> = (0x4E00..0x4E10).collect();
        assert_eq!(
            state.counts().missing,
            expected,
            "twenty misses keep the first sixteen"
        );

        state.clear_labels();
        frame(&mut state, |_, _, _, _| Ok(())).expect("an empty frame runs");
        assert!(
            state.counts().missing.is_empty(),
            "a new frame starts without misses"
        );
    }

    fn spec<'a>(spans: &'a [UiSpan], px: f32) -> UiTextSpec<'a> {
        UiTextSpec {
            spans,
            px,
            color: [1.0; 4],
            line_height: 1.2,
            align: UiTextAlign::Start,
        }
    }

    #[test]
    fn a_panel_label_needs_a_font_and_takes_the_first_one_loaded() {
        let mut state = TextState::new();
        let plain = [UiSpan::Text {
            text: "Hi".to_owned(),
            px: None,
            color: None,
        }];
        let error = state
            .measure(&spec(&plain, 14.0), None)
            .expect_err("nothing can shape without a face");
        assert!(error.contains("font"), "{error}");
        assert!(state
            .paint(
                &spec(&plain, 14.0),
                None,
                (0.0, 0.0),
                1.0,
                UiTextOut {
                    glyphs: &mut Vec::new(),
                    icons: &mut Vec::new(),
                }
            )
            .is_err());

        state.load_font(FONT).expect("the fixture font loads");
        let size = state
            .measure(&spec(&plain, 14.0), None)
            .expect("the default face shapes the label");
        assert!(size.width > 0.0 && size.height > 0.0, "{size:?}");
    }

    #[test]
    fn a_panel_label_paints_glyph_quads_and_reports_its_icons() {
        let mut state = TextState::new();
        state.load_font(FONT).expect("the fixture font loads");
        let icon = UiImage {
            asset: "icon".to_owned(),
            region: 0,
            uv: None,
            slice: None,
            tint: UiColor::WHITE,
        };
        let spans = [
            UiSpan::Text {
                text: "Hi ".to_owned(),
                px: Some(14.0),
                color: Some(UiColor([1.0, 0.0, 0.0, 1.0])),
            },
            UiSpan::Icon {
                image: icon,
                size: 14.0,
            },
            UiSpan::Text {
                text: "42".to_owned(),
                px: Some(28.0),
                color: None,
            },
        ];
        let with_icon = state
            .measure(&spec(&spans, 14.0), None)
            .expect("the spans measure");
        let text_only = [spans[0].clone(), spans[2].clone()];
        let without = state
            .measure(&spec(&text_only, 14.0), None)
            .expect("the text measures");
        assert!(
            with_icon.width > without.width,
            "the icon reserves room on the line: {} vs {}",
            with_icon.width,
            without.width
        );

        let mut glyphs = Vec::new();
        let mut icons = Vec::new();
        state
            .paint(
                &spec(&spans, 14.0),
                None,
                (10.0, 20.0),
                2.0,
                UiTextOut {
                    glyphs: &mut glyphs,
                    icons: &mut icons,
                },
            )
            .expect("the spans paint");
        assert_eq!(glyphs.len(), 4, "H, i, 4 and 2 are inked");
        assert!(glyphs.iter().all(|quad| {
            quad.radius < 0.0
                && quad.clip == [0.0; 4]
                && matches!(quad.texture, PaintTexture::Glyph { .. })
                && quad.rect[0] >= 10.0
                && quad.rect[1] >= 20.0
        }));
        assert_eq!(
            glyphs[0].fill,
            [1.0, 0.0, 0.0, 1.0],
            "a span keeps its tint"
        );
        assert_eq!(
            glyphs[2].fill, [1.0; 4],
            "a span without one takes the label's"
        );
        assert!(
            glyphs[3].rect[3] - glyphs[3].rect[1] > glyphs[0].rect[3] - glyphs[0].rect[1],
            "the 28 px span rasterizes larger at the same scale"
        );
        assert_eq!(icons.len(), 1);
        assert_eq!(icons[0].span, 1, "the box names the icon span");
        let [x0, y0, x1, y1] = icons[0].rect;
        assert!(
            (x1 - x0 - 28.0).abs() < 1.0 && (y1 - y0 - 28.0).abs() < 1.0,
            "the box is 14 logical px, scaled by two: {:?}",
            icons[0].rect
        );
    }

    #[test]
    fn layout_floats_lays_numbers_out_with_the_default_face() {
        let (mut state, face) = state_with_font();
        state
            .add_label(face, "Hi".to_owned(), 0.0, 0.0, 16.0)
            .expect("the label is valid");
        let mut floats = FloatTexts::new(1);
        assert!(floats.push(10.0, 20.0, 7.0, 0));
        state.begin_frame();
        state.layout_world();
        let label_quads = state.counts().quads as usize;
        assert_eq!(label_quads, 2);
        state.layout_floats(&mut floats);
        assert_eq!(floats.pending_layout().count(), 0, "the face laid it out");
        let float_quads = floats.quads().len();
        assert!(float_quads > 0, "the digit produced glyph quads");
        state.append_quads(floats.quads());
        assert_eq!(state.counts().quads as usize, label_quads + float_quads);
        let cols = state.cols().expect("labels and floats share one run");
        assert_eq!(cols.quads.len(), label_quads + float_quads);
    }

    #[test]
    fn layout_floats_without_a_font_keeps_them_pending() {
        let mut state = TextState::new();
        let mut floats = FloatTexts::new(2);
        assert!(floats.push(10.0, 20.0, 7.0, 0));
        state.begin_frame();
        state.layout_floats(&mut floats);
        assert_eq!(
            floats.pending_layout().count(),
            1,
            "still waiting for a face"
        );
        assert!(floats.quads().is_empty(), "no glyphs without a face");
        state.append_quads(floats.quads());
        assert!(state.cols().is_none(), "nothing to draw yet");
    }

    #[test]
    fn layout_floats_relays_out_after_an_atlas_eviction() {
        let (mut state, face) = state_with_font();
        state.atlas = GlyphAtlas::with_pages(1, 16);
        let mut floats = FloatTexts::new(3);
        assert!(floats.push(10.0, 20.0, 7.0, 0));
        state.begin_frame();
        state.layout_floats(&mut floats);
        assert!(!floats.quads().is_empty(), "the first layout draws");
        let before = state.atlas.evictions();
        // Spend the single small page until the atlas recycles it.
        for px in 1..=256u32 {
            state.atlas.begin_frame();
            let _ = layout_line(
                &mut state.faces,
                &mut state.atlas,
                FaceId::from_index(face),
                "H",
                px as f32,
                [1.0; 4],
                (0.0, 0.0),
            );
        }
        assert!(
            state.atlas.evictions() > before,
            "the small page must recycle"
        );
        floats.set_generation(state.atlas.evictions() as u32);
        assert!(
            floats.quads().is_empty(),
            "glyphs from a recycled page are not drawn"
        );
        assert_eq!(floats.pending_layout().count(), 1);
        state.layout_floats(&mut floats);
        assert_eq!(floats.pending_layout().count(), 0, "laid out again");
        assert!(
            !floats.quads().is_empty(),
            "the double draws at the new generation"
        );
    }
}
