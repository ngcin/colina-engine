//! Host-side text display state: the glyph page, the labels and their quads.
//!
//! Labels are host display data, not world data: they live beside the
//! simulation (like the selection), survive world swaps and play sessions, and
//! never enter the ECS, the scene file or a state hash. Every frame lays the
//! labels out against the glyph page and hands the quads to the renderer; the
//! page uploads only when a glyph was added.

use std::collections::BTreeMap;

use colina_engine::{TextCols, TextQuad};
use colina_text::{layout_line, FaceId, Faces, GlyphAtlas};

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
    labels: BTreeMap<u32, Label>,
    next_label: u32,
    /// Flattened quads of the last [`Self::prepare`], reused every frame.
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
}

/// Most errors kept for the report; older ones are dropped.
const MAX_ERRORS: usize = 8;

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
            labels: BTreeMap::new(),
            next_label: 1,
            quads: Vec::new(),
            uploaded: Vec::new(),
            errors: Vec::new(),
            skipped: 0,
        }
    }

    /// Admit one font's bytes; returns the face number labels name.
    pub fn load_font(&mut self, bytes: &[u8]) -> Result<u32, String> {
        self.faces
            .add_face(bytes)
            .map(|face| face.index())
            .map_err(|error| format!("font rejected: {error}"))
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

    /// Replace a label's text. A missing id is an error, not a silent no-op.
    pub fn set_label_text(&mut self, id: u32, text: String) -> Result<(), String> {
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

    /// Lay every label out and upload every page that changed. The upload
    /// closure is the host's renderer call, one page at a time; labels that
    /// fail to lay out are reported and skipped, the rest still draw. `errors`
    /// describes this frame's failures only; `skipped` stays the atlas's
    /// running count.
    pub fn prepare(
        &mut self,
        mut upload: impl FnMut(u32, u32, u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.quads.clear();
        self.skipped = 0;
        self.errors.clear();
        // Page usage is per frame: a page touched below is safe from eviction
        // until the next prepare.
        self.atlas.begin_frame();
        // Nothing to draw and no page yet: a host that never shows text never
        // pays for a glyph page (and play accounting never sees one appear).
        if self.labels.is_empty() && !self.has_page() {
            return Ok(());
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
                Ok(layout) => quads.extend_from_slice(&layout.quads),
                Err(error) => record_error(errors, format!("label {id}: {error}")),
            }
        }
        self.skipped = u32::try_from(self.atlas.skipped()).unwrap_or(u32::MAX);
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

    /// The quads [`Self::prepare`] laid out, for the frame's text run.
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

/// Keep the newest [`MAX_ERRORS`] messages; older ones drop.
fn record_error(errors: &mut Vec<String>, message: String) {
    if errors.len() >= MAX_ERRORS {
        errors.remove(0);
    }
    errors.push(message);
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
/// count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextCounts {
    pub faces: u32,
    pub labels: u32,
    pub quads: u32,
    pub glyphs: u32,
    pub skipped: u32,
    pub pages: u32,
    pub atlas: Option<(u32, u32)>,
    pub errors: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const FONT: &[u8] = include_bytes!("../../colina-text/tests/fonts/Latin-subset.ttf");

    fn state_with_font() -> (TextState, u32) {
        let mut state = TextState::new();
        let face = state.load_font(FONT).expect("the fixture font loads");
        (state, face)
    }

    #[test]
    fn a_font_alone_creates_no_page() {
        let (mut state, _face) = state_with_font();
        let mut uploads = 0;
        state
            .prepare(|_, _, _, _| {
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
        state
            .prepare(|page, width, height, rgba| {
                uploads += 1;
                assert_eq!(page, 0, "the first page is uploaded first");
                assert_eq!(rgba.len(), (width * height * 4) as usize);
                Ok(())
            })
            .expect("the page uploads");
        assert_eq!(uploads, 1);
        assert!(state.has_page());
        assert_eq!(state.counts().quads, 2, "both letters lay out");
        state
            .prepare(|_, _, _, _| {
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
        state
            .prepare(|page, width, height, rgba| {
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
        let error = state
            .prepare(|_, _, _, _| Err("no device".to_owned()))
            .expect_err("the upload failure reaches the host");
        assert_eq!(error, "no device");
        assert_eq!(state.counts().labels, 1, "the label survives");
        assert!(!state.has_page());
        let mut uploads = 0;
        state
            .prepare(|_, _, _, _| {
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
        state.prepare(|_, _, _, _| Ok(())).expect("an idle frame");
        assert!(
            state.counts().errors.is_empty(),
            "a new frame clears the previous frame's errors"
        );
    }
}
