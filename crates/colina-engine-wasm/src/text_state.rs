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
    /// Whether the renderer holds a page. Once true it stays true: a grown
    /// page replaces the textures in place.
    uploaded: bool,
    /// Last layout errors, newest last, bounded so a broken label cannot grow
    /// the list without bound.
    errors: Vec<String>,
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
            uploaded: false,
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

    /// Lay every label out and upload the page if a glyph was added. The
    /// upload closure is the host's renderer call; labels that fail to lay out
    /// are reported and skipped, the rest still draw.
    pub fn prepare(
        &mut self,
        upload: impl FnOnce(u32, u32, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.quads.clear();
        self.skipped = 0;
        // Nothing to draw and no page yet: a host that never shows text never
        // pays for a glyph page (and play accounting never sees one appear).
        if self.labels.is_empty() && !self.uploaded {
            return Ok(());
        }
        // Take the labels out while laying out: the faces and the page are
        // borrowed mutably in the same loop.
        let labels = std::mem::take(&mut self.labels);
        for (&id, label) in &labels {
            match layout_line(
                &mut self.faces,
                &mut self.atlas,
                label.face,
                &label.text,
                label.px,
                label.tint,
                (label.x, label.y),
            ) {
                Ok(layout) => self.quads.extend_from_slice(&layout.quads),
                Err(error) => self.record_error(format!("label {id}: {error}")),
            }
        }
        self.labels = labels;
        self.skipped = u32::try_from(self.atlas.skipped()).unwrap_or(u32::MAX);
        if self.atlas.dirty() || !self.uploaded {
            let (width, height) = self.atlas.size();
            upload(width, height, self.atlas.pixels())?;
            self.atlas.clear_dirty();
            self.uploaded = true;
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
        self.uploaded
    }

    /// Counts for host UI and the gates; the report shape is the host's.
    pub fn counts(&self) -> TextCounts {
        TextCounts {
            faces: self.faces.len() as u32,
            labels: self.labels.len() as u32,
            quads: self.quads.len() as u32,
            glyphs: u32::try_from(self.atlas.rasterized()).unwrap_or(u32::MAX),
            skipped: self.skipped,
            atlas: self.uploaded.then(|| self.atlas.size()),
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

    fn record_error(&mut self, message: String) {
        if self.errors.len() >= MAX_ERRORS {
            self.errors.remove(0);
        }
        self.errors.push(message);
    }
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

/// What the host reports about text: counts are JS numbers, `atlas` the
/// uploaded page size once the renderer holds one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextCounts {
    pub faces: u32,
    pub labels: u32,
    pub quads: u32,
    pub glyphs: u32,
    pub skipped: u32,
    pub atlas: Option<(u32, u32)>,
    pub errors: Vec<String>,
}
