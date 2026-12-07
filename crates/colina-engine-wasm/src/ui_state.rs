//! Host-side panel-layer state: the node tree a script drives through
//! `engine.ui.*`, its layout and its quads.
//!
//! The tree is host display data like the text labels: it lives beside the
//! simulation, belongs to one script context, and never enters the ECS, a
//! scene file, a save or a state hash. Every frame the host applies the
//! commands the script queued, lays the tree out when it is dirty and
//! repaints its quads — every frame, so the glyph pages its labels use stay
//! touched and are not recycled out from under them.
//!
//! Fail-soft: a command the script got wrong — a payload that does not parse,
//! an id nothing answers for, a style the tree refuses — is recorded and
//! skipped, and the rest of the batch still applies.

use serde::de::DeserializeOwned;

use colina_engine::{UiCols, UiCommand, UiEdit, UiOp, UiQuad, UiTexture};
use colina_ui::{
    PaintQuad, PaintTexture, UiContent, UiCounts, UiImage, UiImageRef, UiNode, UiNodeAdd,
    UiStylePatch, UiText, UiTree,
};

/// Most command errors kept for the report; the tree keeps its own.
const MAX_ERRORS: usize = 8;

/// Smallest and largest scale a host may set: physical pixels per logical one.
const SCALE_RANGE: (f64, f64) = (0.25, 4.0);

/// The panel layer of one script context.
pub struct UiState {
    tree: UiTree,
    /// The last paint, in the host's draw format.
    quads: Vec<UiQuad>,
    /// Physical pixels per logical pixel.
    scale: f32,
    /// Commands applied, and refused or dropped, since the tree was last reset.
    applied: u64,
    refused: u64,
    /// Why commands this side could not hand to the tree, newest last.
    errors: Vec<String>,
    /// The last paint as the tree produced it.
    paint: Vec<PaintQuad>,
}

impl Default for UiState {
    fn default() -> Self {
        Self::new()
    }
}

impl UiState {
    pub fn new() -> Self {
        Self {
            tree: UiTree::new(),
            quads: Vec::new(),
            scale: 1.0,
            applied: 0,
            refused: 0,
            errors: Vec::new(),
            paint: Vec::new(),
        }
    }

    /// Empty the tree: a new script context starts without any node.
    pub fn reset(&mut self) {
        *self = Self {
            scale: self.scale,
            ..Self::new()
        };
    }

    /// Physical pixels per logical pixel. A value outside 0.25..=4 is
    /// ignored: the last valid one stays.
    pub fn set_scale(&mut self, scale: f64) {
        if scale.is_finite() && (SCALE_RANGE.0..=SCALE_RANGE.1).contains(&scale) {
            self.scale = scale as f32;
        }
    }

    /// Apply the commands a script queued, in order, and keep the tree's
    /// viewport — the surface in logical pixels — in step with the surface.
    pub fn apply(&mut self, commands: Vec<UiCommand>, dropped: u64, viewport: (f32, f32)) {
        self.refused += dropped;
        for command in commands {
            let outcome = match command.op {
                UiOp::Add { id, parent } => self
                    .parsed::<UiNodeAdd>(&command, "add", id)
                    .and_then(|add| self.tree.add(UiNode(id), UiNode(parent), add)),
                UiOp::Edit { edit, id } => match edit {
                    UiEdit::Style => self
                        .parsed::<UiStylePatch>(&command, "patch", id)
                        .and_then(|patch| self.tree.set_style(UiNode(id), patch)),
                    UiEdit::Text => self
                        .parsed::<UiContent>(&command, "text", id)
                        .and_then(|text| self.tree.set_text(UiNode(id), text)),
                    UiEdit::Image => self
                        .parsed::<UiImage>(&command, "image", id)
                        .and_then(|image| self.tree.set_image(UiNode(id), image)),
                    // The tree answers `false` and keeps no reason of its own.
                    UiEdit::Remove => match self.tree.remove(UiNode(id)) {
                        true => Ok(()),
                        false => Err(self.kept("remove", id, "the node is not live")),
                    },
                },
            };
            match outcome {
                Ok(()) => self.applied += 1,
                Err(_) => self.refused += 1,
            }
        }
        self.tree.set_viewport(viewport.0, viewport.1);
    }

    /// Lay the tree out and repaint its quads for the frame.
    pub fn frame(
        &mut self,
        text: &mut impl UiText,
        images: &mut impl FnMut(&UiImage) -> Option<UiImageRef>,
    ) {
        self.tree.layout(text);
        self.paint.clear();
        self.tree.paint(self.scale, text, images, &mut self.paint);
        self.quads.clear();
        self.quads.extend(self.paint.iter().copied().map(host_quad));
    }

    /// The frame's quads in draw order; `None` when there is nothing to draw.
    pub fn cols(&self) -> Option<UiCols<'_>> {
        (!self.quads.is_empty()).then_some(UiCols { quads: &self.quads })
    }

    /// Where the last layout put a node: `x, y, width, height` in logical
    /// pixels from the viewport's top-left.
    pub fn rect(&self, id: u32) -> Option<[f32; 4]> {
        self.tree.rect(UiNode(id))
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn counts(&self) -> UiCounts {
        self.tree.counts()
    }

    /// Commands applied, and refused or dropped, since the last reset.
    pub fn commands(&self) -> (u64, u64) {
        (self.applied, self.refused)
    }

    /// Why commands or a frame failed: the reasons the tree kept, then the
    /// ones kept here for what never reached it; each list keeps its newest
    /// entries.
    pub fn errors(&self) -> Vec<String> {
        let mut errors = self.tree.errors().to_vec();
        errors.extend(self.errors.iter().cloned());
        errors
    }

    /// The command's payload as the type its operation reads. A payload
    /// that is missing or does not parse never reaches the tree, so its
    /// reason is kept here.
    fn parsed<T: DeserializeOwned>(
        &mut self,
        command: &UiCommand,
        what: &str,
        id: u32,
    ) -> Result<T, String> {
        command
            .payload
            .as_deref()
            .ok_or_else(|| "the command carries no payload".to_owned())
            .and_then(|payload| {
                serde_json::from_str::<T>(payload).map_err(|error| error.to_string())
            })
            .map_err(|error| self.kept(what, id, &error))
    }

    /// Keep a reason the tree does not hold, and hand it back as the error.
    fn kept(&mut self, what: &str, id: u32, error: &str) -> String {
        let message = format!("{what} node {id}: {error}");
        if self.errors.len() >= MAX_ERRORS {
            self.errors.remove(0);
        }
        self.errors.push(message.clone());
        message
    }
}

/// The tree's quad as the renderer draws it: the same fields, in the host's type.
fn host_quad(quad: PaintQuad) -> UiQuad {
    UiQuad {
        rect: quad.rect,
        clip: quad.clip,
        fill: quad.fill,
        border: quad.border,
        radius: quad.radius,
        border_width: quad.border_width,
        texture: match quad.texture {
            PaintTexture::White => UiTexture::White,
            PaintTexture::Image { slot, uv } => UiTexture::Image { slot, uv },
            PaintTexture::Glyph { page, texels } => UiTexture::Glyph { page, texels },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_ui::{IconBox, UiSpan, UiTextOut, UiTextSize, UiTextSpec};

    /// A text stack that answers with fixed sizes — one square glyph per
    /// label and one box per icon span — so the plumbing is what is tested.
    #[derive(Default)]
    struct FakeText {
        fail: bool,
    }

    impl UiText for FakeText {
        fn measure(
            &mut self,
            text: &UiTextSpec<'_>,
            max_width: Option<f32>,
        ) -> Result<UiTextSize, String> {
            if self.fail {
                return Err("no font face is loaded; load a font first".to_owned());
            }
            // One em per character and per icon; text given a width wraps to
            // exactly two lines.
            let ems: f32 = text
                .spans
                .iter()
                .map(|span| match span {
                    UiSpan::Text { text: run, .. } => run.chars().count() as f32,
                    UiSpan::Icon { size, .. } => size / text.px,
                })
                .sum();
            let lines = if max_width.is_some() { 2.0 } else { 1.0 };
            Ok(UiTextSize {
                width: ems * text.px / lines,
                height: lines * text.px * text.line_height,
            })
        }

        fn paint(
            &mut self,
            text: &UiTextSpec<'_>,
            _max_width: Option<f32>,
            origin: (f32, f32),
            scale: f32,
            out: UiTextOut<'_>,
        ) -> Result<(), String> {
            if self.fail {
                return Err("no font face is loaded; load a font first".to_owned());
            }
            let size = text.px * scale;
            out.glyphs.push(PaintQuad {
                rect: [origin.0, origin.1, origin.0 + size, origin.1 + size],
                clip: [0.0; 4],
                fill: [1.0; 4],
                border: [0.0; 4],
                radius: -1.0,
                border_width: 0.0,
                texture: PaintTexture::Glyph {
                    page: 0,
                    texels: [0.0, 0.0, 4.0, 4.0],
                },
            });
            let mut x = origin.0 + size;
            for (index, span) in text.spans.iter().enumerate() {
                if let UiSpan::Icon { size, .. } = span {
                    let side = size * scale;
                    out.icons.push(IconBox {
                        rect: [x, origin.1, x + side, origin.1 + side],
                        span: index,
                    });
                    x += side;
                }
            }
            Ok(())
        }
    }

    fn add(id: u32, parent: u32, payload: &str) -> UiCommand {
        UiCommand {
            op: UiOp::Add { id, parent },
            payload: Some(payload.to_owned()),
        }
    }

    fn edit(edit: UiEdit, id: u32, payload: Option<&str>) -> UiCommand {
        UiCommand {
            op: UiOp::Edit { edit, id },
            payload: payload.map(str::to_owned),
        }
    }

    fn no_images(_: &UiImage) -> Option<UiImageRef> {
        None
    }

    fn frame(ui: &mut UiState, text: &mut FakeText) {
        ui.frame(text, &mut no_images);
    }

    #[test]
    fn commands_reach_the_tree_and_a_bad_one_costs_only_itself() {
        let mut ui = UiState::new();
        ui.apply(
            vec![
                add(1, 0, r#"{"style":{"width":200,"height":100}}"#),
                add(2, 1, r#"{"style":{"grow":1},"text":"HP"}"#),
                // Not JSON; an unknown field; an id nothing answers for; the
                // root; text on a panel.
                add(3, 1, "{not json"),
                add(4, 1, r##"{"style":{"bgg":"#FFFFFF"}}"##),
                edit(UiEdit::Style, 99, Some(r##"{"bg":"#FFFFFF"}"##)),
                edit(UiEdit::Style, 0, None),
                edit(UiEdit::Text, 1, Some(r#""not a label""#)),
                edit(UiEdit::Style, 2, Some(r#"{"px":18}"#)),
                edit(UiEdit::Remove, 2, None),
                // Removing what is already gone is refused like any bad id.
                edit(UiEdit::Remove, 2, None),
            ],
            0,
            (1280.0, 720.0),
        );
        assert_eq!(
            ui.commands(),
            (4, 6),
            "two adds, a patch and the removal applied; the rest refused"
        );
        let errors = ui.errors();
        assert_eq!(errors.len(), 6, "{errors:?}");
        // The tree's reasons come first, then what never reached the tree.
        assert!(errors[0].contains("node 99"), "{errors:?}");
        assert!(errors[1].contains("not a label"), "{errors:?}");
        assert!(errors[2].contains("add node 3"), "{errors:?}");
        assert!(errors[3].contains("bgg"), "{errors:?}");
        assert!(errors[4].contains("patch node 0"), "{errors:?}");
        assert!(
            errors[5].contains("remove node 2: the node is not live"),
            "{errors:?}"
        );
        let counts = ui.counts();
        assert_eq!((counts.nodes, counts.labels, counts.panels), (1, 0, 1));
        assert_eq!(ui.rect(2), None, "the removed label is gone");
    }

    #[test]
    fn a_frame_turns_the_tree_into_host_quads_at_the_scale() {
        let mut ui = UiState::new();
        ui.apply(
            vec![
                add(
                    1,
                    0,
                    r##"{"style":{"width":200,"height":100,"bg":"#808080","radius":6}}"##,
                ),
                add(
                    2,
                    1,
                    r#"{"style":{"width":100},"text":[{"t":"A"},{"icon":"abc","size":10},{"t":"B"}]}"#,
                ),
                add(
                    3,
                    1,
                    r#"{"style":{"width":50,"height":50},"image":{"asset":"def","region":1}}"#,
                ),
            ],
            0,
            (1280.0, 720.0),
        );
        assert_eq!(ui.commands(), (3, 0), "{:?}", ui.errors());
        ui.set_scale(2.0);
        assert_eq!(ui.scale(), 2.0);
        ui.set_scale(f64::NAN);
        ui.set_scale(0.0);
        ui.set_scale(9.0);
        assert_eq!(ui.scale(), 2.0, "a scale out of range keeps the last one");
        let mut text = FakeText::default();
        ui.frame(&mut text, &mut |_: &UiImage| {
            Some(UiImageRef {
                slot: 7,
                uv: [0.5, 0.0, 1.0, 0.5],
            })
        });
        let quads = ui.cols().expect("the tree painted").quads;
        assert!(
            quads
                .iter()
                .any(|quad| quad.radius >= 0.0 && quad.texture == UiTexture::White),
            "the panel paints its fill: {quads:?}"
        );
        let image = UiTexture::Image {
            slot: 7,
            uv: [0.5, 0.0, 1.0, 0.5],
        };
        assert_eq!(
            quads.iter().filter(|quad| quad.texture == image).count(),
            2,
            "the icon and the image node paint through the resolver: {quads:?}"
        );
        let glyph = UiTexture::Glyph {
            page: 0,
            texels: [0.0, 0.0, 4.0, 4.0],
        };
        assert!(
            quads.iter().any(|quad| quad.texture == glyph),
            "the label paints its glyphs: {quads:?}"
        );
        assert_eq!(
            ui.rect(1).expect("the panel was laid out"),
            [0.0, 0.0, 200.0, 100.0],
            "rects stay in logical pixels"
        );
        assert_eq!(ui.counts().quads, quads.len());
    }

    #[test]
    fn reset_empties_everything_but_the_scale_and_drops_are_counted() {
        let mut ui = UiState::new();
        ui.set_scale(2.0);
        ui.apply(vec![add(1, 0, r#"{"style":{}}"#)], 3, (1280.0, 720.0));
        assert_eq!(
            ui.commands(),
            (1, 3),
            "what the queue dropped is refused here"
        );
        assert_eq!(ui.counts().nodes, 1);
        ui.reset();
        assert_eq!(ui.scale(), 2.0);
        assert_eq!(ui.counts().nodes, 0);
        assert!(ui.cols().is_none(), "a reset state paints nothing");
        assert_eq!(ui.commands(), (0, 0));
        assert!(ui.errors().is_empty());
    }

    #[test]
    fn a_text_stack_failure_is_reported_and_does_not_stop_the_frame() {
        let mut ui = UiState::new();
        ui.apply(
            vec![add(1, 0, r#"{"style":{},"text":"HP"}"#)],
            0,
            (1280.0, 720.0),
        );
        assert_eq!(ui.commands(), (1, 0), "{:?}", ui.errors());
        let mut text = FakeText { fail: true };
        frame(&mut ui, &mut text);
        let errors = ui.errors();
        assert!(
            errors.iter().any(|error| error.contains("font")),
            "the frame reports why the label did not lay out: {errors:?}"
        );
        assert_eq!(ui.counts().labels, 1, "the label itself stays");
    }

    #[test]
    fn wrapped_text_is_measured_against_the_width_it_is_given() {
        let mut ui = UiState::new();
        ui.apply(
            vec![
                add(1, 0, r#"{"style":{"width":120},"text":"AAAA"}"#),
                add(2, 0, r#"{"style":{"width":120,"wrap":true},"text":"AAAA"}"#),
            ],
            0,
            (1280.0, 720.0),
        );
        frame(&mut ui, &mut FakeText::default());
        let [_, _, _, one_line] = ui.rect(1).unwrap();
        let [_, _, _, two_lines] = ui.rect(2).unwrap();
        assert!(
            two_lines > one_line,
            "wrapped text takes more than one line: {two_lines} vs {one_line}"
        );
    }
}
