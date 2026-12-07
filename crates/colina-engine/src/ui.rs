//! UI draw data and script commands for the runtime panel layer.
//!
//! The panel layer — a retained tree a host lays out and paints as
//! screen-space quads over the world — is host display data. The engine core
//! knows two things about it and nothing more:
//!
//! - [`UiQuad`] / [`UiCols`]: what one quad needs to be drawn. Like
//!   [`TextQuad`](crate::TextQuad) it carries no font or GPU knowledge; the
//!   renderer draws the quads after the world and its text, on top of both.
//! - [`UiCommands`]: what a script asked for through `engine.ui.*`. Scripts
//!   never reach the tree (it belongs to the host), so every call becomes one
//!   command in a bounded queue that the host drains after the sim step.
//!
//! A command never enters the ECS, a scene, a save or the state digest: the
//! queue is a resource for ownership only, and a play session's world starts
//! with an empty one.

use std::collections::VecDeque;

use bevy_ecs::prelude::Resource;

/// Which texture a UI quad samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UiTexture {
    /// The built-in white texture: the quad is its fill and border colours.
    White,
    /// An asset texture slot and the normalized rectangle it samples.
    Image { slot: u32, uv: [f32; 4] },
    /// A host glyph page and the glyph's rectangle in it, in texels (`x0`,
    /// `y0`, `x1`, `y1`, top-left origin). Texels and not normalized: a page
    /// that grows only changes its size, so the renderer normalizes with the
    /// page it actually holds and no quad can go stale.
    Glyph { page: u32, texels: [f32; 4] },
}

/// One UI quad in surface pixels (top-left origin, y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiQuad {
    /// The quad on the surface: `x0, y0, x1, y1`.
    pub rect: [f32; 4],
    /// Pixels outside this rectangle are discarded: the node's own padding
    /// box intersected with every ancestor's. A quad is never clipped by its
    /// own rounded corners.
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
    pub texture: UiTexture,
}

/// One frame's UI quads, in draw order (later quads on top). An empty slice
/// draws no UI; the textures it names are uploaded through the renderer.
#[derive(Clone, Copy)]
pub struct UiCols<'a> {
    pub quads: &'a [UiQuad],
}

/// One edit of a node a script already added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiEdit {
    /// Merge a style patch into the node's style.
    Style,
    /// Replace a label's content.
    Text,
    /// Replace an image node's image.
    Image,
    /// Remove the node and its subtree.
    Remove,
}

/// What one `engine.ui.*` call asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UiOp {
    /// Add a node, with the id the queue assigned, under `parent` (0 is the
    /// implicit root). The payload says what the node is: text makes a label,
    /// an image makes an image node, neither makes a panel.
    Add { id: u32, parent: u32 },
    /// Edit the node `id`.
    Edit { edit: UiEdit, id: u32 },
}

/// One queued `engine.ui.*` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiCommand {
    pub op: UiOp,
    /// The call's argument as JSON — a style patch, a label's content or an
    /// image — for every command but a remove. The host parses it against
    /// the schema that belongs to the operation.
    pub payload: Option<String>,
}

/// Bounded sink for `engine.ui.*`.
///
/// A full queue drops the newest command and counts it, the rule of
/// [`ScriptEvents`](crate::ScriptEvents): order matters (the host applies
/// commands in order), so dropping the oldest would silently skip a create
/// while keeping the edits addressed to it. The host drains the queue after
/// each tick; a script sees `0` or `false` and can retry on a later frame.
///
/// Ids are assigned here and not by the host's tree because a script needs
/// the handle the moment it adds a node. They start at 1 and are never
/// reused: 0 names the root, and an id that named a removed node keeps
/// naming nothing.
#[derive(Resource)]
pub struct UiCommands {
    commands: VecDeque<UiCommand>,
    next_id: u32,
    /// Commands dropped because the queue or a payload was over its cap.
    dropped: u64,
}

impl Default for UiCommands {
    fn default() -> Self {
        Self {
            commands: VecDeque::new(),
            next_id: 1,
            dropped: 0,
        }
    }
}

impl UiCommands {
    /// Commands kept at most.
    pub const CAPACITY: usize = 4096;
    /// Longest JSON payload, in bytes.
    pub const MAX_PAYLOAD_BYTES: usize = 4096;

    /// Queue one node to add and return its id; 0 when the command was
    /// refused (the queue is full, the payload is over its cap, or the id
    /// space is used up).
    pub(crate) fn add(&mut self, parent: u32, payload: &str) -> u32 {
        let id = self.next_id;
        // Ids past `u32::MAX` would wrap onto a node that may still live, so
        // the last one ends the space instead of continuing.
        if id == 0 {
            self.dropped += 1;
            return 0;
        }
        if !self.push(
            UiCommand {
                op: UiOp::Add { id, parent },
                payload: Some(payload.to_owned()),
            },
            payload.len(),
        ) {
            return 0;
        }
        self.next_id = self.next_id.wrapping_add(1);
        id
    }

    /// Queue one edit of the node `id`; `false` when the command was refused
    /// (as for [`add`](Self::add), and for the root, which no handle names).
    pub(crate) fn edit(&mut self, edit: UiEdit, id: u32, payload: Option<&str>) -> bool {
        if id == 0 {
            self.dropped += 1;
            return false;
        }
        let payload_len = payload.map_or(0, str::len);
        self.push(
            UiCommand {
                op: UiOp::Edit { edit, id },
                payload: payload.map(str::to_owned),
            },
            payload_len,
        )
    }

    fn push(&mut self, command: UiCommand, payload_len: usize) -> bool {
        if payload_len > Self::MAX_PAYLOAD_BYTES || self.commands.len() == Self::CAPACITY {
            self.dropped += 1;
            return false;
        }
        self.commands.push_back(command);
        true
    }

    /// Take every queued command, oldest first, plus the number dropped
    /// since the last drain.
    pub(crate) fn drain(&mut self) -> (Vec<UiCommand>, u64) {
        let commands = self.commands.drain(..).collect();
        (commands, std::mem::take(&mut self.dropped))
    }

    /// Queued commands and drops since the last drain, without clearing either.
    pub fn counts(&self) -> (usize, u64) {
        (self.commands.len(), self.dropped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_take_ids_in_call_order_and_never_the_root() {
        let mut ui = UiCommands::default();
        assert_eq!(ui.add(0, "{}"), 1);
        assert_eq!(ui.add(1, "{}"), 2);
        assert_eq!(ui.add(1, "{}"), 3);
        assert!(ui.edit(UiEdit::Remove, 2, None));
        // A removed node's id is not handed out again.
        assert_eq!(ui.add(1, "{}"), 4);
        let (commands, dropped) = ui.drain();
        assert_eq!(dropped, 0);
        assert_eq!(
            commands
                .iter()
                .map(|command| command.op.clone())
                .collect::<Vec<_>>(),
            vec![
                UiOp::Add { id: 1, parent: 0 },
                UiOp::Add { id: 2, parent: 1 },
                UiOp::Add { id: 3, parent: 1 },
                UiOp::Edit {
                    edit: UiEdit::Remove,
                    id: 2
                },
                UiOp::Add { id: 4, parent: 1 },
            ]
        );
        assert_eq!(commands[3].payload, None, "a remove carries no payload");
        assert_eq!(ui.counts(), (0, 0), "the drain leaves nothing behind");
    }

    #[test]
    fn an_exhausted_id_space_refuses_instead_of_wrapping_onto_a_live_node() {
        let mut ui = UiCommands {
            next_id: u32::MAX,
            ..UiCommands::default()
        };
        assert_eq!(ui.add(0, "{}"), u32::MAX);
        assert_eq!(ui.add(0, "{}"), 0);
        assert_eq!(ui.counts(), (1, 1));
    }

    #[test]
    fn oversized_payloads_and_the_root_are_refused_and_counted() {
        let mut ui = UiCommands::default();
        let huge = "x".repeat(UiCommands::MAX_PAYLOAD_BYTES + 1);
        assert_eq!(ui.add(0, &huge), 0);
        assert!(!ui.edit(UiEdit::Style, 0, Some("{}")));
        assert!(!ui.edit(UiEdit::Text, 1, Some(&huge)));
        let fits = "x".repeat(UiCommands::MAX_PAYLOAD_BYTES);
        assert_eq!(ui.add(0, &fits), 1);
        assert_eq!(ui.counts(), (1, 3));
    }

    #[test]
    fn a_full_queue_drops_the_newest_command() {
        let mut ui = UiCommands::default();
        for _ in 0..UiCommands::CAPACITY {
            assert_ne!(ui.add(0, "{}"), 0);
        }
        assert_eq!(ui.add(0, "{}"), 0);
        assert!(!ui.edit(UiEdit::Remove, 1, None));
        let (commands, dropped) = ui.drain();
        assert_eq!(commands.len(), UiCommands::CAPACITY);
        assert_eq!(dropped, 2, "each refused command is one drop");
        // The refused add did not spend an id either: the next one continues
        // from where the applied commands stopped.
        assert_eq!(ui.add(0, "{}"), UiCommands::CAPACITY as u32 + 1);
    }
}
