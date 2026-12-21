//! UI draw data, script commands and script input for the runtime panel
//! layer.
//!
//! The panel layer — a retained tree a host lays out and paints as
//! screen-space quads over the world — is host display data. The engine core
//! knows three things about it and nothing more:
//!
//! - [`UiQuad`] / [`UiCols`]: what one quad needs to be drawn. Like
//!   [`TextQuad`](crate::TextQuad) it carries no font or GPU knowledge; the
//!   renderer draws the quads after the world and its text, on top of both.
//! - [`UiCommands`]: what a script asked for through `engine.ui.*`. Scripts
//!   never reach the tree (it belongs to the host), so every call becomes one
//!   command in a bounded queue that the host drains after the sim step.
//! - [`UiEvents`]: what the host's pointer did with that tree — discrete
//!   `down` / `up` / `click` actions plus hover and scroll state that the
//!   script takes through `engine.ui.events()`.
//!
//! Neither channel enters the ECS, a scene, a save or the state digest: the
//! queues are resources for ownership only, and a play session's world
//! starts with empty ones.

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

/// What a queued pointer action is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiPointerKind {
    Down,
    Up,
    Click,
}

/// The node the host last hit-tested under the cursor.
#[derive(Clone, Debug, PartialEq)]
pub struct UiHover {
    pub node: u32,
    /// `node` first, then its ancestors; the root is excluded.
    pub path: Vec<u32>,
    pub x: f32,
    pub y: f32,
}

/// One scroll container's state after a wheel step.
#[derive(Clone, Debug, PartialEq)]
pub struct UiScroll {
    pub node: u32,
    /// The container first, then its ancestors; the root is excluded.
    pub path: Vec<u32>,
    pub x: f32,
    pub y: f32,
    /// Net offsets, logical pixels.
    pub offset: [f32; 2],
    /// Raw wheel step this state carried, logical pixels; `[0, 0]` when none.
    /// Reported as its own `wheel` event so a clamped scroll still reaches the
    /// script (a wheel at the end of a container would otherwise vanish).
    pub wheel: [f32; 2],
}

/// One discrete pointer action the host queued, stamped with its tick.
#[derive(Clone, Debug, PartialEq)]
pub struct UiPointerEvent {
    pub kind: UiPointerKind,
    pub node: u32,
    pub path: Vec<u32>,
    pub x: f32,
    pub y: f32,
    pub tick: u64,
    pub button: u8,
}

/// The script-facing input channel of the panel layer: [`UiCommands`] in
/// reverse.
///
/// The host pushes two things:
/// - discrete pointer actions (`down` / `up` / `click`) into a bounded queue;
///   a full queue drops the newest and counts it, as a human cannot produce
///   them faster than a tick takes them;
/// - state: the node under the cursor and each container's net scroll offset.
///   Hovering across a grid and scrolling queue nothing, so stale pointer
///   noise can never push a click out of the queue.
///
/// `engine.ui.events()` takes a batch. State is diffed against what was last
/// reported: a changed hover becomes `leave` / `enter`, each container's net
/// movement one `scroll`. State events carry the taking tick; queued actions
/// keep their enqueue tick. Actions come after the state in the batch.
#[derive(Resource, Default)]
pub struct UiEvents {
    queue: VecDeque<UiPointerEvent>,
    dropped: u64,
    hover: Option<UiHover>,
    reported_hover: Option<UiHover>,
    scrolls: Vec<UiScroll>,
    /// Node and offset as of the last report; the diff base.
    reported_scrolls: Vec<(u32, [f32; 2])>,
}

impl UiEvents {
    /// Actions kept at most.
    pub const CAPACITY: usize = 64;

    /// Queue one action; `false` when the queue was full (the drop is
    /// counted for the next report).
    pub fn push_pointer(&mut self, event: UiPointerEvent) -> bool {
        if self.queue.len() == Self::CAPACITY {
            self.dropped += 1;
            return false;
        }
        self.queue.push_back(event);
        true
    }

    /// Replace the current hover state.
    pub fn set_hover(&mut self, hover: Option<UiHover>) {
        self.hover = hover;
    }

    /// Replace one container's scroll state; raw wheel steps accumulate until
    /// the next report.
    pub fn set_scroll(&mut self, scroll: UiScroll) {
        match self
            .scrolls
            .iter_mut()
            .find(|state| state.node == scroll.node)
        {
            Some(slot) => {
                let wheel = [
                    slot.wheel[0] + scroll.wheel[0],
                    slot.wheel[1] + scroll.wheel[1],
                ];
                *slot = scroll;
                slot.wheel = wheel;
            }
            None => self.scrolls.push(scroll),
        }
    }

    /// Queued actions and drops since the last clear.
    pub fn counts(&self) -> (usize, u64) {
        (self.queue.len(), self.dropped)
    }

    /// Forget queued actions and both sides of the state diff.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Take the batch as JSON text — state differences for `tick`, then the
    /// queued actions in order — or an empty string when there is nothing to
    /// report.
    pub fn report(&mut self, tick: u64) -> String {
        let mut events: Vec<serde_json::Value> = Vec::new();
        if self.hover != self.reported_hover {
            if let Some(old) = &self.reported_hover {
                events.push(state_event(
                    "leave", old.node, &old.path, old.x, old.y, tick,
                ));
            }
            if let Some(new) = &self.hover {
                events.push(state_event(
                    "enter", new.node, &new.path, new.x, new.y, tick,
                ));
            }
            self.reported_hover = self.hover.clone();
        }
        {
            let Self {
                scrolls,
                reported_scrolls,
                ..
            } = self;
            for current in scrolls.iter_mut() {
                let previous = reported_scrolls
                    .iter()
                    .find(|(node, _)| *node == current.node)
                    .map(|(_, offset)| *offset)
                    .unwrap_or([0.0; 2]);
                let delta = [
                    current.offset[0] - previous[0],
                    current.offset[1] - previous[1],
                ];
                match reported_scrolls
                    .iter_mut()
                    .find(|(node, _)| *node == current.node)
                {
                    Some(slot) => slot.1 = current.offset,
                    None => reported_scrolls.push((current.node, current.offset)),
                }
                if delta != [0.0, 0.0] {
                    events.push(serde_json::json!({
                        "type": "scroll",
                        "node": current.node,
                        "path": current.path,
                        "x": current.x,
                        "y": current.y,
                        "tick": tick,
                        "dx": delta[0],
                        "dy": delta[1],
                    }));
                }
                if current.wheel != [0.0, 0.0] {
                    events.push(serde_json::json!({
                        "type": "wheel",
                        "node": current.node,
                        "path": current.path,
                        "x": current.x,
                        "y": current.y,
                        "tick": tick,
                        "dx": current.wheel[0],
                        "dy": current.wheel[1],
                    }));
                    current.wheel = [0.0, 0.0];
                }
            }
        }
        if events.is_empty() && self.queue.is_empty() {
            return String::new();
        }
        for event in self.queue.drain(..) {
            events.push(serde_json::json!({
                "type": match event.kind {
                    UiPointerKind::Down => "down",
                    UiPointerKind::Up => "up",
                    UiPointerKind::Click => "click",
                },
                "node": event.node,
                "path": event.path,
                "x": event.x,
                "y": event.y,
                "tick": event.tick,
                "button": event.button,
            }));
        }
        serde_json::to_string(&events).unwrap_or_default()
    }
}

/// One state-difference event object.
fn state_event(
    kind: &str,
    node: u32,
    path: &[u32],
    x: f32,
    y: f32,
    tick: u64,
) -> serde_json::Value {
    serde_json::json!({
        "type": kind,
        "node": node,
        "path": path,
        "x": x,
        "y": y,
        "tick": tick,
    })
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

    fn hover(node: u32, path: &[u32]) -> UiHover {
        UiHover {
            node,
            path: path.to_vec(),
            x: 1.0,
            y: 2.0,
        }
    }

    fn action(kind: UiPointerKind, node: u32) -> UiPointerEvent {
        UiPointerEvent {
            kind,
            node,
            path: vec![node],
            x: 3.0,
            y: 4.0,
            tick: 7,
            button: 0,
        }
    }

    fn report_events(events: &mut UiEvents, tick: u64) -> Vec<serde_json::Value> {
        serde_json::from_str(&events.report(tick)).expect("report is JSON")
    }

    #[test]
    fn state_diffs_and_actions_arrive_in_one_batch_once() {
        let mut events = UiEvents::default();
        events.set_hover(Some(hover(5, &[5, 2])));
        events.set_scroll(UiScroll {
            node: 9,
            path: vec![9],
            x: 3.0,
            y: 4.0,
            offset: [0.0, 30.0],
            wheel: [0.0, 0.0],
        });
        assert!(events.push_pointer(action(UiPointerKind::Down, 5)));
        let parsed = report_events(&mut events, 100);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0]["type"], "enter");
        assert_eq!(parsed[0]["node"], 5);
        assert_eq!(parsed[0]["path"], serde_json::json!([5, 2]));
        assert_eq!(parsed[0]["tick"], 100, "state carries the taking tick");
        assert_eq!(parsed[1]["type"], "scroll");
        assert_eq!(parsed[1]["dx"], 0.0);
        assert_eq!(parsed[1]["dy"], 30.0);
        assert_eq!(parsed[2]["type"], "down");
        assert_eq!(parsed[2]["tick"], 7, "an action keeps its enqueue tick");
        assert_eq!(parsed[2]["button"], 0);
        // Nothing new from the same state.
        assert_eq!(events.report(101), "");
        // Actions queue again, without a state echo.
        assert!(events.push_pointer(action(UiPointerKind::Click, 5)));
        let again = report_events(&mut events, 102);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0]["type"], "click");
    }

    #[test]
    fn hover_changes_are_reported_as_net_leave_then_enter() {
        let mut events = UiEvents::default();
        events.set_hover(Some(hover(1, &[1])));
        assert!(events.report(10).contains("\"enter\""));
        events.set_hover(Some(hover(2, &[2])));
        let second = report_events(&mut events, 11);
        assert_eq!(second.len(), 2);
        assert_eq!(second[0]["type"], "leave");
        assert_eq!(second[0]["node"], 1);
        assert_eq!(second[1]["type"], "enter");
        assert_eq!(second[1]["node"], 2);
        events.set_hover(None);
        let third = report_events(&mut events, 12);
        assert_eq!(third.len(), 1);
        assert_eq!(third[0]["type"], "leave");
    }

    #[test]
    fn scrolling_two_containers_reports_one_net_delta_each() {
        let mut events = UiEvents::default();
        let scroll = |node: u32, y: f32| UiScroll {
            node,
            path: vec![node],
            x: 0.0,
            y: 0.0,
            offset: [0.0, y],
            wheel: [0.0, 0.0],
        };
        events.set_scroll(scroll(3, 10.0));
        events.set_scroll(scroll(4, 5.0));
        let first = report_events(&mut events, 1);
        assert_eq!(first.len(), 2);
        // Net movement between reports: 3 goes back to zero, 4 moves on.
        events.set_scroll(scroll(3, 0.0));
        events.set_scroll(scroll(4, 8.0));
        let second = report_events(&mut events, 2);
        assert_eq!(second.len(), 2);
        assert_eq!(second[0]["node"], 3);
        assert_eq!(second[0]["dy"], -10.0);
        assert_eq!(second[1]["node"], 4);
        assert_eq!(second[1]["dy"], 3.0);
        // A state that did not move emits nothing.
        events.set_scroll(scroll(3, 0.0));
        assert_eq!(events.report(3), "");
    }

    #[test]
    fn wheel_steps_report_even_when_the_scroll_is_clamped() {
        let mut events = UiEvents::default();
        let step = |offset: f32, wheel: f32| UiScroll {
            node: 9,
            path: vec![9],
            x: 3.0,
            y: 4.0,
            offset: [0.0, offset],
            wheel: [0.0, wheel],
        };
        // A wheel up at the top clamps the offset but still reaches the script.
        events.set_scroll(step(0.0, -120.0));
        let first = report_events(&mut events, 1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0]["type"], "wheel");
        assert_eq!(first[0]["node"], 9);
        assert_eq!(first[0]["dy"], -120.0);
        assert_eq!(events.report(2), "");
        // Two steps before one report sum into one wheel event; the offset
        // still reports its own net scroll.
        events.set_scroll(step(10.0, 60.0));
        events.set_scroll(step(30.0, 40.0));
        let second = report_events(&mut events, 3);
        let wheel = second
            .iter()
            .find(|e| e["type"] == "wheel")
            .expect("wheel event");
        assert_eq!(wheel["dy"], 100.0);
        let scroll = second
            .iter()
            .find(|e| e["type"] == "scroll")
            .expect("scroll event");
        assert_eq!(scroll["dy"], 30.0);
    }

    #[test]
    fn a_full_action_queue_drops_the_newest_and_clear_resets_state() {
        let mut events = UiEvents::default();
        for _ in 0..UiEvents::CAPACITY {
            assert!(events.push_pointer(action(UiPointerKind::Click, 1)));
        }
        assert!(!events.push_pointer(action(UiPointerKind::Click, 1)));
        assert_eq!(events.counts(), (UiEvents::CAPACITY, 1));
        events.set_hover(Some(hover(1, &[1])));
        events.clear();
        assert_eq!(events.counts(), (0, 0));
        assert_eq!(
            events.report(5),
            "",
            "clear also forgets the reported states"
        );
    }
}
