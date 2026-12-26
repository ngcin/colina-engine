//! The retained tree: nodes, layout and paint.

use std::collections::{HashMap, HashSet};

use taffy::compute_leaf_layout;
use taffy::geometry::{Rect, Size};
use taffy::style::{
    AlignContent, AlignItems, Dimension, Display, FlexDirection, FlexWrap, JustifyContent,
    LengthPercentage, LengthPercentageAuto, Position, Style,
};
use taffy::{AvailableSpace, Layout, NodeId, TaffyTree};

use crate::paint::{PaintQuad, PaintTexture, UiImageRef};
use crate::style::{
    check_image, UiAlign, UiColor, UiDirection, UiEdges, UiImage, UiJustify, UiKind, UiNodeAdd,
    UiPosition, UiStateStyle, UiStyle, UiStylePatch, UiVal,
};
use crate::text::{UiContent, UiSpan, UiText, UiTextOut, UiTextSpec};

/// Limits. One refuses what crossed it — the node, the quad, the label — and
/// records an error; the rest of the tree is untouched.
pub const MAX_NODES: usize = 4096;
/// Levels below the root; a node directly under the root is at depth 1.
pub const MAX_DEPTH: usize = 32;
pub const MAX_LABELS: usize = 256;
/// Spans in one label.
pub const MAX_SPANS: usize = 64;
/// Bytes of text one label holds, across all of its spans. The value the
/// engine and the text stack use; this crate is a leaf and names it here.
pub const MAX_LABEL_TEXT_BYTES: usize = 64 * 1024;
/// Icon spans in one label.
pub const MAX_ICONS: usize = 16;
/// Quads one paint produces, glyph quads included.
pub const MAX_QUADS: usize = 16384;
/// Most errors kept at once; an older one is dropped for a newer.
pub const MAX_ERRORS: usize = 8;

/// A node's handle. `UiNode(0)` is the implicit root and names no node a
/// caller added; every other value is an id the caller assigned, never
/// reused inside one tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UiNode(pub u32);

/// What the tree holds and did last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiCounts {
    pub nodes: usize,
    pub panels: usize,
    pub labels: usize,
    pub images: usize,
    /// The deepest level of the last layout.
    pub depth: usize,
    /// Quads the last paint produced, glyph quads included.
    pub quads: usize,
    /// Glyph quads among them.
    pub glyphs: usize,
}

/// Where a pointer lands: the topmost interactive node under it and that
/// node's ancestor chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiHit {
    /// The hit node.
    pub node: UiNode,
    /// `node` first, then its ancestors; the root is excluded.
    pub path: Vec<UiNode>,
}

/// The drawing fields one node paints with. The node's base style with its
/// `hover` patch applied while the pointer is over it or a descendant, then
/// its `active` patch while it or a descendant is the press target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiPaintStyle {
    pub bg: UiColor,
    pub border: UiColor,
    pub radius: f32,
    pub color: UiColor,
}

/// One wheel step applied to a scroll container.
#[derive(Clone, Debug, PartialEq)]
pub struct ScrollOutcome {
    /// The container the wheel scrolled.
    pub node: UiNode,
    /// The container first, then its ancestors; the root is excluded.
    pub path: Vec<UiNode>,
    /// What the offsets actually moved by (zero at a clamp).
    pub applied: [f32; 2],
    /// The container's offsets after the step.
    pub offset: [f32; 2],
}

/// What a node holds and paints.
enum NodeContent {
    Panel,
    Label(Vec<UiSpan>),
    Image(UiImage),
}

impl NodeContent {
    fn kind(&self) -> UiKind {
        match self {
            NodeContent::Panel => UiKind::Panel,
            NodeContent::Label(_) => UiKind::Label,
            NodeContent::Image(_) => UiKind::Image,
        }
    }
}

struct Node {
    id: UiNode,
    parent: UiNode,
    taffy: NodeId,
    content: NodeContent,
    style: UiStyle,
    children: Vec<UiNode>,
    depth: usize,
    /// The last collection's border box on screen: layout plus every
    /// ancestor scroll offset, in logical pixels.
    rect: [f32; 4],
    /// Scroll offset in logical pixels; zero on a node that does not scroll.
    scroll: [f32; 2],
    /// Scrollable content extent from the last collection; zero otherwise.
    content_size: [f32; 2],
    /// Whether the node and all of its ancestors are shown.
    visible: bool,
    /// Whether the last layout placed the node (it did unless it is hidden).
    laid_out: bool,
    /// Whether the text stack refused to lay this label out.
    text_failed: bool,
    /// Whether an oversized slice has already been reported for this image;
    /// the reason is recorded once, not once per frame.
    slice_warned: bool,
}

/// The retained node tree.
///
/// The root takes the viewport: a column flex container the size of the
/// surface. Every other node hangs under it, directly or through a panel,
/// and is laid out with flexbox — a positioned node by its insets. Sizes are
/// logical pixels; nothing is laid out before a viewport is set.
///
/// Fail-soft: a bad id, a bad patch or a limit is an `Err` (or a skipped
/// node) that leaves the tree as it was, and the reason is kept in
/// [`UiTree::errors`]. Layout and paint never fail as a whole.
pub struct UiTree {
    taffy: TaffyTree<usize>,
    root: NodeId,
    nodes: Vec<Node>,
    /// Slots in `nodes` whose node was removed; the next add reuses one.
    free: Vec<usize>,
    by_id: HashMap<UiNode, usize>,
    /// Every id this tree has taken, live or removed.
    used: HashSet<UiNode>,
    root_children: Vec<UiNode>,
    viewport: Option<(f32, f32)>,
    root_rect: [f32; 4],
    dirty: bool,
    laid_out: bool,
    counts: UiCounts,
    errors: Vec<String>,
}

impl Default for UiTree {
    fn default() -> Self {
        Self::new()
    }
}

impl UiTree {
    pub fn new() -> Self {
        let mut taffy: TaffyTree<usize> = TaffyTree::new();
        let root = taffy
            .new_leaf(root_style(None))
            .expect("taffy creates its root node");
        Self {
            taffy,
            root,
            nodes: Vec::new(),
            free: Vec::new(),
            by_id: HashMap::new(),
            used: HashSet::new(),
            root_children: Vec::new(),
            viewport: None,
            root_rect: [0.0; 4],
            dirty: true,
            laid_out: false,
            counts: UiCounts::default(),
            errors: Vec::new(),
        }
    }

    /// Remove every node; the viewport stays.
    pub fn clear(&mut self) {
        let children = std::mem::take(&mut self.root_children);
        for child in children {
            self.remove_subtree(child);
        }
        self.root_children.clear();
        self.counts = UiCounts::default();
        self.dirty = true;
    }

    /// Add the node `id` under `parent` (`UiNode(0)` is the root) from what
    /// the payload holds. `id` must be new (0 is refused), `parent` must be a
    /// live panel, and the node must stay inside the node, depth and label
    /// limits; its style and content are checked for the kind the payload
    /// asks for. A refused node leaves nothing behind.
    pub fn add(&mut self, id: UiNode, parent: UiNode, add: UiNodeAdd) -> Result<(), String> {
        if id.0 == 0 {
            return self.reject("a node id must not be zero");
        }
        if self.used.contains(&id) {
            return self.reject(format!("the node id {} was already used", id.0));
        }
        let parent_index = match self.resolve_parent(parent) {
            Ok(index) => index,
            Err(error) => return self.reject(error),
        };
        let depth = match parent_index {
            None => 1,
            Some(index) => self.nodes[index].depth + 1,
        };
        if depth > MAX_DEPTH {
            return self.reject(format!(
                "a node is at most {MAX_DEPTH} levels below the root"
            ));
        }
        if self.counts.nodes >= MAX_NODES {
            return self.reject(format!("the tree holds at most {MAX_NODES} nodes"));
        }
        let kind = match add.kind() {
            Ok(kind) => kind,
            Err(error) => return self.reject(error),
        };
        let UiNodeAdd {
            mut style,
            text,
            image,
        } = add;
        for reason in style.take_invalid_states() {
            self.push_error(format!("node {}: {reason}", id.0));
        }
        if let Err(error) = style.check(kind) {
            return self.reject(error);
        }
        if kind == UiKind::Label && self.counts.labels >= MAX_LABELS {
            return self.reject(format!("the tree holds at most {MAX_LABELS} labels"));
        }
        let content = match Self::prepare_content(kind, text, image) {
            Ok(content) => content,
            Err(error) => return self.reject(error),
        };
        let slot = self.free.last().copied();
        let index = slot.unwrap_or(self.nodes.len());
        let taffy_style = taffy_style(&style, kind);
        let taffy_node = match kind {
            UiKind::Label => self.taffy.new_leaf_with_context(taffy_style, index),
            _ => self.taffy.new_leaf(taffy_style),
        };
        let taffy_node = match taffy_node {
            Ok(node) => node,
            Err(error) => return self.reject(format!("layout node: {error}")),
        };
        let parent_taffy = match parent_index {
            None => self.root,
            Some(index) => self.nodes[index].taffy,
        };
        if let Err(error) = self.taffy.add_child(parent_taffy, taffy_node) {
            let _ = self.taffy.remove(taffy_node);
            return self.reject(format!("layout child: {error}"));
        }
        let node = Node {
            id,
            parent,
            taffy: taffy_node,
            content,
            style,
            children: Vec::new(),
            depth,
            rect: [0.0; 4],
            scroll: [0.0; 2],
            content_size: [0.0; 2],
            visible: false,
            laid_out: false,
            text_failed: false,
            slice_warned: false,
        };
        if let Some(slot) = slot {
            let popped = self.free.pop();
            debug_assert_eq!(popped, Some(slot), "the peeked slot is still free");
            self.nodes[slot] = node;
        } else {
            self.nodes.push(node);
        }
        match parent_index {
            None => self.root_children.push(id),
            Some(parent_index) => self.nodes[parent_index].children.push(id),
        }
        self.by_id.insert(id, index);
        self.used.insert(id);
        self.counts.nodes += 1;
        match kind {
            UiKind::Panel => self.counts.panels += 1,
            UiKind::Label => self.counts.labels += 1,
            UiKind::Image => self.counts.images += 1,
        }
        self.dirty = true;
        Ok(())
    }

    /// Merge `patch` into the node's style. The patch is checked whole and
    /// applied whole; a failed one changes nothing.
    pub fn set_style(&mut self, id: UiNode, mut patch: UiStylePatch) -> Result<(), String> {
        let Some(index) = self.live_index(id) else {
            return self.reject(format!("node {} is not live", id.0));
        };
        for reason in patch.take_invalid_states() {
            self.push_error(format!("node {}: {reason}", id.0));
        }
        let kind = self.nodes[index].content.kind();
        if let Err(error) = patch.check(kind) {
            return self.reject(error);
        }
        let mut merged = self.nodes[index].style.clone();
        merged.merge(&patch);
        let taffy_node = self.nodes[index].taffy;
        if let Err(error) = self.taffy.set_style(taffy_node, taffy_style(&merged, kind)) {
            return self.reject(format!("style node {}: {error}", id.0));
        }
        self.nodes[index].style = merged;
        self.dirty = true;
        Ok(())
    }

    /// Replace a label's content.
    pub fn set_text(&mut self, id: UiNode, text: UiContent) -> Result<(), String> {
        let Some(index) = self.live_index(id) else {
            return self.reject(format!("node {} is not live", id.0));
        };
        if self.nodes[index].content.kind() != UiKind::Label {
            return self.reject(format!("node {} is not a label", id.0));
        }
        let spans = match prepare_label(text) {
            Ok(spans) => spans,
            Err(error) => return self.reject(error),
        };
        if let NodeContent::Label(slot) = &mut self.nodes[index].content {
            *slot = spans;
        }
        if let Err(error) = self.taffy.mark_dirty(self.nodes[index].taffy) {
            return self.reject(format!("text node {}: {error}", id.0));
        }
        self.dirty = true;
        Ok(())
    }

    /// Replace an image node's image.
    pub fn set_image(&mut self, id: UiNode, image: UiImage) -> Result<(), String> {
        let Some(index) = self.live_index(id) else {
            return self.reject(format!("node {} is not live", id.0));
        };
        if self.nodes[index].content.kind() != UiKind::Image {
            return self.reject(format!("node {} is not an image", id.0));
        }
        if let Err(error) = check_image(&image) {
            return self.reject(error);
        }
        self.nodes[index].content = NodeContent::Image(image);
        self.nodes[index].slice_warned = false;
        self.dirty = true;
        Ok(())
    }

    /// Remove a node and its subtree; `false` when the id names nothing live
    /// (the root included). The ids are not handed out again.
    pub fn remove(&mut self, id: UiNode) -> bool {
        if id.0 == 0 || !self.by_id.contains_key(&id) {
            return false;
        }
        let index = self.by_id[&id];
        let parent = self.nodes[index].parent;
        if parent.0 == 0 {
            self.root_children.retain(|child| *child != id);
        } else if let Some(parent_index) = self.by_id.get(&parent).copied() {
            self.nodes[parent_index]
                .children
                .retain(|child| *child != id);
        }
        self.remove_subtree(id);
        self.dirty = true;
        true
    }

    /// The logical size of the viewport the root fills. A non-finite or
    /// non-positive size is ignored: the last valid one stays.
    pub fn set_viewport(&mut self, width: f32, height: f32) {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return;
        }
        if self.viewport != Some((width, height)) {
            self.viewport = Some((width, height));
            self.dirty = true;
        }
    }

    /// Lay the tree out unless it is already clean. Labels are measured
    /// through `text`: with `wrap` set within the width the label is given,
    /// otherwise unwrapped; one layout measures each distinct label once.
    pub fn layout(&mut self, text: &mut impl UiText) {
        if !self.dirty {
            return;
        }
        let Some(viewport) = self.viewport else {
            return;
        };
        self.dirty = false;
        if let Err(error) = self.taffy.set_style(self.root, root_style(Some(viewport))) {
            self.push_error(format!("layout root: {error}"));
            return;
        }
        let available = Size {
            width: AvailableSpace::Definite(viewport.0),
            height: AvailableSpace::Definite(viewport.1),
        };
        let mut measurements: HashMap<(usize, Option<u32>), Option<Size<f32>>> = HashMap::new();
        let mut failed: Vec<usize> = Vec::new();
        for node in &mut self.nodes {
            node.text_failed = false;
        }
        let result = {
            let taffy = &mut self.taffy;
            let nodes = &self.nodes;
            let errors = &mut self.errors;
            taffy.compute_layout_with_measure(
                self.root,
                available,
                |inputs, _node, context, style| {
                    let Some(index) = context.map(|index| *index) else {
                        return compute_leaf_layout(inputs, style, |_, _| 0.0, |_, _| zero_size());
                    };
                    let NodeContent::Label(spans) = &nodes[index].content else {
                        return compute_leaf_layout(inputs, style, |_, _| 0.0, |_, _| zero_size());
                    };
                    let label_style = &nodes[index].style;
                    let wrap = label_style.wraps_text();
                    compute_leaf_layout(inputs, style, |_, _| 0.0, |_known, available_space| {
                        let max_width = if wrap {
                            match available_space.width {
                                AvailableSpace::Definite(width) if width.is_finite() => {
                                    Some(width.max(0.0))
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let key = (index, max_width.map(f32::to_bits));
                        if let Some(measured) = measurements.get(&key) {
                            return (*measured).unwrap_or(zero_size());
                        }
                        let spec = UiTextSpec {
                            spans,
                            px: label_style.text_px(),
                            color: label_style.text_color().0,
                            line_height: label_style.line_height(),
                            align: label_style.text_align(),
                        };
                        let measured = match text.measure(&spec, max_width) {
                            Ok(size)
                                if size.width.is_finite()
                                    && size.height.is_finite()
                                    && size.width >= 0.0
                                    && size.height >= 0.0 =>
                            {
                                Some(Size {
                                    width: size.width,
                                    height: size.height,
                                })
                            }
                            Ok(_) => {
                                record_error(
                                    errors,
                                    format!(
                                        "label {}: measured a size that is not finite or is negative",
                                        nodes[index].id.0
                                    ),
                                );
                                failed.push(index);
                                None
                            }
                            Err(error) => {
                                record_error(
                                    errors,
                                    format!("label {}: {error}", nodes[index].id.0),
                                );
                                failed.push(index);
                                None
                            }
                        };
                        measurements.insert(key, measured);
                        measured.unwrap_or(zero_size())
                    })
                },
            )
        };
        for index in failed {
            self.nodes[index].text_failed = true;
        }
        if let Err(error) = result {
            self.push_error(format!("layout: {error}"));
            return;
        }
        self.root_rect = match self.taffy.layout(self.root) {
            Ok(layout) => rect_of(layout),
            Err(_) => [0.0, 0.0, viewport.0, viewport.1],
        };
        let depth = self.collect_layouts();
        self.counts.depth = depth;
        self.laid_out = true;
    }

    /// Append this frame's quads to `out`, in draw order, scaled by `scale`
    /// and rounded to whole pixels. A dirty tree is laid out first.
    ///
    /// Depth first, in creation order, later siblings over earlier:
    /// a node's fill, its children, then its border — so a bordered panel
    /// covers the edge its content might overlap. A node with a transparent
    /// fill, no border and nothing to show paints no quad. Children that
    /// outgrow a `hidden` or `scroll` node's padding box are cut off at it
    /// (the cut is a rectangle; rounded corners never cut); a `scroll` node's
    /// children already carry its offset in their rectangles. A label's lines
    /// start at the top-left of its content box, sit in it by `textAlign`, and
    /// are always cut off at it; each icon span paints `image` where the text
    /// left a box for it, as `images` resolved it. A sliced image paints nine
    /// quads: the corners 1:1, the edges stretched along one axis, the centre
    /// along both.
    ///
    /// `hover` and `pressed` are hit chains (a node first, then its
    /// ancestors): every node on a chain paints with its own `hover` /
    /// `active` patch applied, hover first. The patches only replace drawing
    /// fields — layout is untouched. Paint stops at [`MAX_QUADS`].
    pub fn paint(
        &mut self,
        scale: f32,
        text: &mut impl UiText,
        images: &mut impl FnMut(&UiImage) -> Option<UiImageRef>,
        hover: Option<&[UiNode]>,
        pressed: Option<&[UiNode]>,
        out: &mut Vec<PaintQuad>,
    ) {
        self.counts.quads = 0;
        self.counts.glyphs = 0;
        if self.viewport.is_none() {
            return;
        }
        self.layout(text);
        if !self.laid_out {
            return;
        }
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let hover = hover.unwrap_or(&[]);
        let pressed = pressed.unwrap_or(&[]);
        let start = out.len();
        let (produced, glyphs, stopped) = {
            let mut pass = PaintPass {
                text,
                images,
                out,
                scale,
                start,
                stopped: false,
                hover,
                pressed,
            };
            pass.paint_root(self);
            let produced = pass.out.len() - start;
            let glyphs = pass.out[start..]
                .iter()
                .filter(|quad| matches!(quad.texture, PaintTexture::Glyph { .. }))
                .count();
            (produced, glyphs, pass.stopped)
        };
        self.counts.quads = produced;
        self.counts.glyphs = glyphs;
        if stopped {
            self.push_error(format!(
                "paint: more than {MAX_QUADS} quads; the rest of the tree was skipped"
            ));
        }
    }

    /// Where a live node sits on screen: `x, y, width, height` in logical
    /// pixels from the top-left of the viewport, border box included, with
    /// every ancestor scroll offset applied. `None` for the root, a hidden
    /// node and an unknown id.
    pub fn rect(&self, id: UiNode) -> Option<[f32; 4]> {
        if id.0 == 0 {
            return None;
        }
        let index = self.live_index(id)?;
        let node = &self.nodes[index];
        if !node.laid_out || !self.effective_shown(index) {
            return None;
        }
        Some(node.rect)
    }

    /// A live node's scroll offset in logical pixels; `[0, 0]` on a node that
    /// does not scroll.
    pub fn scroll_offset(&self, id: UiNode) -> Option<[f32; 2]> {
        if id.0 == 0 {
            return None;
        }
        self.live_index(id).map(|index| self.nodes[index].scroll)
    }

    /// The topmost interactive node under a logical point, with its ancestor
    /// chain (`node` first, root excluded). A node is interactive when it
    /// paints something: a panel with a visible fill or border, a label with
    /// a paintable span, or an image. A transparent borderless panel passes
    /// the pointer through to what is below it.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<UiHit> {
        if !self.laid_out || !x.is_finite() || !y.is_finite() {
            return None;
        }
        let path = self.find_path((x, y), true)?;
        Some(UiHit {
            node: path[0],
            path,
        })
    }

    /// Scroll the nearest scroll container under the point by `dx, dy`
    /// logical pixels. The lookup walks the interactive hit's chain; a point
    /// with no interactive node still reaches a container through the
    /// topmost laid-out node, so a container's gaps scroll too. `Some` means
    /// a container is there — the wheel is consumed even at an end — and
    /// `None` means the pointer is not over one.
    pub fn scroll_wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32) -> Option<ScrollOutcome> {
        if !self.laid_out || !x.is_finite() || !y.is_finite() || !dx.is_finite() || !dy.is_finite()
        {
            return None;
        }
        let point = (x, y);
        let mut chain = self
            .find_path(point, true)
            .or_else(|| self.find_path(point, false))?;
        let at = chain.iter().position(|id| {
            self.by_id
                .get(id)
                .is_some_and(|index| self.nodes[*index].style.scrolls())
        })?;
        chain = chain.split_off(at);
        let id = chain[0];
        let index = self.by_id[&id];
        let padding = padding_box(
            self.nodes[index].rect,
            self.nodes[index].style.border_width(),
        );
        let content = self.nodes[index].content_size;
        let max = [
            (content[0] - padding[2].max(0.0)).max(0.0),
            (content[1] - padding[3].max(0.0)).max(0.0),
        ];
        let old = self.nodes[index].scroll;
        let next = [
            (old[0] + dx).clamp(0.0, max[0]),
            (old[1] + dy).clamp(0.0, max[1]),
        ];
        let applied = [next[0] - old[0], next[1] - old[1]];
        if applied != [0.0, 0.0] {
            self.nodes[index].scroll = next;
            self.collect_layouts();
        }
        Some(ScrollOutcome {
            node: id,
            path: chain,
            applied,
            offset: next,
        })
    }

    /// The ancestor chain of the topmost node under the point; `interactive`
    /// limits it to nodes that paint something. `path[0]` is the node itself,
    /// the root excluded.
    fn find_path(&self, point: (f32, f32), interactive: bool) -> Option<Vec<UiNode>> {
        let root = self.root_rect;
        let clip = [root[0], root[1], root[0] + root[2], root[1] + root[3]];
        for &child in self.root_children.iter().rev() {
            if let Some(path) = self.hit_in(child, point, clip, interactive) {
                return Some(path);
            }
        }
        None
    }

    fn hit_in(
        &self,
        id: UiNode,
        point: (f32, f32),
        clip: [f32; 4],
        interactive: bool,
    ) -> Option<Vec<UiNode>> {
        let index = self.by_id.get(&id).copied()?;
        let node = &self.nodes[index];
        if !node.visible || !node.laid_out {
            return None;
        }
        // Children are clipped to the padding box, which lies inside the
        // node's border box: a point outside either cannot land in the
        // subtree.
        if !rect_contains(node.rect, point) || !clip_contains(clip, point) {
            return None;
        }
        let child_clip = if node.style.clips_children() {
            intersect(clip, padding_clip(node.rect, node.style.border_width()))
        } else {
            clip
        };
        for &child in node.children.iter().rev() {
            if let Some(mut path) = self.hit_in(child, point, child_clip, interactive) {
                path.push(id);
                return Some(path);
            }
        }
        if !interactive || paints(node) {
            return Some(vec![id]);
        }
        None
    }

    pub fn counts(&self) -> UiCounts {
        self.counts
    }

    /// The drawing fields a live node paints with, after the `hover` and
    /// `active` patches on its position in `hover` / `pressed` apply. `None`
    /// for the root and unknown ids. Hit-testing and layout are untouched.
    pub fn paint_style(
        &self,
        id: UiNode,
        hover: Option<&[UiNode]>,
        pressed: Option<&[UiNode]>,
    ) -> Option<UiPaintStyle> {
        let index = self.live_index(id)?;
        Some(paint_style_of(
            &self.nodes[index],
            hover.is_some_and(|path| path.contains(&id)),
            pressed.is_some_and(|path| path.contains(&id)),
        ))
    }

    /// The errors kept so far, oldest first.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// Forget the errors kept so far — once a report has delivered them.
    pub fn clear_errors(&mut self) {
        self.errors.clear();
    }

    /// The index of a live node, or `None` for the root and unknown ids.
    fn live_index(&self, id: UiNode) -> Option<usize> {
        self.by_id.get(&id).copied()
    }

    /// The index the parent will sit at: `None` for the root.
    fn resolve_parent(&self, parent: UiNode) -> Result<Option<usize>, String> {
        if parent.0 == 0 {
            return Ok(None);
        }
        let Some(index) = self.live_index(parent) else {
            return Err(format!("parent {} is not live", parent.0));
        };
        if self.nodes[index].content.kind() != UiKind::Panel {
            return Err(format!("parent {} is not a panel", parent.0));
        }
        Ok(Some(index))
    }

    /// The content of a payload, with text normalized and limits enforced.
    fn prepare_content(
        kind: UiKind,
        text: Option<UiContent>,
        image: Option<UiImage>,
    ) -> Result<NodeContent, String> {
        match kind {
            UiKind::Panel => Ok(NodeContent::Panel),
            UiKind::Label => {
                let text = text.ok_or_else(|| "a label needs text".to_owned())?;
                Ok(NodeContent::Label(prepare_label(text)?))
            }
            UiKind::Image => {
                let image = image.ok_or_else(|| "an image node needs an image".to_owned())?;
                check_image(&image)?;
                Ok(NodeContent::Image(image))
            }
        }
    }

    /// Remove a live node and its subtree. The caller detaches the node from
    /// its parent first.
    fn remove_subtree(&mut self, id: UiNode) {
        let Some(index) = self.live_index(id) else {
            return;
        };
        let children = std::mem::take(&mut self.nodes[index].children);
        for child in children {
            self.remove_subtree(child);
        }
        let parent = self.nodes[index].parent;
        if parent.0 == 0 {
            self.root_children.retain(|child| *child != id);
        } else if let Some(parent_index) = self.by_id.get(&parent).copied() {
            self.nodes[parent_index]
                .children
                .retain(|child| *child != id);
        }
        let taffy_node = self.nodes[index].taffy;
        if let Err(error) = self.taffy.remove(taffy_node) {
            self.push_error(format!("remove node {}: {error}", id.0));
        }
        self.by_id.remove(&id);
        let kind = self.nodes[index].content.kind();
        self.counts.nodes = self.counts.nodes.saturating_sub(1);
        match kind {
            UiKind::Panel => self.counts.panels = self.counts.panels.saturating_sub(1),
            UiKind::Label => self.counts.labels = self.counts.labels.saturating_sub(1),
            UiKind::Image => self.counts.images = self.counts.images.saturating_sub(1),
        }
        self.nodes[index].content = NodeContent::Panel;
        self.nodes[index].style = UiStylePatch::default();
        self.nodes[index].children = Vec::new();
        self.nodes[index].rect = [0.0; 4];
        self.nodes[index].scroll = [0.0; 2];
        self.nodes[index].content_size = [0.0; 2];
        self.nodes[index].visible = false;
        self.nodes[index].laid_out = false;
        self.nodes[index].text_failed = false;
        self.nodes[index].slice_warned = false;
        // The slot is empty: the next add reuses it, so churn does not grow
        // `nodes` without bound.
        self.free.push(index);
    }

    /// Read every laid-out node's screen rectangle from taffy, update the
    /// scrollable extents, clamp scroll offsets against them, and read once
    /// more when a clamp moved an offset. Labels are not measured again: this
    /// runs on its own after a scroll, with the tree clean. Returns the
    /// deepest level.
    fn collect_layouts(&mut self) -> usize {
        let children = std::mem::take(&mut self.root_children);
        let mut max_depth;
        let clamped;
        {
            let Self {
                taffy,
                nodes,
                by_id,
                errors,
                ..
            } = self;
            let mut reader = LayoutRead {
                taffy,
                nodes,
                by_id,
                errors,
                max_depth: 0,
            };
            reader.visit(None, &children, true, (0.0, 0.0), (0.0, 0.0), 0);
            max_depth = reader.max_depth;
            clamped = reader.clamp_scrolls();
        }
        if clamped {
            let Self {
                taffy,
                nodes,
                by_id,
                errors,
                ..
            } = self;
            let mut reader = LayoutRead {
                taffy,
                nodes,
                by_id,
                errors,
                max_depth: 0,
            };
            reader.visit(None, &children, true, (0.0, 0.0), (0.0, 0.0), 0);
            max_depth = reader.max_depth;
        }
        self.root_children = children;
        max_depth
    }

    /// Whether the node and all of its ancestors are shown right now.
    fn effective_shown(&self, index: usize) -> bool {
        let mut current = Some(index);
        while let Some(index) = current {
            let node = &self.nodes[index];
            if !node.style.shown() {
                return false;
            }
            current = self.by_id.get(&node.parent).copied();
        }
        true
    }

    fn push_error(&mut self, message: String) {
        record_error(&mut self.errors, message);
    }

    fn reject<T>(&mut self, message: impl Into<String>) -> Result<T, String> {
        let message = message.into();
        self.push_error(message.clone());
        Err(message)
    }
}

/// Visits every node under the root and stores its screen rectangle.
struct LayoutRead<'a> {
    taffy: &'a TaffyTree<usize>,
    nodes: &'a mut [Node],
    by_id: &'a HashMap<UiNode, usize>,
    errors: &'a mut Vec<String>,
    max_depth: usize,
}

impl LayoutRead<'_> {
    fn visit(
        &mut self,
        parent: Option<usize>,
        children: &[UiNode],
        parent_visible: bool,
        parent_abs: (f32, f32),
        parent_scroll: (f32, f32),
        parent_depth: usize,
    ) {
        for &child in children {
            let Some(index) = self.by_id.get(&child).copied() else {
                continue;
            };
            let (taffy_node, shown) = {
                let node = &self.nodes[index];
                (node.taffy, node.style.shown())
            };
            let layout = match self.taffy.layout(taffy_node) {
                Ok(layout) => *layout,
                Err(error) => {
                    record_error(self.errors, format!("node {}: {error}", child.0));
                    continue;
                }
            };
            let abs = (
                parent_abs.0 + layout.location.x - parent_scroll.0,
                parent_abs.1 + layout.location.y - parent_scroll.1,
            );
            let visible = parent_visible && shown;
            let depth = parent_depth + 1;
            let scroll = {
                let node = &mut self.nodes[index];
                node.rect = [abs.0, abs.1, layout.size.width, layout.size.height];
                node.visible = visible;
                node.laid_out = visible;
                node.depth = depth;
                (node.scroll[0], node.scroll[1])
            };
            self.max_depth = self.max_depth.max(depth);
            let grandchildren = std::mem::take(&mut self.nodes[index].children);
            if !grandchildren.is_empty() {
                self.visit(Some(index), &grandchildren, visible, abs, scroll, depth);
            }
            self.nodes[index].children = grandchildren;
        }
        if let Some(index) = parent {
            self.collect_content(index, children);
        }
    }

    /// The scrollable extent of `index` from its direct children: their
    /// laid-out right/bottom edges over the padding box origin, with the
    /// node's own scroll added back so the value does not move when it
    /// scrolls.
    fn collect_content(&mut self, index: usize, children: &[UiNode]) {
        let node = &self.nodes[index];
        if !node.style.scrolls() {
            return;
        }
        let border = node.style.border_width();
        let origin = (node.rect[0] + border, node.rect[1] + border);
        let scroll = node.scroll;
        let mut extent = (0.0_f32, 0.0_f32);
        for &child in children {
            let Some(child_index) = self.by_id.get(&child).copied() else {
                continue;
            };
            let rect = self.nodes[child_index].rect;
            extent.0 = extent.0.max(rect[0] + rect[2] - origin.0 + scroll[0]);
            extent.1 = extent.1.max(rect[1] + rect[3] - origin.1 + scroll[1]);
        }
        self.nodes[index].content_size = [extent.0.max(0.0), extent.1.max(0.0)];
    }

    /// Keep every scroll offset inside its content. Returns whether any
    /// offset moved.
    fn clamp_scrolls(&mut self) -> bool {
        let mut clamped = false;
        for node in self.nodes.iter_mut() {
            if !node.style.scrolls() {
                node.scroll = [0.0; 2];
                node.content_size = [0.0; 2];
                continue;
            }
            let padding = padding_box(node.rect, node.style.border_width());
            let max = [
                (node.content_size[0] - padding[2].max(0.0)).max(0.0),
                (node.content_size[1] - padding[3].max(0.0)).max(0.0),
            ];
            let next = [
                node.scroll[0].clamp(0.0, max[0]),
                node.scroll[1].clamp(0.0, max[1]),
            ];
            if next != node.scroll {
                node.scroll = next;
                clamped = true;
            }
        }
        clamped
    }
}

/// One paint pass: the caller's text stack, image lookup and output list.
struct PaintPass<'a, T: UiText, F: FnMut(&UiImage) -> Option<UiImageRef>> {
    text: &'a mut T,
    images: &'a mut F,
    out: &'a mut Vec<PaintQuad>,
    scale: f32,
    start: usize,
    stopped: bool,
    /// The hovered node first, then its ancestors.
    hover: &'a [UiNode],
    /// The press target first, then its ancestors.
    pressed: &'a [UiNode],
}

impl<T: UiText, F: FnMut(&UiImage) -> Option<UiImageRef>> PaintPass<'_, T, F> {
    fn paint_root(&mut self, tree: &mut UiTree) {
        let clip = physical_rect(tree.root_rect, self.scale);
        let children = std::mem::take(&mut tree.root_children);
        for &child in &children {
            if !self.paint_node(tree, child, clip) {
                break;
            }
        }
        tree.root_children = children;
    }

    /// Paint one node and its subtree; `false` means the quad limit was hit.
    fn paint_node(&mut self, tree: &mut UiTree, id: UiNode, clip: [f32; 4]) -> bool {
        let Some(index) = tree.by_id.get(&id).copied() else {
            return true;
        };
        let (rect, style, clips, has_children, kind) = {
            let node = &tree.nodes[index];
            if !node.visible || !node.laid_out {
                return true;
            }
            (
                node.rect,
                paint_style_of(node, self.hover.contains(&id), self.pressed.contains(&id)),
                node.style.clips_children(),
                !node.children.is_empty(),
                node.content.kind(),
            )
        };
        let phys = physical_rect(rect, self.scale);
        let phys_radius = (style.radius * self.scale).round();
        let border_width = tree.nodes[index].style.border_width();
        let phys_border = (border_width * self.scale).round();
        let visible_fill = style.bg.0[3] > 0.0;
        let visible_border = style.border.0[3] > 0.0 && border_width > 0.0;
        if has_children {
            if visible_fill
                && !self.push(PaintQuad {
                    rect: phys,
                    clip,
                    fill: style.bg.0,
                    border: UiColor::CLEAR.0,
                    radius: phys_radius,
                    border_width: 0.0,
                    texture: PaintTexture::White,
                })
            {
                return false;
            }
            let child_clip = if clips {
                intersect(
                    clip,
                    physical_rect(padding_box(rect, border_width), self.scale),
                )
            } else {
                clip
            };
            let children = std::mem::take(&mut tree.nodes[index].children);
            let mut keep_going = true;
            for &child in &children {
                if !self.paint_node(tree, child, child_clip) {
                    keep_going = false;
                    break;
                }
            }
            tree.nodes[index].children = children;
            if !keep_going {
                return false;
            }
            if visible_border
                && !self.push(PaintQuad {
                    rect: phys,
                    clip,
                    fill: UiColor::CLEAR.0,
                    border: style.border.0,
                    radius: phys_radius,
                    border_width: phys_border,
                    texture: PaintTexture::White,
                })
            {
                return false;
            }
            return true;
        }
        if (visible_fill || visible_border)
            && !self.push(PaintQuad {
                rect: phys,
                clip,
                fill: style.bg.0,
                border: if visible_border {
                    style.border.0
                } else {
                    UiColor::CLEAR.0
                },
                radius: phys_radius,
                border_width: if visible_border { phys_border } else { 0.0 },
                texture: PaintTexture::White,
            })
        {
            return false;
        }
        match kind {
            UiKind::Label => self.paint_label(tree, index, clip, rect, border_width, style.color),
            UiKind::Image => self.paint_image(tree, index, clip, rect, border_width, style.radius),
            UiKind::Panel => true,
        }
    }

    fn paint_label(
        &mut self,
        tree: &mut UiTree,
        index: usize,
        clip: [f32; 4],
        rect: [f32; 4],
        border_width: f32,
        color: UiColor,
    ) -> bool {
        if tree.nodes[index].text_failed {
            return true;
        }
        let (id, px, line_height, align, wrap, padding) = {
            let node = &tree.nodes[index];
            (
                node.id,
                node.style.text_px(),
                node.style.line_height(),
                node.style.text_align(),
                node.style.wraps_text(),
                node.style.padding.unwrap_or_default(),
            )
        };
        let content = content_box(rect, border_width, padding);
        let content_phys = physical_rect(content, self.scale);
        let max_width = if wrap {
            Some(content[2].max(0.0))
        } else {
            None
        };
        let mut glyphs = Vec::new();
        let mut icons = Vec::new();
        let painted = {
            let NodeContent::Label(spans) = &tree.nodes[index].content else {
                return true;
            };
            let spec = UiTextSpec {
                spans,
                px,
                color: color.0,
                line_height,
                align,
            };
            self.text.paint(
                &spec,
                max_width,
                (content_phys[0], content_phys[1]),
                self.scale,
                UiTextOut {
                    glyphs: &mut glyphs,
                    icons: &mut icons,
                },
            )
        };
        if let Err(error) = painted {
            tree.push_error(format!("label {}: {error}", id.0));
            return true;
        }
        let glyph_clip = intersect(clip, content_phys);
        for mut quad in glyphs {
            quad.clip = glyph_clip;
            if !self.push(quad) {
                return false;
            }
        }
        for icon in icons {
            let NodeContent::Label(spans) = &tree.nodes[index].content else {
                break;
            };
            let Some(UiSpan::Icon { image, .. }) = spans.get(icon.span) else {
                continue;
            };
            let Some(image_ref) = (self.images)(image) else {
                continue;
            };
            if !self.push(PaintQuad {
                rect: icon.rect,
                clip: glyph_clip,
                fill: image.tint.0,
                border: UiColor::CLEAR.0,
                radius: -1.0,
                border_width: 0.0,
                texture: PaintTexture::Image {
                    slot: image_ref.slot,
                    uv: image_ref.uv,
                },
            }) {
                return false;
            }
        }
        true
    }

    fn paint_image(
        &mut self,
        tree: &mut UiTree,
        index: usize,
        clip: [f32; 4],
        rect: [f32; 4],
        border_width: f32,
        radius: f32,
    ) -> bool {
        let (id, slice, tint, padding, warned, image_ref) = {
            let node = &tree.nodes[index];
            let NodeContent::Image(image) = &node.content else {
                return true;
            };
            let Some(image_ref) = (self.images)(image) else {
                return true;
            };
            (
                node.id,
                image.slice,
                image.tint,
                node.style.padding.unwrap_or_default(),
                node.slice_warned,
                image_ref,
            )
        };
        let content = content_box(rect, border_width, padding);
        let sliced = slice.is_some_and(|slice| slice.iter().any(|edge| *edge > 0.0));
        if !sliced {
            return self.push(PaintQuad {
                rect: physical_rect(content, self.scale),
                clip,
                fill: tint.0,
                border: UiColor::CLEAR.0,
                radius: (radius * self.scale).round(),
                border_width: 0.0,
                texture: PaintTexture::Image {
                    slot: image_ref.slot,
                    uv: image_ref.uv,
                },
            });
        }
        // A sliced image never takes the rounded-corner mask: the corners are
        // the texture's own and a mask would cut them.
        let plain = |pass: &mut Self| {
            pass.push(PaintQuad {
                rect: physical_rect(content, pass.scale),
                clip,
                fill: tint.0,
                border: UiColor::CLEAR.0,
                radius: -1.0,
                border_width: 0.0,
                texture: PaintTexture::Image {
                    slot: image_ref.slot,
                    uv: image_ref.uv,
                },
            })
        };
        let slice = slice.unwrap_or([0.0; 4]);
        let [top, right, bottom, left] = slice;
        let [source_width, source_height] = image_ref.region_pixels;
        let width = content[2].max(0.0);
        let height = content[3].max(0.0);
        if width <= 0.0 || height <= 0.0 {
            return true;
        }
        if !(source_width.is_finite()
            && source_height.is_finite()
            && source_width > 0.0
            && source_height > 0.0)
        {
            // Without the source region's pixel size the lines cannot be
            // placed; the host hands one over for every ready sliced texture,
            // so this is a plain fallback, never a panic.
            return plain(self);
        }
        let oversized = left + right > source_width || top + bottom > source_height;
        if oversized && !warned {
            tree.nodes[index].slice_warned = true;
            tree.push_error(format!(
                "image {}: slice lines exceed the {source_width}x{source_height} source region; scaled down",
                id.0
            ));
        }
        // One ratio shrinks the four lines to fit both the node and the
        // source region: the corners stay square and the node too small for
        // its slices scales them down instead of hiding a corner.
        let mut k = 1.0f32;
        if left + right > 0.0 {
            k = k
                .min(width / (left + right))
                .min(source_width / (left + right));
        }
        if top + bottom > 0.0 {
            k = k
                .min(height / (top + bottom))
                .min(source_height / (top + bottom));
        }
        let k = if k.is_finite() && k > 0.0 {
            k.min(1.0)
        } else {
            0.0
        };
        if k == 0.0 {
            return true;
        }
        let left = left * k;
        let right = right * k;
        let top = top * k;
        let bottom = bottom * k;
        let x0 = content[0];
        let x1 = x0 + width;
        let y0 = content[1];
        let y1 = y0 + height;

        // Each column and row is `[dst start, dst end, src start, src end]`.
        // Columns and rows share their boundary values, so rounding each
        // boundary once makes neighbouring quads meet exactly on the surface.
        let mut columns = [[0.0f32; 4]; 3];
        let mut column_count = 0;
        if left > 0.0 {
            columns[column_count] = [x0, x0 + left, 0.0, left];
            column_count += 1;
        }
        columns[column_count] = [x0 + left, x1 - right, left, source_width - right];
        column_count += 1;
        if right > 0.0 {
            columns[column_count] = [x1 - right, x1, source_width - right, source_width];
            column_count += 1;
        }
        let mut rows = [[0.0f32; 4]; 3];
        let mut row_count = 0;
        if top > 0.0 {
            rows[row_count] = [y0, y0 + top, 0.0, top];
            row_count += 1;
        }
        rows[row_count] = [y0 + top, y1 - bottom, top, source_height - bottom];
        row_count += 1;
        if bottom > 0.0 {
            rows[row_count] = [y1 - bottom, y1, source_height - bottom, source_height];
            row_count += 1;
        }

        let [u0, v0, u1, v1] = image_ref.uv;
        let half_u = (u1 - u0) * 0.5 / source_width;
        let half_v = (v1 - v0) * 0.5 / source_height;
        for row in &rows[..row_count] {
            let py0 = (row[0] * self.scale).round();
            let py1 = (row[1] * self.scale).round();
            if py1 <= py0 {
                continue;
            }
            let v_from = v0 + (v1 - v0) * row[2] / source_height + half_v;
            let v_to = v0 + (v1 - v0) * row[3] / source_height - half_v;
            let (v_from, v_to) = if v_from <= v_to {
                (v_from, v_to)
            } else {
                ((v_from + v_to) * 0.5, (v_from + v_to) * 0.5)
            };
            for column in &columns[..column_count] {
                let px0 = (column[0] * self.scale).round();
                let px1 = (column[1] * self.scale).round();
                // Only a zero target block disappears. A source middle span
                // that k collapsed to zero still fills its target block: the
                // uv midpoint rule above stretches one source line across it,
                // so an oversized slice leaves no hole in the panel.
                if px1 <= px0 {
                    continue;
                }
                let u_from = u0 + (u1 - u0) * column[2] / source_width + half_u;
                let u_to = u0 + (u1 - u0) * column[3] / source_width - half_u;
                let (u_from, u_to) = if u_from <= u_to {
                    (u_from, u_to)
                } else {
                    ((u_from + u_to) * 0.5, (u_from + u_to) * 0.5)
                };
                if !self.push(PaintQuad {
                    rect: [px0, py0, px1, py1],
                    clip,
                    fill: tint.0,
                    border: UiColor::CLEAR.0,
                    radius: -1.0,
                    border_width: 0.0,
                    texture: PaintTexture::Image {
                        slot: image_ref.slot,
                        uv: [u_from, v_from, u_to, v_to],
                    },
                }) {
                    return false;
                }
            }
        }
        true
    }

    /// Append a quad unless this paint already produced [`MAX_QUADS`].
    fn push(&mut self, quad: PaintQuad) -> bool {
        if self.stopped {
            return false;
        }
        if self.out.len() - self.start >= MAX_QUADS {
            self.stopped = true;
            return false;
        }
        self.out.push(quad);
        true
    }
}

/// The layout style of the implicit root for a viewport (or, before one is
/// set, an automatic size).
fn root_style(viewport: Option<(f32, f32)>) -> Style {
    let size = match viewport {
        Some((width, height)) => Size {
            width: Dimension::length(width),
            height: Dimension::length(height),
        },
        None => Size::auto(),
    };
    Style {
        display: Display::Flex,
        flex_direction: FlexDirection::Column,
        position: Position::Relative,
        size,
        ..Style::default()
    }
}

/// The taffy style of a node.
fn taffy_style(style: &UiStyle, kind: UiKind) -> Style {
    let mut out = Style {
        display: if style.shown() {
            Display::Flex
        } else {
            Display::None
        },
        position: match style.position.unwrap_or_default() {
            UiPosition::Relative => Position::Relative,
            UiPosition::Absolute => Position::Absolute,
        },
        ..Style::default()
    };
    if kind == UiKind::Panel {
        out.flex_direction = match style.direction.unwrap_or_default() {
            UiDirection::Row => FlexDirection::Row,
            UiDirection::Column => FlexDirection::Column,
        };
        out.flex_wrap = if style.wrap.unwrap_or(false) {
            FlexWrap::Wrap
        } else {
            FlexWrap::NoWrap
        };
    }
    out.justify_content = match style.justify.unwrap_or_default() {
        UiJustify::Start => JustifyContent::START,
        UiJustify::End => JustifyContent::END,
        UiJustify::Center => JustifyContent::CENTER,
        UiJustify::SpaceBetween => JustifyContent::SPACE_BETWEEN,
        UiJustify::SpaceAround => JustifyContent::SPACE_AROUND,
    };
    out.align_items = match style.align {
        Some(align) => align_items(align),
        None => AlignItems::NORMAL,
    };
    out.align_self = style.alignSelf.map(align_items);
    out.align_content = match style.alignContent {
        Some(align) => align_content(align),
        None => AlignContent::NORMAL,
    };
    let gap = style.gap.unwrap_or(0.0);
    out.gap = Size {
        width: LengthPercentage::length(style.gapColumn.unwrap_or(gap)),
        height: LengthPercentage::length(style.gapRow.unwrap_or(gap)),
    };
    out.flex_grow = style.grow.unwrap_or(0.0);
    out.flex_shrink = style.shrink.unwrap_or(1.0);
    out.flex_basis = dimension(style.basis.unwrap_or_default());
    out.size = Size {
        width: dimension(style.width.unwrap_or_default()),
        height: dimension(style.height.unwrap_or_default()),
    };
    out.min_size = Size {
        width: length_percentage_auto(style.minWidth.unwrap_or_default()),
        height: length_percentage_auto(style.minHeight.unwrap_or_default()),
    };
    out.max_size = Size {
        width: length_percentage_auto(style.maxWidth.unwrap_or_default()),
        height: length_percentage_auto(style.maxHeight.unwrap_or_default()),
    };
    if let Some(padding) = style.padding {
        out.padding = edges(padding);
    }
    if let Some(margin) = style.margin {
        out.margin = Rect {
            left: LengthPercentageAuto::length(margin.0[3]),
            right: LengthPercentageAuto::length(margin.0[1]),
            top: LengthPercentageAuto::length(margin.0[0]),
            bottom: LengthPercentageAuto::length(margin.0[2]),
        };
    }
    let border = LengthPercentage::length(style.border_width());
    out.border = Rect {
        left: border,
        right: border,
        top: border,
        bottom: border,
    };
    if let Some(inset) = style.inset {
        out.inset = Rect {
            left: length_percentage_auto(inset.0[3]),
            right: length_percentage_auto(inset.0[1]),
            top: length_percentage_auto(inset.0[0]),
            bottom: length_percentage_auto(inset.0[2]),
        };
    }
    out
}

fn dimension(value: UiVal) -> Dimension {
    match value {
        UiVal::Auto => Dimension::auto(),
        UiVal::Px(px) => Dimension::length(px),
        UiVal::Percent(percent) => Dimension::percent(percent / 100.0),
    }
}

fn length_percentage_auto(value: UiVal) -> LengthPercentageAuto {
    match value {
        UiVal::Auto => LengthPercentageAuto::auto(),
        UiVal::Px(px) => LengthPercentageAuto::length(px),
        UiVal::Percent(percent) => LengthPercentageAuto::percent(percent / 100.0),
    }
}

fn edges(edges: UiEdges) -> Rect<LengthPercentage> {
    Rect {
        left: LengthPercentage::length(edges.0[3]),
        right: LengthPercentage::length(edges.0[1]),
        top: LengthPercentage::length(edges.0[0]),
        bottom: LengthPercentage::length(edges.0[2]),
    }
}

fn align_items(align: UiAlign) -> AlignItems {
    match align {
        UiAlign::Start => AlignItems::START,
        UiAlign::End => AlignItems::END,
        UiAlign::Center => AlignItems::CENTER,
        UiAlign::Stretch => AlignItems::STRETCH,
    }
}

fn align_content(align: UiAlign) -> AlignContent {
    match align {
        UiAlign::Start => AlignContent::START,
        UiAlign::End => AlignContent::END,
        UiAlign::Center => AlignContent::CENTER,
        UiAlign::Stretch => AlignContent::STRETCH,
    }
}

/// Normalized text: paragraph separators and TAB become one space each.
fn normalize_text(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '\n' | '\r' | '\t' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}' => {
                ' '
            }
            other => other,
        })
        .collect()
}

/// A label's content with every text run normalized and the span and text
/// byte limits enforced.
fn prepare_label(content: UiContent) -> Result<Vec<UiSpan>, String> {
    let spans = match content {
        UiContent::Plain(text) => {
            check_label_text_bytes(text.len())?;
            return Ok(vec![UiSpan::Text {
                text: normalize_text(&text),
                px: None,
                color: None,
            }]);
        }
        UiContent::Spans(spans) => spans,
    };
    if spans.len() > MAX_SPANS {
        return Err(format!("a label holds at most {MAX_SPANS} spans"));
    }
    let mut icons = 0;
    let mut text_bytes = 0usize;
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        match span {
            UiSpan::Text { text, px, color } => {
                if let Some(px) = px {
                    if !px.is_finite() || !(1.0..=512.0).contains(&px) {
                        return Err("span px: a font size must be between 1 and 512".to_owned());
                    }
                }
                if let Some(color) = color {
                    if !color.0.iter().all(|channel| channel.is_finite()) {
                        return Err("span color: color channels must be finite".to_owned());
                    }
                }
                text_bytes = text_bytes.saturating_add(text.len());
                out.push(UiSpan::Text {
                    text: normalize_text(&text),
                    px,
                    color,
                });
            }
            UiSpan::Icon { image, size } => {
                icons += 1;
                if image.slice.is_some() {
                    return Err("icon: slice belongs to an image node, not a span".to_owned());
                }
                check_image(&image)?;
                if !size.is_finite() || size <= 0.0 {
                    return Err("icon size: must be positive and finite".to_owned());
                }
                out.push(UiSpan::Icon { image, size });
            }
        }
    }
    check_label_text_bytes(text_bytes)?;
    if icons > MAX_ICONS {
        return Err(format!("a label holds at most {MAX_ICONS} icon spans"));
    }
    Ok(out)
}

/// Whether `bytes` fits one label's text budget.
fn check_label_text_bytes(bytes: usize) -> Result<(), String> {
    if bytes > MAX_LABEL_TEXT_BYTES {
        Err(format!(
            "a label holds at most {MAX_LABEL_TEXT_BYTES} bytes of text, got {bytes}"
        ))
    } else {
        Ok(())
    }
}

/// Record an error, dropping the oldest once the cap is reached.
fn record_error(errors: &mut Vec<String>, message: String) {
    if errors.len() >= MAX_ERRORS {
        errors.remove(0);
    }
    errors.push(message);
}

fn zero_size() -> Size<f32> {
    Size {
        width: 0.0,
        height: 0.0,
    }
}

fn rect_of(layout: &Layout) -> [f32; 4] {
    [
        layout.location.x,
        layout.location.y,
        layout.size.width,
        layout.size.height,
    ]
}

/// A border box as `x, y, width, height` reduced by the border width: the
/// padding box.
fn padding_box(rect: [f32; 4], border_width: f32) -> [f32; 4] {
    [
        rect[0] + border_width,
        rect[1] + border_width,
        rect[2] - border_width * 2.0,
        rect[3] - border_width * 2.0,
    ]
}

/// The padding box as an `x0, y0, x1, y1` clip — the format [`intersect`]
/// and the hit test use.
fn padding_clip(rect: [f32; 4], border_width: f32) -> [f32; 4] {
    let padding = padding_box(rect, border_width);
    [
        padding[0],
        padding[1],
        padding[0] + padding[2],
        padding[1] + padding[3],
    ]
}

/// A border box reduced by the border width and the padding: the content box.
fn content_box(rect: [f32; 4], border_width: f32, padding: UiEdges) -> [f32; 4] {
    let [top, right, bottom, left] = padding.0;
    [
        rect[0] + border_width + left,
        rect[1] + border_width + top,
        rect[2] - (border_width + left) - (border_width + right),
        rect[3] - (border_width + top) - (border_width + bottom),
    ]
}

/// A `x0, y0, x1, y1` clip contains the point.
fn clip_contains(clip: [f32; 4], point: (f32, f32)) -> bool {
    point.0 >= clip[0] && point.0 < clip[2] && point.1 >= clip[1] && point.1 < clip[3]
}

/// The drawing fields a node paints with: its own, then the `hover` patch,
/// then the `active` one. Only the four fields are touched; nothing is
/// cloned and no layout value is read or written.
fn paint_style_of(node: &Node, hovered: bool, pressed: bool) -> UiPaintStyle {
    let mut style = UiPaintStyle {
        bg: node.style.bg(),
        border: node.style.border_color(),
        radius: node.style.radius(),
        color: node.style.text_color(),
    };
    if hovered {
        if let Some(state) = node.style.hover {
            apply_state_style(&mut style, state);
        }
    }
    if pressed {
        if let Some(state) = node.style.active {
            apply_state_style(&mut style, state);
        }
    }
    style
}

fn apply_state_style(style: &mut UiPaintStyle, state: UiStateStyle) {
    if let Some(bg) = state.bg {
        style.bg = bg;
    }
    if let Some(border) = state.border {
        style.border = border;
    }
    if let Some(radius) = state.radius {
        style.radius = radius;
    }
    if let Some(color) = state.color {
        style.color = color;
    }
}

/// Whether a node paints anything: a panel with a visible fill or border, a
/// label with a paintable span, or an image (which the host resolves).
fn paints(node: &Node) -> bool {
    match &node.content {
        NodeContent::Panel => {
            node.style.bg().0[3] > 0.0
                || (node.style.border_color().0[3] > 0.0 && node.style.border_width() > 0.0)
        }
        NodeContent::Label(spans) => spans.iter().any(|span| match span {
            UiSpan::Text { text, .. } => !text.is_empty(),
            UiSpan::Icon { .. } => true,
        }),
        NodeContent::Image(_) => true,
    }
}

/// A logical `x, y, width, height` box contains the point (top-left
/// inclusive, bottom-right exclusive).
fn rect_contains(rect: [f32; 4], point: (f32, f32)) -> bool {
    point.0 >= rect[0]
        && point.0 < rect[0] + rect[2]
        && point.1 >= rect[1]
        && point.1 < rect[1] + rect[3]
}

/// A logical `x, y, width, height` to rounded surface pixels.
fn physical_rect(rect: [f32; 4], scale: f32) -> [f32; 4] {
    [
        (rect[0] * scale).round(),
        (rect[1] * scale).round(),
        ((rect[0] + rect[2]) * scale).round(),
        ((rect[1] + rect[3]) * scale).round(),
    ]
}

/// The intersection of two `x0, y0, x1, y1` boxes. Boxes that do not
/// overlap (inverted on either axis) collapse to a zero-area box at the
/// corner they would share, never to a negative width or height that a
/// paint quad or a clip would carry.
fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x1 < x0 || y1 < y0 {
        [x0, y0, x0, y0]
    } else {
        [x0, y0, x1, y1]
    }
}

#[cfg(test)]
mod tests {
    use super::{intersect, UiNode, UiTree};
    use crate::style::{
        UiAlign, UiDirection, UiInset, UiJustify, UiNodeAdd, UiPosition, UiStylePatch, UiVal,
    };
    use crate::text::{UiContent, UiSpan, UiText, UiTextOut, UiTextSize, UiTextSpec};

    #[test]
    fn an_inverted_intersection_collapses_to_zero_area() {
        assert_eq!(
            intersect([0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]),
            [20.0, 20.0, 20.0, 20.0],
            "disjoint on both axes"
        );
        assert_eq!(
            intersect([20.0, 0.0, 30.0, 10.0], [0.0, 0.0, 10.0, 10.0]),
            [20.0, 0.0, 20.0, 0.0],
            "disjoint on x only"
        );
        assert_eq!(
            intersect([0.0, 20.0, 10.0, 30.0], [0.0, 0.0, 10.0, 10.0]),
            [0.0, 20.0, 0.0, 20.0],
            "disjoint on y only"
        );
        assert_eq!(
            intersect([0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 20.0]),
            [5.0, 5.0, 10.0, 10.0],
            "an overlapping pair is unchanged"
        );
    }

    #[test]
    fn churn_reuses_freed_slots_and_keeps_the_node_vec_bounded() {
        struct FixedText;

        impl UiText for FixedText {
            fn measure(
                &mut self,
                _text: &UiTextSpec<'_>,
                _max_width: Option<f32>,
            ) -> Result<UiTextSize, String> {
                Ok(UiTextSize {
                    width: 50.0,
                    height: 10.0,
                })
            }

            fn paint(
                &mut self,
                _text: &UiTextSpec<'_>,
                _max_width: Option<f32>,
                _origin: (f32, f32),
                _scale: f32,
                _out: UiTextOut<'_>,
            ) -> Result<(), String> {
                Ok(())
            }
        }

        let rounds = 1usize << 12;
        let mut tree = UiTree::new();
        tree.set_viewport(100.0, 100.0);
        for id in 1..=rounds {
            let id = UiNode(id as u32);
            tree.add(id, UiNode(0), UiNodeAdd::default())
                .expect("panel added");
            assert!(tree.remove(id));
        }
        assert_eq!(tree.counts().nodes, 0);
        assert!(
            tree.nodes.len() <= 4,
            "churn reuses freed slots, got {} slots",
            tree.nodes.len()
        );

        // The reused slot must stay consistent with the taffy context: a
        // label laid out from it measures its own slot, not a stale index.
        let id = UiNode(rounds as u32 + 1);
        tree.add(
            id,
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Plain("x".to_owned())),
                ..UiNodeAdd::default()
            },
        )
        .expect("a label reuses a freed slot");
        let mut text = FixedText;
        tree.layout(&mut text);
        assert_eq!(tree.rect(id), Some([0.0, 0.0, 100.0, 10.0]));
        assert_eq!(tree.counts().labels, 1);
    }

    #[test]
    fn set_text_remeasures_and_grows_the_parent_row() {
        struct CharText;

        impl UiText for CharText {
            fn measure(
                &mut self,
                text: &UiTextSpec<'_>,
                _max_width: Option<f32>,
            ) -> Result<UiTextSize, String> {
                let chars: usize = text
                    .spans
                    .iter()
                    .map(|span| match span {
                        UiSpan::Text { text, .. } => text.chars().count(),
                        UiSpan::Icon { .. } => 0,
                    })
                    .sum();
                Ok(UiTextSize {
                    width: chars as f32 * 10.0,
                    height: 20.0,
                })
            }

            fn paint(
                &mut self,
                _text: &UiTextSpec<'_>,
                _max_width: Option<f32>,
                _origin: (f32, f32),
                _scale: f32,
                _out: UiTextOut<'_>,
            ) -> Result<(), String> {
                Ok(())
            }
        }

        let mut tree = UiTree::new();
        tree.set_viewport(200.0, 100.0);

        let outer = UiNode(1);
        tree.add(
            outer,
            UiNode(0),
            UiNodeAdd {
                style: UiStylePatch {
                    position: Some(UiPosition::Absolute),
                    inset: Some(UiInset([
                        UiVal::Px(0.0),
                        UiVal::Px(0.0),
                        UiVal::Auto,
                        UiVal::Px(0.0),
                    ])),
                    height: Some(UiVal::Px(48.0)),
                    direction: Some(UiDirection::Row),
                    justify: Some(UiJustify::Center),
                    align: Some(UiAlign::Center),
                    ..UiStylePatch::default()
                },
                ..UiNodeAdd::default()
            },
        )
        .expect("outer row added");

        let row = UiNode(2);
        tree.add(
            row,
            outer,
            UiNodeAdd {
                style: UiStylePatch {
                    direction: Some(UiDirection::Row),
                    gap: Some(8.0),
                    align: Some(UiAlign::Center),
                    ..UiStylePatch::default()
                },
                ..UiNodeAdd::default()
            },
        )
        .expect("inner row added");

        let gold = UiNode(3);
        tree.add(
            gold,
            row,
            UiNodeAdd {
                text: Some(UiContent::Plain("Gold".to_owned())),
                ..UiNodeAdd::default()
            },
        )
        .expect("gold label added");

        let number = UiNode(4);
        tree.add(
            number,
            row,
            UiNodeAdd {
                text: Some(UiContent::Plain("220".to_owned())),
                ..UiNodeAdd::default()
            },
        )
        .expect("number label added");

        let mut text = CharText;
        tree.layout(&mut text);
        let before_row = tree.rect(row).expect("inner row laid out");
        let before_number = tree.rect(number).expect("number label laid out");
        assert_eq!(before_number[2], 30.0, "220 measures three chars wide");
        assert_eq!(before_row[2], 40.0 + 8.0 + 30.0, "gold plus gap plus 220");

        tree.set_text(number, UiContent::Plain("1,190".to_owned()))
            .expect("text replaced");
        tree.layout(&mut text);
        let after_row = tree.rect(row).expect("inner row laid out again");
        let after_number = tree.rect(number).expect("number label laid out again");
        assert_eq!(
            after_number[2], 50.0,
            "the label remeasures at its new text width"
        );
        assert_eq!(
            after_row[2] - before_row[2],
            20.0,
            "the parent row grows with the label"
        );
    }
}
