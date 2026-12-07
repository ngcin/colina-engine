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
    UiPosition, UiStyle, UiStylePatch, UiVal,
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
    /// The last layout's border box, absolute and in logical pixels.
    rect: [f32; 4],
    /// Whether the node and all of its ancestors are shown.
    visible: bool,
    /// Whether the last layout placed the node (it did unless it is hidden).
    laid_out: bool,
    /// Whether the text stack refused to lay this label out.
    text_failed: bool,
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
        if let Err(error) = add.style.check(kind) {
            return self.reject(error);
        }
        if kind == UiKind::Label && self.counts.labels >= MAX_LABELS {
            return self.reject(format!("the tree holds at most {MAX_LABELS} labels"));
        }
        let content = match Self::prepare_content(kind, add.text, add.image) {
            Ok(content) => content,
            Err(error) => return self.reject(error),
        };
        let style = taffy_style(&add.style, kind);
        let taffy_node = match kind {
            UiKind::Label => self.taffy.new_leaf_with_context(style, self.nodes.len()),
            _ => self.taffy.new_leaf(style),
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
        let index = self.nodes.len();
        self.nodes.push(Node {
            id,
            parent,
            taffy: taffy_node,
            content,
            style: add.style,
            children: Vec::new(),
            depth,
            rect: [0.0; 4],
            visible: false,
            laid_out: false,
            text_failed: false,
        });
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
    pub fn set_style(&mut self, id: UiNode, patch: UiStylePatch) -> Result<(), String> {
        let Some(index) = self.live_index(id) else {
            return self.reject(format!("node {} is not live", id.0));
        };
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
    /// outgrow a `hidden` node's padding box are cut off at it (the cut is a
    /// rectangle; rounded corners never cut). A label's lines start at the
    /// top-left of its content box, sit in it by `textAlign`, and are always
    /// cut off at it; each icon span paints `image` where the text left a
    /// box for it, as `images` resolved it. Paint stops at [`MAX_QUADS`].
    pub fn paint(
        &mut self,
        scale: f32,
        text: &mut impl UiText,
        images: &mut impl FnMut(&UiImage) -> Option<UiImageRef>,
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
        let start = out.len();
        let (produced, glyphs, stopped) = {
            let mut pass = PaintPass {
                text,
                images,
                out,
                scale,
                start,
                stopped: false,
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

    /// Where the last layout put a live node: `x, y, width, height` in
    /// logical pixels from the top-left of the viewport, border box
    /// included. `None` for the root, a hidden node and an unknown id.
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

    pub fn counts(&self) -> UiCounts {
        self.counts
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
        self.nodes[index].visible = false;
        self.nodes[index].laid_out = false;
        self.nodes[index].text_failed = false;
    }

    /// Read every laid-out node's absolute rectangle from taffy; return the
    /// deepest level.
    fn collect_layouts(&mut self) -> usize {
        let children = std::mem::take(&mut self.root_children);
        let max_depth = {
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
            reader.visit(&children, true, (0.0, 0.0), 0);
            reader.max_depth
        };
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

/// Visits every node under the root and stores its absolute rectangle.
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
        children: &[UiNode],
        parent_visible: bool,
        parent_abs: (f32, f32),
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
                parent_abs.0 + layout.location.x,
                parent_abs.1 + layout.location.y,
            );
            let visible = parent_visible && shown;
            let depth = parent_depth + 1;
            {
                let node = &mut self.nodes[index];
                node.rect = [abs.0, abs.1, layout.size.width, layout.size.height];
                node.visible = visible;
                node.laid_out = visible;
                node.depth = depth;
            }
            self.max_depth = self.max_depth.max(depth);
            let grandchildren = std::mem::take(&mut self.nodes[index].children);
            if !grandchildren.is_empty() {
                self.visit(&grandchildren, visible, abs, depth);
            }
            self.nodes[index].children = grandchildren;
        }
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
        if !tree.nodes[index].visible || !tree.nodes[index].laid_out {
            return true;
        }
        let (rect, fill, border, border_width, radius, clips, has_children) = {
            let node = &tree.nodes[index];
            (
                node.rect,
                node.style.bg(),
                node.style.border_color(),
                node.style.border_width(),
                node.style.radius(),
                node.style.clips_children(),
                !node.children.is_empty(),
            )
        };
        let phys = physical_rect(rect, self.scale);
        let phys_radius = (radius * self.scale).round();
        let phys_border = (border_width * self.scale).round();
        let visible_fill = fill.0[3] > 0.0;
        let visible_border = border.0[3] > 0.0 && border_width > 0.0;
        if has_children {
            if visible_fill
                && !self.push(PaintQuad {
                    rect: phys,
                    clip,
                    fill: fill.0,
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
                    border: border.0,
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
                fill: fill.0,
                border: if visible_border {
                    border.0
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
        match tree.nodes[index].content.kind() {
            UiKind::Label => self.paint_label(tree, index, clip, rect, border_width),
            UiKind::Image => self.paint_image(tree, index, clip, rect, border_width),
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
    ) -> bool {
        if tree.nodes[index].text_failed {
            return true;
        }
        let (id, px, color, line_height, align, wrap, padding) = {
            let node = &tree.nodes[index];
            (
                node.id,
                node.style.text_px(),
                node.style.text_color(),
                node.style.line_height(),
                node.style.text_align(),
                node.style.wraps_text(),
                node.style.padding.unwrap_or_default(),
            )
        };
        let content = content_box(rect, border_width, padding);
        let content_phys = physical_rect(content, self.scale);
        let max_width = if wrap {
            Some((content[2] - content[0]).max(0.0))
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
    ) -> bool {
        let (image_ref, tint, padding, radius) = {
            let node = &tree.nodes[index];
            let NodeContent::Image(image) = &node.content else {
                return true;
            };
            let Some(image_ref) = (self.images)(image) else {
                return true;
            };
            (
                image_ref,
                image.tint,
                node.style.padding.unwrap_or_default(),
                node.style.radius(),
            )
        };
        let content_phys = physical_rect(content_box(rect, border_width, padding), self.scale);
        self.push(PaintQuad {
            rect: content_phys,
            clip,
            fill: tint.0,
            border: UiColor::CLEAR.0,
            radius: (radius * self.scale).round(),
            border_width: 0.0,
            texture: PaintTexture::Image {
                slot: image_ref.slot,
                uv: image_ref.uv,
            },
        })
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

/// A label's content with every text run normalized and the span limits
/// enforced.
fn prepare_label(content: UiContent) -> Result<Vec<UiSpan>, String> {
    let spans = match content {
        UiContent::Plain(text) => {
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
                out.push(UiSpan::Text {
                    text: normalize_text(&text),
                    px,
                    color,
                });
            }
            UiSpan::Icon { image, size } => {
                icons += 1;
                check_image(&image)?;
                if !size.is_finite() || size <= 0.0 {
                    return Err("icon size: must be positive and finite".to_owned());
                }
                out.push(UiSpan::Icon { image, size });
            }
        }
    }
    if icons > MAX_ICONS {
        return Err(format!("a label holds at most {MAX_ICONS} icon spans"));
    }
    Ok(out)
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

/// A logical `x, y, width, height` to rounded surface pixels.
fn physical_rect(rect: [f32; 4], scale: f32) -> [f32; 4] {
    [
        (rect[0] * scale).round(),
        (rect[1] * scale).round(),
        ((rect[0] + rect[2]) * scale).round(),
        ((rect[1] + rect[3]) * scale).round(),
    ]
}

fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}
