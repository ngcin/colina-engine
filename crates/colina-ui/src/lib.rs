//! colina runtime panel layer: a retained node tree, laid out with flexbox
//! and painted as screen-space quads.
//!
//! The crate is a leaf. It knows taffy, its own style and paint types and
//! nothing else: no engine, renderer, VM, font or GPU. A host owns the tree —
//! it hands in nodes and edits, asks for a layout and a frame of
//! [`PaintQuad`]s, and turns those into its own draw data.
//!
//! - [`UiTree`] holds the nodes. Every argument a script can influence is
//!   checked before anything changes, and a bad one is an `Err` that leaves
//!   the tree as it was.
//! - [`UiText`] is what the tree needs from a text stack: the size of a
//!   label's content and its glyph quads. The host implements it; the tree
//!   only decides where a label goes and how big it is.
//! - Sizes in the tree are logical pixels. [`UiTree::paint`] scales them by
//!   the host's `scale` (physical pixels per logical pixel) and rounds to
//!   whole pixels.
//!
//! Fail-soft: a limit that is reached refuses the one node or quad that
//! crossed it, a label the text stack cannot lay out is reported and skipped,
//! and nothing here panics on data.

mod paint;
mod style;
mod text;
mod tree;

pub use paint::{PaintQuad, PaintTexture, UiImageRef};
pub use style::{
    UiAlign, UiColor, UiDirection, UiDisplay, UiEdges, UiImage, UiInset, UiJustify, UiKind,
    UiNodeAdd, UiOverflow, UiPosition, UiStateStyle, UiStyle, UiStylePatch, UiVal,
};
pub use text::{
    IconBox, UiContent, UiSpan, UiText, UiTextAlign, UiTextOut, UiTextSize, UiTextSpec,
};
pub use tree::{
    ScrollOutcome, UiCounts, UiHit, UiNode, UiPaintStyle, UiTree, MAX_DEPTH, MAX_ICONS, MAX_LABELS,
    MAX_LABEL_TEXT_BYTES, MAX_NODES, MAX_QUADS, MAX_SPANS,
};
