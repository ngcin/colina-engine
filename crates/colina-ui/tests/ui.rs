//! Behavior of the retained tree and its style rules, with a fake text stack.

use colina_ui::{
    IconBox, PaintQuad, PaintTexture, UiColor, UiContent, UiEdges, UiImage, UiImageRef, UiInset,
    UiNode, UiNodeAdd, UiSpan, UiStylePatch, UiText, UiTextOut, UiTextSize, UiTextSpec, UiTree,
    UiVal, MAX_ICONS, MAX_LABELS, MAX_LABEL_TEXT_BYTES, MAX_NODES, MAX_QUADS, MAX_SPANS,
};

/// Kept in step with the tree's `MAX_ERRORS`, which the crate does not
/// re-export.
const ERROR_CAP: usize = 8;

/// A text stack with one 10 px quad per character at the label's own size and
/// a line height of `px * lineHeight`. It wraps greedily when given a width.
struct FakeText {
    measures: usize,
    paints: usize,
    seen: Vec<Vec<UiSpan>>,
    fail_measure: bool,
    fail_paint: bool,
}

impl FakeText {
    fn new() -> Self {
        Self {
            measures: 0,
            paints: 0,
            seen: Vec::new(),
            fail_measure: false,
            fail_paint: false,
        }
    }
}

impl UiText for FakeText {
    fn measure(
        &mut self,
        spec: &UiTextSpec<'_>,
        max_width: Option<f32>,
    ) -> Result<UiTextSize, String> {
        self.measures += 1;
        self.seen.push(spec.spans.to_vec());
        if self.fail_measure {
            return Err("measure refused".to_owned());
        }
        let mut width = 0.0;
        for span in spec.spans {
            match span {
                UiSpan::Text { text, px, .. } => {
                    width += text.chars().count() as f32 * px.unwrap_or(spec.px);
                }
                UiSpan::Icon { size, .. } => width += *size,
            }
        }
        let line = spec.px * spec.line_height;
        let (width, height) = match max_width {
            Some(max) if max > 0.0 && width > max => {
                let lines = (width / max).ceil();
                (max, lines * line)
            }
            _ => (width, line),
        };
        Ok(UiTextSize { width, height })
    }

    fn paint(
        &mut self,
        spec: &UiTextSpec<'_>,
        max_width: Option<f32>,
        origin: (f32, f32),
        scale: f32,
        out: UiTextOut<'_>,
    ) -> Result<(), String> {
        self.paints += 1;
        self.seen.push(spec.spans.to_vec());
        if self.fail_paint {
            return Err("paint refused".to_owned());
        }
        let line = spec.px * spec.line_height * scale;
        let left = origin.0;
        let mut x = origin.0;
        let mut y = origin.1;
        for (index, span) in spec.spans.iter().enumerate() {
            match span {
                UiSpan::Text { text, px, color } => {
                    let advance = px.unwrap_or(spec.px) * scale;
                    let fill = color.map(|color| color.0).unwrap_or(spec.color);
                    for _ in text.chars() {
                        if let Some(max) = max_width {
                            if max > 0.0 && x + advance > left + max * scale {
                                x = left;
                                y += line;
                            }
                        }
                        out.glyphs.push(PaintQuad {
                            rect: [x, y, x + advance, y + line],
                            clip: [0.0; 4],
                            fill,
                            border: [0.0; 4],
                            radius: -1.0,
                            border_width: 0.0,
                            texture: PaintTexture::Glyph {
                                page: 0,
                                texels: [0.0, 0.0, 1.0, 1.0],
                            },
                        });
                        x += advance;
                    }
                }
                UiSpan::Icon { size, .. } => {
                    out.icons.push(IconBox {
                        rect: [x, y, x + size * scale, y + size * scale],
                        span: index,
                    });
                    x += size * scale;
                }
            }
        }
        Ok(())
    }
}

fn patch(value: serde_json::Value) -> UiStylePatch {
    serde_json::from_value(value).expect("style patch")
}

fn add_panel(tree: &mut UiTree, id: u32, parent: u32, style: serde_json::Value) {
    tree.add(
        UiNode(id),
        UiNode(parent),
        UiNodeAdd {
            style: patch(style),
            ..UiNodeAdd::default()
        },
    )
    .expect("panel added");
}

fn add_label(tree: &mut UiTree, id: u32, parent: u32, style: serde_json::Value, text: &str) {
    tree.add(
        UiNode(id),
        UiNode(parent),
        UiNodeAdd {
            style: patch(style),
            text: Some(UiContent::Plain(text.to_owned())),
            ..UiNodeAdd::default()
        },
    )
    .expect("label added");
}

fn label_style() -> serde_json::Value {
    serde_json::json!({ "px": 10, "lineHeight": 1 })
}

fn add_image(tree: &mut UiTree, id: u32, parent: u32, style: serde_json::Value, image: UiImage) {
    tree.add(
        UiNode(id),
        UiNode(parent),
        UiNodeAdd {
            style: patch(style),
            image: Some(image),
            ..UiNodeAdd::default()
        },
    )
    .expect("image added");
}

fn white_image(asset: &str, slice: Option<[f32; 4]>) -> UiImage {
    UiImage {
        asset: asset.to_owned(),
        region: 0,
        uv: None,
        slice,
        tint: UiColor::WHITE,
    }
}

fn paint(tree: &mut UiTree, text: &mut FakeText) -> Vec<PaintQuad> {
    let mut out = Vec::new();
    let mut images = |_image: &UiImage| {
        Some(UiImageRef {
            slot: 1,
            uv: [0.1; 4],
            region_pixels: [0.0; 2],
        })
    };
    tree.paint(1.0, text, &mut images, None, None, &mut out);
    out
}

/// Paint with explicit hover and pressed hit chains.
fn paint_with_hits(
    tree: &mut UiTree,
    text: &mut FakeText,
    hover: Option<&[UiNode]>,
    pressed: Option<&[UiNode]>,
) -> Vec<PaintQuad> {
    let mut out = Vec::new();
    let mut images = |_image: &UiImage| {
        Some(UiImageRef {
            slot: 1,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [0.0; 2],
        })
    };
    tree.paint(1.0, text, &mut images, hover, pressed, &mut out);
    out
}

#[test]
fn flex_row_gap_and_justify() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 200, "height": 20, "gap": 10, "justify": "spaceBetween" }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 0.0, 10.0, 10.0]));
    assert_eq!(tree.rect(UiNode(3)), Some([190.0, 0.0, 10.0, 10.0]));

    tree.set_style(UiNode(1), patch(serde_json::json!({ "justify": "center" })))
        .expect("centered");
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([85.0, 0.0, 10.0, 10.0]));
    assert_eq!(tree.rect(UiNode(3)), Some([105.0, 0.0, 10.0, 10.0]));
}

#[test]
fn root_is_a_column_and_a_panel_defaults_to_a_row() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 10 }),
    );
    add_panel(
        &mut tree,
        2,
        0,
        serde_json::json!({ "width": 100, "height": 10 }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    add_panel(
        &mut tree,
        4,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 100.0, 10.0]));
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 10.0, 100.0, 10.0]));
    assert_eq!(tree.rect(UiNode(3)), Some([0.0, 0.0, 10.0, 10.0]));
    assert_eq!(tree.rect(UiNode(4)), Some([10.0, 0.0, 10.0, 10.0]));
    assert_eq!(tree.counts().depth, 2);
}

#[test]
fn a_column_panel_stacks_children_vertically() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 40, "direction": "column", "gap": 4 }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 0.0, 10.0, 10.0]));
    assert_eq!(
        tree.rect(UiNode(3)),
        Some([0.0, 14.0, 10.0, 10.0]),
        "the second child sits below the first, a gap apart"
    );
}

#[test]
fn grow_takes_the_free_space() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 10 }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 20, "height": 10 }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "grow": 1, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 0.0, 20.0, 10.0]));
    assert_eq!(tree.rect(UiNode(3)), Some([20.0, 0.0, 80.0, 10.0]));
}

#[test]
fn percentage_sizes_resolve_against_the_parent_content_box() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": "50%", "height": "25%" }),
    );
    add_panel(
        &mut tree,
        2,
        0,
        serde_json::json!({ "width": "1000%", "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 100.0, 25.0]));
    assert_eq!(tree.rect(UiNode(2)).map(|rect| rect[2]), Some(2000.0));
}

#[test]
fn border_box_holds_padding_and_border() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 100, "height": 50, "padding": 10, "borderWidth": 4
        }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": "100%", "height": "100%" }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 100.0, 50.0]));
    assert_eq!(tree.rect(UiNode(2)), Some([14.0, 14.0, 72.0, 22.0]));
}

#[test]
fn absolute_insets_place_a_node() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 100 }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({
            "position": "absolute",
            "inset": [10, "auto", "auto", 20],
            "width": 30,
            "height": 15
        }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([20.0, 10.0, 30.0, 15.0]));
}

#[test]
fn display_none_lays_out_and_paints_nothing() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50, "bg": "#FF0000" }),
    );
    add_label(&mut tree, 2, 1, label_style(), "abc");
    tree.set_style(UiNode(1), patch(serde_json::json!({ "display": "none" })))
        .expect("hidden");
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), None);
    assert_eq!(tree.rect(UiNode(2)), None);
    assert!(paint(&mut tree, &mut text).is_empty());

    tree.set_style(UiNode(1), patch(serde_json::json!({ "display": "flex" })))
        .expect("shown");
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 100.0, 50.0]));
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 0.0, 30.0, 50.0]));
    assert!(!paint(&mut tree, &mut text).is_empty());
}

#[test]
fn labels_are_measured_and_wrap_in_the_width_they_are_given() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_label(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 40, "px": 10, "lineHeight": 1 }),
        "abcdefgh",
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 40.0, 10.0]));
    let measured = text.measures;

    tree.set_style(UiNode(1), patch(serde_json::json!({ "wrap": true })))
        .expect("wrapped");
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 40.0, 20.0]));
    assert!(text.measures > measured);
}

#[test]
fn a_wrapped_label_far_from_the_origin_wraps_in_its_own_width() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 200, "height": 100, "direction": "column",
            "padding": [0, 0, 0, 120]
        }),
    );
    add_label(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 40, "px": 10, "lineHeight": 1, "wrap": true }),
        "abcdefgh",
    );
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    assert_eq!(
        tree.rect(UiNode(2)),
        Some([120.0, 0.0, 40.0, 20.0]),
        "the measured height counts two lines in the full label width"
    );
    assert_eq!(quads.len(), 8);
    for (index, quad) in quads.iter().enumerate() {
        let line = (index / 4) as f32 * 10.0;
        assert_eq!(quad.rect[1], line, "glyph {index} starts its line");
        assert_eq!(quad.rect[3], line + 10.0, "glyph {index} fills its line");
        assert!(
            quad.rect[0] >= 120.0 && quad.rect[2] <= 160.0,
            "glyph {index} stays in the content box, got {:?}",
            quad.rect
        );
    }
}

#[test]
fn a_dirty_tree_is_measured_once_per_layout_at_most() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_label(&mut tree, 1, 0, label_style(), "abc");
    let mut text = FakeText::new();
    tree.layout(&mut text);
    let measured = text.measures;
    tree.layout(&mut text);
    assert_eq!(text.measures, measured);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 200.0, 10.0]));
}

#[test]
fn nested_overflow_hidden_intersects_the_clips() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 100, "overflow": "hidden" }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({
            "position": "absolute",
            "inset": [40, "auto", "auto", 40],
            "width": 100,
            "height": 100,
            "overflow": "hidden"
        }),
    );
    add_panel(
        &mut tree,
        3,
        2,
        serde_json::json!({ "width": "100%", "height": "100%", "bg": "#FF0000" }),
    );
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].clip, [40.0, 40.0, 100.0, 100.0]);
    assert_eq!(quads[0].rect, [40.0, 40.0, 140.0, 140.0]);
}

#[test]
fn creation_order_is_draw_order_and_a_border_follows_the_children() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 100, "height": 50, "bg": "#101010",
            "border": "#FFFFFF", "borderWidth": 2
        }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 10, "height": 10, "bg": "#FF0000" }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 10, "height": 10, "bg": "#00FF00" }),
    );
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    assert_eq!(quads.len(), 4);
    assert_eq!(quads[0].fill, UiColor::srgb_hex("#101010").unwrap().0);
    assert_eq!((quads[0].border_width, quads[0].fill[3]), (0.0, 1.0));
    assert_eq!(quads[1].fill, UiColor::srgb_hex("#FF0000").unwrap().0);
    assert_eq!(quads[2].fill, UiColor::srgb_hex("#00FF00").unwrap().0);
    assert_eq!(quads[3].border_width, 2.0);
    assert_eq!(quads[3].fill, UiColor::CLEAR.0);
    assert_eq!(quads[3].border, UiColor::WHITE.0);
}

#[test]
fn removing_a_subtree_frees_its_ids_and_never_reuses_them() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50 }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.counts().nodes, 3);

    assert!(tree.remove(UiNode(1)));
    assert_eq!(tree.rect(UiNode(1)), None);
    assert_eq!(tree.rect(UiNode(2)), None);
    assert_eq!(tree.rect(UiNode(3)), None);
    assert!(!tree.remove(UiNode(1)));
    assert!(!tree.remove(UiNode(0)));
    assert_eq!(tree.counts().nodes, 0);

    assert!(tree
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 10, "height": 10 })),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(tree
        .add(
            UiNode(4),
            UiNode(2),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 10, "height": 10 })),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
}

#[test]
fn node_and_depth_limits_refuse_the_node_that_crossed_them() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    for id in 1..=MAX_NODES as u32 {
        add_panel(
            &mut tree,
            id,
            0,
            serde_json::json!({ "width": 1, "height": 1 }),
        );
    }
    assert_eq!(tree.counts().nodes, MAX_NODES);
    let error = tree
        .add(
            UiNode(MAX_NODES as u32 + 1),
            UiNode(0),
            UiNodeAdd::default(),
        )
        .unwrap_err();
    assert!(error.contains("nodes"));
    assert_eq!(tree.counts().nodes, MAX_NODES);

    let mut deep = UiTree::new();
    deep.set_viewport(200.0, 100.0);
    for id in 1..=32 {
        let parent = id - 1;
        add_panel(
            &mut deep,
            id,
            parent,
            serde_json::json!({ "width": 1, "height": 1 }),
        );
    }
    assert!(deep
        .add(
            UiNode(33),
            UiNode(32),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 1, "height": 1 })),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
}

#[test]
fn label_and_span_limits_refuse_the_payload() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    for id in 1..=MAX_LABELS as u32 {
        add_label(&mut tree, id, 0, label_style(), "x");
    }
    assert_eq!(tree.counts().labels, MAX_LABELS);
    assert!(tree
        .add(
            UiNode(MAX_LABELS as u32 + 1),
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Plain("x".to_owned())),
                ..UiNodeAdd::default()
            },
        )
        .is_err());

    let span = UiSpan::Text {
        text: "x".to_owned(),
        px: None,
        color: None,
    };
    let mut too_many = UiTree::new();
    too_many.set_viewport(200.0, 100.0);
    assert!(too_many
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Spans(vec![span.clone(); MAX_SPANS + 1])),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    add_label(&mut too_many, 2, 0, label_style(), "ok");
    assert!(too_many
        .set_text(
            UiNode(2),
            UiContent::Spans(vec![span.clone(); MAX_SPANS + 1]),
        )
        .is_err());

    let icon = UiSpan::Icon {
        image: UiImage {
            asset: "icon".to_owned(),
            region: 0,
            uv: None,
            slice: None,
            tint: UiColor::WHITE,
        },
        size: 10.0,
    };
    let mut icons = UiTree::new();
    icons.set_viewport(200.0, 100.0);
    assert!(icons
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Spans(vec![icon.clone(); MAX_ICONS + 1])),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    icons
        .add(
            UiNode(2),
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Spans(vec![icon; MAX_ICONS])),
                ..UiNodeAdd::default()
            },
        )
        .expect("icon limit exactly");
}

#[test]
fn label_text_past_the_byte_cap_is_refused_and_leaves_the_tree_as_it_was() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let at_cap = "x".repeat(MAX_LABEL_TEXT_BYTES);
    add_label(&mut tree, 1, 0, label_style(), &at_cap);
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.counts().nodes, 1);
    assert!(tree.errors().is_empty());

    let over = "y".repeat(MAX_LABEL_TEXT_BYTES + 1);
    let error = tree
        .add(
            UiNode(2),
            UiNode(0),
            UiNodeAdd {
                text: Some(UiContent::Plain(over.clone())),
                ..UiNodeAdd::default()
            },
        )
        .unwrap_err();
    assert!(error.is_ascii(), "English error: {error}");
    assert!(error.contains("bytes"), "the error names the cap: {error}");
    assert_eq!(tree.counts().nodes, 1, "the refused node left nothing");
    assert_eq!(tree.rect(UiNode(2)), None);
    assert!(tree.set_text(UiNode(1), UiContent::Plain(over)).is_err());

    // The cap is the label's total, not one span: two spans that each fit
    // are refused together.
    let half = MAX_LABEL_TEXT_BYTES / 2 + 1;
    let spans = vec![
        UiSpan::Text {
            text: "a".repeat(half),
            px: None,
            color: None,
        },
        UiSpan::Text {
            text: "b".repeat(half),
            px: None,
            color: None,
        },
    ];
    assert!(tree.set_text(UiNode(1), UiContent::Spans(spans)).is_err());

    // The refused edits changed nothing: a forced re-layout measures the
    // string the label was added with.
    tree.set_style(UiNode(1), patch(serde_json::json!({ "color": "#FFFFFF" })))
        .expect("a valid style still applies");
    tree.layout(&mut text);
    assert_eq!(
        text.seen.last().map(Vec::len),
        Some(1),
        "the label still has its original span"
    );
    match &text.seen.last().unwrap()[0] {
        UiSpan::Text { text, .. } => assert_eq!(text, &at_cap),
        span => panic!("expected the original text span, got {span:?}"),
    }
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 200.0, 10.0]));
}

#[test]
fn a_pixel_length_past_the_layout_cap_is_refused() {
    use colina_ui::UiKind;
    fn check(value: serde_json::Value) -> bool {
        patch(value).check(UiKind::Panel).is_ok()
    }
    assert!(!check(serde_json::json!({ "width": 3.4e38 })));
    assert!(!check(serde_json::json!({ "width": 1_048_577 })));
    assert!(!check(serde_json::json!({ "inset": [3.4e38, 0, 0, 0] })));
    assert!(check(serde_json::json!({ "width": 1_048_576 })));
    assert!(check(serde_json::json!({ "width": 320, "height": 180 })));
}

#[test]
fn paint_stops_at_the_quad_limit() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let long_text = "x".repeat(1000);
    for id in 1..=17 {
        add_label(&mut tree, id, 0, label_style(), &long_text);
    }
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    assert_eq!(quads.len(), MAX_QUADS);
    assert_eq!(tree.counts().quads, MAX_QUADS);
    assert_eq!(tree.errors().len(), 1);
    assert!(tree.errors()[0].contains("quads"));
}

#[test]
fn errors_keep_the_newest_and_stop_at_the_cap() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    for _ in 0..ERROR_CAP + 4 {
        assert!(tree
            .set_style(UiNode(1), patch(serde_json::json!({ "gap": -1 })))
            .is_err());
    }
    assert_eq!(tree.errors().len(), ERROR_CAP);
    assert!(tree.errors().iter().all(|error| error.contains("gap")));
    tree.clear_errors();
    assert!(tree.errors().is_empty());
}

#[test]
fn a_bad_patch_changes_nothing() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 10, "height": 10, "bg": "#FF0000" }),
    );
    let before = {
        let mut text = FakeText::new();
        tree.layout(&mut text);
        tree.rect(UiNode(1))
    };
    assert_eq!(before, Some([0.0, 0.0, 10.0, 10.0]));
    assert!(tree
        .set_style(
            UiNode(1),
            patch(serde_json::json!({ "bg": "#00FF00", "gap": -1 })),
        )
        .is_err());
    assert_eq!(tree.errors().len(), 1);
    assert!(tree
        .set_style(UiNode(1), patch(serde_json::json!({ "px": 12 })))
        .is_err());
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].fill, UiColor::srgb_hex("#FF0000").unwrap().0);
    assert_eq!(tree.rect(UiNode(1)), before);
}

#[test]
fn style_values_are_checked_for_range_and_kind() {
    fn check(value: serde_json::Value, kind: colina_ui::UiKind) -> bool {
        patch(value).check(kind).is_ok()
    }
    use colina_ui::UiKind;

    assert!(check(
        serde_json::json!({ "width": "1000%" }),
        UiKind::Panel
    ));
    assert!(!check(
        serde_json::json!({ "width": "1001%" }),
        UiKind::Panel
    ));
    assert!(!check(serde_json::json!({ "width": -1 }), UiKind::Panel));
    assert!(!check(serde_json::json!({ "radius": 257 }), UiKind::Panel));
    assert!(check(serde_json::json!({ "radius": 256 }), UiKind::Panel));
    assert!(!check(
        serde_json::json!({ "borderWidth": 65 }),
        UiKind::Panel
    ));
    assert!(!check(serde_json::json!({ "grow": -1 }), UiKind::Panel));
    assert!(!check(
        serde_json::json!({ "lineHeight": 0.4 }),
        UiKind::Label
    ));
    assert!(!check(serde_json::json!({ "px": 0 }), UiKind::Label));
    assert!(!check(serde_json::json!({ "px": 513 }), UiKind::Label));
    assert!(check(serde_json::json!({ "px": 512 }), UiKind::Label));
    assert!(!check(serde_json::json!({ "px": 12 }), UiKind::Panel));
    assert!(!check(serde_json::json!({ "gap": 2 }), UiKind::Label));
    assert!(!check(serde_json::json!({ "wrap": true }), UiKind::Image));
    assert!(check(serde_json::json!({ "wrap": true }), UiKind::Panel));
    assert!(check(serde_json::json!({ "wrap": true }), UiKind::Label));
    let bad = UiStylePatch {
        bg: Some(UiColor([f32::NAN, 0.0, 0.0, 1.0])),
        ..UiStylePatch::default()
    };
    assert!(bad.check(UiKind::Panel).is_err());
}

#[test]
fn images_are_checked_and_painted_with_their_tint_and_uv() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let image = UiImage {
        asset: "icon".to_owned(),
        region: 2,
        uv: Some([0.25, 0.25, 0.5, 0.5]),
        slice: None,
        tint: UiColor::srgb_hex("#808080").unwrap(),
    };
    tree.add(
        UiNode(1),
        UiNode(0),
        UiNodeAdd {
            style: patch(serde_json::json!({ "width": 20, "height": 20, "radius": 4 })),
            image: Some(image.clone()),
            ..UiNodeAdd::default()
        },
    )
    .expect("image added");
    let mut text = FakeText::new();
    let mut seen = None;
    let mut images = |image: &UiImage| {
        seen = Some(image.clone());
        Some(UiImageRef {
            slot: 7,
            uv: [0.25, 0.25, 0.5, 0.5],
            region_pixels: [0.0; 2],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(seen.as_ref(), Some(&image));
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].rect, [0.0, 0.0, 20.0, 20.0]);
    assert_eq!(quads[0].radius, 4.0);
    assert_eq!(quads[0].fill, image.tint.0);
    assert_eq!(
        quads[0].texture,
        PaintTexture::Image {
            slot: 7,
            uv: [0.25, 0.25, 0.5, 0.5]
        }
    );

    assert!(tree
        .set_image(
            UiNode(1),
            UiImage {
                asset: String::new(),
                region: 0,
                uv: None,
                slice: None,
                tint: UiColor::WHITE,
            },
        )
        .is_err());
    assert!(tree
        .set_image(
            UiNode(1),
            UiImage {
                asset: "icon".to_owned(),
                region: 0,
                uv: Some([0.0, 0.0, 1.5, 1.0]),
                slice: None,
                tint: UiColor::WHITE,
            },
        )
        .is_err());
    assert!(tree
        .set_image(
            UiNode(1),
            UiImage {
                asset: "a".repeat(257),
                region: 0,
                uv: None,
                slice: None,
                tint: UiColor::WHITE,
            },
        )
        .is_err());
}

#[test]
fn a_nine_slice_image_paints_a_stretched_grid() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_image(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 80, "radius": 6 }),
        white_image("panel", Some([10.0, 10.0, 10.0, 10.0])),
    );
    let mut text = FakeText::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 9, "the image splits into nine blocks");
    let rects: Vec<[f32; 4]> = quads.iter().map(|quad| quad.rect).collect();
    assert_eq!(
        rects,
        vec![
            [0.0, 0.0, 10.0, 10.0],
            [10.0, 0.0, 90.0, 10.0],
            [90.0, 0.0, 100.0, 10.0],
            [0.0, 10.0, 10.0, 70.0],
            [10.0, 10.0, 90.0, 70.0],
            [90.0, 10.0, 100.0, 70.0],
            [0.0, 70.0, 10.0, 80.0],
            [10.0, 70.0, 90.0, 80.0],
            [90.0, 70.0, 100.0, 80.0],
        ],
        "corners stay 1:1, edges stretch on one axis, the centre on both"
    );
    assert!(
        quads.iter().all(|quad| quad.radius == -1.0),
        "a sliced image never takes the rounded-corner mask: {quads:?}"
    );
    // Half a texel of a 40 px region is 0.0125 in uv; every block insets by it.
    let half = 0.5 / 40.0;
    let uv = |quad: &PaintQuad| match quad.texture {
        PaintTexture::Image { uv, .. } => uv,
        other => panic!("not an image quad: {other:?}"),
    };
    assert_eq!(uv(&quads[0]), [half, half, 0.25 - half, 0.25 - half]);
    assert_eq!(
        uv(&quads[4]),
        [0.25 + half, 0.25 + half, 0.75 - half, 0.75 - half]
    );

    let mut plain = UiTree::new();
    plain.set_viewport(200.0, 100.0);
    add_image(
        &mut plain,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 80, "radius": 6 }),
        white_image("panel", Some([0.0; 4])),
    );
    let mut out = Vec::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    plain.paint(1.0, &mut text, &mut images, None, None, &mut out);
    assert_eq!(out.len(), 1, "four zero lines paint one plain quad");
    assert_eq!(out[0].radius, 6.0);
}

#[test]
fn nine_slice_blocks_meet_on_whole_surface_pixels() {
    let mut tree = UiTree::new();
    tree.set_viewport(400.0, 200.0);
    add_image(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 101, "height": 50 }),
        white_image("panel", Some([9.0, 11.0, 13.0, 7.0])),
    );
    let mut text = FakeText::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.5, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 9);
    // Row-major: within a row each block starts where the previous ended;
    // across rows each block starts where the block above ended.
    for row in 0..3 {
        let base = row * 3;
        assert_eq!(quads[base].rect[2], quads[base + 1].rect[0]);
        assert_eq!(quads[base + 1].rect[2], quads[base + 2].rect[0]);
        assert!(quads[base].rect[0] < quads[base].rect[2]);
        assert!(quads[base].rect[1] < quads[base].rect[3]);
        if row > 0 {
            for column in 0..3 {
                assert_eq!(
                    quads[base - 3 + column].rect[3],
                    quads[base + column].rect[1]
                );
            }
        }
    }
    assert_eq!(quads[0].rect, [0.0, 0.0, 11.0, 14.0]);
    assert_eq!(quads[2].rect[2], 152.0, "101 logical px at 1.5 scale");
    assert_eq!(quads[6].rect[3], 75.0, "50 logical px at 1.5 scale");
}

#[test]
fn nine_slice_shrinks_with_one_ratio_and_records_an_oversized_source_once() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_image(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 6, "height": 6 }),
        white_image("panel", Some([10.0, 10.0, 10.0, 10.0])),
    );
    let mut text = FakeText::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    // k = 6 / (10 + 10) = 0.3: the four corners are 3 px and the middle
    // columns/rows have no width left.
    assert_eq!(quads.len(), 4);
    assert_eq!(
        quads.iter().map(|quad| quad.rect).collect::<Vec<_>>(),
        vec![
            [0.0, 0.0, 3.0, 3.0],
            [3.0, 0.0, 6.0, 3.0],
            [0.0, 3.0, 3.0, 6.0],
            [3.0, 3.0, 6.0, 6.0],
        ]
    );
    assert!(quads
        .iter()
        .all(|quad| quad.rect.iter().all(|value| value.is_finite())));

    // Slices larger than the 40 x 40 source: one ratio pulls them inside the
    // source, the blocks still come out finite, and the reason is recorded
    // once, not once per frame.
    let mut wide = UiTree::new();
    wide.set_viewport(200.0, 200.0);
    add_image(
        &mut wide,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 100 }),
        white_image("panel", Some([30.0, 10.0, 30.0, 10.0])),
    );
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    wide.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(
        quads.len(),
        9,
        "the centre block is drawn even when k collapses its source span"
    );
    assert!(quads
        .iter()
        .all(|quad| quad.rect.iter().all(|value| value.is_finite())));
    // Row-major: the centre block spans the target middle on both axes even
    // though its source middle row has zero height and samples one uv line.
    let centre = quads[4];
    assert!(
        (centre.rect[1] - 20.0).abs() < 0.01 && (centre.rect[3] - 80.0).abs() < 0.01,
        "the centre covers the target's vertical middle: {:?}",
        centre.rect
    );
    assert!(
        centre.rect[0] > 0.0 && centre.rect[2] < 100.0,
        "the centre covers the target's horizontal middle: {:?}",
        centre.rect
    );
    if let PaintTexture::Image { uv, .. } = centre.texture {
        assert!(
            (uv[1] - 0.5).abs() < 1e-5 && (uv[3] - 0.5).abs() < 1e-5,
            "{uv:?}"
        );
    } else {
        panic!("the centre block is not an image quad");
    }
    assert_eq!(wide.errors().len(), 1, "{:?}", wide.errors());
    assert!(wide.errors()[0].contains("slice"), "{:?}", wide.errors());
    quads.clear();
    wide.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(
        wide.errors().len(),
        1,
        "the reason is not repeated per frame"
    );
}

#[test]
fn a_zero_slice_edge_paints_no_blocks_on_that_side() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_image(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50 }),
        white_image("panel", Some([0.0, 10.0, 0.0, 10.0])),
    );
    let mut text = FakeText::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 3, "no top or bottom row");
    assert_eq!(
        quads.iter().map(|quad| quad.rect).collect::<Vec<_>>(),
        vec![
            [0.0, 0.0, 10.0, 50.0],
            [10.0, 0.0, 90.0, 50.0],
            [90.0, 0.0, 100.0, 50.0],
        ]
    );
}

#[test]
fn set_image_can_add_and_remove_a_slice() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_image(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50 }),
        white_image("panel", None),
    );
    let mut text = FakeText::new();
    let mut images = |_: &UiImage| {
        Some(UiImageRef {
            slot: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
            region_pixels: [40.0, 40.0],
        })
    };
    let mut quads = Vec::new();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 1);
    tree.set_image(
        UiNode(1),
        white_image("panel", Some([10.0, 10.0, 10.0, 10.0])),
    )
    .expect("slice added through setImage");
    quads.clear();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 9);
    tree.set_image(UiNode(1), white_image("panel", Some([0.0, 0.0, 0.0, 0.0])))
        .expect("slice removed through setImage");
    quads.clear();
    tree.paint(1.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 1);
}

#[test]
fn state_patches_apply_along_the_hit_chain_without_moving_the_rect() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 200, "height": 100, "bg": "#101010",
            "hover": { "bg": "#FF0000" },
            "active": { "bg": "#00FF00" },
        }),
    );
    add_label(
        &mut tree,
        2,
        1,
        serde_json::json!({
            "px": 10, "lineHeight": 1, "color": "#FFFFFF",
            "hover": { "color": "#0000FF" },
            "active": { "color": "#FFFF00" },
        }),
        "AB",
    );
    add_panel(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 20, "height": 20, "bg": "#202020" }),
    );
    let mut text = FakeText::new();
    let base = paint_with_hits(&mut tree, &mut text, None, None);
    let base_panel = base
        .iter()
        .find(|quad| quad.rect == [0.0, 0.0, 200.0, 100.0])
        .expect("the panel fill");
    assert_eq!(base_panel.fill, UiColor::srgb_hex("#101010").unwrap().0);
    let base_sibling = base
        .iter()
        .find(|quad| quad.rect == [20.0, 0.0, 40.0, 20.0])
        .expect("the sibling fill");
    assert_eq!(base_sibling.fill, UiColor::srgb_hex("#202020").unwrap().0);
    let rect = tree.rect(UiNode(1));

    let hit = tree.hit_test(5.0, 5.0).expect("the label is hit");
    assert_eq!(
        hit.path,
        vec![UiNode(2), UiNode(1)],
        "label first, panel next"
    );
    let hovered = paint_with_hits(&mut tree, &mut text, Some(&hit.path), None);
    let panel = hovered
        .iter()
        .find(|quad| quad.rect == [0.0, 0.0, 200.0, 100.0])
        .expect("the panel fill");
    assert_eq!(
        panel.fill,
        UiColor::srgb_hex("#FF0000").unwrap().0,
        "the ancestor panel takes its hover patch"
    );
    let glyphs: Vec<&PaintQuad> = hovered
        .iter()
        .filter(|quad| matches!(quad.texture, PaintTexture::Glyph { .. }))
        .collect();
    assert!(!glyphs.is_empty());
    assert!(glyphs
        .iter()
        .all(|quad| quad.fill == UiColor::srgb_hex("#0000FF").unwrap().0));
    let sibling = hovered
        .iter()
        .find(|quad| quad.rect == [20.0, 0.0, 40.0, 20.0])
        .expect("the sibling fill");
    assert_eq!(
        sibling.fill,
        UiColor::srgb_hex("#202020").unwrap().0,
        "a node off the chain keeps its base style"
    );
    assert_eq!(tree.rect(UiNode(1)), rect, "hover does not relayout");

    let pressed = paint_with_hits(&mut tree, &mut text, Some(&hit.path), Some(&hit.path));
    let panel = pressed
        .iter()
        .find(|quad| quad.rect == [0.0, 0.0, 200.0, 100.0])
        .expect("the panel fill");
    assert_eq!(
        panel.fill,
        UiColor::srgb_hex("#00FF00").unwrap().0,
        "active applies after hover"
    );
    let glyphs: Vec<&PaintQuad> = pressed
        .iter()
        .filter(|quad| matches!(quad.texture, PaintTexture::Glyph { .. }))
        .collect();
    assert!(glyphs
        .iter()
        .all(|quad| quad.fill == UiColor::srgb_hex("#FFFF00").unwrap().0));
    assert_eq!(tree.rect(UiNode(1)), rect);
}

#[test]
fn bad_slices_and_bad_state_patches_are_reported_and_dropped() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    // slice with uv: the host cannot know the sampled region's pixel size.
    assert!(tree
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 40, "height": 40 })),
                image: Some(UiImage {
                    asset: "panel".to_owned(),
                    region: 0,
                    uv: Some([0.0, 0.0, 0.5, 0.5]),
                    slice: Some([4.0, 4.0, 4.0, 4.0]),
                    tint: UiColor::WHITE,
                }),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(
        tree.errors()
            .last()
            .unwrap()
            .contains("uv cannot be combined"),
        "{:?}",
        tree.errors()
    );
    // A negative or non-finite slice line is refused whole.
    assert!(tree
        .add(
            UiNode(2),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 40, "height": 40 })),
                image: Some(white_image("panel", Some([-1.0, 0.0, 0.0, 0.0]))),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(
        tree.errors().last().unwrap().contains("zero or greater"),
        "{:?}",
        tree.errors()
    );
    assert!(tree
        .add(
            UiNode(3),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 40, "height": 40 })),
                image: Some(white_image("panel", Some([f32::NAN, 0.0, 0.0, 0.0]))),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(
        tree.errors().last().unwrap().contains("finite"),
        "{:?}",
        tree.errors()
    );
    // An inline icon cannot be sliced.
    assert!(tree
        .add(
            UiNode(4),
            UiNode(0),
            UiNodeAdd {
                style: patch(label_style()),
                text: Some(UiContent::Spans(vec![UiSpan::Icon {
                    image: white_image("icon", Some([1.0, 1.0, 1.0, 1.0])),
                    size: 8.0,
                }])),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(
        tree.errors().last().unwrap().contains("icon")
            && tree.errors().last().unwrap().contains("slice"),
        "{:?}",
        tree.errors()
    );

    // State patches with a layout field or a nested state are dropped, with a
    // reason, while the rest of the style applies.
    let mut styled = UiTree::new();
    styled.set_viewport(200.0, 100.0);
    add_panel(
        &mut styled,
        1,
        0,
        serde_json::json!({
            "width": 100, "height": 50, "shrink": 0, "bg": "#101010",
            "hover": { "bg": "#FF0000", "borderWidth": 2 },
        }),
    );
    add_panel(
        &mut styled,
        2,
        0,
        serde_json::json!({
            "width": 100, "height": 50, "shrink": 0,
            "active": { "px": 12 },
        }),
    );
    add_panel(
        &mut styled,
        3,
        0,
        serde_json::json!({
            "width": 100, "height": 50, "shrink": 0,
            "hover": { "hover": { "bg": "#FF0000" } },
        }),
    );
    let errors = styled.errors().to_vec();
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(
        errors[0].contains("hover") && errors[0].contains("borderWidth"),
        "{errors:?}"
    );
    assert!(
        errors[1].contains("active") && errors[1].contains("px"),
        "{errors:?}"
    );
    assert!(
        errors[2].contains("hover") && errors[2].contains("nest"),
        "{errors:?}"
    );

    let mut text = FakeText::new();
    let path = [UiNode(1)];
    let quads = paint_with_hits(&mut styled, &mut text, Some(&path), None);
    let panel = quads
        .iter()
        .find(|quad| quad.rect == [0.0, 0.0, 100.0, 50.0])
        .expect("the first panel fill");
    assert_eq!(
        panel.fill,
        UiColor::srgb_hex("#101010").unwrap().0,
        "the invalid hover patch is ignored, the base fill stands"
    );
}

#[test]
fn glyphs_are_clipped_to_the_label_content_box() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 100, "height": 20, "padding": 5, "borderWidth": 2
        }),
    );
    add_label(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": "100%", "height": 10, "px": 10, "lineHeight": 1 }),
        "ab",
    );
    let mut text = FakeText::new();
    let quads = paint(&mut tree, &mut text);
    let glyphs: Vec<_> = quads
        .iter()
        .filter(|quad| matches!(quad.texture, PaintTexture::Glyph { .. }))
        .collect();
    assert_eq!(glyphs.len(), 2);
    assert!(glyphs
        .iter()
        .all(|quad| quad.clip == [7.0, 7.0, 93.0, 17.0]));
    assert_eq!(glyphs[0].rect, [7.0, 7.0, 17.0, 17.0]);
    assert_eq!(glyphs[1].rect, [17.0, 7.0, 27.0, 17.0]);
}

#[test]
fn icons_paint_an_image_quad_where_the_text_left_a_box() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let icon_image = UiImage {
        asset: "star".to_owned(),
        region: 0,
        uv: None,
        slice: None,
        tint: UiColor::srgb_hex("#E8C15A").unwrap(),
    };
    tree.add(
        UiNode(1),
        UiNode(0),
        UiNodeAdd {
            style: patch(serde_json::json!({ "px": 10, "lineHeight": 1 })),
            text: Some(UiContent::Spans(vec![
                UiSpan::Text {
                    text: "ab".to_owned(),
                    px: None,
                    color: None,
                },
                UiSpan::Icon {
                    image: icon_image.clone(),
                    size: 6.0,
                },
            ])),
            ..UiNodeAdd::default()
        },
    )
    .expect("label added");
    let mut text = FakeText::new();
    let mut images = |_image: &UiImage| {
        Some(UiImageRef {
            slot: 9,
            uv: [0.0, 0.0, 0.5, 0.5],
            region_pixels: [0.0; 2],
        })
    };
    let mut quads = Vec::new();
    tree.paint(2.0, &mut text, &mut images, None, None, &mut quads);
    let icon = quads
        .iter()
        .find(|quad| matches!(quad.texture, PaintTexture::Image { .. }))
        .expect("icon quad");
    assert_eq!(icon.rect, [40.0, 0.0, 52.0, 12.0]);
    assert_eq!(icon.radius, -1.0);
    assert_eq!(icon.fill, icon_image.tint.0);
    assert_eq!(
        icon.texture,
        PaintTexture::Image {
            slot: 9,
            uv: [0.0, 0.0, 0.5, 0.5]
        }
    );
}

#[test]
fn paint_scales_and_rounds_logical_pixels() {
    let mut tree = UiTree::new();
    tree.set_viewport(100.0, 50.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "width": 50, "height": 30, "bg": "#FFFFFF", "radius": 4
        }),
    );
    let mut text = FakeText::new();
    let mut quads = Vec::new();
    let mut images = |_image: &UiImage| None;
    tree.paint(2.0, &mut text, &mut images, None, None, &mut quads);
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].rect, [0.0, 0.0, 100.0, 60.0]);
    assert_eq!(quads[0].radius, 8.0);
    assert_eq!(quads[0].clip, [0.0, 0.0, 200.0, 100.0]);
}

#[test]
fn text_is_normalized_on_the_way_in() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_label(&mut tree, 1, 0, label_style(), "a\nb\tc\u{2028}d");
    tree.add(
        UiNode(2),
        UiNode(0),
        UiNodeAdd {
            style: patch(label_style()),
            text: Some(UiContent::Spans(vec![UiSpan::Text {
                text: "e\rf".to_owned(),
                px: None,
                color: None,
            }])),
            ..UiNodeAdd::default()
        },
    )
    .expect("label added");
    let mut text = FakeText::new();
    tree.layout(&mut text);
    let plain = text
        .seen
        .iter()
        .find_map(|spans| match spans.as_slice() {
            [UiSpan::Text { text, .. }] if text.len() > 1 => Some(text.clone()),
            _ => None,
        })
        .expect("plain span seen");
    assert_eq!(plain, "a b c d");
    let span = text
        .seen
        .iter()
        .find_map(|spans| match spans.as_slice() {
            [UiSpan::Text { text, .. }] if text.starts_with('e') => Some(text.clone()),
            _ => None,
        })
        .expect("span seen");
    assert_eq!(span, "e f");
}

#[test]
fn text_stack_failures_are_reported_and_skipped() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_label(&mut tree, 1, 0, label_style(), "abc");
    let mut text = FakeText::new();
    text.fail_measure = true;
    tree.layout(&mut text);
    assert!(!tree.errors().is_empty());
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 200.0, 0.0]));
    assert!(paint(&mut tree, &mut text).is_empty());

    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_label(&mut tree, 1, 0, label_style(), "abc");
    let mut text = FakeText::new();
    text.fail_paint = true;
    let quads = paint(&mut tree, &mut text);
    assert!(quads.is_empty());
    assert!(!tree.errors().is_empty());
}

#[test]
fn counts_track_kinds_depth_and_quads() {
    let mut tree = UiTree::new();
    let mut text = FakeText::new();
    assert_eq!(tree.counts().nodes, 0);
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50 }),
    );
    add_label(&mut tree, 2, 1, label_style(), "ab");
    tree.add(
        UiNode(3),
        UiNode(1),
        UiNodeAdd {
            style: patch(serde_json::json!({ "width": 10, "height": 10 })),
            image: Some(UiImage {
                asset: "a".to_owned(),
                region: 0,
                uv: None,
                slice: None,
                tint: UiColor::WHITE,
            }),
            ..UiNodeAdd::default()
        },
    )
    .expect("image added");
    tree.layout(&mut text);
    let counts = tree.counts();
    assert_eq!(
        (counts.nodes, counts.panels, counts.labels, counts.images),
        (3, 1, 1, 1)
    );
    assert_eq!(counts.depth, 2);
    let quads = paint(&mut tree, &mut text);
    assert_eq!(tree.counts().quads, quads.len());
    assert_eq!(tree.counts().glyphs, 2);
    assert_eq!(quads.len(), 3);
}

#[test]
fn an_invalid_viewport_is_ignored() {
    let mut tree = UiTree::new();
    tree.set_viewport(f32::NAN, 100.0);
    tree.set_viewport(-10.0, 100.0);
    tree.set_viewport(0.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), None);
    assert!(paint(&mut tree, &mut text).is_empty());

    tree.set_viewport(100.0, 100.0);
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 10.0, 10.0]));
}

#[test]
fn clear_removes_every_node_but_keeps_the_viewport() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    tree.clear();
    assert_eq!(tree.counts().nodes, 0);
    assert_eq!(tree.rect(UiNode(1)), None);
    tree.add(
        UiNode(3),
        UiNode(0),
        UiNodeAdd {
            style: patch(serde_json::json!({ "width": 10, "height": 10 })),
            ..UiNodeAdd::default()
        },
    )
    .expect("added after clear");
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(3)), Some([0.0, 0.0, 10.0, 10.0]));
}

#[test]
fn duplicate_and_zero_ids_are_refused() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    assert!(tree
        .add(UiNode(0), UiNode(0), UiNodeAdd::default())
        .is_err());
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 10, "height": 10 }),
    );
    assert!(tree
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 10, "height": 10 })),
                ..UiNodeAdd::default()
            },
        )
        .is_err());
    assert!(tree
        .add(
            UiNode(2),
            UiNode(1),
            UiNodeAdd {
                style: patch(serde_json::json!({ "width": 10, "height": 10 })),
                ..UiNodeAdd::default()
            },
        )
        .is_ok());
}

#[test]
fn json_values_parse_into_the_style_types() {
    assert_eq!(
        serde_json::from_str::<UiVal>("12").unwrap(),
        UiVal::Px(12.0)
    );
    assert_eq!(
        serde_json::from_str::<UiVal>("\"auto\"").unwrap(),
        UiVal::Auto
    );
    assert_eq!(
        serde_json::from_str::<UiVal>("\"50%\"").unwrap(),
        UiVal::Percent(50.0)
    );
    assert!(serde_json::from_str::<UiVal>("\"half\"").is_err());

    assert_eq!(
        serde_json::from_str::<UiEdges>("8").unwrap(),
        UiEdges([8.0; 4])
    );
    assert_eq!(
        serde_json::from_str::<UiEdges>("[1, 2, 3, 4]").unwrap(),
        UiEdges([1.0, 2.0, 3.0, 4.0])
    );
    assert!(serde_json::from_str::<UiEdges>("[1, 2, 3]").is_err());

    assert_eq!(
        serde_json::from_str::<UiInset>("\"auto\"").unwrap(),
        UiInset([UiVal::Auto; 4])
    );
    assert_eq!(
        serde_json::from_str::<UiInset>("[1, \"50%\", \"auto\", 4]").unwrap(),
        UiInset([
            UiVal::Px(1.0),
            UiVal::Percent(50.0),
            UiVal::Auto,
            UiVal::Px(4.0)
        ])
    );

    let patch: UiStylePatch = serde_json::from_str("{\"gapRow\": 4, \"bg\": \"#FFFFFF\"}").unwrap();
    assert_eq!(patch.gapRow, Some(4.0));
    assert!(serde_json::from_str::<UiStylePatch>("{\"nope\": 1}").is_err());
    assert!(serde_json::from_str::<UiStylePatch>("{\"bg\": \"#FFF\"}").is_err());

    let add: UiNodeAdd = serde_json::from_str("{}").unwrap();
    assert_eq!(add.kind().unwrap(), colina_ui::UiKind::Panel);
    let add: UiNodeAdd = serde_json::from_str("{\"text\": \"hi\"}").unwrap();
    assert_eq!(add.kind().unwrap(), colina_ui::UiKind::Label);
    let add: UiNodeAdd =
        serde_json::from_str("{\"image\": {\"asset\": \"a\", \"uv\": [0, 0, 1, 1]}}").unwrap();
    assert_eq!(add.kind().unwrap(), colina_ui::UiKind::Image);
    assert!(serde_json::from_str::<UiNodeAdd>("{\"unknown\": 1}").is_err());
    let both: UiNodeAdd =
        serde_json::from_str("{\"text\": \"hi\", \"image\": {\"asset\": \"a\"}}").unwrap();
    assert!(both.kind().is_err());
}

#[test]
fn json_spans_are_told_apart() {
    let text: UiSpan =
        serde_json::from_str("{\"t\": \"hi\", \"px\": 12, \"color\": \"#FFFFFF\"}").unwrap();
    assert!(matches!(text, UiSpan::Text { px: Some(12.0), .. }));
    let icon: UiSpan =
        serde_json::from_str("{\"icon\": \"star\", \"size\": 16, \"uv\": [0, 0, 1, 1]}").unwrap();
    assert!(matches!(icon, UiSpan::Icon { size: 16.0, .. }));
    assert!(serde_json::from_str::<UiSpan>("{}").is_err());
    assert!(serde_json::from_str::<UiSpan>("{\"t\": \"a\", \"icon\": \"b\"}").is_err());
    assert!(serde_json::from_str::<UiSpan>("{\"t\": \"a\", \"size\": 4}").is_err());
    assert!(serde_json::from_str::<UiSpan>("{\"icon\": \"a\"}").is_err());
    assert!(serde_json::from_str::<UiSpan>("{\"icon\": \"a\", \"px\": 4}").is_err());
    assert!(serde_json::from_str::<UiSpan>("{\"t\": \"a\", \"bogus\": 1}").is_err());
}

#[test]
fn srgb_hex_is_converted_to_linear_once() {
    let gray = UiColor::srgb_hex("#808080").unwrap();
    for channel in &gray.0[..3] {
        assert!((channel - 0.215_86).abs() < 1.0e-3, "{channel}");
    }
    assert_eq!(gray.0[3], 1.0);
    let alpha = UiColor::srgb_hex("#FF000080").unwrap();
    assert_eq!(alpha.0[0], 1.0);
    assert!((alpha.0[3] - 128.0 / 255.0).abs() < 1.0e-6);
    assert!(UiColor::srgb_hex("#GGGGGG").is_none());
    assert!(UiColor::srgb_hex("808080").is_none());
    assert!(UiColor::srgb_hex("#8080").is_none());
    assert!(UiColor::srgb_hex("#a\u{e9}\u{e9}b").is_none());
    assert!(serde_json::from_str::<UiColor>("\"#a\u{e9}\u{e9}b\"").is_err());
}

#[test]
fn text_align_and_span_defaults_reach_the_text_stack() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    tree.add(
        UiNode(1),
        UiNode(0),
        UiNodeAdd {
            style: patch(
                serde_json::json!({ "px": 20, "lineHeight": 2, "textAlign": "center", "color": "#FFFFFF" }),
            ),
            text: Some(UiContent::Spans(vec![UiSpan::Text {
                text: "x".to_owned(),
                px: None,
                color: None,
            }])),
            ..UiNodeAdd::default()
        },
    )
    .expect("label added");
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(1)), Some([0.0, 0.0, 200.0, 40.0]));
    assert_eq!(text.seen.last().unwrap().len(), 1);
}

#[test]
fn hit_test_finds_the_topmost_later_sibling() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let abs = serde_json::json!({
        "position": "absolute", "inset": [0, "auto", "auto", 0],
        "width": 100, "height": 50
    });
    let mut first = abs.clone();
    first["bg"] = serde_json::json!("#FF0000");
    let mut second = abs.clone();
    second["bg"] = serde_json::json!("#00FF00");
    add_panel(&mut tree, 1, 0, first);
    add_panel(&mut tree, 2, 0, second);
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(
        tree.hit_test(10.0, 10.0).map(|hit| hit.node),
        Some(UiNode(2)),
        "the later sibling is painted on top"
    );
    assert!(tree.hit_test(500.0, 10.0).is_none(), "outside the viewport");
}

#[test]
fn transparent_panels_pass_the_pointer_through_and_labels_take_it() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "position": "absolute", "inset": [0, "auto", "auto", 0],
            "width": 100, "height": 50
        }),
    );
    add_label(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 30, "height": 10, "px": 10, "lineHeight": 1 }),
        "ok",
    );
    add_label(
        &mut tree,
        3,
        1,
        serde_json::json!({ "width": 30, "height": 10, "px": 10, "lineHeight": 1 }),
        "",
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    let hit = tree
        .hit_test(10.0, 5.0)
        .expect("the label paints and takes it");
    assert_eq!(hit.node, UiNode(2));
    assert_eq!(hit.path, vec![UiNode(2), UiNode(1)]);
    assert!(
        tree.hit_test(60.0, 30.0).is_none(),
        "the transparent panel and the empty label pass through"
    );
    tree.set_style(UiNode(1), patch(serde_json::json!({ "bg": "#101010" })))
        .expect("fill");
    tree.layout(&mut text);
    assert_eq!(
        tree.hit_test(60.0, 30.0).map(|hit| hit.node),
        Some(UiNode(1)),
        "a visible fill makes the panel itself interactive"
    );
}

#[test]
fn clipped_children_are_not_hittable() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "position": "absolute", "inset": [0, "auto", "auto", 0],
            "width": 100, "height": 100, "overflow": "hidden", "bg": "#101010"
        }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({
            "position": "absolute", "inset": [80, "auto", "auto", 80],
            "width": 100, "height": 100, "bg": "#FF0000"
        }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([80.0, 80.0, 100.0, 100.0]));
    assert_eq!(
        tree.hit_test(90.0, 90.0).map(|hit| hit.node),
        Some(UiNode(2)),
        "inside both, the child is on top"
    );
    assert_eq!(
        tree.hit_test(50.0, 50.0).map(|hit| hit.node),
        Some(UiNode(1)),
        "the parent's own fill answers where no child is"
    );
    assert!(
        tree.hit_test(120.0, 120.0).is_none(),
        "the child is clipped to the parent's padding box, and the point is outside the parent"
    );
    assert!(tree.hit_test(180.0, 50.0).is_none(), "outside the parent");
}

#[test]
fn a_visible_panel_with_a_hidden_subtree_is_still_hittable() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({ "width": 100, "height": 50, "bg": "#101010" }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 20, "height": 20, "bg": "#FF0000", "display": "none" }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), None);
    assert_eq!(
        tree.hit_test(10.0, 10.0).map(|hit| hit.node),
        Some(UiNode(1))
    );
}

#[test]
fn a_wheel_scrolls_the_nearest_container_and_children_move_with_it() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "position": "absolute", "inset": [0, "auto", "auto", 0],
            "width": 100, "height": 40, "direction": "column",
            "overflow": "scroll", "bg": "#101010"
        }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 100, "height": 120, "shrink": 0, "bg": "#202020" }),
    );
    add_label(
        &mut tree,
        3,
        2,
        serde_json::json!({ "width": 100, "height": 10, "px": 10, "lineHeight": 1 }),
        "row",
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, 0.0, 100.0, 120.0]));

    let outcome = tree
        .scroll_wheel(50.0, 20.0, 0.0, 30.0)
        .expect("a container is under the wheel");
    assert_eq!(outcome.node, UiNode(1));
    assert_eq!(outcome.path, vec![UiNode(1)]);
    assert_eq!(outcome.applied, [0.0, 30.0]);
    assert_eq!(outcome.offset, [0.0, 30.0]);
    assert_eq!(tree.scroll_offset(UiNode(1)), Some([0.0, 30.0]));
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, -30.0, 100.0, 120.0]));
    assert_eq!(
        tree.hit_test(50.0, 5.0).map(|hit| hit.node),
        Some(UiNode(2)),
        "the row scrolled away; the panel is under the point"
    );

    let end = tree
        .scroll_wheel(50.0, 20.0, 0.0, 1000.0)
        .expect("an end clamp is still consumed");
    assert_eq!(end.applied, [0.0, 50.0]);
    assert_eq!(end.offset, [0.0, 80.0]);
    let stuck = tree
        .scroll_wheel(50.0, 20.0, 0.0, 10.0)
        .expect("still consumed at the end");
    assert_eq!(stuck.applied, [0.0, 0.0]);
    assert_eq!(stuck.offset, [0.0, 80.0]);

    assert!(
        tree.scroll_wheel(300.0, 300.0, 0.0, 10.0).is_none(),
        "not over a container"
    );
}

#[test]
fn shrinking_content_clamps_the_scroll_offset() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "position": "absolute", "inset": [0, "auto", "auto", 0],
            "width": 100, "height": 40, "direction": "column",
            "overflow": "scroll", "bg": "#101010"
        }),
    );
    add_panel(
        &mut tree,
        2,
        1,
        serde_json::json!({ "width": 100, "height": 120, "shrink": 0 }),
    );
    let mut text = FakeText::new();
    tree.layout(&mut text);
    assert_eq!(
        tree.scroll_wheel(10.0, 10.0, 0.0, 80.0)
            .expect("scrolls to the end")
            .offset,
        [0.0, 80.0]
    );
    tree.set_style(UiNode(2), patch(serde_json::json!({ "height": 50 })))
        .expect("shrink");
    tree.layout(&mut text);
    assert_eq!(tree.scroll_offset(UiNode(1)), Some([0.0, 10.0]));
    assert_eq!(tree.rect(UiNode(2)), Some([0.0, -10.0, 100.0, 50.0]));
}

#[test]
fn scroll_belongs_to_a_panel() {
    let mut tree = UiTree::new();
    tree.set_viewport(200.0, 100.0);
    let error = tree
        .add(
            UiNode(1),
            UiNode(0),
            UiNodeAdd {
                style: patch(serde_json::json!({ "overflow": "scroll" })),
                text: Some(UiContent::Plain("x".to_owned())),
                ..UiNodeAdd::default()
            },
        )
        .unwrap_err();
    assert!(error.contains("scroll"), "{error}");
}

#[test]
fn a_row_at_the_end_of_a_scrolled_container_is_hittable() {
    let mut tree = UiTree::new();
    tree.set_viewport(400.0, 300.0);
    add_panel(
        &mut tree,
        1,
        0,
        serde_json::json!({
            "position": "absolute", "inset": [16, 16, "auto", "auto"],
            "width": 200, "height": 120, "direction": "column",
            "overflow": "scroll", "bg": "#101010", "border": "#FFFFFF", "borderWidth": 1
        }),
    );
    for i in 0..10u32 {
        add_panel(
            &mut tree,
            2 + i,
            1,
            serde_json::json!({ "width": "100%", "height": 32, "shrink": 0, "bg": "#222833" }),
        );
    }
    let mut text = FakeText::new();
    tree.layout(&mut text);
    let end = tree
        .scroll_wheel(200.0, 50.0, 0.0, 1000.0)
        .expect("scrolled to the end");
    assert_eq!(end.offset, [0.0, 202.0]);
    assert_eq!(
        tree.rect(UiNode(11)),
        Some([185.0, 103.0, 198.0, 32.0]),
        "the last row sits at the bottom of the viewport"
    );
    let hit = tree
        .hit_test(200.0, 119.0)
        .expect("the revealed row is hit");
    assert_eq!(hit.node, UiNode(11));
    assert_eq!(hit.path, vec![UiNode(11), UiNode(1)]);
}
