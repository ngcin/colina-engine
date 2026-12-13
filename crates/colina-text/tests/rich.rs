//! Rich-label layout: span tints and sizes, wrapping, measurement, inline
//! icon boxes and argument errors, on real font bytes and without a GPU.

use colina_engine::MAX_LABEL_TEXT_BYTES;
use colina_text::{
    layout_rich, measure_rich, Align, FaceId, Faces, GlyphAtlas, RichLayout, RichSpan, RichStyle,
    MAX_INLINE_ICONS,
};

const FONT: &[u8] = include_bytes!("fonts/Latin-subset.ttf");

fn loaded() -> (Faces, FaceId) {
    let mut faces = Faces::new();
    let face = faces.add_face(FONT).expect("the fixture font loads");
    (faces, face)
}

fn style() -> RichStyle {
    RichStyle {
        line_height: 1.2,
        align: Align::Start,
    }
}

fn text(text: &str, px: f32, color: [f32; 4]) -> RichSpan<'_> {
    RichSpan::Text { text, px, color }
}

/// Lay spans out with no wrapping at `origin` and scale 1.
fn layout(
    faces: &mut Faces,
    atlas: &mut GlyphAtlas,
    face: FaceId,
    spans: &[RichSpan<'_>],
    style: &RichStyle,
    max_width: Option<f32>,
) -> RichLayout {
    let mut out = RichLayout::default();
    layout_rich(
        faces,
        atlas,
        face,
        spans,
        style,
        max_width,
        (10.0, 20.0),
        1.0,
        &mut out,
    )
    .expect("the label lays out");
    out
}

#[test]
fn span_colors_and_sizes_reach_their_quads() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans = [
        text("II", 16.0, [1.0, 0.0, 0.0, 1.0]),
        text("II", 32.0, [0.0, 1.0, 0.0, 0.5]),
    ];
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(out.glyphs.len(), 4, "two letters per span");
    assert_eq!(out.lines, 1);

    for quad in &out.glyphs[..2] {
        assert_eq!(quad.color, [1.0, 0.0, 0.0, 1.0], "the first span's tint");
    }
    for quad in &out.glyphs[2..] {
        assert_eq!(quad.color, [0.0, 1.0, 0.0, 0.5], "the second span's tint");
    }
    let small = out.glyphs[0].y1 - out.glyphs[0].y0;
    let large = out.glyphs[2].y1 - out.glyphs[2].y0;
    assert!(
        (large / small - 2.0).abs() < 0.25,
        "32 px draws about twice as tall as 16 px: {small} vs {large}"
    );
    assert!(
        out.glyphs[2].x0 >= out.glyphs[1].x1,
        "the larger span follows the smaller one"
    );
}

#[test]
fn narrower_widths_wrap_into_more_lines() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans = [text("alpha beta gamma delta", 16.0, [1.0; 4])];
    let mut wrapped =
        |width: Option<f32>| layout(&mut faces, &mut atlas, face, &spans, &style(), width);
    let unwrapped = wrapped(None);
    let wide = wrapped(Some(120.0));
    let narrow = wrapped(Some(45.0));
    assert_eq!(unwrapped.lines, 1, "no width given, no wrapping");
    assert!(wide.lines > unwrapped.lines, "120 px wraps the sentence");
    assert!(
        narrow.lines > wide.lines,
        "45 px wraps further than 120 px: {} vs {}",
        narrow.lines,
        wide.lines
    );
    for out in [&wide, &narrow] {
        assert_eq!(out.skipped, 0);
        assert!(!out.glyphs.is_empty());
    }
}

#[test]
fn paragraph_breaks_and_tabs_become_spaces() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans = [text("A\nB\tC", 16.0, [1.0; 4])];
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(out.lines, 1, "the label is one paragraph");
    assert_eq!(out.glyphs.len(), 3, "the break and the tab leave no ink");
    assert_eq!(out.skipped, 0);
}

#[test]
fn missing_glyphs_report_their_code_points_in_paragraph_order() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    // The fixture covers Latin only: the CJK letter and the emoji shape as
    // .notdef, the control character shapes as .notdef and is not listed, and
    // the ideographic space is dropped by the shaper. The icon placeholder is
    // not text at all.
    let spans = [
        text("A中", 16.0, [1.0; 4]),
        RichSpan::Icon { size: 12.0 },
        text("\u{1F600}\u{3000}\u{7}\tB", 16.0, [1.0; 4]),
    ];
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(
        out.skipped, 3,
        "the control character also shapes as .notdef"
    );
    assert_eq!(out.missing, vec![0x4E2D, 0x1F600]);
}

#[test]
fn measure_agrees_with_layout_on_one_and_many_lines() {
    let (mut faces, face) = loaded();
    let spans = [text("alpha beta gamma delta", 16.0, [1.0; 4])];

    // One line: the measured size bounds every quad's ink.
    let unwrapped = measure_rich(&mut faces, face, &spans, &style(), None).expect("measure");
    let mut atlas = GlyphAtlas::new();
    let one = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(one.lines, 1);
    for quad in &one.glyphs {
        assert!(
            quad.x0 >= 10.0 && quad.x1 <= 10.0 + unwrapped.width + 0.5,
            "{quad:?} outside the measured line"
        );
        assert!(
            quad.y0 >= 20.0 && quad.y1 <= 20.0 + unwrapped.height + 0.5,
            "{quad:?} outside the measured height"
        );
    }

    // Wrapped: the measured height is the number of layout lines times the
    // uniform line height, and the measured width is the widest line.
    let wrapped = measure_rich(&mut faces, face, &spans, &style(), Some(120.0)).expect("measure");
    let many = layout(&mut faces, &mut atlas, face, &spans, &style(), Some(120.0));
    assert!(many.lines > 1);
    let line_height = 16.0 * style().line_height;
    assert_eq!(
        many.lines,
        (wrapped.height / line_height).round() as usize,
        "{} measures {} lines",
        wrapped.height,
        many.lines
    );
    assert!(
        wrapped.width <= 120.0 + 16.0,
        "a wrapped line stays near its width: {}",
        wrapped.width
    );
    assert!(
        wrapped.width < unwrapped.width,
        "wrapping shortens the label"
    );
    for quad in &many.glyphs {
        assert!(
            quad.x0 >= 10.0 && quad.x1 <= 10.0 + wrapped.width + 0.5,
            "{quad:?} outside the wrapped width"
        );
        assert!(
            quad.y0 >= 20.0 && quad.y1 <= 20.0 + wrapped.height + 0.5,
            "{quad:?} outside the wrapped height"
        );
    }
}

#[test]
fn measure_never_touches_the_glyph_atlas() {
    let (mut faces, face) = loaded();
    let atlas = GlyphAtlas::new();
    let pages = atlas.page_count();
    let rasterized = atlas.rasterized();
    let size = measure_rich(
        &mut faces,
        face,
        &[text("Hi", 16.0, [1.0; 4]), RichSpan::Icon { size: 12.0 }],
        &style(),
        Some(200.0),
    )
    .expect("measure");
    assert!(size.width > 0.0 && size.height > 0.0);
    assert_eq!(atlas.page_count(), pages, "measuring opens no page");
    assert_eq!(
        atlas.rasterized(),
        rasterized,
        "measuring rasterizes nothing"
    );
}

#[test]
fn icon_boxes_are_size_square_and_name_their_span() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans = [
        text("A", 16.0, [1.0; 4]),
        RichSpan::Icon { size: 12.0 },
        text("B", 16.0, [1.0; 4]),
        RichSpan::Icon { size: 24.0 },
    ];
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(out.icons.len(), 2);
    assert_eq!(out.glyphs.len(), 2, "only the letters have ink");
    for (icon, (span, size)) in out.icons.iter().zip([(1, 12.0), (3, 24.0)]) {
        let [x0, y0, x1, y1] = icon.rect;
        assert_eq!(icon.span, span, "the box names its icon's span");
        assert!(
            (x1 - x0 - size).abs() < 0.01,
            "the box is {size} wide, got {}",
            x1 - x0
        );
        assert!(
            (y1 - y0 - size).abs() < 0.01,
            "the box is {size} tall, got {}",
            y1 - y0
        );
        assert!(x0 >= 10.0 && y0 < y1);
    }
    assert!(
        out.icons[0].rect[0] < out.icons[1].rect[0],
        "icon boxes are reported in reading order"
    );
    // An icon box is the advance rectangle, so the last one ends exactly where
    // the measured line does, and the tallest span sets the measured height.
    let measured = measure_rich(&mut faces, face, &spans, &style(), None).expect("measure");
    let advance = out.icons[1].rect[2] - 10.0;
    assert!(
        (measured.width - advance).abs() < 0.01,
        "measure and layout agree on the line width: {} vs {advance}",
        measured.width
    );
    assert!(
        (measured.height - 24.0 * style().line_height).abs() < 0.01,
        "the tallest span sets the height: {}",
        measured.height
    );
}

#[test]
fn sixteen_icons_fit_and_seventeen_do_not() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans: Vec<RichSpan<'_>> = (0..MAX_INLINE_ICONS)
        .map(|_| RichSpan::Icon { size: 8.0 })
        .collect();
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(out.icons.len(), MAX_INLINE_ICONS);
    assert_eq!(out.lines, 1);
    for (index, icon) in out.icons.iter().enumerate() {
        assert_eq!(icon.span, index);
    }

    let too_many: Vec<RichSpan<'_>> = (0..=MAX_INLINE_ICONS)
        .map(|_| RichSpan::Icon { size: 8.0 })
        .collect();
    let error = measure_rich(&mut faces, face, &too_many, &style(), None)
        .expect_err("seventeen icons are refused");
    assert!(error.is_ascii(), "English error: {error}");
    assert!(error.contains("icon"), "the error names the limit: {error}");
}

#[test]
fn bad_arguments_are_english_errors() {
    let (mut faces, face) = loaded();
    let good = [text("Hi", 16.0, [1.0; 4])];
    let mut errors = vec![
        measure_rich(&mut faces, FaceId::from_index(99), &good, &style(), None)
            .expect_err("an unknown face is refused"),
        measure_rich(&mut faces, face, &[], &style(), None).expect_err("an empty label is refused"),
        measure_rich(
            &mut faces,
            face,
            &[text("Hi", 0.0, [1.0; 4])],
            &style(),
            None,
        )
        .expect_err("a zero text size is refused"),
        measure_rich(
            &mut faces,
            face,
            &[text("Hi", f32::NAN, [1.0; 4])],
            &style(),
            None,
        )
        .expect_err("a non-finite text size is refused"),
        measure_rich(
            &mut faces,
            face,
            &[RichSpan::Icon { size: 513.0 }],
            &style(),
            None,
        )
        .expect_err("an oversized icon is refused"),
        measure_rich(
            &mut faces,
            face,
            &[text("Hi", 16.0, [f32::INFINITY; 4])],
            &style(),
            None,
        )
        .expect_err("a non-finite tint is refused"),
        measure_rich(&mut faces, face, &good, &style(), Some(f32::NAN))
            .expect_err("a non-finite width is refused"),
        measure_rich(
            &mut faces,
            face,
            &good,
            &RichStyle {
                line_height: 0.0,
                align: Align::Start,
            },
            None,
        )
        .expect_err("a zero line height is refused"),
    ];

    let mut atlas = GlyphAtlas::new();
    let mut out = RichLayout::default();
    errors.push(
        layout_rich(
            &mut faces,
            &mut atlas,
            face,
            &good,
            &style(),
            None,
            (f32::INFINITY, 0.0),
            1.0,
            &mut out,
        )
        .expect_err("a non-finite origin is refused"),
    );
    errors.push(
        layout_rich(
            &mut faces,
            &mut atlas,
            face,
            &good,
            &style(),
            None,
            (0.0, 0.0),
            f32::NAN,
            &mut out,
        )
        .expect_err("a non-finite scale is refused"),
    );

    for error in errors {
        assert!(error.is_ascii(), "English error: {error}");
        assert!(!error.is_empty(), "the error says what is wrong");
    }
    assert_eq!(
        out,
        RichLayout::default(),
        "a failed call leaves an empty layout"
    );
}

#[test]
fn placeholder_icons_never_reach_the_atlas() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let spans = [text("A", 16.0, [1.0; 4]), RichSpan::Icon { size: 20.0 }];
    let out = layout(&mut faces, &mut atlas, face, &spans, &style(), None);
    assert_eq!(out.icons.len(), 1);
    assert_eq!(out.glyphs.len(), 1);
    assert_eq!(atlas.rasterized(), 1, "only the letter is rasterized");
    assert_eq!(atlas.skipped(), 0);

    let mut icon_only = RichLayout::default();
    let mut fresh = GlyphAtlas::new();
    layout_rich(
        &mut faces,
        &mut fresh,
        face,
        &[RichSpan::Icon { size: 16.0 }],
        &style(),
        None,
        (0.0, 0.0),
        1.0,
        &mut icon_only,
    )
    .expect("an icon-only label lays out");
    assert_eq!(icon_only.icons.len(), 1);
    assert!(icon_only.glyphs.is_empty());
    // A 16 px square on a 19.2 px line: the placeholder em box is 0.8 em
    // above the baseline and 0.2 em below, so the line centers it with 1.6 px
    // of leading: the square runs from 1.6 to 17.6.
    let [x0, y0, x1, y1] = icon_only.icons[0].rect;
    assert!(
        (x0 - 0.0).abs() < 0.01 && (x1 - 16.0).abs() < 0.01,
        "{:?}",
        icon_only.icons[0].rect
    );
    assert!(
        (y0 - 1.6).abs() < 0.01 && (y1 - 17.6).abs() < 0.01,
        "four fifths of the square sit above the baseline: {:?}",
        icon_only.icons[0].rect
    );
    assert_eq!(fresh.rasterized(), 0, "the placeholder glyph is not drawn");
    assert_eq!(fresh.skipped(), 0);
    assert!(
        fresh
            .page_pixels(0)
            .is_some_and(|pixels| pixels.iter().all(|&pixel| pixel == 0)),
        "the page stays blank"
    );
}

#[test]
fn scale_multiplies_every_size_from_the_origin() {
    let (mut faces, face) = loaded();
    let spans = [text("HH", 16.0, [1.0; 4]), RichSpan::Icon { size: 10.0 }];
    let mut atlas = GlyphAtlas::new();
    let mut single = RichLayout::default();
    layout_rich(
        &mut faces,
        &mut atlas,
        face,
        &spans,
        &style(),
        None,
        (3.0, 4.0),
        1.0,
        &mut single,
    )
    .expect("scale 1 lays out");
    let mut atlas = GlyphAtlas::new();
    let mut double = RichLayout::default();
    layout_rich(
        &mut faces,
        &mut atlas,
        face,
        &spans,
        &style(),
        None,
        (3.0, 4.0),
        2.0,
        &mut double,
    )
    .expect("scale 2 lays out");

    assert_eq!(single.icons.len(), double.icons.len());
    let one = single.icons[0].rect;
    let two = double.icons[0].rect;
    assert!(
        ((two[2] - two[0]) / (one[2] - one[0]) - 2.0).abs() < 0.01,
        "the icon square doubles: {one:?} vs {two:?}"
    );
    assert!(
        ((two[0] - 3.0) / (one[0] - 3.0) - 2.0).abs() < 0.01,
        "the icon moves twice as far from the origin: {one:?} vs {two:?}"
    );

    assert_eq!(single.glyphs.len(), double.glyphs.len());
    for (one, two) in single.glyphs.iter().zip(&double.glyphs) {
        assert!(
            ((two.x1 - two.x0) / (one.x1 - one.x0) - 2.0).abs() < 0.25,
            "a quad's ink is twice as wide: {one:?} vs {two:?}"
        );
        assert!(
            ((two.y1 - two.y0) / (one.y1 - one.y0) - 2.0).abs() < 0.25,
            "a quad's ink is twice as tall: {one:?} vs {two:?}"
        );
        assert!(
            two.x0 > one.x0 && two.y0 > one.y0,
            "the doubled quad sits further from the origin: {one:?} vs {two:?}"
        );
    }
}

#[test]
fn a_scaled_size_past_the_glyph_cap_is_refused() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let pages = atlas.page_count();
    let mut out = RichLayout::default();
    let spans = [text("Hi", 512.0, [1.0; 4])];
    let error = layout_rich(
        &mut faces,
        &mut atlas,
        face,
        &spans,
        &style(),
        None,
        (0.0, 0.0),
        1e9,
        &mut out,
    )
    .expect_err("a scaled size past the glyph cap is refused");
    assert!(error.is_ascii(), "English error: {error}");
    assert!(
        error.contains("out of range"),
        "the error names the range: {error}"
    );
    assert_eq!(atlas.page_count(), pages, "the refused label opens no page");
    assert_eq!(
        atlas.rasterized(),
        0,
        "the refused label rasterizes nothing"
    );
    assert_eq!(atlas.skipped(), 0);
    assert_eq!(
        out,
        RichLayout::default(),
        "a failed call leaves an empty layout"
    );

    let error = layout_rich(
        &mut faces,
        &mut atlas,
        face,
        &[RichSpan::Icon { size: 16.0 }],
        &style(),
        None,
        (0.0, 0.0),
        1e9,
        &mut out,
    )
    .expect_err("a scaled icon past the glyph cap is refused");
    assert!(error.is_ascii(), "English error: {error}");
    assert!(
        error.contains("out of range"),
        "the error names the range: {error}"
    );

    // A legal size at a legal scale still lays out as before.
    layout_rich(
        &mut faces,
        &mut atlas,
        face,
        &[text("Hi", 16.0, [1.0; 4])],
        &style(),
        None,
        (0.0, 0.0),
        2.0,
        &mut out,
    )
    .expect("16 px at scale 2 still lays out");
    assert_eq!(out.glyphs.len(), 2);
    assert_eq!(out.skipped, 0);
    assert_eq!(atlas.rasterized(), 2);
}

#[test]
fn text_up_to_the_byte_cap_lays_out_and_one_byte_past_is_refused() {
    let (mut faces, face) = loaded();
    let half = MAX_LABEL_TEXT_BYTES / 2;
    let first = "a".repeat(half);
    let second = "b".repeat(half);
    let at_cap = [text(&first, 16.0, [1.0; 4]), text(&second, 16.0, [1.0; 4])];
    let size = measure_rich(&mut faces, face, &at_cap, &style(), None)
        .expect("text that sums to the byte cap is accepted");
    assert!(size.width > 0.0 && size.height > 0.0);

    // The cap counts the whole label, not one span: either span alone is
    // under it.
    let second_over = format!("{second}c");
    let over = [
        text(&first, 16.0, [1.0; 4]),
        text(&second_over, 16.0, [1.0; 4]),
    ];
    let error = measure_rich(&mut faces, face, &over, &style(), None)
        .expect_err("one byte past the cap is refused");
    assert!(error.is_ascii(), "English error: {error}");
    assert!(error.contains("bytes"), "the error names the cap: {error}");
}

#[test]
fn alignment_positions_lines_inside_the_given_width() {
    let (mut faces, face) = loaded();
    let spans = [text("Hi", 16.0, [1.0; 4])];
    let width = 200.0;
    let measured = measure_rich(&mut faces, face, &spans, &style(), Some(width)).expect("measure");
    let mut atlas = GlyphAtlas::new();
    let start = layout(&mut faces, &mut atlas, face, &spans, &style(), Some(width));
    let centered = layout(
        &mut faces,
        &mut atlas,
        face,
        &spans,
        &RichStyle {
            line_height: 1.2,
            align: Align::Center,
        },
        Some(width),
    );
    assert_eq!(start.lines, 1);
    assert!(
        start.glyphs[0].x0 >= 10.0 && start.glyphs[0].x0 - 10.0 < 4.0,
        "start alignment begins at the origin (plus the glyph's bearing): {:?}",
        start.glyphs[0]
    );
    let expected = 10.0 + (width - measured.width) / 2.0;
    assert!(
        (centered.glyphs[0].x0 - expected).abs() < 2.0,
        "center alignment shifts by half the spare width: {} vs {expected}",
        centered.glyphs[0].x0
    );
}
