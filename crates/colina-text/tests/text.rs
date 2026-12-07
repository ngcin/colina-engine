//! Text stack behaviour on real font bytes, without a GPU.

use colina_text::{layout_line, FaceId, Faces, GlyphAtlas, MAX_PAGE};

const FONT: &[u8] = include_bytes!("fonts/Latin-subset.ttf");

fn loaded() -> (Faces, FaceId) {
    let mut faces = Faces::new();
    let face = faces.add_face(FONT).expect("the fixture font loads");
    (faces, face)
}

#[test]
fn corrupt_bytes_are_an_error_and_leave_the_table_empty() {
    let mut faces = Faces::new();
    assert!(faces.add_face(b"").is_err(), "empty data is refused");
    assert!(
        faces.add_face(b"not a font at all, just text").is_err(),
        "junk data is refused"
    );
    assert!(faces.is_empty(), "a refused face is not admitted");
    // Truncating a valid font must fail the same way, not panic.
    assert!(faces.add_face(&FONT[..FONT.len() / 3]).is_err());
    assert!(faces.is_empty());
}

#[test]
fn a_loaded_face_shapes_text_into_ordered_quads() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi",
        16.0,
        [1.0, 1.0, 1.0, 1.0],
        (10.0, 20.0),
    )
    .expect("shaping works");

    assert_eq!(layout.glyphs, 2);
    assert_eq!(layout.skipped, 0, "the subset covers both letters");
    assert_eq!(layout.quads.len(), 2);
    let (h, i) = (layout.quads[0], layout.quads[1]);
    assert!(h.x1 > h.x0 && h.y1 > h.y0, "the glyph has area: {h:?}");
    assert!(i.x0 > h.x0, "the pen advances left to right");
    assert!(
        (h.x0 - 10.0).abs() < 4.0 && (h.y0 - 20.0).abs() < 16.0,
        "the first quad lands at the origin: {h:?}"
    );
    let (page_w, page_h) = atlas.size();
    for quad in &layout.quads {
        let (x0, y0, x1, y1) = (quad.atlas[0], quad.atlas[1], quad.atlas[2], quad.atlas[3]);
        assert!(
            x0 >= 0.0 && y0 >= 0.0 && x1 <= page_w as f32 && y1 <= page_h as f32,
            "the atlas rectangle stays in the page: {:?}",
            quad.atlas
        );
        assert_eq!(quad.color, [1.0, 1.0, 1.0, 1.0]);
    }
    assert_eq!(atlas.rasterized(), 2);
    assert_eq!(atlas.skipped(), 0);
}

#[test]
fn glyph_pixels_carry_coverage() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping works");

    let mut opaque = 0usize;
    let mut transparent = 0usize;
    let mut partial = 0usize;
    for pixel in atlas.pixels().as_chunks::<4>().0 {
        match pixel[3] {
            0 => transparent += 1,
            255 => opaque += 1,
            _ => partial += 1,
        }
        if pixel[3] > 0 {
            assert_eq!(&pixel[..3], &[255, 255, 255], "every glyph pixel is white");
        }
    }
    assert!(opaque > 0, "a glyph has fully covered pixels");
    assert!(transparent > 0, "the empty page stays transparent");
    assert!(partial > 0, "antialiased edges survive");
    assert!(atlas.dirty(), "a new glyph marks the page for upload");
    atlas.clear_dirty();
    assert!(!atlas.dirty());
}

#[test]
fn missing_glyphs_are_skipped_and_counted() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    // The Latin subset has no CJK: the shaped glyph is .notdef (id 0).
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi 中",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping still succeeds");
    assert_eq!(layout.glyphs, 4, "space included");
    assert!(layout.skipped >= 1, "the CJK glyph is skipped");
    assert!(layout.quads.len() < layout.glyphs);
}

#[test]
fn a_page_that_is_full_skips_instead_of_growing_past_its_budget() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::with_page(16);
    // 64px glyphs cannot fit a 16x16 page at all: every glyph is a skip.
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi",
        64.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping still succeeds");
    assert_eq!(atlas.size(), (16, 16), "the capped page never grows");
    assert!(layout.quads.is_empty());
    assert!(layout.skipped >= 2);
    assert!(atlas.skipped() >= 2);
    assert_eq!(atlas.rasterized(), 0);
}

#[test]
fn larger_sizes_grow_the_page_and_keep_old_slots_addressable() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let start = atlas.size();
    let small = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "H",
        12.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("small layout");
    // Wider than the starting page, so the page has to grow to hold it.
    let big = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "H",
        400.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("big layout");
    assert!(!small.quads.is_empty() && !big.quads.is_empty());
    assert!(
        atlas.size().0 > start.0 || atlas.size().1 > start.1,
        "the page grew"
    );
    assert!(atlas.size().0 <= MAX_PAGE && atlas.size().1 <= MAX_PAGE);
    // Texel rectangles stay inside the page whatever its final size; the
    // renderer normalizes against the page it holds.
    let (page_w, page_h) = atlas.size();
    for quad in small.quads.iter().chain(big.quads.iter()) {
        let (x0, y0, x1, y1) = (quad.atlas[0], quad.atlas[1], quad.atlas[2], quad.atlas[3]);
        assert!(
            x0 >= 0.0 && y0 >= 0.0 && x1 <= page_w as f32 && y1 <= page_h as f32,
            "{:?} outside {page_w}x{page_h}",
            quad.atlas
        );
    }
}

#[test]
fn bad_arguments_are_errors() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let color = [1.0; 4];
    assert!(layout_line(
        &mut faces,
        &mut atlas,
        FaceId::from_index(9),
        "Hi",
        16.0,
        color,
        (0.0, 0.0)
    )
    .is_err());
    assert!(layout_line(&mut faces, &mut atlas, face, "Hi", 0.0, color, (0.0, 0.0)).is_err());
    assert!(layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi",
        f32::NAN,
        color,
        (0.0, 0.0)
    )
    .is_err());
    assert!(layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi",
        16.0,
        color,
        (f32::INFINITY, 0.0)
    )
    .is_err());

    let mut empty = Faces::new();
    assert!(layout_line(&mut empty, &mut atlas, face, "Hi", 16.0, color, (0.0, 0.0)).is_err());
}

#[test]
fn explicit_line_breaks_stack_lines() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "H\ni",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("two lines shape");
    assert_eq!(layout.quads.len(), 2);
    assert_eq!(layout.skipped, 0);
    let (h, i) = (layout.quads[0], layout.quads[1]);
    assert!(i.y0 > h.y0, "the second line sits below the first");
    // Both pens start at x = 0; each quad's left bearing differs by glyph.
    assert!(
        (0.0..3.0).contains(&h.x0) && (0.0..3.0).contains(&i.x0),
        "both lines start at the origin: {h:?} {i:?}"
    );
}
