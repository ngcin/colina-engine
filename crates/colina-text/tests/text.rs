//! Text stack behaviour on real font bytes, without a GPU.

use colina_text::fontdb;
use colina_text::{layout_line, FaceId, Faces, GlyphAtlas, GlyphDraw, MAX_PAGE};
use cosmic_text::{CacheKey, CacheKeyFlags};

const FONT: &[u8] = include_bytes!("fonts/Latin-subset.ttf");

/// File offset of a table's data, read from the fixture's table directory.
fn table_offset(font: &[u8], tag: &[u8; 4]) -> usize {
    let count = usize::from(u16::from_be_bytes([font[4], font[5]]));
    for index in 0..count {
        let entry = 12 + index * 16;
        if &font[entry..entry + 4] == tag {
            let offset = u32::from_be_bytes(font[entry + 8..entry + 12].try_into().unwrap());
            return offset as usize;
        }
    }
    panic!("the fixture has no {} table", String::from_utf8_lossy(tag));
}

/// A copy of the fixture that shapes exactly twice as wide: the glyphs are
/// designed on a 2048 em, so halving `head.unitsPerEm` doubles every advance;
/// the weight moves from the fixture's 500 to 700 so the two faces differ in
/// the selection attributes as well.
fn taller_and_bolder() -> Vec<u8> {
    let mut font = FONT.to_vec();
    let head = table_offset(&font, b"head");
    font[head + 18..head + 20].copy_from_slice(&1024u16.to_be_bytes());
    let os2 = table_offset(&font, b"OS/2");
    font[os2 + 4..os2 + 6].copy_from_slice(&700u16.to_be_bytes());
    font
}

/// Horizontal extent of "text": from the first quad's left edge to the last
/// quad's right edge.
fn width_of(faces: &mut Faces, atlas: &mut GlyphAtlas, face: FaceId, text: &str) -> f32 {
    let layout =
        layout_line(faces, atlas, face, text, 16.0, [1.0; 4], (0.0, 0.0)).expect("shaping works");
    let first = layout.quads.first().expect("the text draws");
    let last = layout.quads.last().expect("the text draws");
    last.x1 - first.x0
}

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
fn missing_glyphs_report_their_code_points_once() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    // The Latin subset has no CJK and no emoji. The ideographic space and the
    // control character shape as .notdef too, but ask for an advance, not a
    // glyph, so they are not witnessable text; the emoji is a surrogate pair
    // in UTF-16 but one code point here.
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "H中\u{7}\u{1F600}\u{3000} i",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping still succeeds");
    assert_eq!(
        layout.skipped, 4,
        "the whitespace and the control character also shape as .notdef"
    );
    assert_eq!(layout.missing, vec![0x4E2D, 0x1F600]);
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
fn a_full_page_opens_the_next_one_and_quads_name_their_page() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::with_pages(2, 16);
    // Far more distinct glyphs than one 16x16 page can hold.
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "Hi42ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping still succeeds");
    assert_eq!(atlas.page_count(), 2, "the second page opened");
    assert!(!layout.quads.is_empty());
    for quad in &layout.quads {
        assert!(
            quad.page < atlas.page_count() as u32,
            "quad page {} is outside {} pages",
            quad.page,
            atlas.page_count()
        );
    }
}

#[test]
fn pages_evict_the_least_recently_used_one() {
    let (mut faces, face) = loaded();
    // One 28px glyph fills a 32x32 page, so each frame below uses a whole
    // page and the LRU order is observable.
    let mut atlas = GlyphAtlas::with_pages(2, 32);
    let draw = |faces: &mut Faces, atlas: &mut GlyphAtlas, text: &str| {
        atlas.begin_frame();
        layout_line(faces, atlas, face, text, 28.0, [1.0; 4], (0.0, 0.0))
            .expect("shaping still succeeds")
    };
    let first = draw(&mut faces, &mut atlas, "H");
    assert_eq!(first.quads.len(), 1);
    assert_eq!(atlas.rasterized(), 1);
    let second = draw(&mut faces, &mut atlas, "W");
    assert_eq!(second.quads.len(), 1);
    assert_eq!(atlas.page_count(), 2, "the second glyph opened a page");
    assert_eq!(atlas.rasterized(), 2);
    let third = draw(&mut faces, &mut atlas, "M");
    assert_eq!(third.quads.len(), 1);
    assert_eq!(atlas.rasterized(), 3, "the LRU page was recycled");
    // H's page was the oldest, so its cached bitmap is gone: laying H out
    // again must rasterize it again.
    let again = draw(&mut faces, &mut atlas, "H");
    assert_eq!(again.quads.len(), 1);
    assert_eq!(atlas.rasterized(), 4);
    assert_eq!(atlas.page_count(), 2);
}

#[test]
fn a_page_used_this_frame_is_never_evicted() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::with_pages(2, 32);
    for text in ["H", "W"] {
        atlas.begin_frame();
        let layout = layout_line(
            &mut faces,
            &mut atlas,
            face,
            text,
            28.0,
            [1.0; 4],
            (0.0, 0.0),
        )
        .expect("shaping still succeeds");
        assert_eq!(layout.quads.len(), 1, "{text} is placed");
        assert_eq!(layout.skipped, 0);
    }
    atlas.begin_frame();
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "MWH",
        28.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("shaping still succeeds");
    assert_eq!(atlas.page_count(), 2);
    assert_eq!(
        layout.skipped, 1,
        "the third glyph cannot evict a page used this frame"
    );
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

#[test]
fn corrupt_table_records_are_refused_and_leave_the_table_empty() {
    let mut faces = Faces::new();
    // The table directory is valid, so fontdb admits the face; its `maxp`
    // tag is broken, which the OpenType parser must reject.
    let mut broken = FONT.to_vec();
    broken[12 + 16 * 13 + 2] = b'$'; // maxp's tag
    assert!(
        faces.add_face(&broken).is_err(),
        "a face without a parseable maxp table is refused"
    );
    assert!(faces.is_empty(), "a refused face is not admitted");

    // The `loca` table offset points into unrelated bytes: the glyph records
    // it yields start like a glyph that declares no contours and carry data,
    // which the rasterizer reads out of bounds.
    let mut broken = FONT.to_vec();
    broken[12 + 16 * 12 + 10] = 0x6a; // loca's table offset
    assert!(
        faces.add_face(&broken).is_err(),
        "a face whose glyph offsets are corrupt is refused"
    );
    assert!(faces.is_empty(), "a refused face is not admitted");
}

#[test]
fn a_directory_out_of_tag_order_is_refused() {
    // The metric reader finds its tables by binary search over the directory,
    // so one byte in the tag of an unrelated table hides `hhea` and `hmtx`
    // from it while a linear scan still finds them.
    let mut broken = FONT.to_vec();
    let count = usize::from(u16::from_be_bytes([broken[4], broken[5]]));
    let entry = (0..count)
        .find(|index| &broken[12 + 16 * index..16 + 16 * index] == b"hdmx")
        .expect("the fixture has an hdmx table");
    broken[12 + 16 * entry] = b'i'; // 'hdmx' -> 'idmx'
    let mut faces = Faces::new();
    assert!(
        faces.add_face(&broken).is_err(),
        "a directory out of tag order is refused"
    );
    assert!(faces.is_empty(), "a refused face is not admitted");
}

#[test]
fn a_glyph_beyond_the_extent_limit_is_refused() {
    // The rasterizer works in fixed point, so a glyph whose outline reaches
    // absurd coordinates overflows it instead of drawing nothing. Shrinking
    // the em from 2048 to the smallest legal 16 puts every glyph of the
    // fixture past the limit without touching its outlines.
    let mut broken = FONT.to_vec();
    let head = table_offset(&broken, b"head");
    broken[head + 18..head + 20].copy_from_slice(&16u16.to_be_bytes());
    let mut faces = Faces::new();
    let error = faces
        .add_face(&broken)
        .expect_err("a face with glyphs beyond the limit is refused");
    assert!(
        error.contains("ems"),
        "the error names the extent rule: {error}"
    );
    assert!(faces.is_empty(), "a refused face is not admitted");
}

#[test]
fn paragraph_separators_start_new_lines() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    // The Hebrew letter is outside the subset (it shapes as .notdef, counted
    // as a skip, not drawn); it is here because its right-to-left paragraph
    // is what used to trip the text stack's one-direction-per-line assertion.
    for text in ["A\u{2029}י", "A\rי", "A\u{85}י"] {
        let layout = layout_line(
            &mut faces,
            &mut atlas,
            face,
            text,
            16.0,
            [1.0; 4],
            (0.0, 0.0),
        )
        .unwrap_or_else(|error| panic!("{text:?} shapes: {error}"));
        assert_eq!(layout.quads.len(), 1, "{text:?} keeps the Latin line");
        assert_eq!(layout.skipped, 1, "{text:?} drops the uncovered glyph");
    }
    // With a covered second line each separator really starts a new line: the
    // second quad sits below the first instead of sharing its baseline.
    for text in ["A\u{2029}B", "A\rB", "A\u{85}B"] {
        let layout = layout_line(
            &mut faces,
            &mut atlas,
            face,
            text,
            16.0,
            [1.0; 4],
            (0.0, 0.0),
        )
        .unwrap_or_else(|error| panic!("{text:?} shapes: {error}"));
        assert_eq!(layout.quads.len(), 2, "{text:?} draws two lines");
        assert!(
            layout.quads[1].y0 > layout.quads[0].y0,
            "{text:?} stacks the second line below the first"
        );
    }
    // A CRLF pair is one break, not two.
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "A\r\nB",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("CRLF shapes");
    assert_eq!(layout.quads.len(), 2, "CRLF is a single line break");
    assert!(layout.quads[1].y0 > layout.quads[0].y0);
}

#[test]
fn tabs_advance_the_pen_in_monospace_steps() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let layout = layout_line(
        &mut faces,
        &mut atlas,
        face,
        "AB\tCD",
        16.0,
        [1.0; 4],
        (0.0, 0.0),
    )
    .expect("tabs shape");
    assert_eq!(layout.quads.len(), 4, "the tab itself has no ink");
    let xs = layout.quads.iter().map(|quad| quad.x0).collect::<Vec<_>>();
    assert!(
        xs.windows(2).all(|pair| pair[1] > pair[0]),
        "the pen advances left to right across the tab: {xs:?}"
    );
}

#[test]
fn faces_in_one_family_keep_their_own_metrics() {
    let variant = taller_and_bolder();
    let mut faces = Faces::new();
    let regular = faces.add_face(FONT).expect("the fixture loads");
    let bigger = faces
        .add_face(&variant)
        .expect("the variant loads beside it");
    assert_eq!(faces.len(), 2);

    let mut atlas = GlyphAtlas::new();
    let regular_width = width_of(&mut faces, &mut atlas, regular, "III");
    let bigger_width = width_of(&mut faces, &mut atlas, bigger, "III");
    let ratio = bigger_width / regular_width;
    assert!(
        (1.8..=2.2).contains(&ratio),
        "the 1024 em face draws about twice as wide: {ratio}"
    );

    // Loading the variant alone fits the same face, so its width is the same.
    let mut alone_faces = Faces::new();
    let alone = alone_faces.add_face(&variant).expect("the variant loads");
    let alone_width = width_of(&mut alone_faces, &mut GlyphAtlas::new(), alone, "III");
    assert!(
        (bigger_width - alone_width).abs() < 0.01,
        "selection by weight reaches the same face in either table: {bigger_width} vs {alone_width}"
    );

    assert!(
        faces.add_face(&variant).is_err(),
        "the same face twice is refused"
    );
    assert_eq!(faces.len(), 2, "the refused duplicate is not admitted");
}

#[test]
fn a_page_cap_rounds_down_to_a_power_of_two() {
    let atlas = GlyphAtlas::with_page(20);
    let (width, height) = atlas.size();
    assert!(
        width <= 16 && height <= 16,
        "a cap of 20 never yields a 32x32 page: {width}x{height}"
    );
}

#[test]
fn an_oversized_glyph_key_is_refused_before_rasterizing() {
    let (mut faces, face) = loaded();
    let mut atlas = GlyphAtlas::new();
    let pages = atlas.page_count();
    let page_size = atlas.size();
    let font_id = faces
        .face(face)
        .expect("the fixture face is loaded")
        .font_id;
    // Any glyph at this size would overflow the rasterizer's arithmetic; the
    // capacity check must stop the key before it reaches the rasterizer.
    let (key, _, _) = CacheKey::new(
        font_id,
        1,
        1e9,
        (0.0, 0.0),
        fontdb::Weight::NORMAL,
        CacheKeyFlags::empty(),
    );
    assert_eq!(atlas.glyph(&mut faces, key), GlyphDraw::Skipped);
    assert_eq!(atlas.rasterized(), 0, "nothing reaches the rasterizer");
    assert_eq!(atlas.skipped(), 1);
    assert_eq!(atlas.page_count(), pages, "no page was opened");
    assert_eq!(atlas.size(), page_size, "no page grew");
    // The refusal is cached: asking again skips without rasterizing.
    assert_eq!(atlas.glyph(&mut faces, key), GlyphDraw::Skipped);
    assert_eq!(atlas.rasterized(), 0);
    assert_eq!(atlas.skipped(), 1);
}
