//! Screenshot golden: the two-stage check for every render backend.
//!
//! Stage two (structure) runs on every capture, independent of the backend:
//! the four reference-frame colours exist with the coverage the geometry
//! predicts, chosen points show the expected sprite, and the later sprite of
//! the overlapping pair is the one visible there. Two sprites carry a
//! transform (turned, stretched); the probes that separate each from the
//! upright quad of the same size pin that the transform reached the pixels.
//! The baseline alone cannot be counted on for this: both cover as many
//! pixels as the upright quad, and the turned one differs from it in 0.24%
//! of the frame, below the baseline allowance.
//!
//! Stage one (baseline) compares the capture with its committed PNG: at least
//! 99.5% of the pixels must be within 2/255 per channel.
//!
//! Every test here needs a GPU or a browser, so they are `#[ignore]` and run
//! only through `tools/shot-check.sh`; `cargo test --workspace` never touches
//! a GPU.

use std::fs;
use std::path::{Path, PathBuf};

use glam::{Mat2, Vec2};

use colina_engine::{
    ParticleCols, SpriteCols, TextCols, TextQuad, TileChunk, TileCols, TileQuad, UiCols, UiQuad,
    UiTexture, TILE_ROW_FLAG,
};
use colina_render::palette::{team_color, team_color_linear, unorm8, CLEAR_COLOR};
use colina_render::reference::{
    upload_texture, RefFrame, RefQuad, FRAME_HEIGHT, FRAME_WIDTH, MOVER_CURRENT, MOVER_SPRITE,
    PROBES, RING, SPRITES, VIEW,
};
use colina_render::{Renderer, Target};

/// The capture container the collector writes and these tests read.
const SHOT_MAGIC: [u8; 8] = *b"CLNSHOT\0";
const SHOT_VERSION: u32 = 1;

/// A channel this far off still counts as the same colour.
const CHANNEL_TOLERANCE: u8 = 2;
/// Per-colour coverage may differ from the geometry by this many pixels
/// (0.5% of the frame). A missing element is at least 1,600 pixels.
const COVERAGE_TOLERANCE: usize = (FRAME_WIDTH as usize * FRAME_HEIGHT as usize) / 200;
/// A baseline pass needs this share of the pixels within tolerance.
const BASELINE_MIN_MATCH: f64 = 0.995;

/// One captured frame plus the backend that produced it.
struct Shot {
    end: String,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn web_shot_matches_baseline() {
    let shot = read_shot(&env_path("COLINA_SHOT_CAPTURE"));
    verify(&shot, &env_string("COLINA_SHOT_END"));
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn record_shot() {
    let shot = read_shot(&env_path("COLINA_SHOT_CAPTURE"));
    let path = baseline_path(&shot.end);
    write_png(&path, shot.width, shot.height, &shot.rgba);
    println!(
        "recorded {} ({}x{}, {} bytes)",
        path.display(),
        shot.width,
        shot.height,
        shot.rgba.len()
    );
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_matches_baseline() {
    let shot = render_native_shot();
    verify(&shot, &env_string("COLINA_SHOT_END"));
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn capture_native_shot() {
    let shot = render_native_shot();
    let path = PathBuf::from(env_string("COLINA_SHOT_OUT"));
    fs::write(&path, encode_shot(&shot))
        .unwrap_or_else(|error| panic!("write capture {}: {error}", path.display()));
    println!(
        "captured {} ({}x{}, end {})",
        path.display(),
        shot.width,
        shot.height,
        shot.end
    );
}

/// Render the reference frame offscreen on this machine's Metal backend; no
/// window and no surface takes part.
fn render_native_shot() -> Shot {
    let (device, queue) = native_device();
    let mut renderer = colina_render::Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    upload_texture(&mut renderer).expect("upload the reference texture");
    let view = VIEW.set_view_args();
    renderer.set_view(
        view[0], view[1], view[2], view[3], view[4], view[5], view[6], view[7],
    );
    let frame = RefFrame::build();
    let captured = renderer
        .capture(
            FRAME_WIDTH,
            FRAME_HEIGHT,
            frame.cols(),
            Some(frame.overlay),
            None,
            None,
        )
        .expect("capture the reference frame");
    Shot {
        end: format!("native-{}", captured.backend),
        width: captured.width,
        height: captured.height,
        rgba: captured.rgba,
    }
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_renderer_footprint() {
    let (device, queue) = native_device();
    let renderer = colina_render::Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    // The steady-state objects a play session reconciles on exit, by kind:
    // the camera, sprite-instance, UI-screen and UI-instance buffers, the
    // camera, default-texture and UI-screen bind groups, the kept texture
    // layout, the sprite, additive-particle and UI pipelines, and the built-in
    // white texture with its view and sampler. The camera and UI bind-group
    // layouts, shader modules and pipeline layouts are counted while
    // construction runs and dropped before the renderer is returned, so they
    // never appear in the enter/exit readings.
    assert_eq!(
        renderer.gpu_counts(),
        colina_engine::GpuCounts {
            buffers: 4,
            bind_groups: 3,
            bind_group_layouts: 1,
            pipeline_layouts: 0,
            render_pipelines: 3,
            shader_modules: 0,
            textures: 1,
            texture_views: 1,
            samplers: 1,
        },
        "the renderer's GPU footprint changed"
    );
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_texture_slots() {
    let (device, queue) = native_device();
    let mut renderer = colina_render::Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    let baseline = renderer.gpu_counts();

    assert!(
        renderer
            .upload_texture(
                0,
                1,
                1,
                &[255, 255, 255, 255],
                colina_render::TextureFilter::Nearest
            )
            .is_err(),
        "slot 0 is the built-in white texture"
    );
    assert!(
        renderer
            .upload_texture(1, 2, 2, &[0; 3], colina_render::TextureFilter::Nearest)
            .is_err(),
        "a short buffer is rejected"
    );
    assert!(
        renderer
            .upload_texture(1, 0, 1, &[], colina_render::TextureFilter::Nearest)
            .is_err(),
        "a zero dimension is rejected"
    );
    assert!(
        renderer
            .upload_texture(4096, 1, 1, &[255; 4], colina_render::TextureFilter::Nearest)
            .is_err(),
        "a slot outside the table is rejected"
    );
    assert_eq!(
        renderer.gpu_counts(),
        baseline,
        "a rejected upload must not create GPU objects"
    );

    renderer
        .upload_texture(
            1,
            2,
            2,
            &colina_render::reference::SPRITE_TEXTURE_RGBA,
            colina_render::TextureFilter::Linear,
        )
        .expect("upload a fixture texture");
    let uploaded = renderer.gpu_counts();
    assert_eq!(uploaded.textures, baseline.textures + 1);
    assert_eq!(uploaded.texture_views, baseline.texture_views + 1);
    assert_eq!(uploaded.samplers, baseline.samplers + 1);
    assert_eq!(uploaded.bind_groups, baseline.bind_groups + 1);

    renderer.release_texture(1);
    assert_eq!(
        renderer.gpu_counts(),
        baseline,
        "releasing the slot returns the ledger to its baseline"
    );

    // A sprite still naming the released slot falls back to the white texture;
    // the tint column already carries the colour, so the quad keeps the team
    // colour it would have had as a solid sprite.
    renderer.set_view(0.0, 0.0, 32.0, 32.0, 0.0, 0.0, 32.0, 32.0);
    let (tint_r, tint_g, tint_b) = team_color_linear(0);
    let cols = SpriteCols {
        x: &[16.0],
        y: &[16.0],
        prev_x: &[],
        prev_y: &[],
        linear: &[Mat2::IDENTITY],
        width: &[16.0],
        height: &[16.0],
        team: &[0],
        texture: &[1],
        uv: &[[0.0, 0.0, 1.0, 1.0]],
        anchor: &[],
        tint: &[[tint_r, tint_g, tint_b, 1.0]],
        flash: &[],
        render_index: &[0],
        generation: 0,
        alpha: 1.0,
    };
    let shot = renderer
        .capture(32, 32, cols, None, None, None)
        .expect("capture the fallback frame");
    let offset = (16 * 32 + 16) * 4;
    let pixel = &shot.rgba[offset..offset + 4];
    let (r, g, b) = team_color(0);
    let expected = [unorm8(r), unorm8(g), unorm8(b)];
    for (captured, expected) in pixel[..3].iter().zip(expected) {
        assert!(
            captured.abs_diff(expected) <= 2,
            "released texture slot did not fall back to the team colour: {pixel:?}"
        );
    }
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_text_draws_above_sprites() {
    let (device, queue) = native_device();
    let mut renderer = colina_render::Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    // One world unit is one pixel, no letterbox: a captured pixel maps to a
    // world point by the identity.
    renderer.set_view(0.0, 0.0, 32.0, 32.0, 0.0, 0.0, 32.0, 32.0);

    let (blue_r, blue_g, blue_b) = team_color(0);
    let blue = [unorm8(blue_r), unorm8(blue_g), unorm8(blue_b), 255];
    let (red_r, red_g, red_b) = team_color(1);
    let red = [unorm8(red_r), unorm8(red_g), unorm8(red_b), 255];
    let clear = [0, 0, 0, 0];
    renderer
        .upload_texture(1, 1, 1, &blue, colina_render::TextureFilter::Nearest)
        .expect("upload the sprite texture");

    let before = renderer.gpu_counts();
    // Two rows of two texels: the red glyph texel and a transparent one.
    let mut page = Vec::with_capacity(16);
    for _ in 0..2 {
        page.extend_from_slice(&red);
        page.extend_from_slice(&clear);
    }
    renderer
        .upload_text_atlas(0, 2, 2, &page)
        .expect("upload the glyph page");
    let with_page = renderer.gpu_counts();
    assert_eq!(with_page.textures, before.textures + 1);
    assert_eq!(with_page.texture_views, before.texture_views + 1);
    assert_eq!(with_page.samplers, before.samplers + 1);
    assert_eq!(with_page.bind_groups, before.bind_groups + 1);
    assert_eq!(renderer.text_atlas_size(0), Some((2, 2)));
    assert!(
        renderer.upload_text_atlas(0, 2, 2, &[0; 3]).is_err(),
        "a short page is rejected"
    );
    assert!(
        renderer.upload_text_atlas(64, 2, 2, &page).is_err(),
        "a page past the table is rejected"
    );

    // One blue sprite covers the frame; one text quad covers its middle and
    // samples the red texel of the page. Text is packed after the sprites, so
    // the overlap must show the glyph, and the sprite must show outside it.
    let cols = SpriteCols {
        x: &[16.0],
        y: &[16.0],
        prev_x: &[],
        prev_y: &[],
        linear: &[Mat2::IDENTITY],
        width: &[32.0],
        height: &[32.0],
        team: &[0],
        texture: &[1],
        uv: &[[0.0, 0.0, 1.0, 1.0]],
        anchor: &[],
        tint: &[[1.0, 1.0, 1.0, 1.0]],
        flash: &[],
        render_index: &[0],
        generation: 0,
        alpha: 1.0,
    };
    let quads = [TextQuad {
        x0: 8.0,
        y0: 8.0,
        x1: 24.0,
        y1: 24.0,
        page: 0,
        atlas: [0.0, 0.0, 1.0, 1.0],
        color: [1.0, 1.0, 1.0, 1.0],
    }];
    let shot = renderer
        .capture(32, 32, cols, None, None, Some(TextCols { quads: &quads }))
        .expect("capture the text frame");

    let pixel = |x: u32, y: u32| {
        let offset = ((y * shot.width + x) * 4) as usize;
        &shot.rgba[offset..offset + 4]
    };
    let close = |captured: &[u8], expected: [u8; 4]| {
        captured[..4]
            .iter()
            .zip(expected)
            .all(|(left, right)| left.abs_diff(right) <= 2)
    };
    assert!(
        close(pixel(16, 16), red),
        "the text quad covers the sprite: {:?}",
        pixel(16, 16)
    );
    assert!(
        close(pixel(2, 16), blue),
        "the sprite shows outside the text: {:?}",
        pixel(2, 16)
    );

    // A grown page: the same texel rectangle must still sample the same
    // glyph, because the renderer normalizes against the page it holds.
    let mut grown = Vec::with_capacity(64);
    for _ in 0..16 {
        grown.extend_from_slice(&clear);
    }
    grown[..4].copy_from_slice(&red);
    renderer
        .upload_text_atlas(0, 4, 4, &grown)
        .expect("upload the grown page");
    let shot = renderer
        .capture(32, 32, cols, None, None, Some(TextCols { quads: &quads }))
        .expect("capture the grown-page frame");
    let offset = ((16 * shot.width + 16) * 4) as usize;
    assert!(
        close(&shot.rgba[offset..offset + 4], red),
        "a grown page keeps the glyph where the quad says: {:?}",
        &shot.rgba[offset..offset + 4]
    );

    // A second page: its quads sample that page, which costs one more
    // texture/view/sampler/bind group than the single-page upload.
    let green = [0, 255, 0, 255];
    let mut green_page = Vec::with_capacity(16);
    for _ in 0..4 {
        green_page.extend_from_slice(&green);
    }
    renderer
        .upload_text_atlas(1, 2, 2, &green_page)
        .expect("upload the second page");
    let with_two = renderer.gpu_counts();
    assert_eq!(with_two.textures, with_page.textures + 1);
    assert_eq!(with_two.texture_views, with_page.texture_views + 1);
    assert_eq!(with_two.samplers, with_page.samplers + 1);
    assert_eq!(with_two.bind_groups, with_page.bind_groups + 1);
    assert_eq!(renderer.text_atlas_size(1), Some((2, 2)));
    let two_pages = [
        quads[0],
        TextQuad {
            x0: 2.0,
            y0: 2.0,
            x1: 6.0,
            y1: 6.0,
            page: 1,
            atlas: [0.0, 0.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
        },
    ];
    let shot = renderer
        .capture(
            32,
            32,
            cols,
            None,
            None,
            Some(TextCols { quads: &two_pages }),
        )
        .expect("capture the two-page frame");
    let pixel = |x: u32, y: u32| {
        let offset = ((y * shot.width + x) * 4) as usize;
        &shot.rgba[offset..offset + 4]
    };
    assert!(
        close(pixel(3, 3), green),
        "the second page's quad samples its own texture: {:?}",
        pixel(3, 3)
    );
    assert!(
        close(pixel(16, 16), red),
        "the first page keeps sampling its own texture: {:?}",
        pixel(16, 16)
    );
}

/// A world drawn into a letterboxed surface, then one UI quad over the whole
/// surface: the bars the letterbox left behind must take the quad's colour,
/// because the UI pass restores the full viewport and scissor.
#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_ui_paints_over_the_letterbox() {
    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    // A 64x32 world drawn into the middle 64x32 of a 64x64 surface: 16
    // pixels of letterbox above and below.
    renderer.set_view(0.0, 0.0, 64.0, 32.0, 0.0, 16.0, 64.0, 32.0);
    let cols = empty_cols();

    let clear = [
        unorm8(CLEAR_COLOR.0 as f32),
        unorm8(CLEAR_COLOR.1 as f32),
        unorm8(CLEAR_COLOR.2 as f32),
        unorm8(CLEAR_COLOR.3 as f32),
    ];
    let without = render_ui_shot(&target_device, &queue, &mut renderer, 64, 64, cols, None);
    assert!(
        close(pixel_at(&without, 2, 2), clear),
        "without UI the letterbox is the clear colour: {:?}",
        pixel_at(&without, 2, 2)
    );

    // One quad covers the whole surface, so the bars the letterbox left must
    // take its colour: the UI pass runs after the world pass with the full
    // viewport and scissor restored.
    let quads = [UiQuad {
        rect: [0.0, 0.0, 64.0, 64.0],
        clip: [0.0, 0.0, 64.0, 64.0],
        fill: [0.0, 1.0, 0.0, 1.0],
        border: [0.0, 0.0, 0.0, 0.0],
        radius: -1.0,
        border_width: 0.0,
        texture: UiTexture::White,
    }];
    let with = render_ui_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        Some(UiCols { quads: &quads }),
    );
    let green = [0, 255, 0, 255];
    assert!(
        close(pixel_at(&with, 2, 2), green),
        "the top letterbox bar takes the UI colour: {:?}",
        pixel_at(&with, 2, 2)
    );
    assert!(
        close(pixel_at(&with, 32, 62), green),
        "the bottom letterbox bar takes the UI colour: {:?}",
        pixel_at(&with, 32, 62)
    );
    assert!(
        close(pixel_at(&with, 32, 32), green),
        "the quad covers the letterboxed world too: {:?}",
        pixel_at(&with, 32, 32)
    );

    // The rounded branch: the four corner pixels of the box fall outside its
    // rounded corners and stay clear, the border ring is the border colour,
    // and the inner box is the fill.
    let rounded = [UiQuad {
        rect: [16.0, 16.0, 48.0, 48.0],
        clip: [0.0, 0.0, 64.0, 64.0],
        fill: [0.0, 1.0, 0.0, 1.0],
        border: [1.0, 0.0, 0.0, 1.0],
        radius: 8.0,
        border_width: 4.0,
        texture: UiTexture::White,
    }];
    let rounded_shot = render_ui_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        Some(UiCols { quads: &rounded }),
    );
    assert!(
        close(pixel_at(&rounded_shot, 16, 16), clear),
        "a rounded corner stays clear: {:?}",
        pixel_at(&rounded_shot, 16, 16)
    );
    assert!(
        close(pixel_at(&rounded_shot, 18, 32), [255, 0, 0, 255]),
        "the border ring takes the border colour: {:?}",
        pixel_at(&rounded_shot, 18, 32)
    );
    assert!(
        close(pixel_at(&rounded_shot, 32, 32), green),
        "the inner box takes the fill colour: {:?}",
        pixel_at(&rounded_shot, 32, 32)
    );
}

#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_ui_instances_grow_within_one_buffer() {
    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    let baseline = renderer.gpu_counts();
    assert_eq!(
        baseline.buffers, 4,
        "camera, sprite instances, ui screen and ui instances"
    );

    // More instances than the initial 1024: the buffer grows to 2048 and the
    // old one drops with the assignment, so the ledger still reads one
    // instance buffer.
    let quads: Vec<UiQuad> = (0..1500)
        .map(|index| {
            let x = (index % 64) as f32;
            let y = (index / 64) as f32;
            UiQuad {
                rect: [x, y, x + 1.0, y + 1.0],
                clip: [0.0, 0.0, 64.0, 64.0],
                fill: [1.0, 1.0, 1.0, 1.0],
                border: [0.0, 0.0, 0.0, 0.0],
                radius: -1.0,
                border_width: 0.0,
                texture: UiTexture::White,
            }
        })
        .collect();
    let shot = render_ui_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        empty_cols(),
        Some(UiCols { quads: &quads }),
    );
    assert_eq!(
        renderer.gpu_counts(),
        baseline,
        "growing the ui instance buffer must not add a second live buffer"
    );
    assert!(
        close(pixel_at(&shot, 0, 0), [255, 255, 255, 255]),
        "the packed quads draw: {:?}",
        pixel_at(&shot, 0, 0)
    );
}

/// The particle run draws with additive blending between the sprites and the
/// text: a white particle over a mid-grey sprite brightens that pixel, and a
/// text quad laid over the same spot still reads its own colour (text draws
/// after the particles).
#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_particles_add_over_sprites_and_sit_under_text() {
    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    renderer.set_view(0.0, 0.0, 64.0, 64.0, 0.0, 0.0, 64.0, 64.0);

    // One opaque solid sprite on the built-in white texture, tinted mid-grey.
    let x = [32.0];
    let y = [32.0];
    let linear = [Mat2::IDENTITY];
    let width = [24.0];
    let height = [24.0];
    let team = [0u8];
    let texture = [0u32];
    let uv = [[0.0, 0.0, 1.0, 1.0]];
    let tint = [[0.25, 0.25, 0.25, 1.0]];
    let render_index = [0u32];
    let cols = SpriteCols {
        x: &x,
        y: &y,
        prev_x: &[],
        prev_y: &[],
        linear: &linear,
        width: &width,
        height: &height,
        team: &team,
        texture: &texture,
        uv: &uv,
        anchor: &[],
        tint: &tint,
        flash: &[],
        render_index: &render_index,
        generation: 0,
        alpha: 1.0,
    };
    let px = [32.0f32];
    let py = [32.0f32];
    let size = [8.0f32];
    let color = [[1.0, 1.0, 1.0, 1.0]];
    let particles = ParticleCols {
        x: &px,
        y: &py,
        size: &size,
        color: &color,
    };

    let without = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        None,
        None,
        None,
        None,
    );
    let with = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        None,
        Some(particles),
        None,
        None,
    );
    let sprite = pixel_at(&without, 32, 32);
    let added = pixel_at(&with, 32, 32);
    assert!(
        added[0] > sprite[0] && added[1] > sprite[1] && added[2] > sprite[2],
        "the additive particle brightens the sprite pixel: {sprite:?} -> {added:?}"
    );
    assert!(
        close(pixel_at(&with, 8, 8), pixel_at(&without, 8, 8)),
        "outside the particle the frame is unchanged"
    );

    // One white 2x2 glyph page, then a mid-grey text quad over the particle:
    // text draws after particles, so the additive light never reaches it.
    renderer
        .upload_text_atlas(0, 2, 2, &[255u8; 16])
        .expect("upload the glyph page");
    let quads = [TextQuad {
        x0: 22.0,
        y0: 22.0,
        x1: 42.0,
        y1: 42.0,
        page: 0,
        atlas: [0.0, 0.0, 1.0, 1.0],
        color: [0.25, 0.25, 0.25, 1.0],
    }];
    let text = TextCols { quads: &quads };
    let text_only = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        None,
        None,
        Some(text),
        None,
    );
    let text_over = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        cols,
        None,
        Some(particles),
        Some(text),
        None,
    );
    assert!(
        close(pixel_at(&text_over, 32, 32), pixel_at(&text_only, 32, 32)),
        "text draws after the particles: {:?} vs {:?}",
        pixel_at(&text_only, 32, 32),
        pixel_at(&text_over, 32, 32)
    );
}

/// Tile chunks carry the layer's sort key and are culled by their chunk
/// bounds: a higher-`z` layer paints over a lower one where they overlap, a
/// chunk whose bounds lie outside the view paints nothing even when its quads
/// would land on frame, and the rest of the frame stays clear.
#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_tiles_order_by_layer_and_cull_off_view_chunks() {
    use colina_engine::Entity;

    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    renderer.set_view(0.0, 0.0, 64.0, 64.0, 0.0, 0.0, 64.0, 64.0);

    let red = [255u8, 0, 0, 255];
    let green = [0u8, 255, 0, 255];
    let blue = [0u8, 0, 255, 255];
    renderer
        .upload_texture(1, 1, 1, &red, colina_render::TextureFilter::Nearest)
        .expect("upload the ground texture");
    renderer
        .upload_texture(2, 1, 1, &green, colina_render::TextureFilter::Nearest)
        .expect("upload the top texture");
    renderer
        .upload_texture(3, 1, 1, &blue, colina_render::TextureFilter::Nearest)
        .expect("upload the off-view texture");

    // Ground covers 0..48, the higher-z top layer covers 16..48 where it
    // overlaps Ground. The third row's chunk bounds start past the 64-wide
    // view, but its quad is placed over the overlap: if the row were not
    // culled the blue quad would cover the green pixel.
    let ground_layer = Entity::try_from_bits(1).expect("a ground layer entity");
    let top_layer = Entity::try_from_bits(2).expect("a top layer entity");
    let rows = [
        TileChunk {
            layer: ground_layer,
            sublayer: 0,
            chunk_index: 0,
            first_quad: 0,
            quad_count: 1,
            linear: Mat2::IDENTITY,
            bounds: [0.0, 0.0, 48.0, 48.0],
        },
        TileChunk {
            layer: top_layer,
            sublayer: 0,
            chunk_index: 0,
            first_quad: 1,
            quad_count: 1,
            linear: Mat2::IDENTITY,
            bounds: [16.0, 16.0, 48.0, 48.0],
        },
        TileChunk {
            layer: ground_layer,
            sublayer: 0,
            chunk_index: 1,
            first_quad: 2,
            quad_count: 1,
            linear: Mat2::IDENTITY,
            bounds: [80.0, 0.0, 96.0, 16.0],
        },
    ];
    let quads = [
        TileQuad {
            x: 24.0,
            y: 24.0,
            size: 48.0,
            texture: 1,
            uv: [0.0, 0.0, 1.0, 1.0],
        },
        TileQuad {
            x: 32.0,
            y: 32.0,
            size: 32.0,
            texture: 2,
            uv: [0.0, 0.0, 1.0, 1.0],
        },
        TileQuad {
            x: 32.0,
            y: 32.0,
            size: 16.0,
            texture: 3,
            uv: [0.0, 0.0, 1.0, 1.0],
        },
    ];
    let draw_index = [TILE_ROW_FLAG, TILE_ROW_FLAG | 1, TILE_ROW_FLAG | 2];
    let tiles = TileCols {
        rows: &rows,
        quads: &quads,
        draw_index: &draw_index,
    };
    let shot = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        empty_cols(),
        Some(tiles),
        None,
        None,
        None,
    );
    let clear = [
        unorm8(CLEAR_COLOR.0 as f32),
        unorm8(CLEAR_COLOR.1 as f32),
        unorm8(CLEAR_COLOR.2 as f32),
        unorm8(CLEAR_COLOR.3 as f32),
    ];
    assert!(
        close(pixel_at(&shot, 8, 8), red),
        "the lower layer shows outside the overlap: {:?}",
        pixel_at(&shot, 8, 8)
    );
    assert!(
        close(pixel_at(&shot, 32, 32), green),
        "the higher z layer paints over the lower: {:?}",
        pixel_at(&shot, 32, 32)
    );
    assert!(
        close(pixel_at(&shot, 20, 20), green),
        "the overlap takes the higher layer's colour: {:?}",
        pixel_at(&shot, 20, 20)
    );
    assert!(
        close(pixel_at(&shot, 60, 60), clear),
        "outside every chunk the frame stays clear: {:?}",
        pixel_at(&shot, 60, 60)
    );
    assert!(
        !shot
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| close(*pixel, blue)),
        "the off-view chunk paints nothing"
    );
}

/// The chunk row's linear part reaches the pixels: a mirrored row draws the
/// left half of its atlas region on the world's right side and the right half
/// on the left, the opposite of an identity row.
#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_mirrored_tile_row_paints_the_transformed_side() {
    use colina_engine::Entity;

    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    renderer.set_view(0.0, 0.0, 64.0, 64.0, 0.0, 0.0, 64.0, 64.0);
    let red = [255u8, 0, 0, 255];
    let green = [0u8, 255, 0, 255];
    renderer
        .upload_texture(
            1,
            2,
            1,
            &[
                red[0], red[1], red[2], red[3], green[0], green[1], green[2], green[3],
            ],
            colina_render::TextureFilter::Nearest,
        )
        .expect("upload the side texture");

    let layer = Entity::try_from_bits(1).expect("a layer entity");
    let rows = [TileChunk {
        layer,
        sublayer: 0,
        chunk_index: 0,
        first_quad: 0,
        quad_count: 1,
        linear: Mat2::from_cols(Vec2::new(-1.0, 0.0), Vec2::new(0.0, 1.0)),
        bounds: [16.0, 16.0, 48.0, 48.0],
    }];
    let quads = [TileQuad {
        x: 32.0,
        y: 32.0,
        size: 32.0,
        texture: 1,
        uv: [0.0, 0.0, 1.0, 1.0],
    }];
    let draw_index = [TILE_ROW_FLAG];
    let tiles = TileCols {
        rows: &rows,
        quads: &quads,
        draw_index: &draw_index,
    };
    let shot = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        empty_cols(),
        Some(tiles),
        None,
        None,
        None,
    );
    assert!(
        close(pixel_at(&shot, 40, 32), red),
        "the mirrored left half lands on the right side: {:?}",
        pixel_at(&shot, 40, 32)
    );
    assert!(
        close(pixel_at(&shot, 24, 32), green),
        "the mirrored right half lands on the left side: {:?}",
        pixel_at(&shot, 24, 32)
    );
}

/// Three terrain levels derive from a procedural 3 x 1 cell map and bake onto
/// one layer as three chunk rows ordered by level: every display cell shows
/// its highest drawn level (grass Lv2 over dirt Lv1 over water Lv0), the
/// display grid sits half a cell over the map origin, and a frame without the
/// terrain plane stays clear.
#[test]
#[ignore = "GPU/browser capture; run through tools/shot-check.sh"]
fn native_end_three_terrain_levels_bake_in_ascending_order() {
    use colina_engine::terrain::derive_tiles;
    use colina_engine::{Entity, TerrainEntry, TerrainTileRef};

    let (device, queue) = native_device();
    let target_device = device.clone();
    let mut renderer = Renderer::new(device, queue.clone(), wgpu::TextureFormat::Rgba8Unorm)
        .expect("create the capture renderer");
    renderer.set_view(0.0, 0.0, 64.0, 64.0, 0.0, 0.0, 64.0, 64.0);

    let water = [60u8, 120, 220, 255];
    let dirt = [150u8, 110, 70, 255];
    let grass = [70u8, 160, 80, 255];
    for (slot, color) in [(1u32, water), (2, dirt), (3, grass)] {
        renderer
            .upload_texture(slot, 1, 1, &color, colina_render::TextureFilter::Nearest)
            .expect("upload the terrain colour");
    }

    let mut tiles = [None; 16];
    for slot in tiles.iter_mut().skip(1) {
        *slot = Some(TerrainTileRef {
            source: 0,
            col: 0,
            row: 0,
        });
    }
    let terrains = [
        TerrainEntry {
            id: 1,
            name: "Water".to_owned(),
            level: 0,
            blocking: true,
            tiles,
        },
        TerrainEntry {
            id: 2,
            name: "Dirt".to_owned(),
            level: 1,
            blocking: false,
            tiles,
        },
        TerrainEntry {
            id: 3,
            name: "Grass".to_owned(),
            level: 2,
            blocking: false,
            tiles,
        },
    ];
    let cells = [1u16, 2, 3];
    let derived = derive_tiles(3, 1, &cells, &terrains);
    assert_eq!(
        derived.len(),
        8 + 6 + 4,
        "water, dirt and grass display counts"
    );

    let slot_of = |terrain_id: u16| match terrain_id {
        1 => 1u32,
        2 => 2,
        3 => 3,
        other => panic!("unexpected terrain {other}"),
    };
    let mut rows = Vec::new();
    let mut quads = Vec::new();
    for level in 0..3u16 {
        let first = quads.len() as u32;
        for tile in derived.iter().filter(|tile| tile.level_index == level) {
            quads.push(TileQuad {
                x: 16.0 + (tile.vx as f32 - 0.5) * 16.0,
                y: 16.0 + (tile.vy as f32 - 0.5) * 16.0,
                size: 16.0,
                texture: slot_of(tile.terrain_id),
                uv: [0.0, 0.0, 1.0, 1.0],
            });
        }
        rows.push(TileChunk {
            layer: Entity::try_from_bits(1).expect("layer entity"),
            sublayer: level,
            chunk_index: 0,
            first_quad: first,
            quad_count: quads.len() as u32 - first,
            linear: Mat2::IDENTITY,
            bounds: [0.0, 0.0, 64.0, 64.0],
        });
    }
    let draw_index = [TILE_ROW_FLAG, TILE_ROW_FLAG | 1, TILE_ROW_FLAG | 2];
    let cols = TileCols {
        rows: &rows,
        quads: &quads,
        draw_index: &draw_index,
    };
    let shot = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        empty_cols(),
        Some(cols),
        None,
        None,
        None,
    );
    let clear = [
        unorm8(CLEAR_COLOR.0 as f32),
        unorm8(CLEAR_COLOR.1 as f32),
        unorm8(CLEAR_COLOR.2 as f32),
        unorm8(CLEAR_COLOR.3 as f32),
    ];
    // Display cells (vx, vy) sit at origin + ((vx - 0.5) * 16, (vy - 0.5) * 16):
    // vx 0..3 -> 8, 24, 40, 56; vy 0..1 -> 8, 24. Water covers every display
    // cell; dirt covers vx 1..3; grass covers vx 2..3.
    for (x, y, expected, what) in [
        (8u32, 8u32, water, "water only"),
        (24, 8, dirt, "dirt over water"),
        (40, 8, grass, "grass over dirt"),
        (56, 8, grass, "grass at the right edge"),
        (8, 24, water, "water on the lower row"),
        (24, 24, dirt, "dirt on the lower row"),
        (40, 24, grass, "grass on the lower row"),
        (56, 24, grass, "grass at the lower right"),
    ] {
        assert!(
            close(pixel_at(&shot, x, y), expected),
            "{what} at ({x}, {y}): got {:?}, expected {expected:?}",
            pixel_at(&shot, x, y)
        );
    }
    assert!(
        close(pixel_at(&shot, 2, 60), clear),
        "outside the display grid the frame stays clear: {:?}",
        pixel_at(&shot, 2, 60)
    );

    let empty = render_test_shot(
        &target_device,
        &queue,
        &mut renderer,
        64,
        64,
        empty_cols(),
        None,
        None,
        None,
        None,
    );
    assert!(
        close(pixel_at(&empty, 8, 8), clear),
        "without the tile plane nothing is painted: {:?}",
        pixel_at(&empty, 8, 8)
    );
}

/// Empty sprite columns: UI quads need no sprites to draw.
fn empty_cols() -> SpriteCols<'static> {
    SpriteCols {
        x: &[],
        y: &[],
        prev_x: &[],
        prev_y: &[],
        linear: &[],
        width: &[],
        height: &[],
        team: &[],
        texture: &[],
        uv: &[],
        anchor: &[],
        tint: &[],
        flash: &[],
        render_index: &[],
        generation: 0,
        alpha: 1.0,
    }
}

fn pixel_at(shot: &Shot, x: u32, y: u32) -> [u8; 4] {
    let offset = (y as usize * shot.width as usize + x as usize) * 4;
    shot.rgba[offset..offset + 4]
        .try_into()
        .expect("four channels")
}

fn close(captured: [u8; 4], expected: [u8; 4]) -> bool {
    captured
        .iter()
        .zip(expected)
        .all(|(left, right)| left.abs_diff(right) <= 2)
}

/// Render one frame into an offscreen target and read it back. The capture
/// helper has no UI argument, so this drives `render` directly with a target
/// on the renderer's own device.
fn render_ui_shot(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    width: u32,
    height: u32,
    cols: SpriteCols<'_>,
    ui: Option<UiCols<'_>>,
) -> Shot {
    render_test_shot(
        device, queue, renderer, width, height, cols, None, None, None, ui,
    )
}

/// The general offscreen render: sprites, optional tiles, particles, text and
/// UI, in the renderer's draw order.
#[allow(clippy::too_many_arguments)]
fn render_test_shot(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    width: u32,
    height: u32,
    cols: SpriteCols<'_>,
    tiles: Option<TileCols<'_>>,
    particles: Option<ParticleCols<'_>>,
    text: Option<TextCols<'_>>,
    ui: Option<UiCols<'_>>,
) -> Shot {
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ui test target"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    renderer
        .render_with_tiles(
            Target {
                view: &view,
                width,
                height,
            },
            cols,
            tiles,
            None,
            particles,
            text,
            ui,
            None,
        )
        .expect("render the test frame");

    let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ui test readback"),
        size: u64::from(padded_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ui test copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        extent,
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll the test device");
    receiver
        .recv()
        .expect("the map callback fired")
        .expect("map the test readback");
    let data = slice
        .get_mapped_range()
        .expect("read the mapped test buffer");
    let row_bytes = width as usize * 4;
    let mut rgba = Vec::with_capacity(row_bytes * height as usize);
    for row in 0..height as usize {
        let start = row * padded_row as usize;
        rgba.extend_from_slice(&data[start..start + row_bytes]);
    }
    drop(data);
    readback.unmap();
    Shot {
        end: format!("native-{}", renderer.backend_name()),
        width,
        height,
        rgba,
    }
}

/// A device and queue on this machine's Metal backend, with no surface.
fn native_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no Metal adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("colina shot device"),
        ..Default::default()
    }))
    .expect("no Metal device")
}

// Capture container ---------------------------------------------------------

fn env_string(name: &str) -> String {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} is not set; run through tools/shot-check.sh"))
}

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(env_string(name))
}

fn read_shot(path: &Path) -> Shot {
    let bytes =
        fs::read(path).unwrap_or_else(|error| panic!("read capture {}: {error}", path.display()));
    parse_shot(&bytes).unwrap_or_else(|error| panic!("parse capture {}: {error}", path.display()))
}

fn parse_shot(bytes: &[u8]) -> Result<Shot, String> {
    let header = 8 + 4 * 4;
    if bytes.len() < header {
        return Err(format!(
            "capture is {} bytes, needs a {header}-byte header",
            bytes.len()
        ));
    }
    if bytes[..8] != SHOT_MAGIC {
        return Err("capture does not start with the shot magic".to_owned());
    }
    let field = |offset: usize| -> Result<u32, String> {
        let slice = bytes
            .get(offset..offset + 4)
            .ok_or_else(|| format!("capture has no u32 at offset {offset}"))?;
        Ok(u32::from_le_bytes(
            slice.try_into().map_err(|_| "short u32 field".to_owned())?,
        ))
    };
    let version = field(8)?;
    if version != SHOT_VERSION {
        return Err(format!(
            "capture version {version}, expected {SHOT_VERSION}"
        ));
    }
    let width = field(12)?;
    let height = field(16)?;
    let end_length = field(20)? as usize;
    let end_start = header;
    let end_stop = end_start
        .checked_add(end_length)
        .ok_or_else(|| "capture backend name length overflows".to_owned())?;
    let end = bytes
        .get(end_start..end_stop)
        .ok_or_else(|| "capture is shorter than its backend name".to_owned())?;
    let end = String::from_utf8(end.to_vec())
        .map_err(|error| format!("capture backend name is not UTF-8: {error}"))?;
    let expected_pixels = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "capture dimensions overflow".to_owned())?;
    let pixels = bytes
        .get(end_stop..)
        .ok_or_else(|| "capture has no pixel data".to_owned())?;
    if pixels.len() != expected_pixels {
        return Err(format!(
            "capture has {} pixel bytes, {width}x{height} needs {expected_pixels}",
            pixels.len()
        ));
    }
    Ok(Shot {
        end,
        width,
        height,
        rgba: pixels.to_vec(),
    })
}

fn encode_shot(shot: &Shot) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + 16 + shot.end.len() + shot.rgba.len());
    bytes.extend_from_slice(&SHOT_MAGIC);
    for value in [SHOT_VERSION, shot.width, shot.height, shot.end.len() as u32] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(shot.end.as_bytes());
    bytes.extend_from_slice(&shot.rgba);
    bytes
}

// Verification --------------------------------------------------------------
fn verify(shot: &Shot, expected_end: &str) {
    assert_eq!(
        shot.end, expected_end,
        "capture came from {} but this round requires {expected_end}",
        shot.end
    );
    assert_eq!(
        (shot.width, shot.height),
        (FRAME_WIDTH, FRAME_HEIGHT),
        "capture is {}x{}, the reference frame is {FRAME_WIDTH}x{FRAME_HEIGHT}",
        shot.width,
        shot.height
    );

    let mut failures = structural_failures(shot);
    match baseline_summary(shot) {
        Ok(summary) => {
            if failures.is_empty() {
                println!(
                    "SHOT {}: {}x{}, structural checks passed, {summary}",
                    shot.end, shot.width, shot.height
                );
            }
        }
        Err(mut baseline_failures) => failures.append(&mut baseline_failures),
    }
    if !failures.is_empty() {
        panic!(
            "SHOT {}: {}x{} failed:\n  {}",
            shot.end,
            shot.width,
            shot.height,
            failures.join("\n  ")
        );
    }
}

// Stage two: structure ------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paint {
    Clear,
    Team(u8),
}

const PAINTS: [Paint; 4] = [Paint::Clear, Paint::Team(0), Paint::Team(1), Paint::Team(2)];

fn paint_index(paint: Paint) -> usize {
    match paint {
        Paint::Clear => 0,
        Paint::Team(team) => team as usize + 1,
    }
}

fn paint_name(index: usize) -> &'static str {
    ["clear", "team 0 (blue)", "team 1 (red)", "team 2 (yellow)"][index]
}

fn paint_pixel(paint: Paint) -> [u8; 3] {
    match paint {
        Paint::Clear => [
            unorm8(CLEAR_COLOR.0 as f32),
            unorm8(CLEAR_COLOR.1 as f32),
            unorm8(CLEAR_COLOR.2 as f32),
        ],
        Paint::Team(team) => {
            let (r, g, b) = team_color(team);
            [unorm8(r), unorm8(g), unorm8(b)]
        }
    }
}

/// Classify one pixel by the closest reference colour; `None` when it is not
/// one of the four.
fn classify(rgba: &[u8], offset: usize) -> Option<Paint> {
    let pixel = rgba.get(offset..offset + 4)?;
    PAINTS.into_iter().find(|&paint| {
        let target = paint_pixel(paint);
        (0..3).all(|channel| pixel[channel].abs_diff(target[channel]) <= CHANNEL_TOLERANCE)
    })
}

/// Points that must show one colour, with the rule each one pins.
fn key_points() -> Vec<(&'static str, (u32, u32), Paint)> {
    let blue_left = SPRITES[0].surface_rect();
    let blue_mid = SPRITES[1].surface_rect();
    let red_mid = SPRITES[2].surface_rect();
    let red_right = SPRITES[3].surface_rect();
    let ring = RING.surface_rect();
    let texture = SPRITES[6].surface_rect();
    let overlap = blue_mid
        .intersection(&red_mid)
        .expect("the reference frame has overlapping sprites");
    let mut points = vec![
        (
            "blue sprite centre",
            blue_left.center(),
            Paint::Team(SPRITES[0].team),
        ),
        (
            "blue sprite outside the overlap",
            (blue_mid.x0 + 3, blue_mid.center().1),
            Paint::Team(SPRITES[1].team),
        ),
        (
            "red sprite outside the overlap",
            (red_mid.x1 - 5, red_mid.center().1),
            Paint::Team(SPRITES[2].team),
        ),
        (
            "red sprite centre",
            red_right.center(),
            Paint::Team(SPRITES[3].team),
        ),
        (
            "selection ring band",
            (ring.x0 + 6, ring.center().1),
            Paint::Team(RING.team),
        ),
        // SPRITES is in draw order, so the later sprite of the pair is on top.
        (
            "sprite overlap",
            overlap.center(),
            Paint::Team(SPRITES[2].team),
        ),
        ("letterbox margin", (4, 4), Paint::Clear),
        ("empty letterbox", (450, 50), Paint::Clear),
        (
            "texture blue quadrant",
            (texture.x0 + 16, texture.y0 + 16),
            Paint::Team(0),
        ),
        (
            "texture red quadrant",
            (texture.x0 + 48, texture.y0 + 16),
            Paint::Team(1),
        ),
        (
            "texture yellow quadrant",
            (texture.x0 + 16, texture.y0 + 48),
            Paint::Team(2),
        ),
        (
            "texture transparent quadrant",
            (texture.x0 + 48, texture.y0 + 48),
            Paint::Clear,
        ),
        // The mover pins interpolation: it is drawn at the midpoint of its
        // ticks (the entry's centre), while its current-tick centre stays
        // clear — a renderer without interpolation shows it there instead.
        (
            "mover at its interpolated midpoint",
            (
                (SPRITES[MOVER_SPRITE].x + VIEW.surface[0]) as u32,
                (SPRITES[MOVER_SPRITE].y + VIEW.surface[1]) as u32,
            ),
            Paint::Team(SPRITES[MOVER_SPRITE].team),
        ),
        (
            "mover's current tick position stays clear",
            (
                (MOVER_CURRENT[0] + VIEW.surface[0]) as u32,
                (MOVER_CURRENT[1] + VIEW.surface[1]) as u32,
            ),
            Paint::Clear,
        ),
    ];
    // A probe off the sprite must show the clear colour: nothing else covers it.
    points.extend(PROBES.iter().map(|probe| {
        let expected = if probe.on_sprite {
            Paint::Team(SPRITES[probe.sprite].team)
        } else {
            Paint::Clear
        };
        (probe.label, probe.pixel(), expected)
    }));
    points
}

/// What one quad paints at a world point: a solid quad is its team colour; a
/// textured quad samples the 2x2 fixture (the transparent texel is clear).
fn quad_paint(quad: &RefQuad, point: Vec2) -> Paint {
    if quad.texture == 0 {
        return Paint::Team(quad.team);
    }
    match quad.texture_team(point) {
        Some(team) => Paint::Team(team),
        None => Paint::Clear,
    }
}

/// The coverage the geometry predicts, by painting the quads on paper: ring
/// first, then the sprites in draw order, later quads covering earlier ones.
/// A pixel takes a quad's colour when its centre lies on the quad, whichever
/// way the quad is turned or stretched; a textured quad takes the colour of
/// the texel its centre samples.
fn analytic_coverage() -> [usize; 4] {
    let order: Vec<&RefQuad> = std::iter::once(&RING).chain(SPRITES.iter()).collect();

    let mut counts = [0usize; 4];
    for y in 0..FRAME_HEIGHT {
        for x in 0..FRAME_WIDTH {
            let point = VIEW.pixel_centre(x, y);
            let mut paint = Paint::Clear;
            for quad in &order {
                if quad.contains(point) {
                    paint = quad_paint(quad, point);
                }
            }
            counts[paint_index(paint)] += 1;
        }
    }
    counts
}

fn structural_failures(shot: &Shot) -> Vec<String> {
    let mut failures = Vec::new();

    for (label, (x, y), expected) in key_points() {
        if x >= shot.width || y >= shot.height {
            failures.push(format!("{label}: ({x}, {y}) is outside the frame"));
            continue;
        }
        let offset = (y as usize * shot.width as usize + x as usize) * 4;
        match classify(&shot.rgba, offset) {
            Some(paint) if paint == expected => {}
            Some(paint) => failures.push(format!(
                "{label} at ({x}, {y}): shows {}, expected {}",
                paint_name(paint_index(paint)),
                paint_name(paint_index(expected))
            )),
            None => failures.push(format!(
                "{label} at ({x}, {y}): {:#?} is none of the four colours",
                &shot.rgba[offset..offset + 4]
            )),
        }
    }

    let expected = analytic_coverage();
    let mut measured = [0usize; 4];
    let mut unclassified = 0usize;
    for offset in (0..shot.rgba.len()).step_by(4) {
        match classify(&shot.rgba, offset) {
            Some(paint) => measured[paint_index(paint)] += 1,
            None => unclassified += 1,
        }
    }
    for (index, expected) in expected.iter().enumerate() {
        let difference = measured[index].abs_diff(*expected);
        if difference > COVERAGE_TOLERANCE {
            failures.push(format!(
                "coverage of {}: geometry predicts {expected} px, capture has {} px (allowed {COVERAGE_TOLERANCE})",
                paint_name(index),
                measured[index]
            ));
        }
    }
    if unclassified > 0 {
        failures.push(format!(
            "{unclassified} pixels are none of the four reference colours"
        ));
    }

    failures
}

// Stage one: baseline -------------------------------------------------------

fn baseline_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shots")
}

fn baseline_path(end: &str) -> PathBuf {
    baseline_dir().join(format!("{end}.png"))
}

fn baseline_summary(shot: &Shot) -> Result<String, Vec<String>> {
    let path = baseline_path(&shot.end);
    if !path.exists() {
        return Err(vec![format!(
            "baseline {} is missing (record it first)",
            path.display()
        )]);
    }
    let (width, height, baseline) = decode_png(&path);
    if (width, height) != (shot.width, shot.height) {
        return Err(vec![format!(
            "baseline {} is {width}x{height}, capture is {}x{}",
            path.display(),
            shot.width,
            shot.height
        )]);
    }

    let mut matching = 0usize;
    for (captured, stored) in shot
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(baseline.as_chunks::<4>().0)
    {
        let within = captured
            .iter()
            .zip(stored)
            .all(|(left, right)| left.abs_diff(*right) <= CHANNEL_TOLERANCE);
        matching += usize::from(within);
    }
    let total = (shot.width as usize) * (shot.height as usize);
    let ratio = matching as f64 / total as f64;
    if ratio < BASELINE_MIN_MATCH {
        return Err(vec![format!(
            "baseline {}: {:.3}% of {total} pixels within tolerance, needs {:.1}%",
            path.display(),
            ratio * 100.0,
            BASELINE_MIN_MATCH * 100.0
        )]);
    }
    Ok(format!(
        "baseline match {:.3}% ({matching}/{total} pixels within {CHANNEL_TOLERANCE}/255)",
        ratio * 100.0
    ))
}

fn decode_png(path: &Path) -> (u32, u32, Vec<u8>) {
    let bytes =
        fs::read(path).unwrap_or_else(|error| panic!("read baseline {}: {error}", path.display()));
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .unwrap_or_else(|error| panic!("decode baseline {}: {error}", path.display()));
    let size = reader
        .output_buffer_size()
        .unwrap_or_else(|| panic!("baseline {} is too large", path.display()));
    let mut buffer = vec![0; size];
    let info = reader
        .next_frame(&mut buffer)
        .unwrap_or_else(|error| panic!("decode baseline {}: {error}", path.display()));
    assert_eq!(
        info.color_type,
        png::ColorType::Rgba,
        "baseline {} must store RGBA",
        path.display()
    );
    assert_eq!(
        info.bit_depth,
        png::BitDepth::Eight,
        "baseline {} must store 8-bit channels",
        path.display()
    );
    buffer.truncate(info.buffer_size());
    (info.width, info.height, buffer)
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .unwrap_or_else(|error| panic!("create {}: {error}", parent.display()));
    }
    let file =
        fs::File::create(path).unwrap_or_else(|error| panic!("create {}: {error}", path.display()));
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .unwrap_or_else(|error| panic!("write header {}: {error}", path.display()));
    writer
        .write_image_data(rgba)
        .unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}
