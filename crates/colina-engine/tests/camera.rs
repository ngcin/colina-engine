//! Camera behavior: the framing modes, the world/screen inverse, pixel snap
//! and the projection the renderer consumes. One camera has to answer the
//! same question as the renderer's matrix, the host's picking and the
//! editor's pan/zoom, so these tests pin both directions.

use colina_engine::{Camera2d, CameraTarget, EngineWorld, Fit, ScriptApi};
use glam::Vec2;

const VIEWPORT: Vec2 = Vec2::new(1280.0, 720.0);
const CENTRE: Vec2 = Vec2::new(640.0, 360.0);

fn camera(zoom: f32, rotation: f32) -> Camera2d {
    Camera2d::new(CENTRE, zoom, rotation, VIEWPORT)
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3
}

#[test]
fn zero_rotation_matches_the_rect_projection() {
    let camera = camera(1.0, 0.0);
    let framing = camera
        .framing(Vec2::new(1280.0, 720.0), Fit::Contain)
        .expect("the whole viewport frames the whole surface");
    assert!(close(framing.world.x, 0.0));
    assert!(close(framing.world.y, 0.0));
    assert!(close(framing.world.w, 1280.0));
    assert!(close(framing.world.h, 720.0));
    let expected = glam::camera::rh::proj::opengl::orthographic(0.0, 1280.0, 720.0, 0.0, -1.0, 1.0);
    assert_eq!(camera.view_proj(framing.world), expected);
}

#[test]
fn positive_rotation_turns_the_world_clockwise() {
    let camera = Camera2d::new(
        Vec2::ZERO,
        1.0,
        std::f32::consts::FRAC_PI_2,
        Vec2::new(100.0, 100.0),
    );
    let surface = Vec2::new(100.0, 100.0);
    let screen = camera
        .world_to_screen(Vec2::new(10.0, 0.0), surface, Fit::Contain)
        .expect("the point is inside the frame");
    // +x turns onto +y, which is down on screen.
    assert!(close(screen.x, 50.0), "screen x: {}", screen.x);
    assert!(close(screen.y, 60.0), "screen y: {}", screen.y);
    let world = camera
        .screen_to_world(screen, surface, Fit::Contain)
        .expect("the screen point is inside the frame");
    assert!(close(world.x, 10.0));
    assert!(close(world.y, 0.0));
}

#[test]
fn screen_and_world_round_trip_at_any_rotation() {
    let surface = Vec2::new(1000.0, 800.0);
    for rotation in [0.0, 0.4, -1.2] {
        for fit in [Fit::Contain, Fit::Cover] {
            let camera = camera(1.7, rotation);
            let framing = camera.framing(surface, fit).unwrap();
            for (fx, fy) in [(0.5, 0.5), (0.25, 0.75), (0.9, 0.1)] {
                let point = Vec2::new(
                    framing.surface.x + fx * framing.surface.w,
                    framing.surface.y + fy * framing.surface.h,
                );
                let world = camera.screen_to_world(point, surface, fit).unwrap();
                let back = camera.world_to_screen(world, surface, fit).unwrap();
                assert!(
                    close(back.x, point.x),
                    "{fit:?} {rotation}: {back:?} vs {point:?}"
                );
                assert!(
                    close(back.y, point.y),
                    "{fit:?} {rotation}: {back:?} vs {point:?}"
                );
            }
        }
    }
}

#[test]
fn contain_letterboxes_and_rejects_the_bars() {
    let camera = camera(1.0, 0.0);
    let surface = Vec2::new(1000.0, 1000.0);
    let framing = camera.framing(surface, Fit::Contain).unwrap();
    assert!(close(framing.surface.x, 0.0));
    assert!(close(framing.surface.y, 218.75));
    assert!(close(framing.surface.w, 1000.0));
    assert!(close(framing.surface.h, 562.5));
    assert!(camera
        .screen_to_world(Vec2::new(500.0, 100.0), surface, Fit::Contain)
        .is_none());
    let centre = camera
        .screen_to_world(Vec2::new(500.0, 500.0), surface, Fit::Contain)
        .unwrap();
    assert!(close(centre.x, CENTRE.x));
    assert!(close(centre.y, CENTRE.y));
    let top = camera
        .screen_to_world(Vec2::new(500.0, 218.75), surface, Fit::Contain)
        .unwrap();
    assert!(close(top.y, 0.0));
}

#[test]
fn cover_crops_to_the_surface_aspect() {
    let camera = camera(1.0, 0.0);
    let surface = Vec2::new(1000.0, 1000.0);
    let framing = camera.framing(surface, Fit::Cover).unwrap();
    assert!(close(framing.surface.x, 0.0));
    assert!(close(framing.surface.w, 1000.0));
    assert!(close(framing.world.w, 720.0));
    assert!(close(framing.world.h, 720.0));
    assert!(close(framing.world.x, 280.0));
    assert!(close(framing.world.y, 0.0));
    let corner = camera
        .screen_to_world(Vec2::new(0.0, 0.0), surface, Fit::Cover)
        .unwrap();
    assert!(close(corner.x, 280.0));
    assert!(close(corner.y, 0.0));
}

#[test]
fn pixel_snap_moves_the_centre_to_the_device_grid() {
    let mut camera = Camera2d::new(Vec2::new(640.3, 360.7), 1.5, 0.0, VIEWPORT);
    camera.snap_to_pixels(2.0);
    let scale = 3.0;
    assert_eq!(camera.center.x, libm::roundf(640.3 * scale) / scale);
    assert_eq!(camera.center.y, libm::roundf(360.7 * scale) / scale);

    let turned = Camera2d::new(Vec2::new(640.3, 360.7), 1.5, 0.4, VIEWPORT);
    let mut untouched = turned;
    untouched.snap_to_pixels(2.0);
    assert_eq!(untouched, turned, "a rotated camera is left alone");
}

#[test]
fn the_projection_agrees_with_world_to_screen() {
    let camera = camera(1.3, 0.4);
    let surface = Vec2::new(1000.0, 700.0);
    let framing = camera.framing(surface, Fit::Contain).unwrap();
    let proj = camera.view_proj(framing.world);
    for (wx, wy) in [(0.5, 0.5), (0.2, 0.8), (0.9, 0.1)] {
        let world = Vec2::new(
            framing.world.x + wx * framing.world.w,
            framing.world.y + wy * framing.world.h,
        );
        let clip = proj * glam::Vec4::new(world.x, world.y, 0.0, 1.0);
        let ndc = Vec2::new(clip.x / clip.w, clip.y / clip.w);
        let from_matrix = Vec2::new(
            framing.surface.x + (ndc.x + 1.0) * 0.5 * framing.surface.w,
            framing.surface.y + (1.0 - ndc.y) * 0.5 * framing.surface.h,
        );
        let from_inverse = camera
            .world_to_screen(world, surface, Fit::Contain)
            .unwrap();
        assert!(
            close(from_matrix.x, from_inverse.x),
            "{from_matrix:?} vs {from_inverse:?}"
        );
        assert!(
            close(from_matrix.y, from_inverse.y),
            "{from_matrix:?} vs {from_inverse:?}"
        );
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    for camera in [
        Camera2d::new(CENTRE, 0.0, 0.0, VIEWPORT),
        Camera2d::new(CENTRE, f32::NAN, 0.0, VIEWPORT),
        Camera2d::new(CENTRE, 1.0, f32::NAN, VIEWPORT),
        Camera2d::new(CENTRE, 1.0, 0.0, Vec2::ZERO),
        Camera2d::new(Vec2::new(f32::INFINITY, 0.0), 1.0, 0.0, VIEWPORT),
    ] {
        assert!(!camera.is_valid());
        assert!(camera
            .framing(Vec2::new(100.0, 100.0), Fit::Contain)
            .is_none());
        assert!(camera
            .screen_to_world(Vec2::new(50.0, 50.0), Vec2::new(100.0, 100.0), Fit::Contain)
            .is_none());
    }

    let camera = camera(1.0, 0.0);
    let surface = Vec2::new(1000.0, 1000.0);
    assert!(camera
        .screen_to_world(Vec2::new(f32::NAN, 0.0), surface, Fit::Contain)
        .is_none());
    assert!(camera
        .framing(Vec2::new(0.0, 100.0), Fit::Contain)
        .is_none());
    assert!(camera
        .world_to_screen(Vec2::new(-10.0, -10.0), surface, Fit::Contain)
        .is_none());
}

#[test]
fn a_script_camera_target_coalesces_to_the_last_valid_call() {
    let mut world = EngineWorld::new();
    assert!(world.api_camera_set(10.0, 20.0, None));
    assert!(world.api_camera_set(30.0, 40.0, Some(2.0)));
    assert_eq!(
        world.take_camera_target(),
        Some(CameraTarget {
            center: Vec2::new(30.0, 40.0),
            zoom: Some(2.0),
        })
    );
    assert_eq!(world.take_camera_target(), None, "a target is taken once");
}

#[test]
fn a_refused_script_camera_target_is_logged_and_queues_nothing() {
    let mut world = EngineWorld::new();
    assert!(world.api_camera_set(1.0, 2.0, Some(3.0)));
    for (x, y, zoom) in [
        (f32::NAN, 0.0, None),
        (0.0, f32::INFINITY, None),
        (0.0, 0.0, Some(0.0)),
        (0.0, 0.0, Some(-1.0)),
        (0.0, 0.0, Some(f32::INFINITY)),
    ] {
        assert!(!world.api_camera_set(x, y, zoom), "{x}, {y}, {zoom:?}");
    }
    assert_eq!(
        world.take_camera_target(),
        Some(CameraTarget {
            center: Vec2::new(1.0, 2.0),
            zoom: Some(3.0),
        }),
        "a refused target leaves the pending one alone"
    );
    let lines = world.drain_script_log();
    assert_eq!(lines.len(), 5);
    assert!(lines
        .iter()
        .all(|line| line.starts_with("engine.camera.set: requires")));
}
