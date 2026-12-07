//! Host-owned camera state: the last valid camera a host set, plus the
//! surface -> world inverse picking uses.
//!
//! Target-independent on purpose: only the wasm host calls it, but its
//! fail-soft rules (bad values keep the previous camera, no camera answers
//! `None`) are pinned by native tests.

use colina_engine::{Camera2d, Fit};
use glam::Vec2;

/// How a host names a fit mode on the flat JS surface.
pub fn fit_from_code(code: u32) -> Option<Fit> {
    match code {
        0 => Some(Fit::Contain),
        1 => Some(Fit::Cover),
        _ => None,
    }
}

pub struct CameraState {
    camera: Option<(Camera2d, Fit)>,
}

impl CameraState {
    pub fn new() -> Self {
        Self { camera: None }
    }

    /// Store the camera when it is usable. A bad camera is ignored and the
    /// previous one stays; the caller forwards only accepted cameras to the
    /// renderer.
    pub fn set(&mut self, camera: Camera2d, fit: Fit) -> bool {
        if !camera.is_valid() {
            return false;
        }
        self.camera = Some((camera, fit));
        true
    }

    /// Surface pixel -> world through the stored camera; `None` without a
    /// camera, for an invalid surface, or outside the frame.
    pub fn screen_to_world(&self, point: Vec2, surface: Vec2) -> Option<Vec2> {
        let (camera, fit) = self.camera?;
        camera.screen_to_world(point, surface, fit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera2d {
        Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.0, Vec2::new(1280.0, 720.0))
    }

    #[test]
    fn a_stored_camera_inverts_surface_points() {
        let mut state = CameraState::new();
        assert!(state.set(camera(), Fit::Contain));
        let surface = Vec2::new(1280.0, 720.0);
        let world = state
            .screen_to_world(Vec2::new(640.0, 360.0), surface)
            .unwrap();
        assert_eq!(world, Vec2::new(640.0, 360.0));
    }

    #[test]
    fn a_bad_camera_keeps_the_previous_one() {
        let mut state = CameraState::new();
        assert!(state.set(camera(), Fit::Contain));
        assert!(!state.set(
            Camera2d::new(Vec2::new(0.0, 0.0), 0.0, 0.0, Vec2::new(1280.0, 720.0)),
            Fit::Cover
        ));
        // The rejected call must not switch contain -> cover: a point in the
        // top letterbox bar is still outside.
        assert!(state
            .screen_to_world(Vec2::new(500.0, 100.0), Vec2::new(1000.0, 1000.0))
            .is_none());
    }

    #[test]
    fn without_a_camera_there_is_no_inverse() {
        let state = CameraState::new();
        assert!(state
            .screen_to_world(Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0))
            .is_none());
    }

    #[test]
    fn fit_codes_are_closed() {
        assert_eq!(fit_from_code(0), Some(Fit::Contain));
        assert_eq!(fit_from_code(1), Some(Fit::Cover));
        assert_eq!(fit_from_code(2), None);
    }

    #[test]
    fn letterbox_bars_have_no_world_point() {
        let mut state = CameraState::new();
        assert!(state.set(camera(), Fit::Contain));
        // 1000x1000 is taller than the 16:9 view: the top bar is outside.
        assert!(state
            .screen_to_world(Vec2::new(500.0, 100.0), Vec2::new(1000.0, 1000.0))
            .is_none());
        assert!(state
            .screen_to_world(Vec2::new(500.0, 500.0), Vec2::new(1000.0, 1000.0))
            .is_some());
    }
}
