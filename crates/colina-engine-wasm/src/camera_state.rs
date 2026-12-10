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

    /// Move the stored camera's centre and (when given) zoom, keeping its
    /// rotation, viewport and fit. `None` without a stored camera or with a
    /// target `Camera2d::is_valid` rejects; the previous camera stays.
    pub fn retarget(&mut self, center: Vec2, zoom: Option<f32>) -> Option<(Camera2d, Fit)> {
        let (mut camera, fit) = self.camera?;
        camera.center = center;
        if let Some(zoom) = zoom {
            camera.zoom = zoom;
        }
        if !camera.is_valid() {
            return None;
        }
        self.camera = Some((camera, fit));
        Some((camera, fit))
    }

    /// The stored camera and fit, for a host that parks and restores it.
    pub fn current(&self) -> Option<(Camera2d, Fit)> {
        self.camera
    }

    /// Put back a camera taken by [`CameraState::current`]; `None` clears the
    /// store (a host that had no camera before a session gets none back).
    pub fn restore(&mut self, camera: Option<(Camera2d, Fit)>) {
        self.camera = camera;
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
    fn retarget_moves_the_centre_and_keeps_the_view_frame() {
        let mut state = CameraState::new();
        let turned = Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.25, Vec2::new(1280.0, 720.0));
        assert!(state.set(turned, Fit::Cover));
        let (camera, fit) = state
            .retarget(Vec2::new(100.0, 200.0), Some(2.0))
            .expect("the target is usable");
        assert_eq!(camera.center, Vec2::new(100.0, 200.0));
        assert_eq!(camera.zoom, 2.0);
        assert_eq!(camera.rotation, 0.25);
        assert_eq!(camera.viewport, Vec2::new(1280.0, 720.0));
        assert_eq!(fit, Fit::Cover);
        assert_eq!(state.current(), Some((camera, fit)));
    }

    #[test]
    fn retarget_without_a_zoom_keeps_the_current_one() {
        let mut state = CameraState::new();
        assert!(state.set(camera(), Fit::Contain));
        let (camera, _) = state.retarget(Vec2::new(1.0, 2.0), None).unwrap();
        assert_eq!(camera.zoom, 1.0);
    }

    #[test]
    fn a_bad_retarget_keeps_the_previous_camera() {
        let mut state = CameraState::new();
        assert!(state.set(camera(), Fit::Contain));
        assert!(state
            .retarget(Vec2::new(f32::NAN, 0.0), Some(2.0))
            .is_none());
        assert!(state.retarget(Vec2::new(0.0, 0.0), Some(0.0)).is_none());
        assert_eq!(state.current().map(|(camera, _)| camera), Some(camera()));
        assert!(state.retarget(Vec2::new(0.0, 0.0), None).is_some());
    }

    #[test]
    fn restore_puts_back_exactly_what_current_took() {
        let mut state = CameraState::new();
        assert!(state.retarget(Vec2::new(0.0, 0.0), Some(2.0)).is_none());
        assert!(state.set(camera(), Fit::Contain));
        let parked = state.current();
        assert!(state.retarget(Vec2::new(5.0, 6.0), Some(3.0)).is_some());
        state.restore(parked);
        assert_eq!(state.current(), Some((camera(), Fit::Contain)));
        state.restore(None);
        assert_eq!(state.current(), None);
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
