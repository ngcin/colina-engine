//! The 2D camera: what the viewport shows, how far it is magnified, and how
//! the world is turned on screen.
//!
//! Coordinates: top-left origin, y down, 1 unit = 1 logical px at zoom 1.
//! Rotation is in radians; positive rotation is clockwise **on screen** (the
//! same convention as [`crate::LocalTransform`]). Trigonometry goes through
//! the pure-Rust `libm` crate, so a camera renders the same pixels on native
//! and wasm.
//!
//! The camera is display-only: it never enters the simulation, the state
//! hash or a scene file. A host hands one to the renderer for drawing, and
//! uses [`Camera2d::framing`] and the screen/world conversions here for its
//! own input and picking, so every path shares one inverse.

use bevy_ecs::prelude::Resource;
use glam::{Mat4, Vec2};

use crate::world::EngineWorld;

/// A world or pixel rectangle, `x`/`y` top-left, `w`/`h` positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    /// `None` unless every field is finite and the size is positive.
    fn checked(self) -> Option<Self> {
        let finite = [self.x, self.y, self.w, self.h]
            .iter()
            .all(|value| value.is_finite());
        (finite && self.w > 0.0 && self.h > 0.0).then_some(self)
    }
}

/// How a camera's viewport meets a surface with a different aspect ratio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// Show the whole viewport, letterboxed (bars on the short side).
    Contain,
    /// Fill the whole surface, cropping the viewport on the long side.
    Cover,
}

/// The world rectangle a frame shows and the surface-pixel rectangle it draws
/// into. For [`Fit::Contain`] the drawn rectangle (plus letterbox bars) is the
/// target; for [`Fit::Cover`] it is exactly the target and the world is
/// cropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Framing {
    pub world: Rect,
    pub surface: Rect,
}

/// A 2D camera over a logical design viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera2d {
    /// World point at the centre of the view.
    pub center: Vec2,
    /// Logical pixels per world unit at 1:1 (the view is `viewport / zoom`).
    pub zoom: f32,
    /// Radians; positive turns the world clockwise on screen (y-down).
    pub rotation: f32,
    /// Logical size of the design view before zoom.
    pub viewport: Vec2,
}

impl Camera2d {
    pub fn new(center: Vec2, zoom: f32, rotation: f32, viewport: Vec2) -> Self {
        Self {
            center,
            zoom,
            rotation,
            viewport,
        }
    }

    /// Finite centre/rotation, positive zoom and a positive viewport; a bad
    /// host value is rejected before it reaches the renderer.
    pub fn is_valid(&self) -> bool {
        self.center.is_finite()
            && self.zoom.is_finite()
            && self.zoom > 0.0
            && self.rotation.is_finite()
            && self.viewport.is_finite()
            && self.viewport.x > 0.0
            && self.viewport.y > 0.0
    }

    /// World size the viewport covers at the current zoom.
    pub fn view_size(&self) -> Vec2 {
        self.viewport / self.zoom
    }

    /// Map the camera onto a surface of `surface` pixels. `None` for an
    /// invalid camera or surface; the caller keeps its last valid view.
    pub fn framing(&self, surface: Vec2, fit: Fit) -> Option<Framing> {
        if !self.is_valid() || !surface.is_finite() || surface.x <= 0.0 || surface.y <= 0.0 {
            return None;
        }
        let view = self.view_size();
        let scale = match fit {
            Fit::Contain => (surface.x / view.x).min(surface.y / view.y),
            Fit::Cover => (surface.x / view.x).max(surface.y / view.y),
        };
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let world = match fit {
            Fit::Contain => Rect {
                x: self.center.x - view.x * 0.5,
                y: self.center.y - view.y * 0.5,
                w: view.x,
                h: view.y,
            },
            Fit::Cover => {
                let w = surface.x / scale;
                let h = surface.y / scale;
                Rect {
                    x: self.center.x - w * 0.5,
                    y: self.center.y - h * 0.5,
                    w,
                    h,
                }
            }
        };
        let drawn = match fit {
            Fit::Contain => Rect {
                x: (surface.x - view.x * scale) * 0.5,
                y: (surface.y - view.y * scale) * 0.5,
                w: view.x * scale,
                h: view.y * scale,
            },
            Fit::Cover => Rect {
                x: 0.0,
                y: 0.0,
                w: surface.x,
                h: surface.y,
            },
        };
        Some(Framing {
            world: world.checked()?,
            surface: drawn.checked()?,
        })
    }

    /// World -> clip matrix for the world rectangle a frame shows: the
    /// y-down orthographic projection, then a rotation about the camera
    /// centre (which is the rectangle's centre for both fit modes).
    pub fn view_proj(&self, world: Rect) -> Mat4 {
        let left = world.x;
        let right = world.x + world.w;
        let bottom = world.y + world.h;
        let top = world.y;
        let ortho =
            glam::camera::rh::proj::opengl::orthographic(left, right, bottom, top, -1.0, 1.0);
        let (sin, cos) = (libm::sinf(self.rotation), libm::cosf(self.rotation));
        // Column vectors: x axis (cos, sin), y axis (-sin, cos) in y-down
        // space; a positive angle therefore turns +x toward +y (clockwise).
        let rotation = Mat4::from_cols_array(&[
            cos, sin, 0.0, 0.0, -sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let centre = Mat4::from_translation(glam::Vec3::new(self.center.x, self.center.y, 0.0));
        let origin = Mat4::from_translation(glam::Vec3::new(-self.center.x, -self.center.y, 0.0));
        ortho * centre * rotation * origin
    }

    /// Surface pixel -> world. `None` for an invalid camera/surface, and for
    /// a point in the letterbox bars of [`Fit::Contain`].
    pub fn screen_to_world(&self, point: Vec2, surface: Vec2, fit: Fit) -> Option<Vec2> {
        Some(self.unrotate(self.turned_point(point, surface, fit)?))
    }

    /// Surface pixel -> design-viewport position: top-left origin, logical
    /// pixels at zoom 1, with the camera's zoom and rotation removed. `None`
    /// for an invalid camera/surface, and for a point in the letterbox bars of
    /// [`Fit::Contain`] or outside the surface.
    pub fn screen_to_viewport(&self, point: Vec2, surface: Vec2, fit: Fit) -> Option<Vec2> {
        let turned = self.turned_point(point, surface, fit)?;
        Some(self.viewport * 0.5 + (turned - self.center) * self.zoom)
    }

    /// The surface point in the framing's turned world frame, shared by the
    /// world and viewport inverses.
    fn turned_point(&self, point: Vec2, surface: Vec2, fit: Fit) -> Option<Vec2> {
        if !point.is_finite() {
            return None;
        }
        let framing = self.framing(surface, fit)?;
        let (fx, fy) = fraction(point, framing.surface)?;
        Some(Vec2::new(
            framing.world.x + fx * framing.world.w,
            framing.world.y + fy * framing.world.h,
        ))
    }

    /// World -> surface pixel. `None` for an invalid camera/surface, and for
    /// a world point outside the frame.
    pub fn world_to_screen(&self, point: Vec2, surface: Vec2, fit: Fit) -> Option<Vec2> {
        if !point.is_finite() {
            return None;
        }
        let framing = self.framing(surface, fit)?;
        let turned = self.rotate(point);
        let fx = (turned.x - framing.world.x) / framing.world.w;
        let fy = (turned.y - framing.world.y) / framing.world.h;
        if !(0.0..=1.0).contains(&fx) || !(0.0..=1.0).contains(&fy) {
            return None;
        }
        Some(Vec2::new(
            framing.surface.x + fx * framing.surface.w,
            framing.surface.y + fy * framing.surface.h,
        ))
    }

    /// Snap the camera to whole device pixels: the centre moves to the
    /// `1 / (zoom * dpr)` world grid. A rotated world grid cannot align to
    /// both pixel axes, so a nonzero rotation is left alone.
    pub fn snap_to_pixels(&mut self, dpr: f32) {
        if self.rotation != 0.0 {
            return;
        }
        let scale = self.zoom * dpr;
        if !scale.is_finite() || scale <= 0.0 {
            return;
        }
        self.center.x = libm::roundf(self.center.x * scale) / scale;
        self.center.y = libm::roundf(self.center.y * scale) / scale;
    }

    fn rotate(&self, point: Vec2) -> Vec2 {
        let (sin, cos) = (libm::sinf(self.rotation), libm::cosf(self.rotation));
        let delta = point - self.center;
        self.center + Vec2::new(cos * delta.x - sin * delta.y, sin * delta.x + cos * delta.y)
    }

    fn unrotate(&self, point: Vec2) -> Vec2 {
        let (sin, cos) = (libm::sinf(self.rotation), libm::cosf(self.rotation));
        let delta = point - self.center;
        self.center
            + Vec2::new(
                cos * delta.x + sin * delta.y,
                -sin * delta.x + cos * delta.y,
            )
    }
}

/// A camera the running script asked the host to show: a centre and,
/// optionally, a zoom. Display only — the host applies it to the renderer and
/// to its screen -> world inverse; it never enters a world body or a digest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraTarget {
    pub center: Vec2,
    /// `None` keeps the zoom the host already shows.
    pub zoom: Option<f32>,
}

/// The one camera target a script queued and the host has not taken yet.
///
/// Coalescing is deliberate: a script that sets the camera on every tick (a
/// follow built from `engine.camera.set`) leaves exactly one target per frame,
/// and the host applies the last one written. A rejected target leaves an
/// earlier pending one alone.
#[derive(Resource, Default)]
pub(crate) struct ScriptCamera {
    pending: Option<CameraTarget>,
}

impl ScriptCamera {
    /// Queue a target; `false` (and nothing queued) for a non-finite centre
    /// or a zoom that is not finite and positive.
    pub(crate) fn request(&mut self, center: Vec2, zoom: Option<f32>) -> bool {
        if !center.is_finite() || zoom.is_some_and(|zoom| !zoom.is_finite() || zoom <= 0.0) {
            return false;
        }
        self.pending = Some(CameraTarget { center, zoom });
        true
    }

    /// The queued target, if any; taking empties the queue.
    pub(crate) fn take(&mut self) -> Option<CameraTarget> {
        self.pending.take()
    }
}

impl EngineWorld {
    /// Take the camera target the running script queued, for a host to apply.
    pub fn take_camera_target(&mut self) -> Option<CameraTarget> {
        self.world_mut()
            .get_resource_mut::<ScriptCamera>()
            .and_then(|mut camera| camera.take())
    }
}

/// A surface point as a 0..=1 fraction of the drawn rectangle; points in the
/// bars (or outside a cover frame) are `None`.
fn fraction(point: Vec2, rect: Rect) -> Option<(f32, f32)> {
    let fx = (point.x - rect.x) / rect.w;
    let fy = (point.y - rect.y) / rect.h;
    if (0.0..=1.0).contains(&fx) && (0.0..=1.0).contains(&fy) {
        Some((fx, fy))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEWPORT: Vec2 = Vec2::new(1280.0, 720.0);

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-3
    }

    #[test]
    fn screen_to_viewport_contain_hits_and_rejects_the_bars() {
        let camera = Camera2d::new(Vec2::new(100.0, 200.0), 2.0, 0.0, VIEWPORT);
        let surface = Vec2::new(1000.0, 1000.0);
        let world = camera
            .screen_to_world(Vec2::new(750.0, 500.0), surface, Fit::Contain)
            .unwrap();
        assert!(close(world.x, 260.0), "world x: {}", world.x);
        assert!(close(world.y, 200.0), "world y: {}", world.y);
        let screen = camera
            .screen_to_viewport(Vec2::new(750.0, 500.0), surface, Fit::Contain)
            .unwrap();
        assert!(close(screen.x, 960.0), "screen x: {}", screen.x);
        assert!(close(screen.y, 360.0), "screen y: {}", screen.y);
        assert!(
            camera
                .screen_to_viewport(Vec2::new(500.0, 100.0), surface, Fit::Contain)
                .is_none(),
            "a point in the top letterbox bar has no viewport position"
        );
        assert!(
            camera
                .screen_to_viewport(Vec2::new(f32::NAN, 500.0), surface, Fit::Contain)
                .is_none(),
            "a non-finite point has no viewport position"
        );
    }

    #[test]
    fn screen_to_viewport_cover_crops_the_world_frame() {
        let camera = Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.0, VIEWPORT);
        let surface = Vec2::new(1000.0, 1000.0);
        // A square surface covers with a 720x720 world frame: the contain bar
        // at the top is a real point now, and the surface corners map to the
        // frame edges.
        let hit = camera
            .screen_to_viewport(Vec2::new(500.0, 100.0), surface, Fit::Cover)
            .expect("cover accepts a point the contain bar would reject");
        assert!(close(hit.x, 640.0), "screen x: {}", hit.x);
        assert!(close(hit.y, 72.0), "screen y: {}", hit.y);
        let corner = camera
            .screen_to_viewport(Vec2::new(0.0, 0.0), surface, Fit::Cover)
            .unwrap();
        assert!(close(corner.x, 280.0), "corner x: {}", corner.x);
        assert!(close(corner.y, 0.0), "corner y: {}", corner.y);
        assert!(
            camera
                .screen_to_viewport(Vec2::new(1200.0, 500.0), surface, Fit::Cover)
                .is_none(),
            "a point beyond the surface has no viewport position"
        );
    }

    #[test]
    fn screen_to_viewport_zoom_two_scales_world_deltas() {
        let camera = Camera2d::new(Vec2::new(100.0, 200.0), 2.0, 0.0, VIEWPORT);
        let surface = Vec2::new(1280.0, 720.0);
        let centre = camera
            .screen_to_viewport(Vec2::new(640.0, 360.0), surface, Fit::Contain)
            .unwrap();
        assert!(close(centre.x, 640.0));
        assert!(close(centre.y, 360.0));
        let shifted = camera
            .screen_to_viewport(Vec2::new(740.0, 360.0), surface, Fit::Contain)
            .unwrap();
        assert!(close(shifted.x, 740.0), "screen x: {}", shifted.x);
        assert!(close(shifted.y, 360.0), "screen y: {}", shifted.y);
        let world = camera
            .screen_to_world(Vec2::new(740.0, 360.0), surface, Fit::Contain)
            .unwrap();
        assert!(close(world.x, 150.0), "world x: {}", world.x);
        assert!(close(world.y, 200.0), "world y: {}", world.y);
    }
}
