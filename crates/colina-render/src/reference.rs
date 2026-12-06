//! The reference frame the screenshot golden pins.
//!
//! The frame is 640x360 and shows every colour the sprite pipeline can paint:
//! the clear colour in the letterbox margin, blue and red team sprites, a
//! yellow selection ring, two sprites that overlap so draw order decides what
//! is visible, and two sprites that carry a transform: one turned 45 degrees,
//! one stretched. It is built from the engine's render input types only
//! (`SpriteCols` and `OverlayQuad`): no simulation and no script runs to
//! produce it.
//!
//! Every quad is sized in whole pixels and centred on a whole pixel, so the
//! expected coverage and the colour at any pixel follow from the geometry
//! below instead of from a second renderer: a pixel shows a quad when its
//! centre lies on the quad, by the same rule the host pick applies.

use std::f32::consts::FRAC_PI_4;

use colina_engine::{LocalTransform, OverlayQuad, SpriteCols};
use glam::{Affine2, Mat2, Vec2};

/// Width of the captured frame in pixels.
pub const FRAME_WIDTH: u32 = 640;
/// Height of the captured frame in pixels.
pub const FRAME_HEIGHT: u32 = 360;

/// The world rectangle a frame shows and the surface rectangle it is drawn
/// into. Both are 512x288, so one world unit is one pixel; the margin around
/// the surface rectangle is the letterbox the clear colour fills.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// `left`, `top`, `width`, `height` in world units.
    pub world: [f32; 4],
    /// `x`, `y`, `width`, `height` in surface pixels.
    pub surface: [f32; 4],
}

/// The fixed view every backend captures the reference frame with.
pub const VIEW: View = View {
    world: [0.0, 0.0, 512.0, 288.0],
    surface: [64.0, 36.0, 512.0, 288.0],
};

impl View {
    /// The eight numbers `Renderer::set_view` takes, in its order.
    pub fn set_view_args(self) -> [f32; 8] {
        [
            self.world[0],
            self.world[1],
            self.world[2],
            self.world[3],
            self.surface[0],
            self.surface[1],
            self.surface[2],
            self.surface[3],
        ]
    }

    /// The world point at the centre of surface pixel `(x, y)`.
    pub fn pixel_centre(self, x: u32, y: u32) -> Vec2 {
        Vec2::new(
            x as f32 + 0.5 - self.surface[0],
            y as f32 + 0.5 - self.surface[1],
        )
    }
}

/// A half-open pixel rectangle: `x0..x1` by `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Rect {
    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }

    pub fn center(&self) -> (u32, u32) {
        ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)
    }

    /// The overlap of two rectangles, `None` when they do not overlap.
    pub fn intersection(&self, other: &Rect) -> Option<Rect> {
        let overlap = Rect {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (overlap.x1 > overlap.x0 && overlap.y1 > overlap.y0).then_some(overlap)
    }
}

/// One quad of the reference frame: a world-space centre, a full size in
/// world units, the team whose colour it is painted with, and the rotation
/// (radians) and scale that place it.
#[derive(Clone, Copy, Debug)]
pub struct RefQuad {
    pub name: &'static str,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl RefQuad {
    /// Where the quad sits, composed the way the engine composes the global
    /// transform of a root node.
    fn placement(&self) -> Affine2 {
        LocalTransform {
            translation: Vec2::new(self.x, self.y),
            rotation: self.rotation,
            scale: Vec2::from(self.scale),
        }
        .to_affine()
    }

    /// The linear part of the placement: what the renderer places the corners by.
    pub fn linear(&self) -> Mat2 {
        self.placement().matrix2
    }

    /// Whether a world-space point lies on the quad: its local coordinates,
    /// taken through the inverse placement, are inside the `size` x `size`
    /// square centred on the origin — the host pick's rule.
    pub fn contains(&self, point: Vec2) -> bool {
        let Some(inverse) = self.placement().matrix2.try_inverse() else {
            return false;
        };
        let local = inverse * (point - Vec2::new(self.x, self.y));
        let half = self.size / 2.0;
        local.x.abs() <= half && local.y.abs() <= half
    }

    /// The pixel rectangle this quad covers on the captured frame. Only an
    /// upright quad (`rotation` 0, `scale` `[1, 1]`) has one.
    pub fn surface_rect(&self) -> Rect {
        let half = self.size / 2.0;
        let x0 = VIEW.surface[0] + self.x - half;
        let y0 = VIEW.surface[1] + self.y - half;
        Rect {
            x0: x0 as u32,
            y0: y0 as u32,
            x1: (x0 + self.size) as u32,
            y1: (y0 + self.size) as u32,
        }
    }
}

/// The selection ring. It is packed before every sprite, so the sprite on top
/// of it covers the middle and leaves the outline visible.
pub const RING: RefQuad = RefQuad {
    name: "selection-ring",
    team: 2,
    x: 80.0,
    y: 72.0,
    size: 76.0,
    rotation: 0.0,
    scale: [1.0, 1.0],
};

/// Sprites in draw order (the order `render_index` yields). `blue-mid` is
/// painted before `red-mid`, which overlaps it: the later sprite is the one
/// visible at the overlap.
///
/// `blue-diamond` is turned 45 degrees and `red-stretch` is twice as wide and
/// half as tall as its size. Each covers as many pixels as the upright quad of
/// the same size would, so only their shape shows whether the transform was
/// applied; [`PROBES`] are the points that tell the two apart.
pub const SPRITES: [RefQuad; 6] = [
    RefQuad {
        name: "blue-left",
        team: 0,
        x: 80.0,
        y: 72.0,
        size: 40.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
    },
    RefQuad {
        name: "blue-mid",
        team: 0,
        x: 208.0,
        y: 168.0,
        size: 60.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
    },
    RefQuad {
        name: "red-mid",
        team: 1,
        x: 224.0,
        y: 152.0,
        size: 80.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
    },
    RefQuad {
        name: "red-right",
        team: 1,
        x: 400.0,
        y: 224.0,
        size: 48.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
    },
    RefQuad {
        name: "blue-diamond",
        team: 0,
        x: 400.0,
        y: 80.0,
        size: 40.0,
        rotation: FRAC_PI_4,
        scale: [1.0, 1.0],
    },
    RefQuad {
        name: "red-stretch",
        team: 1,
        x: 96.0,
        y: 224.0,
        size: 40.0,
        rotation: 0.0,
        scale: [2.0, 0.5],
    },
];

/// Storage row order, as draw positions: row `i` holds `SPRITES[ROW_ORDER[i]]`.
/// It differs from the draw order on purpose, so a renderer that packs rows
/// instead of following `render_index` puts the wrong sprite on top at the
/// overlap.
pub const ROW_ORDER: [usize; 6] = [4, 2, 0, 5, 1, 3];

/// One probe of a transformed sprite: a whole-pixel offset from the sprite's
/// centre, and whether the sprite covers the pixel there. The pixel centre is
/// half a pixel further on both axes.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub label: &'static str,
    /// Index into [`SPRITES`].
    pub sprite: usize,
    pub offset: [f32; 2],
    pub on_sprite: bool,
}

impl Probe {
    /// The surface pixel the probe looks at.
    pub fn pixel(&self) -> (u32, u32) {
        let quad = &SPRITES[self.sprite];
        (
            (quad.x + self.offset[0] + VIEW.surface[0]) as u32,
            (quad.y + self.offset[1] + VIEW.surface[1]) as u32,
        )
    }

    /// The world point at that pixel's centre.
    pub fn centre_world(&self) -> Vec2 {
        let quad = &SPRITES[self.sprite];
        Vec2::new(quad.x + self.offset[0] + 0.5, quad.y + self.offset[1] + 0.5)
    }
}

/// Probes that tell a transformed sprite from the upright quad of the same
/// size at the same place: every point on the sprite lies outside that upright
/// quad, and every point off the sprite lies inside it. A renderer that
/// ignores the transform fails each of them with the opposite colour.
pub const PROBES: [Probe; 4] = [
    Probe {
        label: "rotated sprite arm, outside the upright quad",
        sprite: 4,
        offset: [24.0, 0.0],
        on_sprite: true,
    },
    Probe {
        label: "upright quad corner, outside the rotated sprite",
        sprite: 4,
        offset: [18.0, 18.0],
        on_sprite: false,
    },
    Probe {
        label: "stretched sprite arm, outside the upright quad",
        sprite: 5,
        offset: [36.0, 0.0],
        on_sprite: true,
    },
    Probe {
        label: "upright quad edge, outside the squashed sprite",
        sprite: 5,
        offset: [0.0, -15.0],
        on_sprite: false,
    },
];

/// The reference frame as the renderer's own input: a column store plus the
/// overlay quad.
pub struct RefFrame {
    x: Vec<f64>,
    y: Vec<f64>,
    linear: Vec<Mat2>,
    size: Vec<f32>,
    team: Vec<u8>,
    render_index: Vec<u32>,
    pub overlay: OverlayQuad,
}

impl RefFrame {
    /// Build the frame: storage rows in `ROW_ORDER`, draw order from
    /// `render_index`, ring first.
    pub fn build() -> Self {
        let mut x = Vec::with_capacity(SPRITES.len());
        let mut y = Vec::with_capacity(SPRITES.len());
        let mut linear = Vec::with_capacity(SPRITES.len());
        let mut size = Vec::with_capacity(SPRITES.len());
        let mut team = Vec::with_capacity(SPRITES.len());
        for &draw_position in &ROW_ORDER {
            let quad = &SPRITES[draw_position];
            x.push(f64::from(quad.x));
            y.push(f64::from(quad.y));
            linear.push(quad.linear());
            size.push(quad.size);
            team.push(quad.team);
        }

        // The inverse of ROW_ORDER: draw position -> storage row.
        let mut render_index = vec![0; SPRITES.len()];
        for (row, &draw_position) in ROW_ORDER.iter().enumerate() {
            render_index[draw_position] = row as u32;
        }

        Self {
            x,
            y,
            linear,
            size,
            team,
            render_index,
            overlay: OverlayQuad {
                x: RING.x,
                y: RING.y,
                linear: RING.linear(),
                size: RING.size,
                team: RING.team,
            },
        }
    }

    /// The frame in the column-store shape the renderer reads.
    pub fn cols(&self) -> SpriteCols<'_> {
        SpriteCols {
            x: &self.x,
            y: &self.y,
            prev_x: &[],
            prev_y: &[],
            linear: &self.linear,
            size: &self.size,
            team: &self.team,
            render_index: &self.render_index,
            generation: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The golden rests on these probes, so each one must separate the
    /// transformed sprite from the upright quad of the same size: a probe
    /// that both shapes cover, or neither does, proves nothing about the
    /// transform.
    #[test]
    fn probes_tell_a_transformed_sprite_from_an_upright_one() {
        for probe in &PROBES {
            let quad = &SPRITES[probe.sprite];
            let upright = RefQuad {
                rotation: 0.0,
                scale: [1.0, 1.0],
                ..*quad
            };
            let point = probe.centre_world();
            assert_eq!(
                quad.contains(point),
                probe.on_sprite,
                "{}: the probe point is not where it says it is",
                probe.label
            );
            assert_ne!(
                upright.contains(point),
                probe.on_sprite,
                "{}: an upright quad gives the same answer, the probe does not test the transform",
                probe.label
            );
        }
    }
}
