//! The reference frame the screenshot golden pins.
//!
//! The frame is 640x360 and shows every colour the sprite pipeline can paint:
//! the clear colour in the letterbox margin, blue and red team sprites, a
//! yellow selection ring, two sprites that overlap so draw order decides what
//! is visible, two sprites that carry a transform (one turned 45 degrees, one
//! stretched), one sprite that samples a 2x2 texture whose quadrants are
//! blue, red, yellow and transparent, and one mover that is drawn between its
//! previous and current tick at [`ALPHA`]. It is built from the engine's render
//! input types only (`SpriteCols` and `OverlayQuad`): no simulation and no
//! script runs to produce it.
//!
//! Every quad is sized in whole pixels and centred on a whole pixel, so the
//! expected coverage and the colour at any pixel follow from the geometry
//! below instead of from a second renderer: a pixel shows a quad when its
//! centre lies on the quad, by the same rule the host pick applies.

use std::f32::consts::FRAC_PI_4;

use colina_engine::{LocalTransform, OverlayQuad, SpriteCols};
use glam::{Affine2, Mat2, Vec2};

use crate::palette::team_color_linear;
use crate::renderer::{Renderer, TextureFilter};

/// Width of the captured frame in pixels.
pub const FRAME_WIDTH: u32 = 640;
/// Height of the captured frame in pixels.
pub const FRAME_HEIGHT: u32 = 360;

/// The fixture texture slot in the reference frame. Slot 0 is the renderer's
/// built-in white texture, so the fixture starts at 1.
pub const SPRITE_TEXTURE_SLOT: u32 = 1;
/// The fixture texture is 2x2: blue, red / yellow, transparent.
pub const SPRITE_TEXTURE_WIDTH: u32 = 2;
pub const SPRITE_TEXTURE_HEIGHT: u32 = 2;
/// sRGB bytes: the three team colours and one transparent texel.
pub const SPRITE_TEXTURE_RGBA: [u8; 16] = [
    54, 138, 221, 255, // blue (team 0)
    226, 75, 74, 255, // red (team 1)
    255, 211, 61, 255, // yellow (team 2)
    0, 0, 0, 0, // transparent: the clear colour shows through
];
/// What each opaque texel paints; `None` is the transparent texel. Row-major,
/// matching [`SPRITE_TEXTURE_RGBA`].
pub const TEXTURE_TEXELS: [Option<u8>; 4] = [Some(0), Some(1), Some(2), None];

/// Upload the fixture texture to the renderer before capturing the frame.
pub fn upload_texture(renderer: &mut Renderer) -> Result<(), String> {
    renderer.upload_texture(
        SPRITE_TEXTURE_SLOT,
        SPRITE_TEXTURE_WIDTH,
        SPRITE_TEXTURE_HEIGHT,
        &SPRITE_TEXTURE_RGBA,
        TextureFilter::Nearest,
    )
}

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
/// world units, the team whose colour it is painted with, the rotation
/// (radians) and scale that place it, and the texture slot and rectangle it
/// samples (slot 0 = the solid team colour).
#[derive(Clone, Copy, Debug)]
pub struct RefQuad {
    pub name: &'static str,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub rotation: f32,
    pub scale: [f32; 2],
    pub texture: u32,
    pub uv: [f32; 4],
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

    /// The fixture texel a world-space point samples, or `None` when the point
    /// is outside the quad or the quad is solid (texture slot 0). Nearest
    /// sampling: the point is mapped into the texture rectangle and floored.
    pub fn texture_texel(&self, point: Vec2) -> Option<usize> {
        if self.texture == 0 {
            return None;
        }
        let inverse = self.placement().matrix2.try_inverse()?;
        let local = inverse * (point - Vec2::new(self.x, self.y));
        let half = self.size / 2.0;
        if local.x.abs() > half || local.y.abs() > half {
            return None;
        }
        let u01 = (local.x / self.size + 0.5).clamp(0.0, 1.0);
        let v01 = (local.y / self.size + 0.5).clamp(0.0, 1.0);
        let u = self.uv[0] + u01 * (self.uv[2] - self.uv[0]);
        let v = self.uv[1] + v01 * (self.uv[3] - self.uv[1]);
        let x = ((u * SPRITE_TEXTURE_WIDTH as f32).floor() as u32).min(SPRITE_TEXTURE_WIDTH - 1);
        let y = ((v * SPRITE_TEXTURE_HEIGHT as f32).floor() as u32).min(SPRITE_TEXTURE_HEIGHT - 1);
        Some((y * SPRITE_TEXTURE_WIDTH + x) as usize)
    }

    /// The team colour a textured quad paints at a point; `None` when the
    /// texel is transparent or the point is outside the quad.
    pub fn texture_team(&self, point: Vec2) -> Option<u8> {
        self.texture_texel(point)
            .and_then(|texel| TEXTURE_TEXELS[texel])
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
    texture: 0,
    uv: [0.0, 0.0, 1.0, 1.0],
};

/// Sprites in draw order (the order `render_index` yields). `blue-mid` is
/// painted before `red-mid`, which overlaps it: the later sprite is the one
/// visible at the overlap.
///
/// `blue-diamond` is turned 45 degrees and `red-stretch` is twice as wide and
/// half as tall as its size. Each covers as many pixels as the upright quad of
/// the same size would, so only their shape shows whether the transform was
/// applied; [`PROBES`] are the points that tell the two apart.
pub const SPRITES: [RefQuad; 8] = [
    RefQuad {
        name: "blue-left",
        team: 0,
        x: 80.0,
        y: 72.0,
        size: 40.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    RefQuad {
        name: "blue-mid",
        team: 0,
        x: 208.0,
        y: 168.0,
        size: 60.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    RefQuad {
        name: "red-mid",
        team: 1,
        x: 224.0,
        y: 152.0,
        size: 80.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    RefQuad {
        name: "red-right",
        team: 1,
        x: 400.0,
        y: 224.0,
        size: 48.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    RefQuad {
        name: "blue-diamond",
        team: 0,
        x: 400.0,
        y: 80.0,
        size: 40.0,
        rotation: FRAC_PI_4,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    RefQuad {
        name: "red-stretch",
        team: 1,
        x: 96.0,
        y: 224.0,
        size: 40.0,
        rotation: 0.0,
        scale: [2.0, 0.5],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    // A 64x64 quad sampling the 2x2 fixture: four 32x32 quadrants, the last
    // one transparent. No other sprite overlaps it, so `analytic_coverage`
    // can resolve each pixel to its texel without a second renderer.
    RefQuad {
        name: "texture-quad",
        team: 0,
        x: 320.0,
        y: 80.0,
        size: 64.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: SPRITE_TEXTURE_SLOT,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
    // The moving sprite: its previous tick sits 48 px left of the current one
    // and the frame draws it at [`ALPHA`], the midpoint — which is this
    // entry's position. A renderer that ignores interpolation draws it at
    // `MOVER_CURRENT` instead and fails the golden's two mover points.
    RefQuad {
        name: "blue-mover",
        team: 0,
        x: 456.0,
        y: 260.0,
        size: 40.0,
        rotation: 0.0,
        scale: [1.0, 1.0],
        texture: 0,
        uv: [0.0, 0.0, 1.0, 1.0],
    },
];

/// Index of the moving sprite in [`SPRITES`].
pub const MOVER_SPRITE: usize = 7;
/// Current-tick centre of the mover (what a renderer without interpolation
/// would draw). It stays clear of the drawn quad, so the golden can probe it.
pub const MOVER_CURRENT: [f32; 2] = [480.0, 260.0];
/// Previous-tick centre of the mover; the drawn midpoint is `SPRITES[7]`.
pub const MOVER_PREV: [f32; 2] = [432.0, 260.0];
/// The interpolation factor every captured frame is drawn with.
pub const ALPHA: f32 = 0.5;

/// Storage row order, as draw positions: row `i` holds `SPRITES[ROW_ORDER[i]]`.
/// It differs from the draw order on purpose, so a renderer that packs rows
/// instead of following `render_index` puts the wrong sprite on top at the
/// overlap.
pub const ROW_ORDER: [usize; 8] = [4, 2, 0, 5, 1, 3, 6, 7];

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
    prev_x: Vec<f64>,
    prev_y: Vec<f64>,
    linear: Vec<Mat2>,
    size: Vec<f32>,
    team: Vec<u8>,
    texture: Vec<u32>,
    uv: Vec<[f32; 4]>,
    tint: Vec<[f32; 4]>,
    render_index: Vec<u32>,
    pub overlay: OverlayQuad,
}

impl RefFrame {
    /// Build the frame: storage rows in `ROW_ORDER`, draw order from
    /// `render_index`, ring first.
    pub fn build() -> Self {
        let mut x = Vec::with_capacity(SPRITES.len());
        let mut y = Vec::with_capacity(SPRITES.len());
        let mut prev_x = Vec::with_capacity(SPRITES.len());
        let mut prev_y = Vec::with_capacity(SPRITES.len());
        let mut linear = Vec::with_capacity(SPRITES.len());
        let mut size = Vec::with_capacity(SPRITES.len());
        let mut team = Vec::with_capacity(SPRITES.len());
        let mut texture = Vec::with_capacity(SPRITES.len());
        let mut uv = Vec::with_capacity(SPRITES.len());
        let mut tint = Vec::with_capacity(SPRITES.len());
        for &draw_position in &ROW_ORDER {
            let quad = &SPRITES[draw_position];
            // Only the mover carries a previous tick that differs; every other
            // row draws its current position at any alpha.
            let (current, previous) = if draw_position == MOVER_SPRITE {
                (MOVER_CURRENT, MOVER_PREV)
            } else {
                ([quad.x, quad.y], [quad.x, quad.y])
            };
            x.push(f64::from(current[0]));
            y.push(f64::from(current[1]));
            prev_x.push(f64::from(previous[0]));
            prev_y.push(f64::from(previous[1]));
            linear.push(quad.linear());
            size.push(quad.size);
            team.push(quad.team);
            texture.push(quad.texture);
            uv.push(quad.uv);
            // The tint column carries the final colour: a solid row (slot 0)
            // paints its team color, a textured row stays white.
            let color = if quad.texture == 0 {
                let (r, g, b) = team_color_linear(quad.team);
                [r, g, b, 1.0]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };
            tint.push(color);
        }

        // The inverse of ROW_ORDER: draw position -> storage row.
        let mut render_index = vec![0; SPRITES.len()];
        for (row, &draw_position) in ROW_ORDER.iter().enumerate() {
            render_index[draw_position] = row as u32;
        }

        Self {
            x,
            y,
            prev_x,
            prev_y,
            linear,
            size,
            team,
            texture,
            uv,
            tint,
            render_index,
            overlay: OverlayQuad {
                x: RING.x,
                y: RING.y,
                linear: RING.linear(),
                size: Vec2::splat(RING.size),
                team: RING.team,
            },
        }
    }

    /// The frame in the column-store shape the renderer reads. `alpha` is
    /// [`ALPHA`], so the mover draws at the midpoint between its ticks.
    pub fn cols(&self) -> SpriteCols<'_> {
        SpriteCols {
            x: &self.x,
            y: &self.y,
            prev_x: &self.prev_x,
            prev_y: &self.prev_y,
            linear: &self.linear,
            width: &self.size,
            height: &self.size,
            team: &self.team,
            texture: &self.texture,
            uv: &self.uv,
            anchor: &[],
            tint: &self.tint,
            flash: &[],
            render_index: &self.render_index,
            generation: 0,
            alpha: ALPHA,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mover must be drawn at the interpolation midpoint its geometry
    /// promises: the drawn centre is on the sprite, the current-tick centre
    /// is clear of it (a renderer without interpolation fails the second),
    /// and the still sprites carry prev = current.
    #[test]
    fn the_mover_is_drawn_at_the_interpolation_midpoint() {
        let drawn = &SPRITES[MOVER_SPRITE];
        let mid_x = MOVER_PREV[0] + (MOVER_CURRENT[0] - MOVER_PREV[0]) * ALPHA;
        let mid_y = MOVER_PREV[1] + (MOVER_CURRENT[1] - MOVER_PREV[1]) * ALPHA;
        assert_eq!([drawn.x, drawn.y], [mid_x, mid_y]);
        assert!(drawn.contains(Vec2::new(drawn.x, drawn.y)));
        assert!(
            !drawn.contains(Vec2::new(MOVER_CURRENT[0], MOVER_CURRENT[1])),
            "a renderer that ignores interpolation would draw here; the pixel must stay clear"
        );

        let frame = RefFrame::build();
        let cols = frame.cols();
        let row = frame.render_index[MOVER_SPRITE] as usize;
        assert_eq!(cols.x[row], f64::from(MOVER_CURRENT[0]));
        assert_eq!(cols.prev_x[row], f64::from(MOVER_PREV[0]));
        for (draw_position, &stored) in ROW_ORDER.iter().enumerate() {
            if stored == MOVER_SPRITE {
                continue;
            }
            assert_eq!(
                cols.prev_x[draw_position], cols.x[draw_position],
                "a still sprite carries prev = current"
            );
        }
        assert_eq!(cols.alpha, ALPHA);
    }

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

    #[test]
    fn texture_quadrants_map_to_their_texels() {
        let quad = &SPRITES[6];
        assert_eq!(quad.texture, SPRITE_TEXTURE_SLOT);
        let at = |dx: f32, dy: f32| Vec2::new(quad.x + dx, quad.y + dy);
        assert_eq!(quad.texture_team(at(-16.0, -16.0)), Some(0));
        assert_eq!(quad.texture_team(at(16.0, -16.0)), Some(1));
        assert_eq!(quad.texture_team(at(-16.0, 16.0)), Some(2));
        assert_eq!(quad.texture_team(at(16.0, 16.0)), None);
        assert!(
            quad.texture_texel(at(16.0, 16.0)).is_some(),
            "the transparent texel is inside the quad"
        );
        assert!(
            quad.texture_texel(at(40.0, 0.0)).is_none(),
            "a point outside the quad samples nothing"
        );
    }
}
