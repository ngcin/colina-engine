//! The reference frame the screenshot golden pins.
//!
//! The frame is 640x360 and shows every colour the sprite pipeline can paint:
//! the clear colour in the letterbox margin, blue and red team sprites, a
//! yellow selection ring, and two sprites that overlap so draw order decides
//! what is visible. It is built from the engine's render input types only
//! (`SpriteCols` and `OverlayQuad`): no simulation and no script runs to
//! produce it.
//!
//! Every quad is axis-aligned and sized in whole pixels, so the expected
//! coverage and the colour at any pixel follow from the geometry below instead
//! of from a second renderer.

use colina_engine::{OverlayQuad, SpriteCols};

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
/// world units, and the team whose colour it is painted with.
#[derive(Clone, Copy, Debug)]
pub struct RefQuad {
    pub name: &'static str,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub size: f32,
}

impl RefQuad {
    /// The pixel rectangle this quad covers on the captured frame.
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
};

/// Sprites in draw order (the order `render_index` yields). `blue-mid` is
/// painted before `red-mid`, which overlaps it: the later sprite is the one
/// visible at the overlap.
pub const SPRITES: [RefQuad; 4] = [
    RefQuad {
        name: "blue-left",
        team: 0,
        x: 80.0,
        y: 72.0,
        size: 40.0,
    },
    RefQuad {
        name: "blue-mid",
        team: 0,
        x: 208.0,
        y: 168.0,
        size: 60.0,
    },
    RefQuad {
        name: "red-mid",
        team: 1,
        x: 224.0,
        y: 152.0,
        size: 80.0,
    },
    RefQuad {
        name: "red-right",
        team: 1,
        x: 400.0,
        y: 224.0,
        size: 48.0,
    },
];

/// Storage row order, as draw positions: row `i` holds `SPRITES[ROW_ORDER[i]]`.
/// It differs from the draw order on purpose, so a renderer that packs rows
/// instead of following `render_index` puts the wrong sprite on top at the
/// overlap.
pub const ROW_ORDER: [usize; 4] = [2, 0, 1, 3];

/// The reference frame as the renderer's own input: a column store plus the
/// overlay quad.
pub struct RefFrame {
    x: Vec<f64>,
    y: Vec<f64>,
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
        let mut size = Vec::with_capacity(SPRITES.len());
        let mut team = Vec::with_capacity(SPRITES.len());
        for &draw_position in &ROW_ORDER {
            let quad = &SPRITES[draw_position];
            x.push(f64::from(quad.x));
            y.push(f64::from(quad.y));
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
            size,
            team,
            render_index,
            overlay: OverlayQuad {
                x: RING.x,
                y: RING.y,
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
            size: &self.size,
            team: &self.team,
            render_index: &self.render_index,
            generation: 0,
        }
    }
}
