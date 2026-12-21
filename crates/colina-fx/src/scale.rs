//! Presentation pools of the scale layer: health bars, fading corpses and floating
//! damage numbers.
//!
//! All three pools are display data: the host steps them by its frame delta,
//! they never enter ECS state, the digest or a save, and every column is
//! allocated once at its cap. The bar pool packs from the engine's
//! [`SwarmBar`] channel and the current sprite columns; the ghost ring keeps
//! the newest [`GHOST_CAP`] corpses; the float pool formats a damage number
//! once, stores glyphs relative to its anchor and fades them on the way up.
//!
//! Floats draw through the world-text channel: the host lays out their text
//! against its glyph atlas with the pool's layout generation, and a float
//! whose cached glyphs predate the current atlas generation is skipped until
//! it is laid out again.

use colina_engine::color::{srgb_to_linear, team_color_linear};
use colina_engine::rng::{mix, to_unit_f32, RngDomain};
use colina_engine::soa::SpriteCols;
use colina_engine::{QuadCols, SwarmBar, TextQuad};

/// Most health bars drawn at once; each bar is at most two quads.
pub const BAR_CAP: usize = 10_000;
/// Health-bar width in world units.
pub const BAR_WIDTH: f32 = 16.0;
/// Health-bar height in world units.
pub const BAR_HEIGHT: f32 = 2.0;
/// How far above the unit centre the bar sits, in world units.
pub const BAR_LIFT: f32 = 11.0;
/// Health-bar backing plate, linear RGBA.
pub const BAR_PLATE: [f32; 4] = [0.0, 0.0, 0.0, 0.55];
/// Most floating damage numbers kept at once.
pub const FLOAT_CAP: usize = 1_024;
/// Floating number lifetime, in seconds.
pub const FLOAT_LIFE: f32 = 1.0;
/// Floating number rise speed, world units per second.
pub const FLOAT_RISE: f32 = 34.0;
/// Half-width of the horizontal spawn jitter, world units.
pub const FLOAT_JITTER: f32 = 18.0;
/// Half-height of the vertical spawn jitter, world units.
const FLOAT_Y_JITTER: f32 = 6.0;
/// Glyph pixel size the host lays a floating number out at, world units.
pub const FLOAT_PX: f32 = 20.0;
/// Offset of each glyph's dark outline quad, world units on both axes.
const OUTLINE_OFFSET: f32 = 1.5;
/// Alpha factor of each glyph's dark outline quad.
const OUTLINE_ALPHA: f32 = 0.85;
/// Most fading corpses in the ring.
pub const GHOST_CAP: usize = 4_096;
/// Corpse lifetime, in seconds.
pub const GHOST_LIFE: f32 = 0.6;
/// Corpse square edge, world units.
pub const GHOST_SIZE: f32 = 16.0;

/// The scale pool's RNG domain; separate from the particle pool's sequence.
const DOMAIN_NAME: &str = "scale";

/// One laid-out glyph stored relative to its float's anchor.
///
/// The pool keeps no colour here: every glyph of a float takes the float's
/// tint and fade when the frame's quads are assembled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatGlyph {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub page: u32,
    pub atlas: [f32; 4],
}

/// Health-bar output pool: two quads per damaged live member (backing plate
/// and left-aligned fill), packed from the sprite columns in the same pass
/// the renderer draws them.
pub struct BarQuads {
    x: Vec<f32>,
    y: Vec<f32>,
    width: Vec<f32>,
    height: Vec<f32>,
    color: Vec<[f32; 4]>,
    drawn: usize,
    dropped: u64,
    skipped: u64,
}

impl Default for BarQuads {
    fn default() -> Self {
        Self::new()
    }
}

impl BarQuads {
    /// An empty pool whose five columns are allocated at the quad cap once.
    pub fn new() -> Self {
        let quads = BAR_CAP * 2;
        Self {
            x: Vec::with_capacity(quads),
            y: Vec::with_capacity(quads),
            width: Vec::with_capacity(quads),
            height: Vec::with_capacity(quads),
            color: Vec::with_capacity(quads),
            drawn: 0,
            dropped: 0,
            skipped: 0,
        }
    }

    /// Rebuild this frame's bar quads from `bars` and the sprite columns.
    ///
    /// The columns are cleared first. Empty x or y columns (lent to a script)
    /// leave the frame empty without drawing. Rows outside the columns or
    /// with a non-finite centre are skipped; past [`BAR_CAP`] drawn bars the
    /// newest bars are dropped and counted.
    pub fn pack(&mut self, bars: &[SwarmBar], cols: &SpriteCols<'_>) {
        self.x.clear();
        self.y.clear();
        self.width.clear();
        self.height.clear();
        self.color.clear();
        self.drawn = 0;
        if cols.x.is_empty() || cols.y.is_empty() {
            return;
        }
        let alpha = frame_alpha(cols.alpha);
        for bar in bars {
            let row = bar.row as usize;
            if row >= cols.x.len() || row >= cols.y.len() {
                self.skipped += 1;
                continue;
            }
            let (center_x, center_y) = row_position(cols, row, alpha);
            if !center_x.is_finite() || !center_y.is_finite() {
                self.skipped += 1;
                continue;
            }
            if self.drawn == BAR_CAP {
                self.dropped += 1;
                continue;
            }
            self.drawn += 1;
            let bar_y = center_y - BAR_LIFT;
            self.push_quad(center_x, bar_y, BAR_WIDTH, BAR_HEIGHT, BAR_PLATE);
            if bar.ratio > 0.0 {
                let width = BAR_WIDTH * bar.ratio;
                let fill_x = center_x - BAR_WIDTH / 2.0 + width / 2.0;
                let (r, g, b) = team_color_linear(bar.team);
                self.push_quad(fill_x, bar_y, width, BAR_HEIGHT, [r, g, b, 1.0]);
            }
        }
    }

    fn push_quad(&mut self, x: f32, y: f32, width: f32, height: f32, color: [f32; 4]) {
        self.x.push(x);
        self.y.push(y);
        self.width.push(width);
        self.height.push(height);
        self.color.push(color);
    }

    /// The quads drawn by the last [`Self::pack`], in bar order.
    pub fn cols(&self) -> QuadCols<'_> {
        QuadCols {
            x: &self.x,
            y: &self.y,
            width: &self.width,
            height: &self.height,
            color: &self.color,
        }
    }

    /// Bars drawn by the last pack, bars dropped past the cap, and bars
    /// skipped for an out-of-range row or non-finite centre (cumulative).
    pub fn counts(&self) -> (usize, u64, u64) {
        (self.drawn, self.dropped, self.skipped)
    }
}

/// Ring of fading team-coloured squares for dead swarm members. A full ring
/// overwrites the oldest corpse instead of refusing the newest.
pub struct GhostRing {
    x: Vec<f32>,
    y: Vec<f32>,
    team: Vec<u8>,
    age: Vec<f32>,
    head: usize,
    filled: usize,
    skipped: u64,
    out_x: Vec<f32>,
    out_y: Vec<f32>,
    out_width: Vec<f32>,
    out_height: Vec<f32>,
    out_color: Vec<[f32; 4]>,
}

impl Default for GhostRing {
    fn default() -> Self {
        Self::new()
    }
}

impl GhostRing {
    /// An empty ring with its slots and output columns allocated at the cap.
    pub fn new() -> Self {
        Self {
            x: vec![0.0; GHOST_CAP],
            y: vec![0.0; GHOST_CAP],
            team: vec![0; GHOST_CAP],
            age: vec![GHOST_LIFE; GHOST_CAP],
            head: 0,
            filled: 0,
            skipped: 0,
            out_x: Vec::with_capacity(GHOST_CAP),
            out_y: Vec::with_capacity(GHOST_CAP),
            out_width: Vec::with_capacity(GHOST_CAP),
            out_height: Vec::with_capacity(GHOST_CAP),
            out_color: Vec::with_capacity(GHOST_CAP),
        }
    }

    /// Add one fading square at `(x, y)` in `team`'s colour; a non-finite
    /// position or an unknown team is refused and counted.
    pub fn push(&mut self, x: f32, y: f32, team: u8) -> bool {
        if !x.is_finite() || !y.is_finite() || team > 1 {
            self.skipped += 1;
            return false;
        }
        let at = self.head;
        self.x[at] = x;
        self.y[at] = y;
        self.team[at] = team;
        self.age[at] = 0.0;
        self.head = (at + 1) % GHOST_CAP;
        if self.filled < GHOST_CAP {
            self.filled += 1;
        }
        true
    }

    /// Age every corpse by `dt` seconds; a bad delta changes nothing.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for slot in 0..self.filled {
            self.age[slot] += dt;
        }
    }

    /// This frame's quads, oldest to newest, skipping expired corpses.
    pub fn cols(&mut self) -> QuadCols<'_> {
        let Self {
            x,
            y,
            team,
            age,
            head,
            filled,
            out_x,
            out_y,
            out_width,
            out_height,
            out_color,
            ..
        } = self;
        out_x.clear();
        out_y.clear();
        out_width.clear();
        out_height.clear();
        out_color.clear();
        let start = if *filled < GHOST_CAP { 0 } else { *head };
        for offset in 0..*filled {
            let slot = (start + offset) % GHOST_CAP;
            let age = age[slot];
            if !age.is_finite() || age >= GHOST_LIFE {
                continue;
            }
            let alpha = (1.0 - age / GHOST_LIFE).clamp(0.0, 1.0);
            let (r, g, b) = team_color_linear(team[slot]);
            out_x.push(x[slot]);
            out_y.push(y[slot]);
            out_width.push(GHOST_SIZE);
            out_height.push(GHOST_SIZE);
            out_color.push([r, g, b, alpha]);
        }
        QuadCols {
            x: out_x.as_slice(),
            y: out_y.as_slice(),
            width: out_width.as_slice(),
            height: out_height.as_slice(),
            color: out_color.as_slice(),
        }
    }

    /// Corpses that have not expired yet.
    pub fn alive(&self) -> usize {
        (0..self.filled)
            .filter(|&slot| self.age[slot] < GHOST_LIFE)
            .count()
    }

    /// Live corpses and refused pushes since the ring was made.
    pub fn counts(&self) -> (usize, u64) {
        (self.alive(), self.skipped)
    }
}

/// Pool of floating damage numbers: rising, fading text quads whose glyphs
/// are laid out once and re-laid out after a glyph-atlas page eviction.
pub struct FloatTexts {
    seed: u64,
    domain: RngDomain,
    pushes: u64,
    len: usize,
    current_generation: u32,
    x: Vec<f32>,
    y: Vec<f32>,
    age: Vec<f32>,
    tint: Vec<[f32; 4]>,
    text: Vec<[u8; 7]>,
    text_len: Vec<u8>,
    glyphs: Vec<[FloatGlyph; 8]>,
    glyph_len: Vec<u8>,
    generation: Vec<u32>,
    dropped: u64,
    skipped: u64,
    quads: Vec<TextQuad>,
}

impl FloatTexts {
    /// An empty pool for one session, seeded like the world so the same
    /// events paint the same jitter.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            domain: RngDomain::from_name(DOMAIN_NAME),
            pushes: 0,
            len: 0,
            current_generation: 0,
            x: vec![0.0; FLOAT_CAP],
            y: vec![0.0; FLOAT_CAP],
            age: vec![0.0; FLOAT_CAP],
            tint: vec![[0.0; 4]; FLOAT_CAP],
            text: vec![[0u8; 7]; FLOAT_CAP],
            text_len: vec![0; FLOAT_CAP],
            glyphs: vec![[FloatGlyph::default(); 8]; FLOAT_CAP],
            glyph_len: vec![0; FLOAT_CAP],
            generation: vec![0; FLOAT_CAP],
            dropped: 0,
            skipped: 0,
            quads: Vec::with_capacity(FLOAT_CAP * 16),
        }
    }

    /// Add one damage number at `(x, y)` in `team`'s colour.
    ///
    /// A non-finite position, or a non-finite or non-positive amount, is
    /// refused and counted as skipped; a full pool refuses the newest float
    /// and counts it as dropped. The accepted float's x and y are jittered
    /// from the pool's addressed RNG stream and its tint is the team's
    /// damage colour.
    pub fn push(&mut self, x: f32, y: f32, amount: f32, team: u8) -> bool {
        if !x.is_finite() || !y.is_finite() || !amount.is_finite() || amount <= 0.0 {
            self.skipped += 1;
            return false;
        }
        if self.len == FLOAT_CAP {
            self.dropped += 1;
            return false;
        }
        let jitter =
            (to_unit_f32(mix(self.seed, self.domain, self.pushes, 0)) - 0.5) * 2.0 * FLOAT_JITTER;
        let jitter_y =
            (to_unit_f32(mix(self.seed, self.domain, self.pushes, 1)) - 0.5) * 2.0 * FLOAT_Y_JITTER;
        let (bytes, text_len) = format_amount(amount);
        let at = self.len;
        self.x[at] = x + jitter;
        self.y[at] = y + jitter_y;
        self.age[at] = 0.0;
        let (r, g, b) = damage_color_linear(team);
        self.tint[at] = [r, g, b, 1.0];
        self.text[at] = bytes;
        self.text_len[at] = text_len;
        self.glyph_len[at] = 0;
        // A fresh float has not been laid out for any generation yet.
        self.generation[at] = self.current_generation.wrapping_sub(1);
        self.len += 1;
        self.pushes += 1;
        true
    }

    /// Advance every float by `dt` seconds: age, rise, and remove the ones
    /// whose lifetime ran out. A bad delta changes nothing.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let mut index = 0;
        while index < self.len {
            self.age[index] += dt;
            self.y[index] -= FLOAT_RISE * dt;
            if self.age[index] >= FLOAT_LIFE {
                self.swap_remove(index);
                continue;
            }
            index += 1;
        }
    }

    /// Record the glyph atlas generation; cached glyphs from another
    /// generation are pending layout and are not drawn.
    pub fn set_generation(&mut self, generation: u32) {
        self.current_generation = generation;
    }

    /// Floats whose glyphs were laid out for a different atlas generation:
    /// their pool index and formatted text.
    pub fn pending_layout(&self) -> impl Iterator<Item = (usize, &str)> + '_ {
        let current = self.current_generation;
        (0..self.len)
            .filter(move |&index| self.generation[index] != current)
            .map(move |index| {
                let len = self.text_len[index] as usize;
                let text = std::str::from_utf8(&self.text[index][..len]).unwrap_or("");
                (index, text)
            })
    }

    /// Store the glyphs laid out for `index` at the anchor `(0, 0)`, tagged
    /// with the current atlas generation. At most eight glyphs are kept; any
    /// excess is dropped and counted.
    pub fn store_layout(&mut self, index: usize, quads: &[TextQuad]) {
        if index >= self.len {
            return;
        }
        let kept = quads.len().min(8);
        for (slot, quad) in self.glyphs[index].iter_mut().zip(quads).take(kept) {
            *slot = FloatGlyph {
                x0: quad.x0,
                y0: quad.y0,
                x1: quad.x1,
                y1: quad.y1,
                page: quad.page,
                atlas: quad.atlas,
            };
        }
        self.glyph_len[index] = kept as u8;
        self.generation[index] = self.current_generation;
        if quads.len() > kept {
            self.dropped += (quads.len() - kept) as u64;
        }
    }

    /// This frame's text quads in pool order: every glyph of every float laid
    /// out for the current generation, offset from the float's anchor and
    /// tinted by its team colour faded toward zero. Each glyph emits a dark
    /// outline quad shifted by the outline offset at the outline alpha before
    /// the glyph itself.
    pub fn quads(&mut self) -> &[TextQuad] {
        let Self {
            len,
            current_generation,
            x,
            y,
            age,
            tint,
            glyphs,
            glyph_len,
            generation,
            quads: out,
            ..
        } = self;
        out.clear();
        let current = *current_generation;
        for index in 0..*len {
            if generation[index] != current {
                continue;
            }
            let fade = (1.0 - age[index] / FLOAT_LIFE).clamp(0.0, 1.0);
            let base = tint[index];
            let color = [base[0], base[1], base[2], fade];
            let outline_color = [0.0, 0.0, 0.0, fade * OUTLINE_ALPHA];
            let anchor_x = x[index];
            let anchor_y = y[index];
            for glyph in &glyphs[index][..glyph_len[index] as usize] {
                let x0 = anchor_x + glyph.x0;
                let y0 = anchor_y + glyph.y0;
                let x1 = anchor_x + glyph.x1;
                let y1 = anchor_y + glyph.y1;
                out.push(TextQuad {
                    x0: x0 + OUTLINE_OFFSET,
                    y0: y0 + OUTLINE_OFFSET,
                    x1: x1 + OUTLINE_OFFSET,
                    y1: y1 + OUTLINE_OFFSET,
                    page: glyph.page,
                    atlas: glyph.atlas,
                    color: outline_color,
                });
                out.push(TextQuad {
                    x0,
                    y0,
                    x1,
                    y1,
                    page: glyph.page,
                    atlas: glyph.atlas,
                    color,
                });
            }
        }
        out.as_slice()
    }

    /// Floats alive, floats or excess glyphs dropped, and refused pushes.
    pub fn counts(&self) -> (usize, u64, u64) {
        (self.len, self.dropped, self.skipped)
    }

    /// Floats alive in the pool.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no float is alive.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The formatted text of one live float, or `None` outside the pool.
    pub fn text_at(&self, index: usize) -> Option<&str> {
        if index >= self.len {
            return None;
        }
        let len = self.text_len[index] as usize;
        Some(std::str::from_utf8(&self.text[index][..len]).unwrap_or(""))
    }

    /// Whether float `index` has no glyphs for the current atlas generation.
    pub fn needs_layout(&self, index: usize) -> bool {
        index < self.len && self.generation[index] != self.current_generation
    }

    fn swap_remove(&mut self, index: usize) {
        let last = self.len - 1;
        if index != last {
            self.x.swap(index, last);
            self.y.swap(index, last);
            self.age.swap(index, last);
            self.tint.swap(index, last);
            self.text.swap(index, last);
            self.text_len.swap(index, last);
            self.glyphs.swap(index, last);
            self.glyph_len.swap(index, last);
            self.generation.swap(index, last);
        }
        self.len = last;
    }
}

/// The frame's interpolation factor: finite values clamp to the one-tick
/// window, anything else draws the current tick (the renderer's rule).
fn frame_alpha(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// This frame's position of one column row, the renderer's `row_position`
/// rule: the current tick at `alpha >= 1` or without previous columns,
/// otherwise the point `alpha` of the way from previous to current.
fn row_position(cols: &SpriteCols<'_>, row: usize, alpha: f32) -> (f32, f32) {
    let x = cols.x[row] as f32;
    let y = cols.y[row] as f32;
    if alpha >= 1.0 {
        return (x, y);
    }
    let (Some(&prev_x), Some(&prev_y)) = (cols.prev_x.get(row), cols.prev_y.get(row)) else {
        return (x, y);
    };
    let prev_x = prev_x as f32;
    let prev_y = prev_y as f32;
    (prev_x + (x - prev_x) * alpha, prev_y + (y - prev_y) * alpha)
}

/// Floating damage number rgb in linear space: warm gold for hits on team 1,
/// bright red-orange for hits on team 0, white for every other team.
fn damage_color_linear(team: u8) -> (f32, f32, f32) {
    match team {
        1 => srgb_to_linear((1.0, 0.84, 0.32)),
        0 => srgb_to_linear((1.0, 0.42, 0.34)),
        _ => (1.0, 1.0, 1.0),
    }
}

/// Format a damage amount into at most seven ASCII bytes: a whole number as
/// decimal digits (more than six digits reads `999999`), otherwise one
/// decimal place after rounding half up.
fn format_amount(amount: f32) -> ([u8; 7], u8) {
    let mut bytes = [0u8; 7];
    if amount.fract() == 0.0 {
        if amount > 999_999.0 {
            return capped_amount();
        }
        let mut len = 0usize;
        write_uint(amount as u64, &mut bytes, &mut len);
        return (bytes, len as u8);
    }
    let tenths = amount * 10.0 + 0.5;
    if !tenths.is_finite() || tenths >= 1.0e15 {
        return capped_amount();
    }
    let tenths = tenths as u64;
    let whole = tenths / 10;
    let fraction = (tenths % 10) as u8;
    if whole > 99_999 {
        return capped_amount();
    }
    let mut len = 0usize;
    if whole == 0 {
        bytes[0] = b'0';
        len = 1;
    } else {
        write_uint(whole, &mut bytes, &mut len);
    }
    bytes[len] = b'.';
    bytes[len + 1] = b'0' + fraction;
    (bytes, (len + 2) as u8)
}

fn capped_amount() -> ([u8; 7], u8) {
    let mut bytes = [0u8; 7];
    bytes[..6].copy_from_slice(b"999999");
    (bytes, 6)
}

fn write_uint(mut value: u64, bytes: &mut [u8; 7], len: &mut usize) {
    let mut digits = [0u8; 20];
    let mut count = 0usize;
    loop {
        digits[count] = b'0' + (value % 10) as u8;
        count += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    for at in (0..count).rev() {
        bytes[*len] = digits[at];
        *len += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sprite_cols<'a>(
        x: &'a [f64],
        y: &'a [f64],
        prev_x: &'a [f64],
        prev_y: &'a [f64],
        alpha: f32,
    ) -> SpriteCols<'a> {
        SpriteCols {
            x,
            y,
            prev_x,
            prev_y,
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
            alpha,
        }
    }

    fn bar(row: u32, ratio: f32, team: u8) -> SwarmBar {
        SwarmBar { row, ratio, team }
    }

    fn quad_layout(offset: f32) -> TextQuad {
        TextQuad {
            x0: 0.0 + offset,
            y0: -10.0 + offset,
            x1: 6.0 + offset,
            y1: 0.0 + offset,
            page: 0,
            atlas: [1.0, 2.0, 7.0, 12.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }

    #[test]
    fn bars_draw_a_plate_and_a_left_aligned_fill() {
        let cols = sprite_cols(&[100.0], &[50.0], &[], &[], 1.0);
        let mut pool = BarQuads::new();
        for ratio in [0.5f32, 1.0, 0.25] {
            pool.pack(&[bar(0, ratio, 1)], &cols);
            let quads = pool.cols();
            assert_eq!(quads.x.len(), 2);
            assert_eq!(quads.x[0], 100.0);
            assert_eq!(quads.y[0], 50.0 - BAR_LIFT);
            assert_eq!(quads.width[0], BAR_WIDTH);
            assert_eq!(quads.height[0], BAR_HEIGHT);
            assert_eq!(quads.color[0], BAR_PLATE);

            let width = BAR_WIDTH * ratio;
            let (r, g, b) = team_color_linear(1);
            assert_eq!(quads.width[1], width);
            assert_eq!(quads.x[1], 100.0 - BAR_WIDTH / 2.0 + width / 2.0);
            assert_eq!(quads.x[1] - width / 2.0, 100.0 - BAR_WIDTH / 2.0);
            assert_eq!(quads.y[1], 50.0 - BAR_LIFT);
            assert_eq!(quads.height[1], BAR_HEIGHT);
            assert_eq!(quads.color[1], [r, g, b, 1.0]);
            assert_eq!(pool.counts(), (1, 0, 0));
        }

        // A zero ratio draws the plate only.
        pool.pack(&[bar(0, 0.0, 0)], &cols);
        assert_eq!(pool.cols().x.len(), 1);
        assert_eq!(pool.counts(), (1, 0, 0));
    }

    #[test]
    fn bars_interpolate_with_the_sprite_columns() {
        let mut pool = BarQuads::new();
        let current = sprite_cols(&[20.0], &[40.0], &[10.0], &[20.0], 0.5);
        pool.pack(&[bar(0, 1.0, 0)], &current);
        assert_eq!(pool.cols().x[0], 15.0);
        assert_eq!(pool.cols().y[0], 30.0 - BAR_LIFT);

        // A non-finite alpha draws the current tick.
        let hostile = sprite_cols(&[20.0], &[40.0], &[10.0], &[20.0], f32::NAN);
        pool.pack(&[bar(0, 1.0, 0)], &hostile);
        assert_eq!(pool.cols().x[0], 20.0);
        assert_eq!(pool.cols().y[0], 40.0 - BAR_LIFT);

        // No previous columns also draws the current tick.
        let fresh = sprite_cols(&[20.0], &[40.0], &[], &[], 0.5);
        pool.pack(&[bar(0, 1.0, 0)], &fresh);
        assert_eq!(pool.cols().x[0], 20.0);
        assert_eq!(pool.cols().y[0], 40.0 - BAR_LIFT);

        // alpha >= 1 ignores the previous columns.
        let done = sprite_cols(&[20.0], &[40.0], &[10.0], &[20.0], 1.0);
        pool.pack(&[bar(0, 1.0, 0)], &done);
        assert_eq!(pool.cols().x[0], 20.0);
    }

    #[test]
    fn bars_skip_bad_rows_and_lent_columns_and_drop_past_the_cap() {
        let cols = sprite_cols(&[10.0], &[20.0], &[], &[], 1.0);
        let mut pool = BarQuads::new();
        pool.pack(&[bar(5, 0.5, 0), bar(0, 0.5, 0)], &cols);
        assert_eq!(pool.cols().x.len(), 2);
        assert_eq!(pool.counts(), (1, 0, 1), "the out-of-range row is skipped");

        let nan_cols = sprite_cols(&[f64::NAN], &[20.0], &[], &[], 1.0);
        pool.pack(&[bar(0, 0.5, 0)], &nan_cols);
        assert!(pool.cols().x.is_empty());
        assert_eq!(pool.counts(), (0, 0, 2), "the non-finite centre is skipped");

        // Lent columns leave the frame empty without counting bars.
        let lent = sprite_cols(&[], &[], &[], &[], 1.0);
        pool.pack(&[bar(0, 0.5, 0)], &lent);
        assert!(pool.cols().x.is_empty());
        assert_eq!(pool.counts(), (0, 0, 2));

        let mut bars = vec![bar(0, 1.0, 0); BAR_CAP + 3];
        bars.truncate(BAR_CAP + 3);
        pool.pack(&bars, &cols);
        assert_eq!(pool.cols().x.len(), BAR_CAP * 2);
        assert_eq!(pool.counts(), (BAR_CAP, 3, 2));
    }

    #[test]
    fn the_ghost_ring_keeps_the_newest_corpses_and_fades_them_out() {
        let mut ring = GhostRing::new();
        assert!(ring.push(0.0, 100.0, 0));
        ring.step(GHOST_LIFE / 2.0);
        let quads = ring.cols();
        assert_eq!(quads.x, [0.0]);
        assert_eq!(quads.y, [100.0]);
        assert_eq!(quads.width, [GHOST_SIZE]);
        assert_eq!(quads.height, [GHOST_SIZE]);
        let (r, g, b) = team_color_linear(0);
        assert_eq!(quads.color[0][0], r);
        assert_eq!(quads.color[0][1], g);
        assert_eq!(quads.color[0][2], b);
        assert!((quads.color[0][3] - 0.5).abs() < 1e-6);
        assert_eq!(ring.alive(), 1);

        // Bad deltas leave age and output unchanged.
        let before = ring.cols().color[0][3];
        for dt in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            ring.step(dt);
            assert_eq!(ring.cols().color[0][3], before, "dt {dt}");
        }
        ring.step(GHOST_LIFE);
        assert_eq!(ring.alive(), 0);
        assert!(ring.cols().x.is_empty(), "an expired corpse is not drawn");

        // A full ring overwrites the oldest slot.
        let mut ring = GhostRing::new();
        for index in 0..=GHOST_CAP {
            assert!(ring.push(index as f32, 0.0, 0));
        }
        assert_eq!(ring.alive(), GHOST_CAP);
        let quads = ring.cols();
        assert_eq!(quads.x.len(), GHOST_CAP);
        assert_eq!(quads.x[0], 1.0, "the oldest corpse was overwritten");
        assert_eq!(quads.x[GHOST_CAP - 1], GHOST_CAP as f32);

        // Bad positions and unknown teams are refused and counted.
        assert!(!ring.push(f32::NAN, 0.0, 0));
        assert!(!ring.push(0.0, f32::INFINITY, 1));
        assert!(!ring.push(0.0, 0.0, 2));
        assert_eq!(ring.counts(), (GHOST_CAP, 3));
    }

    fn pending(pool: &FloatTexts) -> Vec<(usize, String)> {
        pool.pending_layout()
            .map(|(index, text)| (index, text.to_owned()))
            .collect()
    }

    #[test]
    fn float_amounts_format_to_at_most_seven_bytes() {
        let mut pool = FloatTexts::new(1);
        for bad in [0.0, -5.0, f32::NAN, f32::INFINITY] {
            assert!(!pool.push(10.0, 10.0, bad, 0), "amount {bad} must refuse");
        }
        for good in [10.0, 12.34, 12.35, 0.04, 1_000_000.0, 999_999.0, 99_999.9] {
            assert!(pool.push(10.0, 10.0, good, 0), "amount {good}");
        }
        let texts: Vec<String> = pending(&pool).into_iter().map(|(_, text)| text).collect();
        assert_eq!(
            texts,
            vec!["10", "12.3", "12.4", "0.0", "999999", "999999", "99999.9"]
        );
        assert_eq!(pool.counts(), (7, 0, 4));
    }

    #[test]
    fn a_full_float_pool_refuses_the_newest() {
        let mut pool = FloatTexts::new(2);
        for index in 0..FLOAT_CAP {
            assert!(pool.push(index as f32, 0.0, 3.3, 0));
        }
        assert_eq!(pool.counts(), (FLOAT_CAP, 0, 0));
        assert!(!pool.push(0.0, 0.0, 3.3, 0));
        assert_eq!(pool.counts(), (FLOAT_CAP, 1, 0));
    }

    #[test]
    fn floats_rise_fade_and_expire_together() {
        let mut pool = FloatTexts::new(3);
        assert!(pool.push(100.0, 200.0, 7.5, 1));
        let anchor_x = pool.x[0];
        let anchor_y = pool.y[0];
        assert!(
            (anchor_x - 100.0).abs() <= FLOAT_JITTER,
            "jitter stays inside the half-width"
        );
        let expected_y = 200.0
            + (to_unit_f32(mix(3, RngDomain::from_name(DOMAIN_NAME), 0, 1)) - 0.5)
                * 2.0
                * FLOAT_Y_JITTER;
        assert_eq!(
            anchor_y, expected_y,
            "vertical jitter is drawn from the second RNG channel"
        );
        pool.store_layout(0, &[quad_layout(0.0)]);
        let quads = pool.quads().to_vec();
        assert_eq!(quads.len(), 2, "outline then glyph");
        assert_eq!(quads[0].x0, anchor_x + OUTLINE_OFFSET);
        assert_eq!(quads[0].y0, anchor_y - 10.0 + OUTLINE_OFFSET);
        assert_eq!(quads[0].x1, anchor_x + 6.0 + OUTLINE_OFFSET);
        assert_eq!(quads[0].y1, anchor_y + OUTLINE_OFFSET);
        assert_eq!(quads[0].atlas, [1.0, 2.0, 7.0, 12.0]);
        assert_eq!(quads[0].color, [0.0, 0.0, 0.0, OUTLINE_ALPHA]);
        assert_eq!(quads[1].x0, anchor_x);
        assert_eq!(quads[1].y0, anchor_y - 10.0);
        assert_eq!(quads[1].x1, anchor_x + 6.0);
        assert_eq!(quads[1].y1, anchor_y);
        assert_eq!(quads[1].atlas, [1.0, 2.0, 7.0, 12.0]);
        let (r, g, b) = srgb_to_linear((1.0, 0.84, 0.32));
        assert_eq!(quads[1].color, [r, g, b, 1.0]);

        pool.step(FLOAT_LIFE / 2.0);
        let quads = pool.quads().to_vec();
        assert_eq!(quads.len(), 2);
        assert_eq!(
            quads[1].y0,
            anchor_y - FLOAT_RISE * (FLOAT_LIFE / 2.0) - 10.0
        );
        assert!((quads[1].color[3] - 0.5).abs() < 1e-6);
        assert_eq!(
            quads[1].color[0], r,
            "rgb keeps the team colour while fading"
        );
        assert_eq!(quads[1].color[1], g);
        assert_eq!(quads[1].color[2], b);
        assert!(
            (quads[0].color[3] - OUTLINE_ALPHA * 0.5).abs() < 1e-6,
            "the outline fades with the glyph"
        );
        assert_eq!(quads[0].y0, quads[1].y0 + OUTLINE_OFFSET);

        // A bad delta moves and ages nothing.
        let before = pool.quads()[0];
        for dt in [0.0, -0.25, f32::NAN, f32::INFINITY] {
            pool.step(dt);
            assert_eq!(pool.quads()[0], before, "dt {dt}");
        }
        pool.step(FLOAT_LIFE);
        assert_eq!(pool.counts(), (0, 0, 0));
        assert!(pool.quads().is_empty());
    }

    #[test]
    fn floats_tint_damage_by_team() {
        let mut pool = FloatTexts::new(5);
        assert!(pool.push(0.0, 0.0, 1.0, 1));
        assert!(pool.push(0.0, 0.0, 1.0, 0));
        assert!(pool.push(0.0, 0.0, 1.0, 2));
        let gold = srgb_to_linear((1.0, 0.84, 0.32));
        let red = srgb_to_linear((1.0, 0.42, 0.34));
        assert_eq!(pool.tint[0], [gold.0, gold.1, gold.2, 1.0]);
        assert_eq!(pool.tint[1], [red.0, red.1, red.2, 1.0]);
        assert_eq!(pool.tint[2], [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn floats_with_stale_glyph_generations_are_not_drawn() {
        let mut pool = FloatTexts::new(4);
        assert!(pool.push(0.0, 0.0, 1.0, 0));
        assert_eq!(pending(&pool), vec![(0, "1".to_owned())]);
        pool.store_layout(0, &[quad_layout(0.0)]);
        assert_eq!(pool.quads().len(), 2);

        // An atlas page eviction bumps the generation: old glyphs are not
        // drawn and the float is pending again.
        pool.set_generation(1);
        assert!(pool.quads().is_empty());
        assert_eq!(pending(&pool), vec![(0, "1".to_owned())]);
        pool.store_layout(0, &[quad_layout(5.0)]);
        let quads = pool.quads().to_vec();
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[1].x0, pool.x[0] + 5.0);

        // A float pushed after the generation change is pending and hidden
        // until its layout is stored.
        assert!(pool.push(0.0, 0.0, 2.0, 0));
        assert_eq!(
            pending(&pool),
            vec![(1, "2".to_owned())],
            "only the new float is pending"
        );
        assert_eq!(pool.quads().len(), 2);
        pool.store_layout(1, &[quad_layout(0.0)]);
        assert_eq!(pool.quads().len(), 4);

        // More than eight glyphs: the first eight are kept and the excess
        // counted.
        let many: Vec<TextQuad> = (0..9).map(|i| quad_layout(i as f32)).collect();
        pool.store_layout(1, &many);
        assert_eq!(pool.quads().len(), 2 + 8 * 2);
        assert_eq!(pool.counts(), (2, 1, 0));
        // Out-of-range indices are ignored.
        pool.store_layout(99, &many);
        assert_eq!(pool.counts(), (2, 1, 0));
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn the_same_seed_and_events_paint_the_same_floats() {
        let events = [
            (10.0f64, 20.0f64, 3.5f32, 0u8),
            (30.0, 40.0, 10.0, 1),
            (50.0, 60.0, 99.9, 0),
        ];
        let mut a = FloatTexts::new(0xDEAD_BEEF);
        let mut b = FloatTexts::new(0xDEAD_BEEF);
        for &(x, y, amount, team) in &events {
            assert!(a.push(x as f32, y as f32, amount, team));
            assert!(b.push(x as f32, y as f32, amount, team));
        }
        for index in 0..a.len {
            a.store_layout(index, &[quad_layout(index as f32)]);
            b.store_layout(index, &[quad_layout(index as f32)]);
        }
        a.step(0.25);
        b.step(0.25);
        assert_eq!(bits(&a.x), bits(&b.x));
        assert_eq!(bits(&a.y), bits(&b.y));
        assert_eq!(bits(&a.age), bits(&b.age));
        let quads_a = a.quads().to_vec();
        let quads_b = b.quads().to_vec();
        assert_eq!(quads_a.len(), quads_b.len());
        for (qa, qb) in quads_a.iter().zip(&quads_b) {
            assert_eq!(qa.x0.to_bits(), qb.x0.to_bits());
            assert_eq!(qa.color[3].to_bits(), qb.color[3].to_bits());
        }

        let mut c = FloatTexts::new(0xDEAD_BEF0);
        assert!(c.push(10.0, 20.0, 3.5, 0));
        assert_ne!(
            bits(&c.x[..1]),
            bits(&a.x[..1]),
            "another seed jitters differently"
        );
        assert_ne!(
            RngDomain::from_name(DOMAIN_NAME),
            RngDomain::from_name("fx"),
            "the scale domain stays separate from the particle sequence"
        );
    }
}
