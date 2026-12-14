//! Presentation-domain particle pool.
//!
//! Particles are decoration: the pool lives beside the simulation, steps by
//! the host's frame delta (never the fixed tick) and never enters ECS state,
//! the digest or a save. One pool per play session; Stop drops it.
//!
//! Colors arrive linear from the engine's burst validation, so the pool only
//! fades them. The random stream reuses the engine core's addressed `mix`
//! under the `fx` domain: the same seed and call sequence always produce the
//! same picture, and the simulation domain is never perturbed.
//!
//! The `scale` module holds the scale-layer pools (health bars, fading
//! corpses, floating damage numbers) under the same rules: stepped by host
//! frame time, never in ECS state, the digest or a save.

use colina_engine::fx::FxBurst;
use colina_engine::rng::{mix, to_unit_f32, RngDomain};
use colina_engine::ParticleCols;

pub mod scale;
pub use scale::{
    BarQuads, FloatGlyph, FloatTexts, GhostRing, BAR_CAP, BAR_HEIGHT, BAR_LIFT, BAR_PLATE,
    BAR_WIDTH, FLOAT_CAP, FLOAT_JITTER, FLOAT_LIFE, FLOAT_PX, FLOAT_RISE, GHOST_CAP, GHOST_LIFE,
    GHOST_SIZE,
};

/// Particles one pool keeps at most; a burst past it drops and counts.
pub const PARTICLE_CAP: usize = 4096;

/// The presentation-domain RNG name. The audio crate will use its own
/// (`audio`); the two must not share a sequence.
const DOMAIN_NAME: &str = "fx";

const TAU: f32 = std::f32::consts::TAU;

/// One session's particles, one column per field.
///
/// Every column is allocated at the cap when the pool is made and never
/// grows. Removal swaps the last particle into the hole: pool order carries
/// no meaning.
pub struct ParticlePool {
    seed: u64,
    domain: RngDomain,
    /// Bursts created so far; the RNG key of the next burst.
    bursts: u64,
    len: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    age: Vec<f32>,
    life: Vec<f32>,
    base_size: Vec<f32>,
    base_color: Vec<[f32; 4]>,
    /// Output columns: the base values faded by `1 - age / life`.
    size: Vec<f32>,
    color: Vec<[f32; 4]>,
    dropped: u64,
}

impl ParticlePool {
    /// A pool for one session. The seed is the session world's seed, so the
    /// same run of script calls paints the same particles.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            domain: RngDomain::from_name(DOMAIN_NAME),
            bursts: 0,
            len: 0,
            x: vec![0.0; PARTICLE_CAP],
            y: vec![0.0; PARTICLE_CAP],
            vx: vec![0.0; PARTICLE_CAP],
            vy: vec![0.0; PARTICLE_CAP],
            age: vec![0.0; PARTICLE_CAP],
            life: vec![1.0; PARTICLE_CAP],
            base_size: vec![0.0; PARTICLE_CAP],
            base_color: vec![[0.0; 4]; PARTICLE_CAP],
            size: vec![0.0; PARTICLE_CAP],
            color: vec![[0.0; 4]; PARTICLE_CAP],
            dropped: 0,
        }
    }

    /// Add one burst at `(x, y)`; answers how many particles the pool kept.
    /// The burst is already validated and linear — the pool re-checks nothing.
    pub fn burst(&mut self, x: f32, y: f32, burst: &FxBurst) -> u16 {
        let count = usize::from(burst.count);
        let mut kept = 0u16;
        for index in 0..count {
            if self.len == PARTICLE_CAP {
                self.dropped += (count - index) as u64;
                break;
            }
            let lane = |lane: u64| {
                to_unit_f32(mix(
                    self.seed,
                    self.domain,
                    self.bursts * 4 + lane,
                    index as u32,
                ))
            };
            let angle = TAU * lane(0);
            let speed = burst.speed * (0.35 + 0.65 * lane(1));
            let life = burst.life * (0.6 + 0.4 * lane(2));
            let size = burst.size * (0.6 + 0.4 * lane(3));
            let at = self.len;
            self.x[at] = x;
            self.y[at] = y;
            self.vx[at] = speed * libm::cosf(angle);
            self.vy[at] = speed * libm::sinf(angle);
            self.age[at] = 0.0;
            self.life[at] = life;
            self.base_size[at] = size;
            self.base_color[at] = burst.color;
            self.size[at] = size;
            self.color[at] = burst.color;
            self.len += 1;
            kept += 1;
        }
        self.bursts += 1;
        kept
    }

    /// Advance every particle by `dt` seconds of host frame time: integrate,
    /// fade size and alpha, and drop the ones whose life ran out. A dt that
    /// is not finite and positive changes nothing.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let mut index = 0;
        while index < self.len {
            self.age[index] += dt;
            if self.age[index] >= self.life[index] {
                self.swap_remove(index);
                continue;
            }
            self.x[index] += self.vx[index] * dt;
            self.y[index] += self.vy[index] * dt;
            let left = 1.0 - self.age[index] / self.life[index];
            self.size[index] = self.base_size[index] * left;
            let base = self.base_color[index];
            self.color[index] = [base[0], base[1], base[2], base[3] * left];
            index += 1;
        }
    }

    /// This frame's columns, in pool order.
    pub fn cols(&mut self) -> ParticleCols<'_> {
        ParticleCols {
            x: &self.x[..self.len],
            y: &self.y[..self.len],
            size: &self.size[..self.len],
            color: &self.color[..self.len],
        }
    }

    /// Particles alive and particles dropped since the pool was made.
    pub fn counts(&self) -> (usize, u64) {
        (self.len, self.dropped)
    }

    /// Move the last particle into `index` and shrink the pool by one.
    fn swap_remove(&mut self, index: usize) {
        let last = self.len - 1;
        if index != last {
            self.x[index] = self.x[last];
            self.y[index] = self.y[last];
            self.vx[index] = self.vx[last];
            self.vy[index] = self.vy[last];
            self.age[index] = self.age[last];
            self.life[index] = self.life[last];
            self.base_size[index] = self.base_size[last];
            self.base_color[index] = self.base_color[last];
            self.size[index] = self.size[last];
            self.color[index] = self.color[last];
        }
        self.len = last;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burst(count: u16, speed: f32, life: f32, size: f32) -> FxBurst {
        FxBurst {
            x: 100.0,
            y: 50.0,
            count,
            color: [1.0, 0.5, 0.25, 0.75],
            speed,
            life,
            size,
        }
    }

    #[test]
    fn a_burst_spreads_over_a_ring_of_the_requested_width() {
        let mut pool = ParticlePool::new(0x5EED_CAFE);
        let spec = burst(64, 100.0, 1.0, 4.0);
        let kept = pool.burst(spec.x, spec.y, &spec);
        assert_eq!(kept, 64);
        let counts = pool.counts();
        assert_eq!(counts, (64, 0));

        let t = 0.25f32;
        pool.step(t);
        let cols = pool.cols();
        assert_eq!(cols.x.len(), 64);
        for index in 0..cols.x.len() {
            let dx = cols.x[index] - 100.0;
            let dy = cols.y[index] - 50.0;
            let distance = (dx * dx + dy * dy).sqrt();
            let slowest = 0.35 * 100.0 * t;
            let fastest = 100.0 * t;
            assert!(
                distance >= slowest - 1e-3 && distance < fastest + 1e-3,
                "particle {index} flew {distance}, outside [{slowest}, {fastest})"
            );
            assert!(
                cols.size[index] > 0.0 && cols.size[index] < 4.0,
                "the quad shrinks as it ages"
            );
            assert!(
                cols.color[index][3] < 0.75 && cols.color[index][3] > 0.0,
                "the alpha fades toward zero"
            );
        }
    }

    #[test]
    fn lifetime_expiry_empties_the_pool_and_drops_nothing() {
        let mut pool = ParticlePool::new(7);
        let spec = burst(32, 10.0, 0.5, 2.0);
        pool.burst(spec.x, spec.y, &spec);
        let mut last = pool.counts().0;
        for _ in 0..20 {
            pool.step(0.02);
            let now = pool.counts().0;
            assert!(now <= last, "the pool never grows by stepping");
            last = now;
        }
        assert!(last > 0, "half a second of 0.02 steps is still alive");
        pool.step(0.5);
        assert_eq!(pool.counts(), (0, 0), "every particle outlives nothing");
        assert!(pool.cols().x.is_empty());
    }

    #[test]
    fn a_full_pool_drops_and_counts_the_newest_particles() {
        let mut pool = ParticlePool::new(11);
        let spec = burst(256, 10.0, 1.0, 2.0);
        for _ in 0..16 {
            assert_eq!(pool.burst(spec.x, spec.y, &spec), 256);
        }
        assert_eq!(pool.counts(), (PARTICLE_CAP, 0));
        assert_eq!(pool.burst(spec.x, spec.y, &spec), 0);
        assert_eq!(pool.counts(), (PARTICLE_CAP, 256));
        for _ in 0..3 {
            pool.burst(spec.x, spec.y, &spec);
        }
        assert_eq!(pool.counts(), (PARTICLE_CAP, 1024));
    }

    #[test]
    fn the_same_seed_and_calls_paint_the_same_particles() {
        let spec = burst(24, 220.0, 0.5, 8.0);
        let mut a = ParticlePool::new(0xDEAD_BEEF);
        let mut b = ParticlePool::new(0xDEAD_BEEF);
        for _ in 0..3 {
            a.burst(spec.x, spec.y, &spec);
            b.burst(spec.x, spec.y, &spec);
        }
        a.step(0.1);
        b.step(0.1);
        let (ca, cb) = (a.cols(), b.cols());
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(ca.x), bits(cb.x));
        assert_eq!(bits(ca.y), bits(cb.y));
        assert_eq!(bits(ca.size), bits(cb.size));
        assert_eq!(bits(&ca.color[0]), bits(&cb.color[0]));

        let mut c = ParticlePool::new(0xDEAD_BEF0);
        c.burst(spec.x, spec.y, &spec);
        c.step(0.1);
        assert_ne!(
            bits(c.cols().x),
            bits(a.cols().x),
            "another seed paints another ring"
        );
    }

    #[test]
    fn a_bad_dt_changes_nothing() {
        let spec = burst(8, 50.0, 1.0, 4.0);
        let mut pool = ParticlePool::new(3);
        pool.burst(spec.x, spec.y, &spec);
        pool.step(0.1);
        let before = {
            let cols = pool.cols();
            (
                cols.x.to_vec(),
                cols.y.to_vec(),
                cols.size.to_vec(),
                cols.color.to_vec(),
            )
        };
        for dt in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            pool.step(dt);
            let cols = pool.cols();
            assert_eq!(cols.x, before.0, "dt {dt} moved a particle");
            assert_eq!(cols.y, before.1);
            assert_eq!(cols.size, before.2);
            assert_eq!(cols.color, before.3);
        }
    }

    #[test]
    fn the_fx_domain_anchor_matches_the_shared_model() {
        let seed = colina_engine::DEFAULT_SEED;
        let word = mix(seed, RngDomain::from_name("fx"), 0, 0);
        assert_eq!(
            word, 0xD82B_6E08_7C50_8404,
            "the fx domain sequence drifted from the shared model"
        );
        assert_eq!(DOMAIN_NAME, "fx");
    }
}
