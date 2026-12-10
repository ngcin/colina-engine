//! Counter-based RNG: pure addressed draws for the deterministic simulation.
//!
//! Every draw is a pure function of the address `(seed, domain, key, counter)`,
//! so the simulation domain keeps no RNG state that changes with draws: the
//! same address always yields the same word, no matter the evaluation order,
//! the call count or which system evaluates it. The engine tick is the
//! `counter`; callers keep draws within one tick apart by `key` (entity serial,
//! event serial, script choice).
//!
//! The unit-conversion helpers slice the word so the value range and the
//! resolution always agree: `to_unit_f64` keeps the top 53 bits (the f64
//! mantissa width) and scales by `2^-53`; `to_unit_f32` keeps the top 24 bits
//! (the f32 mantissa width plus the implicit bit) and scales by `2^-24`. Both
//! produce `[0, 1)` and every produced value is exactly representable.

use bevy_ecs::prelude::*;

/// Default master seed: a historical fixed value; changing it re-pins every
/// golden, so treat it as frozen.
pub const DEFAULT_SEED: u64 = 0x6D6F_7265_616C_3031;
/// Golden-gamma odd multiplier: `counter -> counter * GAMMA` is injective on u64.
pub const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Named simulation domain (spawn positions, damage rolls, …). Two domains
/// that hash to the same value share a sequence; pick names that differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RngDomain(pub u32);

impl RngDomain {
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw)
    }

    /// FNV-1a 32 over the UTF-8 bytes (offset basis `0x811C_9DC5`, prime
    /// `0x0100_0193`); any string is valid, a bad name never errors.
    pub fn from_name(name: &str) -> Self {
        let mut hash: u32 = 0x811C_9DC5;
        for byte in name.as_bytes() {
            hash ^= u32::from(*byte);
            hash = hash.wrapping_mul(0x0100_0193);
        }
        Self(hash)
    }
}

/// SplitMix64 output function; every step wraps.
pub const fn splitmix64_out(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Pure addressed draw. No state anywhere.
///
/// The counter enters through the odd `GAMMA` multiplier: without it, a
/// diagonal address such as `key = counter ^ const` correlates the stream
/// input with the counter and fails the chi-square gate in this module's tests.
pub fn mix(seed: u64, domain: RngDomain, key: u64, counter: u32) -> u64 {
    let stream =
        splitmix64_out(seed ^ (u64::from(domain.0) << 32)).rotate_left(17) ^ splitmix64_out(key);
    splitmix64_out(stream ^ u64::from(counter).wrapping_mul(GAMMA))
}

/// `[0, 1)` with 53 bits of resolution, exactly representable.
pub const fn to_unit_f64(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// `[0, 1)` with 24 bits of resolution, exactly representable.
pub const fn to_unit_f32(word: u64) -> f32 {
    (word >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
}

/// Low 32 bits.
pub const fn to_u32(word: u64) -> u32 {
    word as u32
}

/// Engine tick counter: the RNG `counter`. `tick` = number of engine ticks started.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimTick {
    pub tick: u32,
    pub epoch: u32,
}

impl SimTick {
    /// Overflow rule: at `tick == u32::MAX` the counter restarts at 0 and `epoch`
    /// increments (wrapping). Never a silent wrap.
    pub fn advance(&mut self) {
        if self.tick == u32::MAX {
            self.tick = 0;
            self.epoch = self.epoch.wrapping_add(1);
        } else {
            self.tick += 1;
        }
    }

    /// `key` as seen by the RNG in the current epoch: unchanged in epoch 0,
    /// otherwise re-derived so a later epoch never repeats an earlier sequence.
    pub fn resolve_key(&self, key: u64) -> u64 {
        if self.epoch == 0 {
            key
        } else {
            splitmix64_out(key ^ u64::from(self.epoch).wrapping_mul(GAMMA))
        }
    }
}

/// Master seed resource; the only RNG state the simulation keeps.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimRng {
    pub seed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::EngineWorld;

    #[test]
    fn vectors_anchor() {
        // Independent Python 64-bit model of the contract. A mismatch means the
        // implementation drifted; never move these constants to match it.
        const EXPECTED: [u64; 8] = [
            0x70A5_8ED0_B010_2493,
            0x4293_9D82_790A_587C,
            0x6AA5_0B01_8CB4_4AE8,
            0x1795_7079_1C65_C2FF,
            0xDD94_40C0_C8FD_FDB7,
            0x8483_06A6_AF7F_D3F9,
            0x46AE_881C_F207_7C8F,
            0x2162_D296_B579_47E3,
        ];
        let domain = RngDomain(7);
        for (counter, expected) in EXPECTED.iter().copied().enumerate() {
            let word = mix(0x5EED_CAFE, domain, 1, counter as u32);
            assert_eq!(word, expected, "anchor word mismatch at counter {counter}");
        }
    }

    #[test]
    fn unit_conversions_are_exact_and_half_open() {
        assert_eq!(to_unit_f32(0), 0.0);
        // The first non-zero slice: one 2^-24 quantum (bits below 40 truncate).
        assert_eq!(to_unit_f32(1 << 40), 2f32.powi(-24));
        assert_eq!(to_unit_f32(1), 0.0);
        assert_eq!(to_unit_f32(u64::MAX), 1.0 - 2f32.powi(-24));
        assert_eq!(to_unit_f64(0), 0.0);
        // The first non-zero slice: one 2^-53 quantum (bits below 11 truncate).
        assert_eq!(to_unit_f64(1 << 11), 2f64.powi(-53));
        assert_eq!(to_unit_f64(1), 0.0);
        assert_eq!(to_unit_f64(u64::MAX), 1.0 - 2f64.powi(-53));

        let domain = RngDomain::from_u32(3);
        for counter in 0..(1 << 16) {
            let word = mix(DEFAULT_SEED, domain, 11, counter);
            let unit64 = to_unit_f64(word);
            let unit32 = to_unit_f32(word);
            assert!(
                (0.0..1.0).contains(&unit64),
                "f64 output {unit64} out of [0, 1) at counter {counter}"
            );
            assert!(
                (0.0..1.0).contains(&unit32),
                "f32 output {unit32} out of [0, 1) at counter {counter}"
            );
        }
    }

    #[test]
    fn distribution_fills_unit_range() {
        const N: u32 = 1 << 20;
        let domain = RngDomain::from_name("distribution");
        let mut min64 = f64::INFINITY;
        let mut max64 = f64::NEG_INFINITY;
        let mut sum64 = 0.0f64;
        let mut min32 = f64::INFINITY;
        let mut max32 = f64::NEG_INFINITY;
        let mut sum32 = 0.0f64;
        for counter in 0..N {
            let word = mix(DEFAULT_SEED, domain, 0xABCD, counter);
            let unit64 = to_unit_f64(word);
            min64 = min64.min(unit64);
            max64 = max64.max(unit64);
            sum64 += unit64;
            // Accumulate the f32 draws as f64 so the mean keeps its precision.
            let unit32 = f64::from(to_unit_f32(word));
            min32 = min32.min(unit32);
            max32 = max32.max(unit32);
            sum32 += unit32;
        }
        let n = f64::from(N);
        let tolerance = 5.0 / n.sqrt();
        assert!(max64 > 0.9, "f64 draws never reach the top: max {max64}");
        assert!(min64 < 0.1, "f64 draws never reach the bottom: min {min64}");
        assert!(
            (sum64 / n - 0.5).abs() < tolerance,
            "f64 mean {} drifts past 5 sigma",
            sum64 / n
        );
        assert!(max32 > 0.9, "f32 draws never reach the top: max {max32}");
        assert!(min32 < 0.1, "f32 draws never reach the bottom: min {min32}");
        assert!(
            (sum32 / n - 0.5).abs() < tolerance,
            "f32 mean {} drifts past 5 sigma",
            sum32 / n
        );
    }

    fn chi2_z(values: &[f64]) -> f64 {
        let mut buckets = [0u32; 256];
        for &value in values {
            let bucket = ((value * 256.0) as usize).min(255);
            buckets[bucket] += 1;
        }
        let expected = values.len() as f64 / 256.0;
        let chi2: f64 = buckets
            .iter()
            .map(|&count| {
                let delta = f64::from(count) - expected;
                delta * delta / expected
            })
            .sum();
        let df = 255.0;
        (chi2 / df - 1.0) / (2.0 / df).sqrt()
    }

    /// Sweeps every address axis through a 256-bucket chi-square test. The
    /// known-bad lookup (counter enters without the `GAMMA` multiply) scores
    /// z ≈ 3.4 on the `key = counter ^ 0xAAAAAAAA` diagonal; this gate exists
    /// to keep that regression out. ≈0.1–0.3 s by design (4M samples per sweep).
    #[test]
    fn address_axes_pass_chi_square() {
        const N: u32 = 1 << 22;
        const SEED: u64 = 0x5EED_CAFE;

        fn sweep_z(mut word_at: impl FnMut(u32) -> u64) -> f64 {
            let values: Vec<f64> = (0..N).map(|c| to_unit_f64(word_at(c))).collect();
            chi2_z(&values)
        }

        let domain = RngDomain(7);
        let sweeps = [
            ("counter", sweep_z(|c| mix(SEED, domain, 1, c))),
            ("key", sweep_z(|c| mix(SEED, domain, u64::from(c), 0))),
            ("domain", sweep_z(|c| mix(SEED, RngDomain(c), 1, 0))),
            ("seed", sweep_z(|c| mix(u64::from(c), domain, 1, 0))),
            (
                "diagonal key = counter",
                sweep_z(|c| mix(SEED, domain, u64::from(c), c)),
            ),
            (
                "diagonal key = counter ^ 0xAAAAAAAA",
                sweep_z(|c| mix(SEED, domain, u64::from(c) ^ 0xAAAA_AAAA, c)),
            ),
            (
                "diagonal key = 2 * counter + 1",
                sweep_z(|c| mix(SEED, domain, u64::from(c) * 2 + 1, c)),
            ),
        ];
        for (name, z) in sweeps {
            assert!(z < 2.5, "{name} sweep chi-square z = {z} exceeds 2.5");
        }
    }

    #[test]
    fn addressing_is_order_independent() {
        let addresses: Vec<(RngDomain, u64, u32)> = (0..64u32)
            .map(|i| {
                let domain = RngDomain::from_name(if i % 2 == 0 { "spawn" } else { "damage" });
                (domain, u64::from(i) * 977 + 13, i.wrapping_mul(31))
            })
            .collect();
        let first: Vec<u64> = addresses
            .iter()
            .map(|&(domain, key, counter)| mix(DEFAULT_SEED, domain, key, counter))
            .collect();

        // Reverse order, interleaved with unrelated domains / keys and with
        // tick advances: none of that may perturb an addressed draw.
        let mut tick = SimTick::default();
        let mut second = vec![0u64; addresses.len()];
        for (index, &(domain, key, counter)) in addresses.iter().enumerate().rev() {
            let _ = mix(
                DEFAULT_SEED,
                RngDomain::from_name("unrelated"),
                key ^ 0xF00D,
                counter,
            );
            let _ = mix(DEFAULT_SEED ^ 0xDEAD_BEEF, domain, key, counter);
            tick.advance();
            second[index] = mix(DEFAULT_SEED, domain, key, counter);
        }
        assert_eq!(tick.tick, addresses.len() as u32);
        assert_eq!(
            second, first,
            "draws changed when evaluated in another order"
        );
    }

    #[test]
    fn tick_overflow_advances_epoch_without_repeating() {
        let mut tick = SimTick {
            tick: u32::MAX - 1,
            epoch: 0,
        };
        tick.advance();
        assert_eq!(
            tick,
            SimTick {
                tick: u32::MAX,
                epoch: 0
            },
            "advance must stop at u32::MAX before wrapping"
        );
        tick.advance();
        assert_eq!(
            tick,
            SimTick { tick: 0, epoch: 1 },
            "overflow must restart the counter and bump the epoch"
        );

        assert_ne!(tick.resolve_key(5), 5, "epoch 1 must re-derive keys");

        let first_epoch = SimTick { tick: 0, epoch: 0 };
        let domain = RngDomain(1);
        let old = mix(
            DEFAULT_SEED,
            domain,
            first_epoch.resolve_key(5),
            first_epoch.tick,
        );
        let new = mix(DEFAULT_SEED, domain, tick.resolve_key(5), tick.tick);
        assert_ne!(
            old, new,
            "post-overflow draws must not repeat the first epoch sequence"
        );

        let mut a = SimTick {
            tick: u32::MAX - 2,
            epoch: 3,
        };
        let mut b = a;
        let mut keys_a = Vec::with_capacity(8);
        let mut keys_b = Vec::with_capacity(8);
        for _ in 0..8 {
            keys_a.push(a.resolve_key(42));
            a.advance();
            keys_b.push(b.resolve_key(42));
            b.advance();
        }
        assert_eq!(
            keys_a, keys_b,
            "identical advance paths must yield identical key sequences"
        );

        let mut wrapped = SimTick {
            tick: u32::MAX,
            epoch: u32::MAX,
        };
        wrapped.advance();
        assert_eq!(
            wrapped,
            SimTick { tick: 0, epoch: 0 },
            "epoch must wrap at u32::MAX"
        );
    }

    #[test]
    fn domain_names_hash_fnv1a() {
        assert_eq!(RngDomain::from_name(""), RngDomain(0x811C_9DC5));
        assert_eq!(RngDomain::from_name("a"), RngDomain(0xE40C_292C));
        assert_ne!(
            RngDomain::from_name("spawn.x"),
            RngDomain::from_name("spawn.y")
        );
        assert_eq!(RngDomain::from_u32(7).0, 7);
    }

    #[test]
    fn world_draws_follow_seed_and_tick() {
        let domain = RngDomain::from_name("world.test");
        let seeded_a = EngineWorld::with_seed(0x1111);
        let seeded_b = EngineWorld::with_seed(0x2222);
        assert_ne!(
            seeded_a.rand(domain, 7),
            seeded_b.rand(domain, 7),
            "different seeds must diverge"
        );

        let mut world = EngineWorld::with_seed(0x5EED_CAFE);
        assert_eq!(world.seed(), 0x5EED_CAFE);
        assert_eq!(world.sim_tick().tick, 0, "a fresh world starts at tick 0");

        let first = world.rand(domain, 7);
        let second = world.rand(domain, 7);
        assert_eq!(
            first, second,
            "repeat draws in one tick must not consume hidden state"
        );

        world.tick(1.0 / 60.0);
        assert_eq!(
            world.sim_tick().tick,
            1,
            "each tick must advance the counter by one"
        );
        assert_ne!(
            world.rand(domain, 7),
            first,
            "a new tick must change the draw"
        );
        world.tick(1.0 / 60.0);
        assert_eq!(world.sim_tick().tick, 2);

        assert_eq!(EngineWorld::new().seed(), DEFAULT_SEED);

        let tick = world.sim_tick();
        let word = mix(world.seed(), domain, tick.resolve_key(9), tick.tick);
        assert_eq!(world.rand(domain, 9), to_unit_f64(word));
        assert_eq!(world.rand_f32(domain, 9), to_unit_f32(word));
        assert!((0.0..1.0).contains(&world.rand(domain, 9)));
        assert!((0.0..1.0).contains(&world.rand_f32(domain, 9)));
    }
}
