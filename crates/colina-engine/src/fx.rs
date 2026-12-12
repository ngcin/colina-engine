//! Presentation-domain particles: the script's burst command and its columns.
//!
//! A burst is display data — it never enters ECS state, the digest or a save.
//! The script queues validated bursts here; the host's particle pool drains
//! them each frame. This module owns the queue, the validated [`FxBurst`]
//! shape and the four columns the renderer packs; the pool itself lives in
//! `colina-fx`.

use std::collections::VecDeque;

use bevy_ecs::prelude::Resource;

use crate::color::srgb8_to_linear;

/// Bursts kept between two host frames; a full queue refuses the newest one.
pub const FX_BURST_CAPACITY: usize = 256;
/// Most particles one burst may ask for.
pub const FX_MAX_COUNT: u16 = 256;
/// Default particles per burst.
pub const FX_DEFAULT_COUNT: u16 = 16;
/// Fastest particle speed, world units per second.
pub const FX_MAX_SPEED: f32 = 2000.0;
/// Default particle speed, world units per second.
pub const FX_DEFAULT_SPEED: f32 = 180.0;
/// Longest burst lifetime, in seconds.
pub const FX_MAX_LIFE: f32 = 5.0;
/// Default burst lifetime, in seconds.
pub const FX_DEFAULT_LIFE: f32 = 0.5;
/// Largest particle edge, in world units.
pub const FX_MAX_SIZE: f32 = 256.0;
/// Default particle edge, in world units.
pub const FX_DEFAULT_SIZE: f32 = 6.0;

/// One validated burst: a world-space origin, the particle count and the
/// per-particle upper bounds. Colors are already linear, so the pool never
/// converts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxBurst {
    pub x: f32,
    pub y: f32,
    pub count: u16,
    /// Linear RGBA; alpha is the burst's starting opacity.
    pub color: [f32; 4],
    /// Fastest particle speed, world units per second.
    pub speed: f32,
    /// Longest particle lifetime, in seconds.
    pub life: f32,
    /// Largest particle edge, in world units.
    pub size: f32,
}

/// The raw `engine.fx.burst` options as the VM hands them over. Every field
/// was type-checked by the binding already; the value rules live here so the
/// defaults have one definition.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FxBurstOptions {
    pub count: Option<f64>,
    pub color: Option<[f64; 4]>,
    pub speed: Option<f64>,
    pub life: Option<f64>,
    pub size: Option<f64>,
}

/// Bounded queue of bursts the running script queued for the host.
///
/// A full queue drops the newest burst and counts its particles as dropped;
/// dropping the oldest would silently reorder what the script asked for.
#[derive(Resource, Default)]
pub struct FxCommands {
    bursts: VecDeque<FxBurst>,
    /// Particles dropped because the queue was full, since the last drain.
    dropped: u64,
}

impl FxCommands {
    /// Queue one burst; `false` when the queue is full (the burst's particles
    /// are then counted as dropped).
    pub fn push(&mut self, burst: FxBurst) -> bool {
        if self.bursts.len() == FX_BURST_CAPACITY {
            self.dropped += u64::from(burst.count);
            return false;
        }
        self.bursts.push_back(burst);
        true
    }

    /// Take every queued burst, oldest first, plus the particle count dropped
    /// since the last drain.
    pub fn drain(&mut self) -> (Vec<FxBurst>, u64) {
        let bursts = self.bursts.drain(..).collect();
        (bursts, std::mem::take(&mut self.dropped))
    }

    /// Queued bursts, without clearing the queue.
    pub fn len(&self) -> usize {
        self.bursts.len()
    }

    /// Whether no burst is queued.
    pub fn is_empty(&self) -> bool {
        self.bursts.is_empty()
    }
}

/// One frame's particles: the pool's columns, in pool order. Empty when no
/// pool runs; the renderer draws them with the additive pipeline between
/// sprites and text.
#[derive(Clone, Copy)]
pub struct ParticleCols<'a> {
    pub x: &'a [f32],
    pub y: &'a [f32],
    pub size: &'a [f32],
    /// Linear RGBA.
    pub color: &'a [[f32; 4]],
}

/// Validate raw options and turn them into one burst.
///
/// The first value that breaks a rule answers `Err` with an English reason;
/// the caller logs it and refuses the call. Defaults and limits are applied
/// here, in one place.
pub fn validate_burst(x: f64, y: f64, opts: Option<FxBurstOptions>) -> Result<FxBurst, String> {
    if !x.is_finite() || !y.is_finite() {
        return Err(format!("x and y must be finite numbers, got {x}, {y}"));
    }
    let opts = opts.unwrap_or_default();
    let count = match opts.count {
        None => FX_DEFAULT_COUNT,
        Some(value) => {
            if !value.is_finite() || value.fract() != 0.0 {
                return Err(format!("count must be an integer, got {value}"));
            }
            if !(1.0..=f64::from(FX_MAX_COUNT)).contains(&value) {
                return Err(format!("count must be in 1..={FX_MAX_COUNT}, got {value}"));
            }
            value as u16
        }
    };
    let color = match opts.color {
        None => [1.0, 1.0, 1.0, 1.0],
        Some(channels) => {
            let mut bytes = [0u8; 4];
            for (slot, (value, name)) in bytes
                .iter_mut()
                .zip(channels.into_iter().zip(["r", "g", "b", "a"]))
            {
                if !value.is_finite() || value.fract() != 0.0 {
                    return Err(format!(
                        "color channel {name} must be an integer in 0..=255, got {value}"
                    ));
                }
                if !(0.0..=255.0).contains(&value) {
                    return Err(format!(
                        "color channel {name} must be in 0..=255, got {value}"
                    ));
                }
                *slot = value as u8;
            }
            [
                srgb8_to_linear(bytes[0]),
                srgb8_to_linear(bytes[1]),
                srgb8_to_linear(bytes[2]),
                f32::from(bytes[3]) / 255.0,
            ]
        }
    };
    let speed = match opts.speed {
        None => FX_DEFAULT_SPEED,
        Some(value) => {
            if !value.is_finite() || !(0.0..=f64::from(FX_MAX_SPEED)).contains(&value) {
                return Err(format!(
                    "speed must be a finite number in 0..={FX_MAX_SPEED}, got {value}"
                ));
            }
            value as f32
        }
    };
    let life = match opts.life {
        None => FX_DEFAULT_LIFE,
        Some(value) => {
            if !value.is_finite() || value <= 0.0 || value > f64::from(FX_MAX_LIFE) {
                return Err(format!(
                    "life must be a finite number in (0, {FX_MAX_LIFE}], got {value}"
                ));
            }
            value as f32
        }
    };
    let size = match opts.size {
        None => FX_DEFAULT_SIZE,
        Some(value) => {
            if !value.is_finite() || !(0.0..=f64::from(FX_MAX_SIZE)).contains(&value) {
                return Err(format!(
                    "size must be a finite number in 0..={FX_MAX_SIZE}, got {value}"
                ));
            }
            value as f32
        }
    };
    Ok(FxBurst {
        x: x as f32,
        y: y as f32,
        count,
        color,
        speed,
        life,
        size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(count: Option<f64>) -> FxBurstOptions {
        FxBurstOptions {
            count,
            ..FxBurstOptions::default()
        }
    }

    #[test]
    fn defaults_fill_every_field() {
        let burst = validate_burst(10.0, 20.0, None).expect("defaults are valid");
        assert_eq!(burst.x, 10.0);
        assert_eq!(burst.y, 20.0);
        assert_eq!(burst.count, FX_DEFAULT_COUNT);
        assert_eq!(burst.speed, FX_DEFAULT_SPEED);
        assert_eq!(burst.life, FX_DEFAULT_LIFE);
        assert_eq!(burst.size, FX_DEFAULT_SIZE);
        assert_eq!(burst.color, [1.0, 1.0, 1.0, 1.0], "white in linear space");
    }

    #[test]
    fn an_srgb_color_converts_channel_by_channel() {
        let burst = validate_burst(
            0.0,
            0.0,
            Some(FxBurstOptions {
                color: Some([0.0, 128.0, 255.0, 128.0]),
                ..FxBurstOptions::default()
            }),
        )
        .expect("the color is in range");
        assert_eq!(burst.color[0], srgb8_to_linear(0));
        assert_eq!(burst.color[1], srgb8_to_linear(128));
        assert_eq!(burst.color[2], srgb8_to_linear(255));
        assert_eq!(burst.color[3], 128.0 / 255.0);
    }

    #[test]
    fn bad_values_are_refused_with_a_reason() {
        let cases: Vec<(&str, FxBurstOptions, &str)> = vec![
            ("count 0", options(Some(0.0)), "count"),
            ("count 257", options(Some(257.0)), "count"),
            ("count fraction", options(Some(1.5)), "count"),
            (
                "color channel",
                FxBurstOptions {
                    color: Some([256.0, 0.0, 0.0, 0.0]),
                    ..FxBurstOptions::default()
                },
                "color channel r",
            ),
            (
                "speed",
                FxBurstOptions {
                    speed: Some(2001.0),
                    ..FxBurstOptions::default()
                },
                "speed",
            ),
            (
                "life",
                FxBurstOptions {
                    life: Some(0.0),
                    ..FxBurstOptions::default()
                },
                "life",
            ),
            (
                "size",
                FxBurstOptions {
                    size: Some(-1.0),
                    ..FxBurstOptions::default()
                },
                "size",
            ),
        ];
        for (label, opts, needle) in cases {
            let error = validate_burst(0.0, 0.0, Some(opts)).expect_err(label);
            assert!(error.contains(needle), "{label}: {error}");
        }
        assert!(validate_burst(f64::NAN, 0.0, None).is_err());
        assert!(validate_burst(0.0, f64::INFINITY, None).is_err());
    }

    #[test]
    fn a_full_queue_refuses_the_newest_burst_and_counts_its_particles() {
        let mut queue = FxCommands::default();
        let burst = FxBurst {
            x: 0.0,
            y: 0.0,
            count: 3,
            color: [1.0; 4],
            speed: 1.0,
            life: 1.0,
            size: 1.0,
        };
        for _ in 0..FX_BURST_CAPACITY {
            assert!(queue.push(burst));
        }
        assert!(!queue.push(burst), "the newest burst is refused");
        let (drained, dropped) = queue.drain();
        assert_eq!(drained.len(), FX_BURST_CAPACITY);
        assert_eq!(dropped, 3, "the refused burst counts its particles");
        assert!(queue.is_empty());
        assert_eq!(queue.len(), 0);
    }
}
