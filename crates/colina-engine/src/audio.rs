//! Audio display data: the script's `engine.audio.*` queue and its handles.
//!
//! Audio is display data like panels and particles: a queued command never
//! enters ECS state, the digest or a save. The script queues validated
//! commands here; the host drains them after the tick, maps each project
//! path to an asset and hands the result to `colina-audio`'s policy layer.
//!
//! Handles are assigned here because a script needs the number the moment it
//! calls: they start at 1, are never reused, and 0 means the call was refused
//! on the spot. A command carries the simulation tick it was queued at; the
//! host drains several ticks in one frame without changing which tick a
//! command belongs to.

use std::collections::{BTreeSet, VecDeque};

use bevy_ecs::prelude::Resource;

/// Commands kept between two host frames; a full queue refuses the newest one.
pub const AUDIO_QUEUE_CAPACITY: usize = 256;
/// Longest audio path, in bytes (a project-relative path).
pub const MAX_AUDIO_PATH_BYTES: usize = 256;

/// Default linear gain of one `play` call.
pub const AUDIO_DEFAULT_VOLUME: f32 = 1.0;
/// Default playback rate multiplier of one `play` call.
pub const AUDIO_DEFAULT_PITCH: f32 = 1.0;
/// Slowest playback rate a `play` call may ask for.
pub const AUDIO_MIN_PITCH: f32 = 0.5;
/// Fastest playback rate a `play` call may ask for.
pub const AUDIO_MAX_PITCH: f32 = 2.0;

/// One of the three mixing buses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioBus {
    Bgm,
    Sfx,
    Ui,
}

impl AudioBus {
    /// Every bus, in gain-report order.
    pub const ALL: [AudioBus; 3] = [AudioBus::Bgm, AudioBus::Sfx, AudioBus::Ui];

    /// The bus a script name selects; any other name is `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bgm" => Some(Self::Bgm),
            "sfx" => Some(Self::Sfx),
            "ui" => Some(Self::Ui),
            _ => None,
        }
    }

    /// The script-facing name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bgm => "bgm",
            Self::Sfx => "sfx",
            Self::Ui => "ui",
        }
    }

    /// Index into a per-bus table in [`AudioBus::ALL`] order.
    pub fn index(self) -> usize {
        match self {
            Self::Bgm => 0,
            Self::Sfx => 1,
            Self::Ui => 2,
        }
    }
}

/// The raw `engine.audio.play` options as the VM hands them over. The binding
/// type-checked them already; the value rules live here so the defaults have
/// one definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioPlayOptions {
    pub volume: Option<f64>,
    pub pitch: Option<f64>,
    /// Raw bus name; `None` defaults to `sfx`.
    pub bus: Option<Box<str>>,
}

/// One queued `engine.audio.*` call.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioCommand {
    Play {
        handle: u32,
        tick: u32,
        path: Box<str>,
        bus: AudioBus,
        volume: f32,
        pitch: f32,
    },
    Bgm {
        handle: u32,
        tick: u32,
        path: Box<str>,
    },
    Stop {
        tick: u32,
        handle: u32,
    },
    Bus {
        tick: u32,
        bus: AudioBus,
        volume: f32,
    },
}

/// Bounded sink for `engine.audio.*`.
///
/// A full queue drops the newest command and counts it, the rule of
/// [`UiCommands`](crate::UiCommands): order matters (the host applies commands
/// in order), so dropping the oldest would silently reorder what the script
/// asked for. A script sees `0` or `false` and can retry on a later frame.
///
/// The queue also keeps the handles it issued and that have not been stopped
/// yet, so `stop` can tell a live handle from one the script already stopped
/// or one it invented; the policy layer's own endings are not visible here
/// (the write-only rule).
#[derive(Resource)]
pub struct AudioCommands {
    commands: VecDeque<AudioCommand>,
    next_handle: u32,
    live: BTreeSet<u32>,
    /// Commands dropped because the queue was full, since the last drain.
    dropped: u64,
}

impl Default for AudioCommands {
    fn default() -> Self {
        Self {
            commands: VecDeque::new(),
            next_handle: 1,
            live: BTreeSet::new(),
            dropped: 0,
        }
    }
}

impl AudioCommands {
    /// Queue one `play` and return its handle; `Ok(0)` when the queue is full.
    /// A value the call cannot take answers `Err` with an English reason.
    pub fn play(
        &mut self,
        tick: u32,
        path: &str,
        opts: Option<AudioPlayOptions>,
    ) -> Result<u32, String> {
        validate_path(path)?;
        let opts = opts.unwrap_or_default();
        let volume = match opts.volume {
            None => AUDIO_DEFAULT_VOLUME,
            Some(value) => {
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(format!(
                        "volume must be a finite number in 0..=1, got {value}"
                    ));
                }
                value as f32
            }
        };
        let pitch = match opts.pitch {
            None => AUDIO_DEFAULT_PITCH,
            Some(value) => {
                if !value.is_finite()
                    || !(f64::from(AUDIO_MIN_PITCH)..=f64::from(AUDIO_MAX_PITCH)).contains(&value)
                {
                    return Err(format!(
                        "pitch must be a finite number in {AUDIO_MIN_PITCH}..={AUDIO_MAX_PITCH}, got {value}"
                    ));
                }
                value as f32
            }
        };
        let bus = match opts.bus.as_deref() {
            None => AudioBus::Sfx,
            Some(name) => match AudioBus::from_name(name) {
                Some(AudioBus::Sfx) => AudioBus::Sfx,
                Some(AudioBus::Ui) => AudioBus::Ui,
                _ => return Err(format!("bus must be \"sfx\" or \"ui\", got \"{name}\"")),
            },
        };
        let Some(handle) = self.alloc_handle() else {
            return Ok(0);
        };
        if !self.push(AudioCommand::Play {
            handle,
            tick,
            path: path.into(),
            bus,
            volume,
            pitch,
        }) {
            return Ok(0);
        }
        self.live.insert(handle);
        Ok(handle)
    }

    /// Queue one looping `bgm` and return its handle; `Ok(0)` when the queue
    /// is full. An empty or over-long path answers `Err`.
    pub fn bgm(&mut self, tick: u32, path: &str) -> Result<u32, String> {
        validate_path(path)?;
        let Some(handle) = self.alloc_handle() else {
            return Ok(0);
        };
        if !self.push(AudioCommand::Bgm {
            handle,
            tick,
            path: path.into(),
        }) {
            return Ok(0);
        }
        self.live.insert(handle);
        Ok(handle)
    }

    /// Queue a stop for one handle the script still holds. A handle that is
    /// zero, was never issued or was already stopped answers `false`; so does
    /// a full queue.
    pub fn stop(&mut self, tick: u32, handle: u32) -> bool {
        if self.commands.len() == AUDIO_QUEUE_CAPACITY {
            self.dropped += 1;
            return false;
        }
        if !self.live.remove(&handle) {
            return false;
        }
        self.push(AudioCommand::Stop { tick, handle })
    }

    /// Queue one bus gain; `Ok(false)` when the queue is full. A volume the
    /// call cannot take answers `Err`.
    pub fn bus(&mut self, tick: u32, bus: AudioBus, volume: f64) -> Result<bool, String> {
        if !volume.is_finite() || !(0.0..=1.0).contains(&volume) {
            return Err(format!(
                "volume must be a finite number in 0..=1, got {volume}"
            ));
        }
        Ok(self.push(AudioCommand::Bus {
            tick,
            bus,
            volume: volume as f32,
        }))
    }

    /// Handles issued and not stopped yet.
    pub fn live_handles(&self) -> usize {
        self.live.len()
    }

    /// Take every queued command, oldest first, plus the number of commands
    /// (and refused stops) dropped since the last drain.
    pub(crate) fn drain(&mut self) -> (Vec<AudioCommand>, u64) {
        let commands = self.commands.drain(..).collect();
        (commands, std::mem::take(&mut self.dropped))
    }

    /// Queued commands and drops since the last drain, without clearing either.
    pub fn counts(&self) -> (usize, u64) {
        (self.commands.len(), self.dropped)
    }

    /// Handles start at 1 and never repeat; 0 is the refusal marker, so the
    /// last handle ends the space instead of wrapping.
    fn alloc_handle(&mut self) -> Option<u32> {
        if self.next_handle == u32::MAX {
            return None;
        }
        let handle = self.next_handle;
        self.next_handle += 1;
        Some(handle)
    }

    fn push(&mut self, command: AudioCommand) -> bool {
        if self.commands.len() == AUDIO_QUEUE_CAPACITY {
            self.dropped += 1;
            return false;
        }
        self.commands.push_back(command);
        true
    }
}

fn validate_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("path must not be empty".to_owned());
    }
    if path.len() > MAX_AUDIO_PATH_BYTES {
        return Err(format!(
            "path must be at most {MAX_AUDIO_PATH_BYTES} bytes, got {}",
            path.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_queue_refuses_the_newest_command_and_counts_it() {
        let mut audio = AudioCommands::default();
        for i in 0..AUDIO_QUEUE_CAPACITY {
            let handle = audio
                .play(i as u32, "sfx/pickup.wav", None)
                .expect("the defaults are valid");
            assert_eq!(handle, i as u32 + 1, "handles are monotonic");
        }
        assert_eq!(audio.play(0, "sfx/pickup.wav", None), Ok(0));
        assert_eq!(audio.bgm(0, "audio/bgm.ogg"), Ok(0));
        let (drained, dropped) = audio.drain();
        assert_eq!(drained.len(), AUDIO_QUEUE_CAPACITY);
        assert_eq!(dropped, 2, "both refusals are counted");
        assert!(audio.counts() == (0, 0), "the drain clears the counters");
    }

    #[test]
    fn bad_values_are_refused_with_a_reason() {
        let mut audio = AudioCommands::default();
        let long = "x".repeat(MAX_AUDIO_PATH_BYTES + 1);
        let cases: Vec<(String, Option<AudioPlayOptions>, &str)> = vec![
            (String::new(), None, "path"),
            (long, None, "path"),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    volume: Some(1.5),
                    ..AudioPlayOptions::default()
                }),
                "volume",
            ),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    volume: Some(f64::NAN),
                    ..AudioPlayOptions::default()
                }),
                "volume",
            ),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    pitch: Some(0.4),
                    ..AudioPlayOptions::default()
                }),
                "pitch",
            ),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    pitch: Some(2.1),
                    ..AudioPlayOptions::default()
                }),
                "pitch",
            ),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    bus: Some("master".into()),
                    ..AudioPlayOptions::default()
                }),
                "bus",
            ),
            (
                "a.wav".to_owned(),
                Some(AudioPlayOptions {
                    bus: Some("bgm".into()),
                    ..AudioPlayOptions::default()
                }),
                "bus",
            ),
        ];
        for (path, opts, needle) in cases {
            let error = audio
                .play(0, &path, opts)
                .expect_err(&format!("{needle} must be refused"));
            assert!(error.contains(needle), "{needle}: {error}");
        }
        assert!(audio.bgm(0, "").is_err());
        assert!(audio.bus(0, AudioBus::Sfx, 2.0).is_err());
        assert!(audio.bus(0, AudioBus::Sfx, f32::NAN.into()).is_err());
    }

    #[test]
    fn defaults_and_the_ui_bus_pass_through() {
        let mut audio = AudioCommands::default();
        let handle = audio
            .play(
                7,
                "ui/click.wav",
                Some(AudioPlayOptions {
                    bus: Some("ui".into()),
                    ..AudioPlayOptions::default()
                }),
            )
            .expect("a named bus is valid");
        assert!(audio.stop(8, handle));
        let (commands, _) = audio.drain();
        assert_eq!(
            commands,
            vec![
                AudioCommand::Play {
                    handle,
                    tick: 7,
                    path: "ui/click.wav".into(),
                    bus: AudioBus::Ui,
                    volume: AUDIO_DEFAULT_VOLUME,
                    pitch: AUDIO_DEFAULT_PITCH,
                },
                AudioCommand::Stop { tick: 8, handle },
            ]
        );
    }

    #[test]
    fn stop_refuses_zero_unknown_and_already_stopped_handles() {
        let mut audio = AudioCommands::default();
        assert!(!audio.stop(0, 0), "0 names no handle");
        assert!(!audio.stop(0, 9), "a handle never issued");
        let handle = audio.bgm(0, "audio/bgm.ogg").expect("a valid path");
        assert!(audio.stop(1, handle));
        assert!(!audio.stop(2, handle), "a handle stops once");
        assert_eq!(audio.live_handles(), 0);
    }
}
