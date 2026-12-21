//! Native output layer: kira 0.12.6 behind the non-default `kira` feature
//! (non-wasm32 only, gated in `lib.rs`).
//!
//! Thin output: executes policy [`SinkOp`]s in order; caps, cooldowns and
//! voice bookkeeping live in the policy layer. Every operation is a hard cut:
//! all changes use a zero-duration [`Tween`], because kira's default tween is
//! 10 ms.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::time::Duration;

use colina_engine::AudioBus;
use kira::{
    sound::static_sound::{StaticSoundData, StaticSoundHandle},
    track::{TrackBuilder, TrackHandle},
    AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Easing, StartTime, Tween,
};

use crate::{AudioSink, ClipId, DecodeResult, SinkContext, SinkOp};

/// Sounds each bus sub-track can play at once. The policy layer caps active
/// voices at 64 globally, so 128 leaves one doubling of headroom.
const TRACK_SOUND_CAPACITY: usize = 128;

/// Zero-duration tween for hard cuts; `Tween::default()` is 10 ms.
const HARD_CUT: Tween = Tween {
    start_time: StartTime::Immediate,
    duration: Duration::ZERO,
    easing: Easing::Linear,
};

/// One [`SinkOp`] with its linear gain converted to decibels.
#[derive(Clone, Debug, PartialEq)]
enum TranslatedOp {
    Start {
        voice: u32,
        clip: ClipId,
        bus: AudioBus,
        gain: Decibels,
        rate: f32,
        looping: bool,
    },
    Stop {
        voice: u32,
    },
    Suspend {
        voice: u32,
    },
    Resume {
        voice: u32,
    },
    BusGain {
        bus: AudioBus,
        gain: Decibels,
    },
}

/// The native output sink: one kira manager, one sub-track per bus, the
/// decoded clip table, the live voice handles and the decode results waiting
/// for the frame loop.
pub struct KiraSink {
    /// Kept for liveness: dropping the manager stops audio output.
    _manager: AudioManager<DefaultBackend>,
    /// Indexed by [`AudioBus::index`]: bgm, sfx, ui.
    tracks: [TrackHandle; 3],
    clips: BTreeMap<ClipId, StaticSoundData>,
    voices: BTreeMap<u32, StaticSoundHandle>,
    decodes: Vec<DecodeResult>,
}

impl KiraSink {
    /// Starts the native output manager and its three bus tracks. `Err` when
    /// no output device or stream can be started; the reason is one line of
    /// English.
    pub fn new() -> Result<Self, String> {
        let mut manager = AudioManager::<DefaultBackend>::new(AudioManagerSettings::default())
            .map_err(|error| format!("could not start audio output: {error}"))?;
        let tracks = [
            add_track(&mut manager)?,
            add_track(&mut manager)?,
            add_track(&mut manager)?,
        ];
        Ok(Self {
            _manager: manager,
            tracks,
            clips: BTreeMap::new(),
            voices: BTreeMap::new(),
            decodes: Vec::new(),
        })
    }
}

impl AudioSink for KiraSink {
    fn apply(&mut self, op: &SinkOp) {
        match translate(op) {
            TranslatedOp::Start {
                voice,
                clip,
                bus,
                gain,
                rate,
                looping,
            } => {
                let Some(data) = self.clips.get(&clip) else {
                    return;
                };
                let mut data = data.volume(gain).playback_rate(f64::from(rate));
                if looping {
                    data = data.loop_region(..);
                }
                match self.tracks[bus.index()].play(data) {
                    Ok(handle) => {
                        self.voices.insert(voice, handle);
                    }
                    Err(error) => {
                        eprintln!(
                            "audio: could not play voice {voice} for clip {}: {error}",
                            clip.0
                        );
                    }
                }
            }
            TranslatedOp::Stop { voice } => {
                if let Some(mut handle) = self.voices.remove(&voice) {
                    handle.stop(HARD_CUT);
                }
            }
            TranslatedOp::Suspend { voice } => {
                if let Some(handle) = self.voices.get_mut(&voice) {
                    handle.pause(HARD_CUT);
                }
            }
            TranslatedOp::Resume { voice } => {
                if let Some(handle) = self.voices.get_mut(&voice) {
                    handle.resume(HARD_CUT);
                }
            }
            TranslatedOp::BusGain { bus, gain } => {
                self.tracks[bus.index()].set_volume(gain, HARD_CUT);
            }
        }
    }

    fn context(&self) -> SinkContext {
        SinkContext::Running
    }

    /// Decode one clip's encoded bytes synchronously. Always takes the bytes:
    /// success stores the clip and queues its duration, failure queues the
    /// reason.
    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        let (data, result) = decode_clip(clip, bytes);
        if let Some(data) = data {
            self.clips.insert(clip, data);
        }
        self.decodes.push(result);
        true
    }

    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        std::mem::take(&mut self.decodes)
    }
}

fn add_track(manager: &mut AudioManager<DefaultBackend>) -> Result<TrackHandle, String> {
    manager
        .add_sub_track(TrackBuilder::new().sound_capacity(TRACK_SOUND_CAPACITY))
        .map_err(|error| format!("could not add an audio bus track: {error}"))
}

/// Pure op translation: converts linear gains to decibels before touching kira.
fn translate(op: &SinkOp) -> TranslatedOp {
    match op {
        SinkOp::Start {
            voice,
            clip,
            bus,
            gain,
            rate,
            looping,
        } => TranslatedOp::Start {
            voice: *voice,
            clip: *clip,
            bus: *bus,
            gain: amplitude_to_decibels(*gain),
            rate: *rate,
            looping: *looping,
        },
        SinkOp::Stop { voice } => TranslatedOp::Stop { voice: *voice },
        SinkOp::Suspend { voice } => TranslatedOp::Suspend { voice: *voice },
        SinkOp::Resume { voice } => TranslatedOp::Resume { voice: *voice },
        SinkOp::BusGain { bus, gain } => TranslatedOp::BusGain {
            bus: *bus,
            gain: amplitude_to_decibels(*gain),
        },
    }
}

/// Linear amplitude to kira decibels: non-finite becomes 1.0, out-of-range is
/// clamped to 0..=1, zero maps to kira's silence floor, everything else is
/// `20 * log10`.
fn amplitude_to_decibels(amplitude: f32) -> Decibels {
    let amplitude = if amplitude.is_finite() {
        amplitude.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if amplitude <= 0.0 {
        Decibels::SILENCE
    } else {
        Decibels(20.0 * amplitude.log10()) // libm-exempt: presentation-domain dB for kira
    }
}

/// Decodes one clip from memory; the duration is frames divided by sample
/// rate, the same convention as the web sink's `AudioBuffer.duration`.
fn decode_clip(clip: ClipId, bytes: &[u8]) -> (Option<StaticSoundData>, DecodeResult) {
    match StaticSoundData::from_cursor(Cursor::new(bytes)) {
        Ok(data) => {
            let seconds = if data.sample_rate == 0 {
                0.0
            } else {
                data.num_frames() as f32 / data.sample_rate as f32
            };
            (
                Some(data),
                DecodeResult {
                    clip,
                    seconds,
                    error: None,
                },
            )
        }
        Err(error) => (
            None,
            DecodeResult {
                clip,
                seconds: 0.0,
                error: Some(error.to_string()),
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sink_ops_translate_with_decibel_gains() {
        let start = translate(&SinkOp::Start {
            voice: 5,
            clip: ClipId(11),
            bus: AudioBus::Ui,
            gain: 0.5,
            rate: 1.5,
            looping: true,
        });
        match start {
            TranslatedOp::Start {
                voice,
                clip,
                bus,
                gain,
                rate,
                looping,
            } => {
                assert_eq!(voice, 5);
                assert_eq!(clip, ClipId(11));
                assert_eq!(bus, AudioBus::Ui);
                assert!((gain.0 + 6.0206).abs() < 1e-3);
                assert_eq!(rate, 1.5);
                assert!(looping);
            }
            other => panic!("expected a start op, got {other:?}"),
        }
        assert_eq!(
            translate(&SinkOp::Stop { voice: 5 }),
            TranslatedOp::Stop { voice: 5 }
        );
        assert_eq!(
            translate(&SinkOp::Suspend { voice: 5 }),
            TranslatedOp::Suspend { voice: 5 }
        );
        assert_eq!(
            translate(&SinkOp::Resume { voice: 5 }),
            TranslatedOp::Resume { voice: 5 }
        );
        match translate(&SinkOp::BusGain {
            bus: AudioBus::Bgm,
            gain: 0.5,
        }) {
            TranslatedOp::BusGain { bus, gain } => {
                assert_eq!(bus, AudioBus::Bgm);
                assert!((gain.0 + 6.0206).abs() < 1e-3);
            }
            other => panic!("expected a bus gain op, got {other:?}"),
        }
    }

    #[test]
    fn amplitude_conversion_clamps_and_sanitizes() {
        assert_eq!(amplitude_to_decibels(0.0), Decibels::SILENCE);
        assert!((amplitude_to_decibels(0.5).0 + 6.0206).abs() < 1e-3);
        assert!(amplitude_to_decibels(1.0).0.abs() < 1e-6);
        for gain in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(amplitude_to_decibels(gain).0.abs() < 1e-6);
        }
        assert!(amplitude_to_decibels(4.0).0.abs() < 1e-6);
        assert_eq!(amplitude_to_decibels(-0.5), Decibels::SILENCE);
    }

    #[test]
    fn a_wav_built_in_memory_decodes_to_its_duration() {
        let wav = wav_pcm16_mono(8_000, 8_000);
        let (data, result) = decode_clip(ClipId(7), &wav);
        assert_eq!(result.clip, ClipId(7));
        assert!(result.error.is_none());
        assert!((result.seconds - 1.0).abs() < 1e-4);
        let data = data.expect("decoded wav");
        assert_eq!(data.sample_rate, 8_000);
        assert_eq!(data.num_frames(), 8_000);
    }

    #[test]
    fn garbage_bytes_fail_to_decode_with_an_error() {
        let (data, result) = decode_clip(ClipId(9), b"this is not an audio file");
        assert!(data.is_none());
        assert_eq!(result.clip, ClipId(9));
        assert_eq!(result.seconds, 0.0);
        assert!(result.error.is_some());
    }

    /// A minimal RIFF/WAVE PCM16 mono file with `frames` samples at `sample_rate`.
    fn wav_pcm16_mono(sample_rate: u32, frames: u32) -> Vec<u8> {
        let data_bytes = frames * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        wav.resize(44 + data_bytes as usize, 0);
        wav
    }
}
