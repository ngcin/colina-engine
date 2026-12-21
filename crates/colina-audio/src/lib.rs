//! colina audio: the thick policy layer and the thin sink contract.
//!
//! The script queues `engine.audio.*` commands into the engine core
//! ([`colina_engine::AudioCommands`]); the host maps each path to an asset and
//! submits [`AudioRequest`]s here, one tick at a time. The policy layer is
//! pure Rust: the voice ledger, the caps, the retrigger cooldown, the pitch
//! jitter, the bounded wait for undecoded clips, pause and bus gains all live
//! here, and it produces the deterministic [`SinkOp`] stream the sinks
//! execute in order. Audio never feeds back into the simulation.
//!
//! Three sinks exist: the WebAudio sink in the wasm host, the recording
//! silent sink here (native development shell, Node tests, an environment
//! with no audio device), and the native kira sink behind the non-default
//! `kira` feature.

mod policy;
mod silent;

#[cfg(all(feature = "kira", not(target_arch = "wasm32")))]
mod kira_sink;

#[cfg(all(feature = "kira", not(target_arch = "wasm32")))]
pub use kira_sink::KiraSink;
pub use policy::{
    AudioPolicy, AudioReport, AudioRequest, ClipId, PolicyError, PolicyStats, MAX_WAIT_TICKS,
    PER_CLIP_CAP, PITCH_JITTER, RETRIGGER_COOLDOWN_TICKS, TICK_HZ, VOICE_CAP, WAIT_CAPACITY,
};
pub use silent::{AudioSink, DecodeResult, SilentSink, SinkContext};

use colina_engine::AudioBus;

/// One policy-layer output: what a sink executes, in stream order.
#[derive(Clone, Debug, PartialEq)]
pub enum SinkOp {
    /// Start one voice of `clip` on `bus` at `gain` and `rate`.
    Start {
        voice: u32,
        clip: ClipId,
        bus: AudioBus,
        gain: f32,
        rate: f32,
        looping: bool,
    },
    /// Stop one voice (explicit stop, steal or natural end).
    Stop { voice: u32 },
    /// Hold a looping voice where it is (pause).
    Suspend { voice: u32 },
    /// Continue a suspended voice.
    Resume { voice: u32 },
    /// Set one bus gain (linear).
    BusGain { bus: AudioBus, gain: f32 },
}
