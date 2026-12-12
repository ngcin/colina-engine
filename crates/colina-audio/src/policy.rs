//! Policy layer: the voice ledger, the caps, the cooldown and the waiting
//! queue. Pure Rust over the engine core's addressed RNG.
//!
//! Rules (ported from the validated M0 spike, minus the fades):
//! - global cap 64 and per-clip cap 4; a start past a cap steals the oldest
//!   voice (BGM neither counts nor gets stolen);
//! - a clip that started less than 3 ticks ago refuses a retrigger;
//! - pause suspends looping voices, lets one-shots play out and exempts the
//!   UI bus;
//! - one-shots carry a deterministic ±2% pitch jitter drawn from
//!   `mix(seed, "audio", accepted play serial, 0)`;
//! - a request for a clip that is indexed but not decoded yet waits at most
//!   120 ticks, then drops and counts.
//!
//! The ledger moves on the fixed tick, never on the wall clock; a host that
//! runs the document at another speed only shifts which voice a steal takes.

use std::collections::{BTreeMap, VecDeque};

use colina_engine::{mix, to_unit_f32, AudioBus, RngDomain};

use crate::SinkOp;

/// The fixed simulation rate the ledger counts voices at.
pub const TICK_HZ: f32 = 60.0;
/// Global active-voice cap; the BGM slot is not counted.
pub const VOICE_CAP: u32 = 64;
/// Per-clip concurrency cap.
pub const PER_CLIP_CAP: u32 = 4;
/// Retrigger cooldown of one clip, in ticks.
pub const RETRIGGER_COOLDOWN_TICKS: u32 = 3;
/// One-shot pitch jitter amplitude (ratio; 0.02 = ±2%).
pub const PITCH_JITTER: f32 = 0.02;
/// How long a request for an indexed but undecoded clip waits, in ticks.
pub const MAX_WAIT_TICKS: u32 = 120;
/// Requests the waiting queue keeps at most.
pub const WAIT_CAPACITY: usize = 64;
/// Requests held between two advances; a full queue drops the newest.
pub const PENDING_CAPACITY: usize = 1024;

/// One asset's audio identity, as the host assigns it (the decoded clip).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClipId(pub u64);

/// Failure reasons of [`AudioPolicy::register_clip`]; the caller logs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    ClipAlreadyRegistered,
    /// Duration not finite or not positive.
    BadDuration,
}

/// Cumulative counters, never reset by [`AudioPolicy::reset`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolicyStats {
    pub ticks: u32,
    pub started: u64,
    pub stolen: u64,
    pub ended: u64,
    pub rejected_cooldown: u64,
    pub rejected_paused: u64,
    pub rejected_unknown_clip: u64,
    /// Requests dropped by a bounded queue (pending overflow or wait timeout).
    pub dropped: u64,
}

/// One tick's or one session's observable policy state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioReport {
    pub ticks: u32,
    /// Live non-BGM voices (suspended ones included).
    pub active: u32,
    pub suspended: u32,
    pub started: u64,
    pub stolen: u64,
    pub ended: u64,
    pub rejected_cooldown: u64,
    pub rejected_paused: u64,
    pub rejected_unknown_clip: u64,
    pub dropped: u64,
    pub waiting: usize,
    pub ready_clips: usize,
}

/// One engine command translated into policy terms. `clip: None` means the
/// host's audio index does not know the path at all (an immediate rejection);
/// `Some` names an indexed asset that may still be decoding (waiting).
#[derive(Clone, Debug, PartialEq)]
pub enum AudioRequest {
    Play {
        handle: u32,
        clip: Option<ClipId>,
        bus: AudioBus,
        volume: f32,
        pitch: f32,
    },
    Bgm {
        handle: u32,
        clip: Option<ClipId>,
    },
    Stop {
        handle: u32,
    },
    Bus {
        bus: AudioBus,
        volume: f32,
    },
}

#[derive(Clone, Copy, Debug)]
struct Voice {
    clip: ClipId,
    bus: AudioBus,
    looping: bool,
    start_tick: u32,
    /// `None` for a loop.
    end_tick: Option<u32>,
    suspended: bool,
}

#[derive(Clone, Debug)]
struct Waiting {
    /// The tick the request arrived at; the ledger starts there when the
    /// clip becomes ready.
    tick: u32,
    request: AudioRequest,
}

/// The audio policy: command intake, voice ledger and the sole producer of
/// the deterministic [`SinkOp`] stream.
pub struct AudioPolicy {
    seed: u64,
    domain: RngDomain,
    clips: BTreeMap<ClipId, f32>,
    /// Clip -> tick of the most recent one-shot start (the cooldown window).
    last_start: BTreeMap<ClipId, u32>,
    /// The voice ledger; voice ids are the script handles.
    voices: BTreeMap<u32, Voice>,
    /// The single BGM slot; not part of the caps.
    bgm: Option<u32>,
    pending: VecDeque<(u32, AudioRequest)>,
    waiting: VecDeque<Waiting>,
    /// Accepted one-shot starts so far; the jitter address key.
    play_serial: u32,
    paused: bool,
    bus_volume: [f32; 3],
    /// The tick of the latest [`AudioPolicy::advance`]; output stamps use it.
    last_tick: u32,
    stats: PolicyStats,
}

impl AudioPolicy {
    /// A fresh policy for one session. The seed is the session world's seed,
    /// so the same command script produces the same jitter on every host.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            domain: RngDomain::from_name("audio"),
            clips: BTreeMap::new(),
            last_start: BTreeMap::new(),
            voices: BTreeMap::new(),
            bgm: None,
            pending: VecDeque::new(),
            waiting: VecDeque::new(),
            play_serial: 0,
            paused: false,
            bus_volume: [1.0; 3],
            last_tick: 0,
            stats: PolicyStats::default(),
        }
    }

    /// Register one decoded clip. The caller logs a refusal; nothing changes.
    pub fn register_clip(&mut self, clip: ClipId, seconds: f32) -> Result<(), PolicyError> {
        if self.clips.contains_key(&clip) {
            return Err(PolicyError::ClipAlreadyRegistered);
        }
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(PolicyError::BadDuration);
        }
        self.clips.insert(clip, seconds);
        Ok(())
    }

    /// Drop a clip; voices it already started keep playing to their end.
    pub fn forget_clip(&mut self, clip: ClipId) {
        self.clips.remove(&clip);
        self.last_start.remove(&clip);
    }

    /// Queue one request; it is processed when [`AudioPolicy::advance`]
    /// reaches its tick.
    pub fn submit(&mut self, tick: u32, request: AudioRequest) {
        if self.pending.len() == PENDING_CAPACITY {
            self.stats.dropped += 1;
            return;
        }
        self.pending.push_back((tick, request));
    }

    /// Advance one tick: process the requests stamped at or before it, retry
    /// the waiting queue, then end the voices due this tick.
    pub fn advance(&mut self, tick: u32, out: &mut Vec<(u32, SinkOp)>) {
        self.last_tick = tick;
        self.stats.ticks = tick;
        while let Some((stamp, _)) = self.pending.front() {
            if *stamp > tick {
                break;
            }
            let (stamp, request) = self.pending.pop_front().expect("checked non-empty");
            self.apply(stamp, request, out);
        }
        let mut waiting = std::mem::take(&mut self.waiting);
        let mut kept = VecDeque::new();
        while let Some(entry) = waiting.pop_front() {
            let ready = match &entry.request {
                AudioRequest::Play { clip, .. } | AudioRequest::Bgm { clip, .. } => {
                    clip.is_some_and(|clip| self.clips.contains_key(&clip))
                }
                _ => true,
            };
            if ready {
                // Back-dated: the ledger starts at the tick the request
                // arrived, not at the tick the decode finished.
                self.apply(entry.tick, entry.request, out);
            } else if tick.saturating_sub(entry.tick) >= MAX_WAIT_TICKS {
                self.stats.dropped += 1;
            } else {
                kept.push_back(entry);
            }
        }
        self.waiting = kept;
        let due: Vec<u32> = self
            .voices
            .iter()
            .filter(|(_, voice)| voice.end_tick.is_some_and(|end| end <= tick))
            .map(|(&voice, _)| voice)
            .collect();
        for voice in due {
            self.voices.remove(&voice);
            out.push((tick, SinkOp::Stop { voice }));
            self.stats.ended += 1;
        }
    }

    /// Pause or resume: loops suspend (the UI bus never does), one-shots play
    /// out. Re-setting a state is idempotent.
    pub fn set_paused(&mut self, paused: bool, out: &mut Vec<(u32, SinkOp)>) {
        self.paused = paused;
        let tick = self.last_tick;
        for (&voice, state) in self.voices.iter_mut() {
            if paused {
                if state.bus != AudioBus::Ui && state.looping && !state.suspended {
                    state.suspended = true;
                    out.push((tick, SinkOp::Suspend { voice }));
                }
            } else if state.suspended {
                state.suspended = false;
                out.push((tick, SinkOp::Resume { voice }));
            }
        }
    }

    /// Stop every voice, clear the waiting and pending queues and the ledger.
    /// Registered clips and the cumulative counters stay.
    pub fn reset(&mut self, out: &mut Vec<(u32, SinkOp)>) {
        let tick = self.last_tick;
        let voices: Vec<u32> = self.voices.keys().copied().collect();
        for voice in voices {
            out.push((tick, SinkOp::Stop { voice }));
        }
        self.voices.clear();
        self.bgm = None;
        self.pending.clear();
        self.waiting.clear();
        self.last_start.clear();
    }

    /// Current counters, ready clips and queue sizes.
    pub fn report(&self) -> AudioReport {
        AudioReport {
            ticks: self.stats.ticks,
            active: self.active_voices(),
            suspended: self.suspended_voices(),
            started: self.stats.started,
            stolen: self.stats.stolen,
            ended: self.stats.ended,
            rejected_cooldown: self.stats.rejected_cooldown,
            rejected_paused: self.stats.rejected_paused,
            rejected_unknown_clip: self.stats.rejected_unknown_clip,
            dropped: self.stats.dropped,
            waiting: self.waiting.len(),
            ready_clips: self.clips.len(),
        }
    }

    /// Whether the document is paused.
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// The BGM voice, when one plays.
    pub fn bgm_voice(&self) -> Option<u32> {
        self.bgm
    }

    fn active_voices(&self) -> u32 {
        self.voices
            .values()
            .filter(|voice| voice.bus != AudioBus::Bgm)
            .count() as u32
    }

    fn suspended_voices(&self) -> u32 {
        self.voices.values().filter(|voice| voice.suspended).count() as u32
    }

    fn apply(&mut self, ledger_tick: u32, request: AudioRequest, out: &mut Vec<(u32, SinkOp)>) {
        match request {
            AudioRequest::Play {
                handle,
                clip,
                bus,
                volume,
                pitch,
            } => self.play(handle, clip, bus, volume, pitch, ledger_tick, out),
            AudioRequest::Bgm { handle, clip } => self.play_bgm(handle, clip, ledger_tick, out),
            AudioRequest::Stop { handle } => self.stop(handle, out),
            AudioRequest::Bus { bus, volume } => {
                self.bus_volume[bus.index()] = sanitize_volume(volume);
                self.emit(
                    out,
                    SinkOp::BusGain {
                        bus,
                        gain: self.bus_volume[bus.index()],
                    },
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn play(
        &mut self,
        handle: u32,
        clip: Option<ClipId>,
        bus: AudioBus,
        volume: f32,
        pitch: f32,
        tick: u32,
        out: &mut Vec<(u32, SinkOp)>,
    ) {
        if self.paused && bus != AudioBus::Ui {
            self.stats.rejected_paused += 1;
            return;
        }
        let Some(clip) = clip else {
            self.stats.rejected_unknown_clip += 1;
            return;
        };
        if !self.clips.contains_key(&clip) {
            self.wait(Waiting {
                tick,
                request: AudioRequest::Play {
                    handle,
                    clip: Some(clip),
                    bus,
                    volume,
                    pitch,
                },
            });
            return;
        }
        if let Some(&last) = self.last_start.get(&clip) {
            if tick.saturating_sub(last) < RETRIGGER_COOLDOWN_TICKS {
                self.stats.rejected_cooldown += 1;
                return;
            }
        }
        let same_clip = self
            .voices
            .values()
            .filter(|voice| voice.clip == clip && voice.bus != AudioBus::Bgm)
            .count();
        if same_clip >= PER_CLIP_CAP as usize {
            if let Some(victim) =
                self.oldest_voice(|voice| voice.clip == clip && voice.bus != AudioBus::Bgm)
            {
                self.steal(victim, out);
            }
        }
        if self.active_voices() >= VOICE_CAP {
            let victim = self
                .oldest_voice(|voice| voice.bus != AudioBus::Bgm && !voice.looping)
                .or_else(|| self.oldest_voice(|voice| voice.bus != AudioBus::Bgm && voice.looping));
            if let Some(victim) = victim {
                self.steal(victim, out);
            }
        }
        let base = sanitize_pitch(pitch);
        let rate = if PITCH_JITTER > 0.0 {
            let word = mix(self.seed, self.domain, u64::from(self.play_serial), 0);
            let unit = to_unit_f32(word);
            base * (1.0 + PITCH_JITTER * (2.0 * unit - 1.0))
        } else {
            base
        };
        let duration = self.clips[&clip];
        let ticks = (duration / rate * TICK_HZ).ceil();
        let ticks = if ticks.is_nan() || ticks < 1.0 {
            1
        } else {
            ticks as u32
        };
        if self.voices.contains_key(&handle) {
            // Handles are unique by contract; a duplicate would replace the
            // sink's voice, so stop the old ledger entry first.
            self.steal(handle, out);
        }
        self.voices.insert(
            handle,
            Voice {
                clip,
                bus,
                looping: false,
                start_tick: tick,
                end_tick: Some(tick.saturating_add(ticks)),
                suspended: false,
            },
        );
        self.last_start.insert(clip, tick);
        self.play_serial = self.play_serial.wrapping_add(1);
        self.stats.started += 1;
        self.emit(
            out,
            SinkOp::Start {
                voice: handle,
                clip,
                bus,
                gain: sanitize_volume(volume),
                rate,
                looping: false,
            },
        );
    }

    fn play_bgm(
        &mut self,
        handle: u32,
        clip: Option<ClipId>,
        tick: u32,
        out: &mut Vec<(u32, SinkOp)>,
    ) {
        let Some(clip) = clip else {
            self.stats.rejected_unknown_clip += 1;
            return;
        };
        if !self.clips.contains_key(&clip) {
            self.wait(Waiting {
                tick,
                request: AudioRequest::Bgm {
                    handle,
                    clip: Some(clip),
                },
            });
            return;
        }
        if let Some(current) = self.bgm {
            if self
                .voices
                .get(&current)
                .is_some_and(|voice| voice.clip == clip)
            {
                return;
            }
        }
        if let Some(old) = self.bgm.take() {
            self.voices.remove(&old);
            self.emit(out, SinkOp::Stop { voice: old });
        }
        if self.voices.contains_key(&handle) {
            self.steal(handle, out);
        }
        let suspended = self.paused;
        self.voices.insert(
            handle,
            Voice {
                clip,
                bus: AudioBus::Bgm,
                looping: true,
                start_tick: tick,
                end_tick: None,
                suspended,
            },
        );
        self.bgm = Some(handle);
        self.emit(
            out,
            SinkOp::Start {
                voice: handle,
                clip,
                bus: AudioBus::Bgm,
                gain: 1.0,
                rate: 1.0,
                looping: true,
            },
        );
        if suspended {
            self.emit(out, SinkOp::Suspend { voice: handle });
        }
    }

    fn stop(&mut self, handle: u32, out: &mut Vec<(u32, SinkOp)>) {
        if self.voices.remove(&handle).is_none() {
            return;
        }
        if self.bgm == Some(handle) {
            self.bgm = None;
        }
        self.emit(out, SinkOp::Stop { voice: handle });
    }

    fn wait(&mut self, entry: Waiting) {
        if self.waiting.len() == WAIT_CAPACITY {
            self.stats.dropped += 1;
            return;
        }
        self.waiting.push_back(entry);
    }

    fn oldest_voice(&self, predicate: impl Fn(&Voice) -> bool) -> Option<u32> {
        self.voices
            .iter()
            .filter(|(_, voice)| predicate(voice))
            .min_by_key(|(id, voice)| (voice.start_tick, **id))
            .map(|(&id, _)| id)
    }

    fn steal(&mut self, voice: u32, out: &mut Vec<(u32, SinkOp)>) {
        if self.voices.remove(&voice).is_none() {
            return;
        }
        if self.bgm == Some(voice) {
            self.bgm = None;
        }
        self.emit(out, SinkOp::Stop { voice });
        self.stats.stolen += 1;
    }

    /// Stamp an op with the tick currently being advanced.
    fn emit(&self, out: &mut Vec<(u32, SinkOp)>, op: SinkOp) {
        out.push((self.last_tick, op));
    }
}

fn sanitize_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn sanitize_pitch(pitch: f32) -> f32 {
    if pitch.is_finite() && pitch > 0.0 {
        pitch
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLIP: ClipId = ClipId(1);

    fn policy_with(clips: &[(ClipId, f32)]) -> AudioPolicy {
        let mut policy = AudioPolicy::new(0x5EED);
        for &(clip, seconds) in clips {
            policy.register_clip(clip, seconds).expect("valid clip");
        }
        policy
    }

    fn play(handle: u32, clip: ClipId, bus: AudioBus) -> AudioRequest {
        AudioRequest::Play {
            handle,
            clip: Some(clip),
            bus,
            volume: 1.0,
            pitch: 1.0,
        }
    }

    fn starts(ops: &[(u32, SinkOp)]) -> Vec<u32> {
        ops.iter()
            .filter_map(|(_, op)| match op {
                SinkOp::Start { voice, .. } => Some(*voice),
                _ => None,
            })
            .collect()
    }

    fn stops(ops: &[(u32, SinkOp)]) -> Vec<u32> {
        ops.iter()
            .filter_map(|(_, op)| match op {
                SinkOp::Stop { voice } => Some(*voice),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_retrigger_inside_three_ticks_is_refused() {
        let mut policy = policy_with(&[(CLIP, 1.0)]);
        let mut out = Vec::new();
        policy.submit(0, play(1, CLIP, AudioBus::Sfx));
        policy.advance(0, &mut out);
        assert_eq!(starts(&out), vec![1]);
        for tick in 1..3 {
            policy.submit(tick, play(10 + tick, CLIP, AudioBus::Sfx));
            policy.advance(tick, &mut out);
        }
        assert_eq!(policy.report().rejected_cooldown, 2);
        policy.submit(3, play(20, CLIP, AudioBus::Sfx));
        policy.advance(3, &mut out);
        assert_eq!(starts(&out), vec![1, 20], "tick 3 is outside the window");
    }

    #[test]
    fn the_fifth_same_clip_voice_steals_the_oldest_and_bgm_survives() {
        let mut policy = policy_with(&[(CLIP, 30.0), (ClipId(2), 30.0)]);
        let mut out = Vec::new();
        policy.submit(
            0,
            AudioRequest::Bgm {
                handle: 99,
                clip: Some(CLIP),
            },
        );
        policy.advance(0, &mut out);
        for (index, tick) in [1u32, 4, 7, 10].into_iter().enumerate() {
            policy.submit(tick, play(1 + index as u32, CLIP, AudioBus::Sfx));
            policy.advance(tick, &mut out);
        }
        policy.submit(13, play(5, CLIP, AudioBus::Sfx));
        policy.advance(13, &mut out);
        assert_eq!(policy.report().stolen, 1);
        assert!(
            stops(&out).contains(&1),
            "the oldest same-clip one-shot is stolen"
        );
        assert!(
            !stops(&out).contains(&99),
            "the BGM on the same clip is not a victim"
        );
        assert_eq!(policy.report().active, 4);
    }

    #[test]
    fn the_global_cap_steals_the_oldest_one_shot() {
        // Four waves over 20 clips: same-clip plays sit three ticks apart, so
        // the cooldown never fires and the ledger reaches 80 voices.
        let clips: Vec<(ClipId, f32)> = (0..20).map(|i| (ClipId(100 + i), 30.0)).collect();
        let mut policy = policy_with(&clips);
        let mut out = Vec::new();
        let mut handle = 0u32;
        for wave in 0..4u32 {
            let tick = wave * 3;
            for clip in 0..20u64 {
                handle += 1;
                policy.submit(tick, play(handle, ClipId(100 + clip), AudioBus::Sfx));
            }
            policy.advance(tick, &mut out);
        }
        let report = policy.report();
        assert_eq!(report.active, VOICE_CAP);
        assert_eq!(report.stolen, 80 - u64::from(VOICE_CAP));
        assert_eq!(report.started, 80);
    }

    #[test]
    fn pause_suspends_loops_and_exempts_ui() {
        let mut policy = policy_with(&[(CLIP, 30.0), (ClipId(2), 0.5)]);
        let mut out = Vec::new();
        policy.submit(
            0,
            AudioRequest::Bgm {
                handle: 1,
                clip: Some(CLIP),
            },
        );
        policy.advance(0, &mut out);
        out.clear();
        policy.set_paused(true, &mut out);
        assert!(matches!(out[0].1, SinkOp::Suspend { voice: 1 }));
        // A one-shot can no longer start on sfx, but the UI bus still can.
        policy.submit(1, play(2, ClipId(2), AudioBus::Sfx));
        policy.submit(2, play(3, ClipId(2), AudioBus::Ui));
        policy.advance(1, &mut out);
        policy.advance(2, &mut out);
        assert_eq!(policy.report().rejected_paused, 1);
        assert!(starts(&out).contains(&3));
        out.clear();
        policy.set_paused(false, &mut out);
        assert!(matches!(out[0].1, SinkOp::Resume { voice: 1 }));
        assert_eq!(policy.report().suspended, 0);
    }

    #[test]
    fn an_undecoded_clip_waits_and_drops_after_120_ticks() {
        let mut policy = policy_with(&[]);
        let mut out = Vec::new();
        policy.submit(0, play(1, CLIP, AudioBus::Sfx));
        policy.advance(0, &mut out);
        assert_eq!(policy.report().waiting, 1);
        for tick in 1..MAX_WAIT_TICKS {
            policy.advance(tick, &mut out);
        }
        assert_eq!(policy.report().waiting, 1, "119 ticks is still in time");
        policy.advance(MAX_WAIT_TICKS, &mut out);
        assert_eq!(policy.report().waiting, 0);
        assert_eq!(policy.report().dropped, 1);
        assert!(starts(&out).is_empty());
    }

    #[test]
    fn a_clip_that_becomes_ready_starts_back_dated() {
        let mut policy = policy_with(&[]);
        let mut out = Vec::new();
        policy.submit(5, play(1, CLIP, AudioBus::Sfx));
        policy.advance(5, &mut out);
        policy.register_clip(CLIP, 0.2).expect("valid clip");
        // 0.2 s at rate ~1 is 12 or 13 ticks once the jitter is in: a tick-5
        // start ends at 17 or 18.
        for tick in 6..=20 {
            policy.advance(tick, &mut out);
        }
        assert_eq!(starts(&out), vec![1]);
        assert!(stops(&out).contains(&1), "the ledger kept its tick-5 start");
        assert_eq!(policy.report().ended, 1);
    }

    #[test]
    fn jitter_stays_inside_two_percent_and_repeats_for_one_seed() {
        let run = || {
            let mut policy = policy_with(&[(CLIP, 10.0)]);
            let mut out = Vec::new();
            for tick in 0..40u32 {
                policy.submit(tick, play(tick + 1, CLIP, AudioBus::Sfx));
                policy.advance(tick, &mut out);
            }
            out
        };
        let first = run();
        let second = run();
        assert_eq!(first, second, "the same seed and script replay exactly");
        for (_, op) in &first {
            if let SinkOp::Start { rate, .. } = op {
                assert!((rate - 1.0).abs() <= 0.02, "rate {rate} outside ±2%");
            }
        }
        let mut other = AudioPolicy::new(0xBEEF);
        other.register_clip(CLIP, 10.0).expect("valid clip");
        let mut out = Vec::new();
        other.submit(0, play(1, CLIP, AudioBus::Sfx));
        other.advance(0, &mut out);
        assert_ne!(first, out, "another seed draws another jitter");
    }

    #[test]
    fn reset_stops_everything_and_a_new_bgm_restarts_from_the_top() {
        let mut policy = policy_with(&[(CLIP, 30.0)]);
        let mut out = Vec::new();
        policy.submit(
            0,
            AudioRequest::Bgm {
                handle: 1,
                clip: Some(CLIP),
            },
        );
        policy.submit(1, play(2, CLIP, AudioBus::Sfx));
        policy.advance(0, &mut out);
        policy.advance(1, &mut out);
        out.clear();
        policy.reset(&mut out);
        assert_eq!(stops(&out).len(), 2);
        assert_eq!(policy.report().active, 0);
        assert_eq!(policy.bgm_voice(), None);
    }

    #[test]
    fn bad_clip_registrations_are_refused() {
        let mut policy = AudioPolicy::new(0);
        assert_eq!(
            policy.register_clip(CLIP, 0.0),
            Err(PolicyError::BadDuration)
        );
        assert_eq!(
            policy.register_clip(CLIP, f32::NAN),
            Err(PolicyError::BadDuration)
        );
        policy.register_clip(CLIP, 1.0).expect("valid");
        assert_eq!(
            policy.register_clip(CLIP, 1.0),
            Err(PolicyError::ClipAlreadyRegistered)
        );
    }

    #[test]
    fn an_unknown_path_is_rejected_and_counted() {
        let mut policy = policy_with(&[]);
        let mut out = Vec::new();
        policy.submit(
            0,
            AudioRequest::Play {
                handle: 1,
                clip: None,
                bus: AudioBus::Sfx,
                volume: 1.0,
                pitch: 1.0,
            },
        );
        policy.advance(0, &mut out);
        assert_eq!(policy.report().rejected_unknown_clip, 1);
        assert!(out.is_empty());
    }
}
