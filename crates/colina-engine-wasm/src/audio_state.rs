//! Host-owned audio: the project index, the decoded clips and one session's
//! policy.
//!
//! The index maps a project-relative path to a clip id derived from the
//! asset's GUID; a decoded clip stores its duration for the policy ledger.
//! The policy exists exactly while a play session runs. Everything here is
//! display data: no clip, command or voice ever enters a world, a save or the
//! state digest.

use std::collections::{BTreeMap, BTreeSet};

use colina_audio::{AudioPolicy, AudioReport, AudioRequest, AudioSink, ClipId, SinkOp};
use colina_engine::{AssetGuid, AudioCommand, EngineWorld};

/// The clip id one GUID names: the low 64 bits of the UUID.
pub fn clip_of_guid(guid: AssetGuid) -> ClipId {
    ClipId(guid.0.as_u128() as u64)
}

/// Longest decoded clip the host accepts, in seconds.
pub const MAX_CLIP_SECONDS: f32 = 600.0;
/// Encoded audio bytes the whole project may hold.
pub const MAX_PROJECT_AUDIO_BYTES: u64 = 32 * 1024 * 1024;

/// Host-owned audio state.
pub struct AudioState {
    /// Project-relative path -> clip.
    index: BTreeMap<String, ClipId>,
    /// GUID -> clip (the load side of the same index).
    by_guid: BTreeMap<AssetGuid, ClipId>,
    /// Decoded (or silent-fallback) clip -> duration in seconds.
    decoded: BTreeMap<ClipId, f32>,
    /// Encoded bytes accepted per clip (the project cap counts these).
    encoded: BTreeMap<ClipId, u64>,
    /// `Some` exactly while a play session runs.
    policy: Option<AudioPolicy>,
    /// The tick of the latest policy advance.
    last_tick: u32,
    /// Clips whose decode is in flight.
    pending: BTreeSet<ClipId>,
    /// Commands the engine queue dropped since the host started.
    pub queue_dropped: u64,
    /// Clip decodes that failed since the host started.
    pub decode_failed: u64,
}

impl Default for AudioState {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioState {
    pub fn new() -> Self {
        Self {
            index: BTreeMap::new(),
            by_guid: BTreeMap::new(),
            decoded: BTreeMap::new(),
            encoded: BTreeMap::new(),
            policy: None,
            last_tick: 0,
            pending: BTreeSet::new(),
            queue_dropped: 0,
            decode_failed: 0,
        }
    }

    /// Replace the audio index from a JSON list of `{guid, path}` rows. A row
    /// that is not an object with two strings is skipped and reported; the
    /// whole call never fails. A clip no longer referenced is forgotten.
    pub fn set_index(&mut self, entries_json: &str) -> String {
        let rows: Vec<serde_json::Value> = match serde_json::from_str(entries_json) {
            Ok(rows) => rows,
            Err(error) => {
                return serde_json::json!({
                    "paths": self.index.len(),
                    "errors": [format!("audio index: {error}")],
                })
                .to_string();
            }
        };
        let mut index = BTreeMap::new();
        let mut by_guid = BTreeMap::new();
        let mut errors = Vec::new();
        for row in rows {
            let Some(object) = row.as_object() else {
                errors.push("audio index: a row is not an object".to_owned());
                continue;
            };
            let guid_text = object.get("guid").and_then(|value| value.as_str());
            let path = object.get("path").and_then(|value| value.as_str());
            let (Some(guid_text), Some(path)) = (guid_text, path) else {
                errors.push("audio index: a row needs string guid and path fields".to_owned());
                continue;
            };
            let guid = match AssetGuid::parse(guid_text) {
                Ok(guid) => guid,
                Err(error) => {
                    errors.push(format!("audio index: bad guid \"{guid_text}\": {error}"));
                    continue;
                }
            };
            let clip = clip_of_guid(guid);
            if index.insert(path.to_owned(), clip).is_some() {
                errors.push(format!("audio index: duplicate path \"{path}\""));
            }
            by_guid.insert(guid, clip);
        }
        let live: BTreeSet<ClipId> = index.values().copied().collect();
        let gone: Vec<ClipId> = self
            .decoded
            .keys()
            .copied()
            .filter(|clip| !live.contains(clip))
            .collect();
        for clip in gone {
            self.decoded.remove(&clip);
            self.encoded.remove(&clip);
            if let Some(policy) = &mut self.policy {
                policy.forget_clip(clip);
            }
        }
        self.index = index;
        self.by_guid = by_guid;
        serde_json::json!({
            "paths": self.index.len(),
            "errors": errors,
        })
        .to_string()
    }

    /// The clip an indexed project path names.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn clip_for_path(&self, path: &str) -> Option<ClipId> {
        self.index.get(path).copied()
    }

    /// The clip a GUID names when the index contains it.
    pub fn clip_for_guid(&self, guid: &str) -> Option<ClipId> {
        AssetGuid::parse(guid)
            .ok()
            .and_then(|guid| self.by_guid.get(&guid).copied())
    }

    /// Note a decode started; it ends in [`register_decoded`](Self::register_decoded)
    /// or [`decode_failed`](Self::decode_failed).
    pub fn note_decode_started(&mut self, clip: ClipId) {
        self.pending.insert(clip);
    }

    /// Count one clip's encoded bytes against the project cap; `Err` means the
    /// clip must not be decoded (the caller logs one line and skips it).
    pub fn reserve_encoded(&mut self, clip: ClipId, bytes: usize) -> Result<(), String> {
        let previous = self.encoded.get(&clip).copied().unwrap_or(0);
        let used: u64 = self.encoded.values().copied().sum();
        let next = used - previous + bytes as u64;
        if next > MAX_PROJECT_AUDIO_BYTES {
            return Err(format!(
                "the project audio would hold {next} bytes (limit {MAX_PROJECT_AUDIO_BYTES})"
            ));
        }
        self.encoded.insert(clip, bytes as u64);
        Ok(())
    }

    /// A decoded clip: store its duration and make it visible to the running
    /// session's policy (waiting requests start on the next advance). `Err`
    /// means the clip was discarded and the caller logs the reason.
    pub fn register_decoded(&mut self, clip: ClipId, seconds: f32) -> Result<(), String> {
        self.pending.remove(&clip);
        if !seconds.is_finite() || seconds <= 0.0 {
            self.encoded.remove(&clip);
            self.decode_failed += 1;
            return Err("the clip has no usable duration".to_owned());
        }
        if seconds > MAX_CLIP_SECONDS {
            self.encoded.remove(&clip);
            self.decode_failed += 1;
            return Err(format!(
                "the clip is {seconds:.1} s long (limit {MAX_CLIP_SECONDS} s)"
            ));
        }
        self.decoded.insert(clip, seconds);
        if let Some(policy) = &mut self.policy {
            // A changed file keeps its clip id: re-register with the new
            // duration (voices already playing hold their old buffer).
            policy.forget_clip(clip);
            let _ = policy.register_clip(clip, seconds);
        }
        Ok(())
    }

    /// A clip whose bytes did not decode: count it and release its bytes.
    pub fn decode_failed(&mut self, clip: ClipId) {
        self.pending.remove(&clip);
        self.encoded.remove(&clip);
        self.decode_failed += 1;
    }

    /// The number of index rows, decoded clips and decodes in flight.
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.index.len(), self.decoded.len(), self.pending.len())
    }

    /// Start one session: a fresh policy over the decoded clips.
    pub fn begin_session(&mut self, seed: u64, tick: u32) {
        let mut policy = AudioPolicy::new(seed);
        for (&clip, &seconds) in &self.decoded {
            let _ = policy.register_clip(clip, seconds);
        }
        self.policy = Some(policy);
        self.last_tick = tick;
    }

    /// End the session: every voice stops and the ledger clears. Registered
    /// clips and the counters stay.
    pub fn end_session(&mut self, sink: &mut dyn AudioSink) {
        if let Some(mut policy) = self.policy.take() {
            let mut ops = Vec::new();
            policy.reset(&mut ops);
            apply_ops(sink, ops);
        }
    }

    /// A loaded save replaces the script context: stop everything and anchor
    /// the ledger at the loaded world's tick.
    pub fn reload_session(&mut self, sink: &mut dyn AudioSink, tick: u32) {
        if let Some(policy) = &mut self.policy {
            let mut ops = Vec::new();
            policy.reset(&mut ops);
            apply_ops(sink, ops);
        }
        self.last_tick = tick;
    }

    /// Pause or resume the running session (loops suspend; UI stays audible).
    pub fn set_paused(&mut self, paused: bool, sink: &mut dyn AudioSink) {
        if let Some(policy) = &mut self.policy {
            let mut ops = Vec::new();
            policy.set_paused(paused, &mut ops);
            apply_ops(sink, ops);
        }
    }

    /// One host frame: take the commands the ticks queued, map each path to
    /// the index, then advance the policy one tick at a time up to the
    /// world's current tick, applying every op in order.
    pub fn frame(&mut self, world: &mut EngineWorld, sink: &mut dyn AudioSink) {
        let index = &self.index;
        let Some(policy) = self.policy.as_mut() else {
            return;
        };
        let (commands, dropped) = world.take_audio_commands();
        self.queue_dropped += dropped;
        for command in commands {
            let (tick, request) = translate(command, index);
            policy.submit(tick, request);
        }
        let tick = world.sim_tick().tick;
        if tick > self.last_tick {
            let mut ops = Vec::new();
            for step in self.last_tick.saturating_add(1)..=tick {
                policy.advance(step, &mut ops);
                for (_, op) in ops.drain(..) {
                    sink.apply(&op);
                }
            }
            self.last_tick = tick;
        }
    }

    /// The session report; outside a session every session counter is zero.
    pub fn report(&self, sink: &dyn AudioSink) -> String {
        let policy = self.policy.as_ref().map(AudioPolicy::report);
        let report = policy.unwrap_or_default();
        let (paths, ready, pending) = self.counts();
        serde_json::json!({
            "context": match sink.context() {
                colina_audio::SinkContext::Running => "running",
                colina_audio::SinkContext::Suspended => "suspended",
                colina_audio::SinkContext::Silent => "silent",
            },
            "session": self.policy.is_some(),
            "paths": paths,
            "ready_clips": ready,
            "pending_decodes": pending,
            "decode_failed": self.decode_failed,
            "queue_dropped": self.queue_dropped,
            "ticks": report.ticks,
            "active": report.active,
            "suspended": report.suspended,
            "started": report.started,
            "stolen": report.stolen,
            "ended": report.ended,
            "rejected_cooldown": report.rejected_cooldown,
            "rejected_paused": report.rejected_paused,
            "rejected_unknown": report.rejected_unknown_clip,
            "dropped": report.dropped,
            "waiting": report.waiting,
        })
        .to_string()
    }

    /// The running session's policy report, for tests and native hosts.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn session_report(&self) -> AudioReport {
        self.policy
            .as_ref()
            .map(AudioPolicy::report)
            .unwrap_or_default()
    }
}

fn translate(command: AudioCommand, index: &BTreeMap<String, ClipId>) -> (u32, AudioRequest) {
    match command {
        AudioCommand::Play {
            handle,
            tick,
            path,
            bus,
            volume,
            pitch,
        } => (
            tick,
            AudioRequest::Play {
                handle,
                clip: index.get(path.as_ref()).copied(),
                bus,
                volume,
                pitch,
            },
        ),
        AudioCommand::Bgm { handle, tick, path } => (
            tick,
            AudioRequest::Bgm {
                handle,
                clip: index.get(path.as_ref()).copied(),
            },
        ),
        AudioCommand::Stop { tick, handle } => (tick, AudioRequest::Stop { handle }),
        AudioCommand::Bus { tick, bus, volume } => (tick, AudioRequest::Bus { bus, volume }),
    }
}

fn apply_ops(sink: &mut dyn AudioSink, ops: Vec<(u32, SinkOp)>) {
    for (_, op) in ops {
        sink.apply(&op);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_audio::SilentSink;
    use colina_engine::{AudioBus, AudioPlayOptions, ScriptApi};

    const GUID_A: &str = "0193c0de-0000-7000-8000-0000000000aa";
    const GUID_B: &str = "0193c0de-0000-7000-8000-0000000000bb";

    fn index_json() -> String {
        format!(
            r#"[{{"guid":"{GUID_A}","path":"assets/audio/pickup.wav"}},
                {{"guid":"{GUID_B}","path":"assets/audio/bgm.ogg"}}]"#
        )
    }

    fn state() -> AudioState {
        let mut state = AudioState::new();
        state.set_index(&index_json());
        state
    }

    #[test]
    fn the_index_maps_paths_and_guids_to_one_clip() {
        let state = state();
        assert_eq!(state.counts().0, 2);
        let from_path = state
            .clip_for_path("assets/audio/pickup.wav")
            .expect("indexed");
        let from_guid = state.clip_for_guid(GUID_A).expect("indexed");
        assert_eq!(from_path, from_guid);
        assert!(state.clip_for_path("missing.wav").is_none());
        assert!(state.clip_for_guid("not a guid").is_none());
    }

    #[test]
    fn a_clip_over_ten_minutes_or_past_the_project_byte_cap_is_discarded() {
        let mut state = state();
        let a = state.clip_for_guid(GUID_A).expect("indexed");
        let b = state.clip_for_guid(GUID_B).expect("indexed");
        assert!(state.register_decoded(a, MAX_CLIP_SECONDS + 1.0).is_err());
        assert_eq!(state.decode_failed, 1);
        assert_eq!(state.counts().1, 0, "the long clip stays out of the table");
        assert!(state.reserve_encoded(a, 24 * 1024 * 1024).is_ok());
        assert!(
            state.reserve_encoded(b, 9 * 1024 * 1024).is_err(),
            "the project cap is 32 MiB"
        );
        assert!(state.register_decoded(a, 4.0).is_ok());
        assert_eq!(state.counts().1, 1);
    }

    #[test]
    fn bad_index_rows_are_reported_not_accepted() {
        let mut state = AudioState::new();
        let report = state.set_index(r#"[{"guid":"nope","path":"a.wav"}, 7]"#);
        assert!(report.contains("errors"), "the report names the bad rows");
        assert_eq!(state.counts().0, 0);
    }

    #[test]
    fn a_frame_starts_an_indexed_decoded_clip() {
        let mut state = state();
        let clip = state
            .clip_for_path("assets/audio/pickup.wav")
            .expect("indexed");
        state.register_decoded(clip, 0.2).expect("valid clip");
        let mut world = EngineWorld::new();
        state.begin_session(world.seed(), 0);
        let handle = world.api_audio_play("assets/audio/pickup.wav", None);
        assert!(handle > 0);
        world.tick(1.0 / 60.0);
        let mut sink = SilentSink::new();
        state.frame(&mut world, &mut sink);
        assert_eq!(state.session_report().started, 1);
        assert!(
            sink.ops().iter().any(|op| matches!(
                op,
                SinkOp::Start { voice, .. } if *voice == handle
            )),
            "the sink saw the start"
        );
    }

    #[test]
    fn an_unknown_path_is_rejected_and_an_undecoded_one_waits() {
        let mut state = state();
        let known = state
            .clip_for_path("assets/audio/pickup.wav")
            .expect("indexed");
        let mut world = EngineWorld::new();
        state.begin_session(world.seed(), 0);
        assert!(world.api_audio_play("assets/audio/nope.wav", None) > 0);
        assert!(world.api_audio_play("assets/audio/pickup.wav", None) > 0);
        world.tick(1.0 / 60.0);
        let mut sink = SilentSink::new();
        state.frame(&mut world, &mut sink);
        let report = state.session_report();
        assert_eq!(report.rejected_unknown_clip, 1);
        assert_eq!(report.waiting, 1, "an indexed clip still decoding waits");
        // The decode lands: the waiting request starts on the next advance.
        state.register_decoded(known, 0.3).expect("valid clip");
        world.tick(1.0 / 60.0);
        state.frame(&mut world, &mut sink);
        assert_eq!(state.session_report().waiting, 0);
        assert_eq!(state.session_report().started, 1);
    }

    #[test]
    fn ending_the_session_stops_every_voice() {
        let mut state = state();
        let clip = state
            .clip_for_path("assets/audio/bgm.ogg")
            .expect("indexed");
        state.register_decoded(clip, 4.0).expect("valid clip");
        let mut world = EngineWorld::new();
        state.begin_session(world.seed(), 0);
        assert!(world.api_audio_bgm("assets/audio/bgm.ogg") > 0);
        world.tick(1.0 / 60.0);
        let mut sink = SilentSink::new();
        state.frame(&mut world, &mut sink);
        assert_eq!(
            state.session_report().active,
            0,
            "BGM is not an active voice"
        );
        state.end_session(&mut sink);
        assert!(
            sink.ops()
                .iter()
                .any(|op| matches!(op, SinkOp::Stop { .. })),
            "Stop ends the BGM voice"
        );
        assert_eq!(state.session_report().active, 0);
        assert!(state.policy.is_none(), "the session policy is dropped");
    }

    #[test]
    fn pause_suspends_the_bgm_and_resume_brings_it_back() {
        let mut state = state();
        let clip = state
            .clip_for_path("assets/audio/bgm.ogg")
            .expect("indexed");
        state.register_decoded(clip, 4.0).expect("valid clip");
        let mut world = EngineWorld::new();
        state.begin_session(world.seed(), 0);
        assert!(world.api_audio_bgm("assets/audio/bgm.ogg") > 0);
        world.tick(1.0 / 60.0);
        let mut sink = SilentSink::new();
        state.frame(&mut world, &mut sink);
        state.set_paused(true, &mut sink);
        assert!(matches!(sink.ops().last(), Some(SinkOp::Suspend { .. })));
        state.set_paused(false, &mut sink);
        assert!(matches!(sink.ops().last(), Some(SinkOp::Resume { .. })));
    }

    #[test]
    fn a_script_play_option_bus_is_respected() {
        let mut state = state();
        let clip = state
            .clip_for_path("assets/audio/pickup.wav")
            .expect("indexed");
        state.register_decoded(clip, 2.0).expect("valid clip");
        let mut world = EngineWorld::new();
        state.begin_session(world.seed(), 0);
        let handle = world.api_audio_play(
            "assets/audio/pickup.wav",
            Some(AudioPlayOptions {
                bus: Some("ui".into()),
                ..AudioPlayOptions::default()
            }),
        );
        world.tick(1.0 / 60.0);
        let mut sink = SilentSink::new();
        state.frame(&mut world, &mut sink);
        assert!(sink.ops().iter().any(|op| matches!(
            op,
            SinkOp::Start { voice, bus: AudioBus::Ui, .. } if *voice == handle
        )));
    }
}
