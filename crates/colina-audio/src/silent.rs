//! The thin output contract and the recording silent sink.
//!
//! A sink executes the policy layer's [`SinkOp`] stream in order and reports
//! whether its context is running, suspended or absent. The silent sink keeps
//! every accepted op so tests and the native development shell can observe the
//! stream without an audio device.

use crate::{ClipId, SinkOp};

/// What the sink's audio context is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SinkContext {
    Running,
    Suspended,
    /// No audio device (or no `AudioContext`): ops are accepted and dropped.
    #[default]
    Silent,
}

/// The output side of the policy layer.
pub trait AudioSink {
    fn apply(&mut self, op: &SinkOp);
    fn context(&self) -> SinkContext;

    /// Admit one clip's encoded bytes for decoding; `true` when the sink took
    /// them. A sink with no decoder leaves them and answers `false`, so the
    /// host keeps the clip's timing nominal.
    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        let _ = (clip, bytes);
        false
    }

    /// Every decode that finished since the last call.
    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        Vec::new()
    }
}

/// One finished decode as the frame loop reads it.
pub struct DecodeResult {
    pub clip: ClipId,
    pub seconds: f32,
    pub error: Option<String>,
}

/// A sink that records the ops it received and reports [`SinkContext::Silent`].
#[derive(Default)]
pub struct SilentSink {
    ops: Vec<SinkOp>,
}

impl SilentSink {
    pub fn new() -> Self {
        Self::default()
    }

    /// Every op received so far, in stream order.
    pub fn ops(&self) -> &[SinkOp] {
        &self.ops
    }

    pub fn clear(&mut self) {
        self.ops.clear();
    }
}

impl AudioSink for SilentSink {
    fn apply(&mut self, op: &SinkOp) {
        self.ops.push(op.clone());
    }

    fn context(&self) -> SinkContext {
        SinkContext::Silent
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ClipId;
    use colina_engine::AudioBus;

    #[test]
    fn a_silent_sink_records_the_stream_in_order() {
        let mut sink = SilentSink::new();
        let start = SinkOp::Start {
            voice: 1,
            clip: ClipId(7),
            bus: AudioBus::Sfx,
            gain: 0.5,
            rate: 1.0,
            looping: false,
        };
        sink.apply(&start);
        sink.apply(&SinkOp::Stop { voice: 1 });
        assert_eq!(sink.ops().len(), 2);
        assert_eq!(sink.ops()[0], start);
        assert_eq!(sink.context(), SinkContext::Silent);
        sink.clear();
        assert!(sink.ops().is_empty());
    }

    #[test]
    fn a_silent_sink_takes_no_decodes_and_answers_false() {
        let mut sink = SilentSink::new();
        assert!(!sink.load(ClipId(3), b"\0"));
        assert!(sink.take_decodes().is_empty());
        assert!(sink.ops().is_empty());
    }
}
