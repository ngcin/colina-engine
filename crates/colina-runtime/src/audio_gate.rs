//! Output gate for the native runner: suspends live voices while the window
//! is occluded and resumes them when it shows again, without the policy
//! layer knowing.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use colina_audio::{AudioSink, ClipId, DecodeResult, SinkContext, SinkOp};

/// One voice's state as the gate has seen it in the policy's op stream.
#[derive(Default)]
struct VoiceState {
    policy_paused: bool,
    gate_paused: bool,
}

/// An [`AudioSink`] wrapper with a visibility gate. Closing suspends every
/// live voice the policy has not paused itself; opening resumes exactly the
/// voices the gate suspended that are still live and not policy-paused.
pub(crate) struct GatedSink {
    inner: Box<dyn AudioSink>,
    closed: bool,
    voices: BTreeMap<u32, VoiceState>,
}

impl GatedSink {
    pub(crate) fn new(inner: Box<dyn AudioSink>) -> Self {
        Self {
            inner,
            closed: false,
            voices: BTreeMap::new(),
        }
    }

    /// Close the gate: suspend every live voice not paused by the policy and
    /// remember which ones the gate suspended.
    pub(crate) fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let suspended: Vec<u32> = self
            .voices
            .iter()
            .filter(|(_, state)| !state.policy_paused && !state.gate_paused)
            .map(|(voice, _)| *voice)
            .collect();
        for voice in suspended {
            self.inner.apply(&SinkOp::Suspend { voice });
            if let Some(state) = self.voices.get_mut(&voice) {
                state.gate_paused = true;
            }
        }
    }

    /// Open the gate: resume the voices the gate suspended that are still
    /// live and not paused by the policy, and clear the gate record.
    pub(crate) fn open(&mut self) {
        if !self.closed {
            return;
        }
        self.closed = false;
        let resumed: Vec<u32> = self
            .voices
            .iter()
            .filter(|(_, state)| state.gate_paused && !state.policy_paused)
            .map(|(voice, _)| *voice)
            .collect();
        for voice in resumed {
            self.inner.apply(&SinkOp::Resume { voice });
        }
        for state in self.voices.values_mut() {
            state.gate_paused = false;
        }
    }
}

impl AudioSink for GatedSink {
    fn apply(&mut self, op: &SinkOp) {
        match op {
            SinkOp::Start { voice, .. } => {
                if self.closed {
                    return;
                }
                self.voices.insert(*voice, VoiceState::default());
            }
            SinkOp::Stop { voice } => {
                self.voices.remove(voice);
            }
            SinkOp::Suspend { voice } => {
                if let Some(state) = self.voices.get_mut(voice) {
                    state.policy_paused = true;
                }
            }
            SinkOp::Resume { voice } => {
                // The gate's own hold wins over the policy's release: the
                // voice stays suspended until the gate opens.
                if let Some(state) = self.voices.get_mut(voice) {
                    if self.closed && state.gate_paused {
                        state.policy_paused = false;
                        return;
                    }
                    state.policy_paused = false;
                }
            }
            SinkOp::BusGain { .. } => {}
        }
        self.inner.apply(op);
    }

    fn context(&self) -> SinkContext {
        if self.closed {
            SinkContext::Suspended
        } else {
            self.inner.context()
        }
    }

    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        self.inner.load(clip, bytes)
    }

    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        self.inner.take_decodes()
    }
}

/// A shared handle to a [`GatedSink`]: the runner passes a clone to the
/// runtime as the sink and keeps one to close and open the gate on window
/// occlusion events.
#[derive(Clone)]
pub(crate) struct GateHandle(Rc<RefCell<GatedSink>>);

impl GateHandle {
    pub(crate) fn new(sink: GatedSink) -> Self {
        Self(Rc::new(RefCell::new(sink)))
    }

    pub(crate) fn close(&self) {
        if let Ok(mut gate) = self.0.try_borrow_mut() {
            gate.close();
        }
    }

    pub(crate) fn open(&self) {
        if let Ok(mut gate) = self.0.try_borrow_mut() {
            gate.open();
        }
    }
}

impl AudioSink for GateHandle {
    fn apply(&mut self, op: &SinkOp) {
        if let Ok(mut gate) = self.0.try_borrow_mut() {
            gate.apply(op);
        }
    }

    fn context(&self) -> SinkContext {
        match self.0.try_borrow() {
            Ok(gate) => gate.context(),
            Err(_) => SinkContext::Suspended,
        }
    }

    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        match self.0.try_borrow_mut() {
            Ok(mut gate) => gate.load(clip, bytes),
            Err(_) => false,
        }
    }

    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        match self.0.try_borrow_mut() {
            Ok(mut gate) => gate.take_decodes(),
            Err(_) => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_engine::AudioBus;

    struct FakeSink {
        ops: Rc<RefCell<Vec<SinkOp>>>,
        loads: Rc<RefCell<Vec<ClipId>>>,
        context: SinkContext,
    }

    impl AudioSink for FakeSink {
        fn apply(&mut self, op: &SinkOp) {
            self.ops.borrow_mut().push(op.clone());
        }

        fn context(&self) -> SinkContext {
            self.context
        }

        fn load(&mut self, clip: ClipId, _bytes: &[u8]) -> bool {
            self.loads.borrow_mut().push(clip);
            true
        }

        fn take_decodes(&mut self) -> Vec<DecodeResult> {
            vec![DecodeResult {
                clip: ClipId(3),
                seconds: 0.5,
                error: None,
            }]
        }
    }

    type FakeLog = (Rc<RefCell<Vec<SinkOp>>>, Rc<RefCell<Vec<ClipId>>>);

    fn gated(context: SinkContext) -> (GatedSink, FakeLog) {
        let ops = Rc::new(RefCell::new(Vec::new()));
        let loads = Rc::new(RefCell::new(Vec::new()));
        let inner = FakeSink {
            ops: Rc::clone(&ops),
            loads: Rc::clone(&loads),
            context,
        };
        (GatedSink::new(Box::new(inner)), (ops, loads))
    }

    fn start(voice: u32) -> SinkOp {
        SinkOp::Start {
            voice,
            clip: ClipId(u64::from(voice)),
            bus: AudioBus::Sfx,
            gain: 1.0,
            rate: 1.0,
            looping: false,
        }
    }

    #[test]
    fn close_suspends_live_voices_and_open_resumes_them() {
        let (mut gate, (ops, _)) = gated(SinkContext::Running);
        gate.apply(&start(1));
        gate.apply(&start(2));
        gate.close();
        gate.close();
        assert_eq!(gate.context(), SinkContext::Suspended);
        assert_eq!(
            *ops.borrow(),
            vec![
                start(1),
                start(2),
                SinkOp::Suspend { voice: 1 },
                SinkOp::Suspend { voice: 2 }
            ]
        );

        ops.borrow_mut().clear();
        gate.open();
        gate.open();
        assert_eq!(gate.context(), SinkContext::Running);
        assert_eq!(
            *ops.borrow(),
            vec![SinkOp::Resume { voice: 1 }, SinkOp::Resume { voice: 2 }]
        );
    }

    #[test]
    fn a_policy_paused_voice_is_not_resumed_on_open() {
        let (mut gate, (ops, _)) = gated(SinkContext::Running);
        gate.apply(&start(1));
        gate.apply(&start(2));
        gate.apply(&SinkOp::Suspend { voice: 2 });
        ops.borrow_mut().clear();

        gate.close();
        assert_eq!(*ops.borrow(), vec![SinkOp::Suspend { voice: 1 }]);
        ops.borrow_mut().clear();

        gate.open();
        assert_eq!(*ops.borrow(), vec![SinkOp::Resume { voice: 1 }]);
        ops.borrow_mut().clear();

        gate.apply(&SinkOp::Resume { voice: 2 });
        assert_eq!(*ops.borrow(), vec![SinkOp::Resume { voice: 2 }]);
    }

    #[test]
    fn a_start_while_closed_is_not_forwarded() {
        let (mut gate, (ops, _)) = gated(SinkContext::Silent);
        gate.apply(&start(1));
        gate.close();
        ops.borrow_mut().clear();

        gate.apply(&start(2));
        assert!(ops.borrow().is_empty(), "a Start while closed is dropped");
        assert_eq!(gate.context(), SinkContext::Suspended);

        gate.open();
        assert_eq!(gate.context(), SinkContext::Silent);
        assert_eq!(*ops.borrow(), vec![SinkOp::Resume { voice: 1 }]);
    }

    #[test]
    fn a_stop_of_a_gate_paused_voice_is_forwarded_and_forgotten() {
        let (mut gate, (ops, _)) = gated(SinkContext::Running);
        gate.apply(&start(1));
        gate.close();
        ops.borrow_mut().clear();

        gate.apply(&SinkOp::Stop { voice: 1 });
        assert_eq!(*ops.borrow(), vec![SinkOp::Stop { voice: 1 }]);
        ops.borrow_mut().clear();

        gate.open();
        assert!(ops.borrow().is_empty(), "a stopped voice is not resumed");
    }

    #[test]
    fn policy_suspend_and_resume_while_closed_update_the_gate_record() {
        let (mut gate, (ops, _)) = gated(SinkContext::Running);
        gate.apply(&start(1));
        gate.apply(&start(2));
        gate.close();
        ops.borrow_mut().clear();

        gate.apply(&SinkOp::Suspend { voice: 1 });
        gate.apply(&SinkOp::Suspend { voice: 2 });
        gate.apply(&SinkOp::Resume { voice: 2 });
        assert_eq!(
            *ops.borrow(),
            vec![SinkOp::Suspend { voice: 1 }, SinkOp::Suspend { voice: 2 }],
            "a policy release of a gate-held voice waits for the gate"
        );
        ops.borrow_mut().clear();

        gate.open();
        assert_eq!(
            *ops.borrow(),
            vec![SinkOp::Resume { voice: 2 }],
            "only the voice the policy resumed is resumed on open"
        );
    }

    #[test]
    fn load_and_take_decodes_pass_through() {
        let (mut gate, (_, loads)) = gated(SinkContext::Running);
        assert!(gate.load(ClipId(7), b"bytes"));
        assert_eq!(*loads.borrow(), vec![ClipId(7)]);
        let decodes = gate.take_decodes();
        assert_eq!(decodes.len(), 1);
        assert_eq!(decodes[0].clip, ClipId(3));
    }

    #[test]
    fn a_taken_gate_handle_skips_ops_instead_of_panicking() {
        let (sink, (ops, _)) = gated(SinkContext::Running);
        let handle = GateHandle::new(sink);
        let mut clone = handle.clone();
        let held = handle.0.borrow_mut();

        clone.apply(&start(1));
        assert_eq!(clone.context(), SinkContext::Suspended);
        assert!(!clone.load(ClipId(1), b"x"));
        assert!(clone.take_decodes().is_empty());
        clone.close();
        assert!(ops.borrow().is_empty());
        drop(held);

        clone.apply(&start(1));
        assert_eq!(*ops.borrow(), vec![start(1)]);
    }
}
