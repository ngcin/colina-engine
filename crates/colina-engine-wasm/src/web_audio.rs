//! WebAudio sink: one `AudioContext`, one `GainNode` per bus, one source and
//! one gain per voice. The context is created on the main thread; when it
//! cannot be created (Node, no device) the host falls back to the silent sink.
//!
//! Decoding runs on a detached future (`decodeAudioData`); the result lands
//! in a mailbox the frame loop drains, so a host method is never held across
//! an await (the async-bindgen exclusivity trap). Gesture and visibility
//! listeners keep the context usable on a real web host with an autoplay
//! policy; background tabs suspend the context and resume without a replay.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::rc::Rc;

use colina_audio::{AudioSink, ClipId, DecodeResult, SilentSink, SinkContext, SinkOp};
use colina_engine::AudioBus;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioBuffer, AudioBufferSourceNode, AudioContext, AudioScheduledSourceNode, GainNode,
};

struct VoiceNodes {
    source: AudioBufferSourceNode,
    gain: GainNode,
    clip: ClipId,
    bus: AudioBus,
    voice_gain: f32,
    rate: f32,
    looping: bool,
    buffer_duration: f64,
    start_when: f64,
}

struct SuspendedVoice {
    clip: ClipId,
    bus: AudioBus,
    voice_gain: f32,
    rate: f32,
    looping: bool,
    offset: f64,
}

#[derive(Default)]
struct Shared {
    ctx: Option<AudioContext>,
    buses: Vec<GainNode>,
    buffers: BTreeMap<ClipId, AudioBuffer>,
    voices: BTreeMap<u32, VoiceNodes>,
    suspended: BTreeMap<u32, SuspendedVoice>,
    mailbox: VecDeque<DecodeResult>,
    starts: u64,
    missing_clip: u64,
    exec_errors: u64,
    listeners: Vec<Closure<dyn FnMut()>>,
}

/// The host's audio output: the WebAudio sink when a context exists, the
/// recording silent sink otherwise.
pub enum HostAudioSink {
    Web(WebAudioSink),
    Silent(SilentSink),
}

impl AudioSink for HostAudioSink {
    fn apply(&mut self, op: &SinkOp) {
        match self {
            Self::Web(sink) => sink.apply(op),
            Self::Silent(sink) => sink.apply(op),
        }
    }

    fn context(&self) -> SinkContext {
        match self {
            Self::Web(sink) => sink.context(),
            Self::Silent(sink) => sink.context(),
        }
    }

    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        match self {
            Self::Web(sink) => sink.load(clip, bytes),
            Self::Silent(sink) => sink.load(clip, bytes),
        }
    }

    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        match self {
            Self::Web(sink) => sink.take_decodes(),
            Self::Silent(sink) => sink.take_decodes(),
        }
    }
}

/// The WebAudio graph and its voice ledger.
pub struct WebAudioSink {
    shared: Rc<RefCell<Shared>>,
}

fn js_error_text(error: &JsValue) -> String {
    error.as_string().unwrap_or_else(|| format!("{error:?}"))
}

impl WebAudioSink {
    /// Build the context and the three bus gains. `Err` when the environment
    /// has no usable `AudioContext`; the caller falls back to silence.
    pub fn new() -> Result<Self, JsValue> {
        let ctx = AudioContext::new()?;
        let mut buses = Vec::with_capacity(3);
        for _ in AudioBus::ALL {
            let gain = ctx.create_gain()?;
            gain.gain().set_value(1.0);
            gain.connect_with_audio_node(&ctx.destination())?;
            buses.push(gain);
        }
        let shared = Shared {
            ctx: Some(ctx),
            buses,
            ..Shared::default()
        };
        Ok(Self {
            shared: Rc::new(RefCell::new(shared)),
        })
    }

    /// Gesture unlock plus background suspend/resume. A host that grants
    /// autoplay starts the context running; a browser host under a gesture
    /// policy needs the listeners, so they are installed regardless.
    pub fn install_listeners(&self) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let Some(document) = window.document() else {
            return;
        };
        // Gesture unlock: while the context is not running, any gesture tries
        // a resume; the listeners go away once it runs.
        let shared = Rc::clone(&self.shared);
        let unlock = Closure::<dyn FnMut()>::new(move || {
            let shared = shared.borrow_mut();
            let Some(ctx) = &shared.ctx else {
                return;
            };
            if JsValue::from(ctx.state()).as_string().as_deref() != Some("running") {
                let _ = ctx.resume();
            }
        });
        for event in ["pointerdown", "keydown", "touchend"] {
            let _ = window.add_event_listener_with_callback(event, unlock.as_ref().unchecked_ref());
        }
        self.shared.borrow_mut().listeners.push(unlock);
        // Background: hide suspends the whole context, show resumes it. The
        // policy never learns of this and does not replay anything.
        let shared = Rc::clone(&self.shared);
        let doc = document.clone();
        let visibility = Closure::<dyn FnMut()>::new(move || {
            let shared = shared.borrow_mut();
            let Some(ctx) = &shared.ctx else {
                return;
            };
            if doc.hidden() {
                let _ = ctx.suspend();
            } else {
                let _ = ctx.resume();
            }
        });
        let _ = document.add_event_listener_with_callback(
            "visibilitychange",
            visibility.as_ref().unchecked_ref(),
        );
        self.shared.borrow_mut().listeners.push(visibility);
    }

    /// Start, stop, suspend or resume one voice, or set a bus gain. A JS
    /// failure is caught, counted and logged; never a panic.
    fn apply_inner(&mut self, op: &SinkOp) -> Result<(), JsValue> {
        let mut shared = self.shared.borrow_mut();
        let Some(ctx) = shared.ctx.clone() else {
            return Ok(());
        };
        match op {
            SinkOp::Start {
                voice,
                clip,
                bus,
                gain,
                rate,
                looping,
            } => {
                let Some(buffer) = shared.buffers.get(clip).cloned() else {
                    shared.missing_clip += 1;
                    return Ok(());
                };
                let now = ctx.current_time();
                let source = ctx.create_buffer_source()?;
                source.set_buffer(Some(&buffer));
                source.set_loop(*looping);
                source.playback_rate().set_value(*rate);
                let voice_gain = ctx.create_gain()?;
                voice_gain.gain().set_value(*gain);
                voice_gain.connect_with_audio_node(&shared.buses[bus.index()])?;
                source.connect_with_audio_node(&voice_gain)?;
                source.start()?;
                shared.starts += 1;
                shared.voices.insert(
                    *voice,
                    VoiceNodes {
                        source,
                        gain: voice_gain,
                        clip: *clip,
                        bus: *bus,
                        voice_gain: *gain,
                        rate: *rate,
                        looping: *looping,
                        buffer_duration: buffer.duration(),
                        start_when: now,
                    },
                );
                Ok(())
            }
            SinkOp::Stop { voice } => {
                let Some(nodes) = shared.voices.remove(voice) else {
                    return Ok(());
                };
                let _ = scheduled(&nodes.source).stop();
                let _ = nodes.source.disconnect();
                let _ = nodes.gain.disconnect();
                Ok(())
            }
            SinkOp::Suspend { voice } => {
                let Some(nodes) = shared.voices.remove(voice) else {
                    return Ok(());
                };
                let now = ctx.current_time();
                let mut offset = (now - nodes.start_when) * f64::from(nodes.rate);
                if nodes.looping && nodes.buffer_duration > 0.0 {
                    offset %= nodes.buffer_duration;
                } else {
                    offset = offset.clamp(0.0, nodes.buffer_duration.max(0.0));
                }
                let _ = scheduled(&nodes.source).stop();
                let _ = nodes.source.disconnect();
                let _ = nodes.gain.disconnect();
                shared.suspended.insert(
                    *voice,
                    SuspendedVoice {
                        clip: nodes.clip,
                        bus: nodes.bus,
                        voice_gain: nodes.voice_gain,
                        rate: nodes.rate,
                        looping: nodes.looping,
                        offset,
                    },
                );
                Ok(())
            }
            SinkOp::Resume { voice } => {
                let Some(saved) = shared.suspended.remove(voice) else {
                    return Ok(());
                };
                let Some(buffer) = shared.buffers.get(&saved.clip).cloned() else {
                    shared.missing_clip += 1;
                    return Ok(());
                };
                let now = ctx.current_time();
                let source = ctx.create_buffer_source()?;
                source.set_buffer(Some(&buffer));
                source.set_loop(saved.looping);
                source.playback_rate().set_value(saved.rate);
                let voice_gain = ctx.create_gain()?;
                voice_gain.gain().set_value(saved.voice_gain);
                voice_gain.connect_with_audio_node(&shared.buses[saved.bus.index()])?;
                source.connect_with_audio_node(&voice_gain)?;
                source.start_with_when_and_grain_offset(now, saved.offset)?;
                shared.starts += 1;
                let rate = saved.rate.max(f32::EPSILON);
                shared.voices.insert(
                    *voice,
                    VoiceNodes {
                        source,
                        gain: voice_gain,
                        clip: saved.clip,
                        bus: saved.bus,
                        voice_gain: saved.voice_gain,
                        rate: saved.rate,
                        looping: saved.looping,
                        buffer_duration: buffer.duration(),
                        start_when: now - saved.offset / f64::from(rate),
                    },
                );
                Ok(())
            }
            SinkOp::BusGain { bus, gain } => {
                let param = shared.buses[bus.index()].gain();
                param.set_value(*gain);
                Ok(())
            }
        }
    }
}

impl AudioSink for WebAudioSink {
    fn apply(&mut self, op: &SinkOp) {
        if let Err(error) = self.apply_inner(op) {
            let mut shared = self.shared.borrow_mut();
            shared.exec_errors += 1;
            web_sys::console::error_1(
                &format!("[audio] {op:?} failed: {}", js_error_text(&error)).into(),
            );
        }
    }

    fn context(&self) -> SinkContext {
        let shared = self.shared.borrow();
        let Some(ctx) = &shared.ctx else {
            return SinkContext::Silent;
        };
        match JsValue::from(ctx.state()).as_string().as_deref() {
            Some("running") => SinkContext::Running,
            Some("suspended") | Some("interrupted") => SinkContext::Suspended,
            _ => SinkContext::Silent,
        }
    }

    /// Decode encoded audio bytes off the frame path. The promise may resolve
    /// after this call returns; the buffer lands in the shared map and the
    /// result in the mailbox.
    fn load(&mut self, clip: ClipId, bytes: &[u8]) -> bool {
        let Some(ctx) = self.shared.borrow().ctx.clone() else {
            return true;
        };
        let data = js_sys::Uint8Array::new_with_length(bytes.len() as u32);
        data.copy_from(bytes);
        let buffer_js = data.buffer();
        let shared = Rc::clone(&self.shared);
        wasm_bindgen_futures::spawn_local(async move {
            let decoded = match ctx.decode_audio_data(&buffer_js) {
                Ok(promise) => match JsFuture::from(promise).await {
                    Ok(value) => value.dyn_into::<AudioBuffer>(),
                    Err(error) => Err(error),
                },
                Err(error) => Err(error),
            };
            let mut shared = shared.borrow_mut();
            match decoded {
                Ok(buffer) => {
                    let seconds = buffer.duration() as f32;
                    shared.buffers.insert(clip, buffer);
                    shared.mailbox.push_back(DecodeResult {
                        clip,
                        seconds,
                        error: None,
                    });
                }
                Err(error) => shared.mailbox.push_back(DecodeResult {
                    clip,
                    seconds: 0.0,
                    error: Some(js_error_text(&error)),
                }),
            }
        });
        true
    }

    /// Take every finished decode since the last call.
    fn take_decodes(&mut self) -> Vec<DecodeResult> {
        self.shared.borrow_mut().mailbox.drain(..).collect()
    }
}

fn scheduled(source: &AudioBufferSourceNode) -> &AudioScheduledSourceNode {
    source.unchecked_ref()
}
