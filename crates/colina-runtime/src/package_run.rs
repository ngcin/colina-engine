//! Package runner: manifest boot, frame loop and in-memory save/prefs storage.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "kira")]
use colina_audio::KiraSink;
use colina_audio::{AudioSink, SilentSink};
use colina_binding::app::{PrefWrite, SaveRequest, SaveSlotInfo};
use colina_engine::{AssetGuid, EngineWorld, OverlayQuad};
use colina_host::{parse_manifest, BuildManifest, FrameHooks, Runtime, View};
use serde_json::{json, Value};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::input;
use crate::probe::{Probe, ProbeOptions};
use crate::surface::{HostServices, Surface};

/// Logical window size.
const WINDOW_W: f64 = 1280.0;
const WINDOW_H: f64 = 720.0;
/// The device pixel ratio cap for the panel layer.
const MAX_SCALE_FACTOR: f64 = 2.0;
/// A frame gap longer than this is a host suspend, not a slow frame.
const SUSPEND_GAP_SECONDS: f64 = 1.0;
/// The longest fixed step a frame hands the simulation.
const MAX_FRAME_STEP: f64 = 0.05;

/// Saves and preferences kept in memory for one process: a slot table keyed by
/// slot number and a merged preferences table keyed in ascending order.
pub struct MemoryStorage {
    slots: BTreeMap<u32, (String, Vec<u8>)>,
    prefs: Vec<PrefWrite>,
}

impl Default for MemoryStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryStorage {
    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
            prefs: Vec::new(),
        }
    }

    /// The slot table in ascending slot order.
    pub fn list(&self) -> Vec<SaveSlotInfo> {
        self.slots
            .iter()
            .map(|(slot, (label, _))| SaveSlotInfo {
                slot: *slot,
                label: label.clone(),
            })
            .collect()
    }

    /// One slot's bytes; an empty slot is an English error.
    pub fn read(&self, slot: u32) -> Result<Vec<u8>, String> {
        match self.slots.get(&slot) {
            Some((_, bytes)) => Ok(bytes.clone()),
            None => Err(format!("save slot {slot} is empty")),
        }
    }

    /// Store one slot and return the confirmed slot table.
    pub fn write(&mut self, slot: u32, label: String, bytes: Vec<u8>) -> Vec<SaveSlotInfo> {
        self.slots.insert(slot, (label, bytes));
        self.list()
    }

    /// Merge preference writes into the table (the last write per key wins)
    /// and return the table in ascending key order.
    pub fn write_prefs(&mut self, requests: Vec<PrefWrite>) -> Vec<PrefWrite> {
        for write in requests {
            match self.prefs.iter_mut().find(|row| row.key == write.key) {
                Some(row) => row.value = write.value,
                None => self.prefs.push(write),
            }
        }
        self.prefs.sort_by(|a, b| a.key.cmp(&b.key));
        self.prefs.clone()
    }

    /// The current preferences table in ascending key order.
    pub fn prefs_table(&self) -> Vec<PrefWrite> {
        self.prefs.clone()
    }
}

/// Read one file inside the package directory. The canonical path must stay
/// under the canonical package directory; an escape is a read failure.
fn read_package_bytes(package_dir: &Path, file: &str) -> Result<Vec<u8>, String> {
    let root = std::fs::canonicalize(package_dir).map_err(|error| error.to_string())?;
    let candidate = package_dir.join(file);
    let path = std::fs::canonicalize(&candidate).map_err(|error| error.to_string())?;
    if !path.starts_with(&root) {
        return Err("path escapes the package directory".to_owned());
    }
    std::fs::read(&path).map_err(|error| error.to_string())
}

/// Read one UTF-8 text file inside the package directory.
fn read_package_text(package_dir: &Path, file: &str) -> Result<String, String> {
    let bytes = read_package_bytes(package_dir, file)?;
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

fn parse_guid(text: &str) -> Result<AssetGuid, String> {
    AssetGuid::parse(text).map_err(|error| format!("invalid asset GUID {text:?}: {error}"))
}

/// Pick the audio sink for this run: the silent sink when COLINA_AUDIO=off or
/// when no output device is available, the kira sink otherwise in kira builds.
fn audio_sink() -> Box<dyn AudioSink> {
    if std::env::var("COLINA_AUDIO").ok().as_deref() == Some("off") {
        eprintln!("audio: disabled by COLINA_AUDIO=off, using the silent sink");
        return Box::new(SilentSink::new());
    }
    #[cfg(feature = "kira")]
    match KiraSink::new() {
        Ok(sink) => return Box::new(sink),
        Err(reason) => {
            eprintln!("audio: no output device, using the silent sink: {reason}");
        }
    }
    Box::new(SilentSink::new())
}

/// One JSON report's `errors` array, one line each; a body that is not JSON
/// gets the fallback line.
fn report_errors(report: &str, label: &str, failure: &str) {
    match serde_json::from_str::<Value>(report) {
        Ok(value) => {
            if let Some(errors) = value.get("errors").and_then(Value::as_array) {
                for line in errors {
                    match line.as_str() {
                        Some(text) => eprintln!("{label}: {text}"),
                        None => eprintln!("{label}: {line}"),
                    }
                }
            }
        }
        Err(error) => eprintln!("{failure}: {error}"),
    }
}

/// The `error` field of a JSON failure body, or the whole body when it has no
/// string error field.
fn error_field_or_text(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| body.to_owned())
}

/// Boot a package from its directory. Returns the process exit code.
pub fn run(package_dir: PathBuf, repl: Vec<String>, probe_options: Option<ProbeOptions>) -> u8 {
    let start = Instant::now();
    // 1. Manifest, before any window exists.
    let manifest_path = package_dir.join("build.cln");
    let manifest_text = match std::fs::read_to_string(&manifest_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("boot failed: manifest read failed: {error}");
            return 1;
        }
    };
    let check = match parse_manifest(&manifest_text) {
        Ok(check) => check,
        Err(error) => {
            eprintln!("boot failed: {error}");
            return 1;
        }
    };
    if !check.fatal.is_empty() {
        eprintln!("boot failed: {}", check.fatal.join("; "));
        return 1;
    }
    for line in &check.errors {
        eprintln!("{line}");
    }
    let Some(manifest) = check.manifest else {
        eprintln!("boot failed: manifest is missing");
        return 1;
    };
    let saves_enabled = manifest.project.is_some();

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("boot failed: event loop: {error}");
            return 1;
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = PackageApp {
        package_dir,
        manifest,
        repl,
        storage: MemoryStorage::new(),
        saves_enabled,
        start,
        window: None,
        surface: None,
        runtime: None,
        probe: probe_options.map(|options| Probe::new(options, start)),
        last_frame: Instant::now(),
        save_queue: VecDeque::new(),
        prefs_write_warned: false,
        exit_code: 0,
        started: false,
        modifiers: ModifiersState::empty(),
        ui_pressed: false,
        last_pointer: None,
    };
    match event_loop.run_app(&mut app) {
        Ok(()) => app.finish(),
        Err(error) => {
            eprintln!("boot failed: event loop: {error}");
            1
        }
    }
}

struct PackageApp {
    package_dir: PathBuf,
    manifest: BuildManifest,
    repl: Vec<String>,
    storage: MemoryStorage,
    saves_enabled: bool,
    start: Instant,
    window: Option<&'static Window>,
    surface: Option<Surface>,
    runtime: Option<Runtime>,
    probe: Option<Probe>,
    last_frame: Instant,
    save_queue: VecDeque<SaveRequest>,
    prefs_write_warned: bool,
    exit_code: u8,
    started: bool,
    modifiers: ModifiersState,
    ui_pressed: bool,
    /// Last cursor position in physical surface pixels; button and wheel
    /// events carry no position of their own.
    last_pointer: Option<(f64, f64)>,
}

impl PackageApp {
    /// Steps 3..12 of the boot sequence, synchronous over the package files.
    /// An `Err` is one fatal boot line; non-fatal lines are printed here.
    fn boot_steps(&mut self, runtime: &mut Runtime, surface: &mut Surface) -> Result<(), String> {
        // 3. The font: labels wait for it, the package does not.
        match read_package_bytes(&self.package_dir, &self.manifest.font.file) {
            Ok(bytes) => {
                if let Err(error) = runtime.load_font(&bytes) {
                    eprintln!("font load failed: {error}");
                }
            }
            Err(error) => eprintln!("font load failed: {error}"),
        }

        // 4. The asset index.
        let rows: Vec<Value> = self
            .manifest
            .index
            .iter()
            .map(|row| json!({ "path": &row.key, "meta": &row.meta }))
            .collect();
        let report = runtime.rebuild_asset_index(&Value::Array(rows).to_string());
        report_errors(&report, "asset index", "asset index failed");

        // 5. Textures, one file at a time.
        for row in &self.manifest.textures {
            let guid = match parse_guid(&row.guid) {
                Ok(guid) => guid,
                Err(error) => {
                    eprintln!("texture {}: {error}", row.key);
                    continue;
                }
            };
            if let Err(error) = runtime.begin_texture_load(guid) {
                eprintln!("texture {}: {error}", row.key);
                continue;
            }
            let bytes = match read_package_bytes(&self.package_dir, &row.file) {
                Ok(bytes) => bytes,
                Err(error) => {
                    let reason = format!("read failed: {error}");
                    let _ = runtime.fail_texture_load(guid, &reason);
                    eprintln!("texture {}: {reason}", row.key);
                    continue;
                }
            };
            if let Err(error) = runtime.finish_texture_load(guid, &bytes, surface) {
                eprintln!("texture {}: {error}", row.key);
            }
        }

        // 5. Packed atlases, one file at a time.
        for row in &self.manifest.packs {
            let guids: Vec<AssetGuid> = match row
                .guids
                .iter()
                .map(|guid| parse_guid(guid))
                .collect::<Result<Vec<AssetGuid>, String>>()
            {
                Ok(guids) => guids,
                Err(error) => {
                    eprintln!("texture pack {}: {error}", row.file);
                    continue;
                }
            };
            if let Err(error) = runtime.begin_texture_pack_load(guids.clone()) {
                eprintln!("texture pack {}: {error}", row.file);
                continue;
            }
            let bytes = match read_package_bytes(&self.package_dir, &row.file) {
                Ok(bytes) => bytes,
                Err(error) => {
                    let reason = format!("read failed: {error}");
                    let _ = runtime.fail_texture_pack_load(guids, &reason);
                    eprintln!("texture pack {}: {reason}", row.file);
                    continue;
                }
            };
            if let Err(error) = runtime.finish_texture_pack_load(guids, &bytes, surface) {
                eprintln!("texture pack {}: {error}", row.file);
            }
        }

        // 6. Clips and animation sets.
        let rows: Vec<Value> = self
            .manifest
            .clips
            .iter()
            .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
            .collect();
        let report = runtime.load_clips(&Value::Array(rows).to_string());
        report_errors(&report, "clips", "clips failed");
        let rows: Vec<Value> = self
            .manifest
            .sets
            .iter()
            .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
            .collect();
        let report = runtime.load_sets(&Value::Array(rows).to_string());
        report_errors(&report, "sets", "sets failed");

        // 7. The audio index, then one file per row.
        let rows: Vec<Value> = self
            .manifest
            .audio
            .iter()
            .map(|row| json!({ "guid": &row.guid, "path": &row.key }))
            .collect();
        let report = runtime.set_audio_index(&Value::Array(rows).to_string());
        report_errors(&report, "audio index", "audio index failed");
        for row in &self.manifest.audio {
            let bytes = match read_package_bytes(&self.package_dir, &row.file) {
                Ok(bytes) => bytes,
                Err(error) => {
                    eprintln!("audio {}: read failed: {error}", row.key);
                    continue;
                }
            };
            if let Err(error) = runtime.load_audio(&row.guid, &bytes) {
                eprintln!("audio {}: {error}", row.key);
            }
        }

        // 8. The entry scene.
        let text = read_package_text(&self.package_dir, &self.manifest.entry_scene.file)
            .map_err(|error| format!("entry scene read failed: {error}"))?;
        match runtime.load_scene(&text) {
            Err(body) => {
                let error = error_field_or_text(&body);
                return Err(format!("entry scene rejected: {error}"));
            }
            Ok(report) => {
                let value: Value = serde_json::from_str(&report)
                    .map_err(|error| format!("entry scene failed: {error}"))?;
                if let Some(warnings) = value.get("warnings").and_then(Value::as_array) {
                    for line in warnings {
                        if let Some(text) = line.as_str() {
                            eprintln!("entry scene: {text}");
                        }
                    }
                }
            }
        }

        // 9. The project script.
        let text = read_package_text(&self.package_dir, &self.manifest.script.file)
            .map_err(|error| format!("script read failed: {error}"))?;
        runtime
            .set_script(&text)
            .map_err(|error| format!("script rejected: {error}"))?;

        // 10. The save slot table.
        if self.saves_enabled {
            runtime.set_save_slots(self.storage.list());
        }

        // 11. The preferences table.
        if self.saves_enabled {
            let table = self.storage.prefs_table();
            runtime.install_prefs_table(table);
        }

        // 12. Enter play.
        match runtime.start_session(false, surface) {
            Err(failure) => return Err(format!("play entry rejected: {}", failure.error)),
            Ok((enter, _)) => {
                for line in enter.warnings {
                    eprintln!("play entry: {line}");
                }
            }
        }
        Ok(())
    }

    /// The window's current scale factor, or 1 when there is no usable one.
    fn pointer_scale(&self) -> f64 {
        let scale = self.window.map_or(1.0, |window| window.scale_factor());
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        }
    }

    /// Mirror a physical surface point into the script's world pointer: the
    /// world point when it resolves to finite coordinates, else clear it.
    fn forward_pointer_world(&mut self, x: f64, y: f64) {
        let Some(surface) = self.surface.as_ref() else {
            return;
        };
        let (width, height) = surface.size();
        let Some(runtime) = self.runtime.as_mut() else {
            return;
        };
        match runtime.screen_to_world(x as f32, y as f32, width as f32, height as f32) {
            Some(point) if point.x.is_finite() && point.y.is_finite() => {
                runtime.set_pointer_world(point.x as f64, point.y as f64);
            }
            _ => runtime.clear_pointer(),
        }
    }

    /// One physical key event: Escape keeps closing the window (not
    /// forwarded); the rest follow the shared key rule.
    fn key_event(&mut self, event_loop: &ActiveEventLoop, event: KeyEvent) {
        if matches!(event.physical_key, PhysicalKey::Code(KeyCode::Escape)) {
            if event.state == ElementState::Pressed {
                event_loop.exit();
            }
            return;
        }
        let PhysicalKey::Code(code) = event.physical_key else {
            return;
        };
        let down = event.state == ElementState::Pressed;
        if let Some(down) = input::key_action(down, event.repeat, self.modifiers) {
            if let Some(runtime) = self.runtime.as_mut() {
                runtime.set_key(input::dom_code(code), down);
            }
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: String) {
        eprintln!("boot failed: {error}");
        self.exit_code = 1;
        event_loop.exit();
    }

    /// One redraw: advance and draw, drain script lines, service one save
    /// request, merge prefs, sample the probe, schedule the next redraw.
    /// Returns true when the probe finished sampling and the loop should exit.
    fn redraw(&mut self) -> bool {
        let Some(runtime) = self.runtime.as_mut() else {
            return false;
        };
        let Some(surface) = self.surface.as_mut() else {
            return false;
        };
        let now = Instant::now();
        let gap = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        let dt = if gap > SUSPEND_GAP_SECONDS {
            let _ = runtime.settle_suspended(gap);
            if let Some(probe) = self.probe.as_mut() {
                probe.settle();
            }
            0.0
        } else {
            gap.min(MAX_FRAME_STEP) as f32
        };
        let mut overlay = |_: &EngineWorld, _: f32| -> Option<OverlayQuad> { None };
        let _ = surface.acquire();
        if let Err(error) = runtime.frame(
            dt,
            surface,
            FrameHooks {
                follow_script_camera: true,
                overlay: &mut overlay,
            },
        ) {
            eprintln!("frame failed: {error}");
        }
        let mut probe_done = false;
        if self.probe.is_some() {
            let stats = runtime.stats(&*surface);
            let dpr = self
                .window
                .map_or(1.0, |window| window.scale_factor().min(MAX_SCALE_FACTOR));
            let size = surface.size();
            if let Some(probe) = self.probe.as_mut() {
                probe_done = probe.after_frame(&stats, dpr, size);
            }
        }
        for line in runtime.drain_logs() {
            eprintln!("{line}");
        }
        for line in runtime.drain_warnings() {
            eprintln!("{line}");
        }
        for request in runtime.take_save_requests() {
            self.save_queue.push_back(request);
        }
        if let Some(request) = self.save_queue.pop_front() {
            if self.saves_enabled {
                match request {
                    SaveRequest::Store { slot, label, bytes } => {
                        let table = self.storage.write(slot, label, bytes);
                        runtime.set_save_slots(table);
                    }
                    SaveRequest::Load { slot } => match self.storage.read(slot) {
                        Ok(bytes) => {
                            runtime.deliver_save_bytes(slot, bytes);
                        }
                        Err(reason) => eprintln!("save read failed: {reason}"),
                    },
                }
            } else {
                match request {
                    SaveRequest::Store { .. } => {
                        eprintln!("save write failed: no save storage");
                    }
                    SaveRequest::Load { .. } => {
                        eprintln!("save read failed: no save storage");
                    }
                }
            }
        }
        let requests = runtime.take_prefs_requests();
        if self.saves_enabled {
            let merged = self.storage.write_prefs(requests);
            runtime.install_prefs_table(merged);
        } else if !requests.is_empty() && !self.prefs_write_warned {
            self.prefs_write_warned = true;
            eprintln!("prefs write failed: storage unavailable: no project name");
        }
        if probe_done {
            self.exit_code = 0;
        } else if let Some(window) = self.window {
            window.request_redraw();
        }
        probe_done
    }

    /// Common ending for probe completion or window close: print the timing
    /// line, write the JSON output when asked, and settle the exit code.
    fn finish(&mut self) -> u8 {
        if let Some(runtime) = self.runtime.as_ref() {
            eprintln!("audio: {}", runtime.audio_report());
        }
        if let Some(probe) = self.probe.take() {
            if self.runtime.is_some() {
                let wants_hash = probe.options().ticks.is_some();
                let out = probe.options().out.clone();
                let state_hash = if wants_hash {
                    Some(
                        self.runtime
                            .as_ref()
                            .map_or_else(|| Err("no runtime".to_owned()), Runtime::state_hash),
                    )
                } else {
                    None
                };
                let dpr = self
                    .window
                    .map_or(1.0, |window| window.scale_factor().min(MAX_SCALE_FACTOR));
                let size = self
                    .surface
                    .as_ref()
                    .map_or((0, 0), |surface| surface.size());
                let (report, samples) = probe.finish(state_hash, dpr, size);
                if samples.is_empty() {
                    println!("NATIVE TIMING: no frames measured");
                    self.exit_code = 3;
                } else {
                    println!("{}", report.timing_line());
                    if let Some(path) = out {
                        let json = report.json(&samples);
                        if let Err(error) = std::fs::write(&path, json) {
                            eprintln!("probe write failed: {error}");
                        }
                    }
                }
            }
        }
        self.exit_code
    }
}

impl ApplicationHandler for PackageApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.started {
            return;
        }
        self.started = true;
        // 2. The window and its surface.
        let title = self
            .manifest
            .project
            .as_ref()
            .map(|project| project.name.clone())
            .unwrap_or_else(|| "colina".to_owned());
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(WINDOW_W, WINDOW_H));
        let window = match event_loop.create_window(attrs) {
            Ok(window) => window,
            Err(error) => {
                self.fail(event_loop, format!("create window: {error}"));
                return;
            }
        };
        let window: &'static Window = Box::leak(Box::new(window));
        let mut surface = match pollster::block_on(Surface::new(window)) {
            Ok(surface) => surface,
            Err(error) => {
                self.fail(event_loop, error);
                return;
            }
        };
        let mut runtime = Runtime::new(Box::new(HostServices { start: self.start }), audio_sink());
        runtime.set_ui_scale(window.scale_factor().min(MAX_SCALE_FACTOR));
        if let Err(error) = self.boot_steps(&mut runtime, &mut surface) {
            self.fail(event_loop, error);
            return;
        }
        for script in &self.repl {
            if let Err(error) = runtime.eval(script) {
                eprintln!("repl: {error}");
            }
        }
        self.window = Some(window);
        self.surface = Some(surface);
        self.runtime = Some(runtime);
        self.last_frame = Instant::now();
        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                if !is_synthetic {
                    self.key_event(event_loop, event);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x, position.y);
                self.last_pointer = Some((x, y));
                let scale = self.pointer_scale();
                if let Some(runtime) = self.runtime.as_mut() {
                    runtime.ui_pointer_move(x / scale, y / scale);
                }
                self.forward_pointer_world(x, y);
            }
            WindowEvent::CursorLeft { .. } => {
                let ui_pressed = self.ui_pressed;
                if let Some(runtime) = self.runtime.as_mut() {
                    if !ui_pressed {
                        runtime.ui_pointer_leave();
                    }
                    runtime.clear_pointer();
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                if let Some((x, y)) = self.last_pointer {
                    let scale = self.pointer_scale();
                    match state {
                        ElementState::Pressed => {
                            self.forward_pointer_world(x, y);
                            let taken = self.runtime.as_mut().is_some_and(|runtime| {
                                runtime.ui_pointer_down(x / scale, y / scale)
                            });
                            if taken {
                                self.ui_pressed = true;
                            }
                        }
                        ElementState::Released => {
                            if self.ui_pressed {
                                self.ui_pressed = false;
                                if let Some(runtime) = self.runtime.as_mut() {
                                    let _ = runtime.ui_pointer_up(x / scale, y / scale);
                                }
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scale = self.pointer_scale();
                let (_, dy) = input::wheel_delta(delta, scale);
                if let Some((x, y)) = self.last_pointer {
                    if let Some(runtime) = self.runtime.as_mut() {
                        let _ = runtime.ui_wheel(x / scale, y / scale, dy);
                    }
                }
            }
            WindowEvent::Focused(false) => {
                if self.ui_pressed {
                    self.ui_pressed = false;
                    if let Some(runtime) = self.runtime.as_mut() {
                        runtime.ui_pointer_cancel();
                    }
                }
                if let Some(runtime) = self.runtime.as_mut() {
                    runtime.clear_keys();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(surface) = self.surface.as_mut() {
                    surface.resize(size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(runtime) = self.runtime.as_mut() {
                    runtime.set_ui_scale(scale_factor.min(MAX_SCALE_FACTOR));
                }
            }
            WindowEvent::RedrawRequested if self.redraw() => event_loop.exit(),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_binding::app::PrefValue;

    fn pref(key: &str, value: PrefValue) -> PrefWrite {
        PrefWrite {
            key: key.to_owned(),
            value,
        }
    }

    fn keys(table: &[PrefWrite]) -> Vec<&str> {
        table.iter().map(|row| row.key.as_str()).collect()
    }

    #[test]
    fn memory_storage_writes_lists_and_reads_slots() {
        let mut storage = MemoryStorage::new();
        assert!(storage.list().is_empty());
        assert!(storage.read(1).is_err());

        let table = storage.write(2, "second".to_owned(), vec![2, 2]);
        assert_eq!(
            table,
            vec![SaveSlotInfo {
                slot: 2,
                label: "second".to_owned(),
            }]
        );
        let table = storage.write(1, "first".to_owned(), vec![1, 1, 1]);
        assert_eq!(
            table,
            vec![
                SaveSlotInfo {
                    slot: 1,
                    label: "first".to_owned(),
                },
                SaveSlotInfo {
                    slot: 2,
                    label: "second".to_owned(),
                },
            ]
        );
        assert_eq!(storage.read(1).expect("slot 1"), vec![1, 1, 1]);
        assert_eq!(storage.read(2).expect("slot 2"), vec![2, 2]);

        let table = storage.write(1, "updated".to_owned(), vec![9]);
        assert_eq!(table[0].label, "updated");
        assert_eq!(table.len(), 2);
        assert_eq!(storage.read(1).expect("slot 1"), vec![9]);
    }

    #[test]
    fn memory_storage_empty_slot_is_an_error() {
        let storage = MemoryStorage::new();
        assert_eq!(storage.read(4), Err("save slot 4 is empty".to_owned()));
    }

    #[test]
    fn memory_storage_merges_prefs_in_key_order() {
        let mut storage = MemoryStorage::new();
        let table = storage.write_prefs(vec![
            pref("volume", PrefValue::Number(0.5)),
            pref("music", PrefValue::Bool(true)),
        ]);
        assert_eq!(keys(&table), vec!["music", "volume"]);

        let table = storage.write_prefs(vec![
            pref("volume", PrefValue::Text("loud".to_owned())),
            pref("fullscreen", PrefValue::Bool(false)),
        ]);
        assert_eq!(keys(&table), vec!["fullscreen", "music", "volume"]);
        let volume = table
            .iter()
            .find(|row| row.key == "volume")
            .expect("volume row");
        assert_eq!(volume.value, PrefValue::Text("loud".to_owned()));

        let table = storage.write_prefs(vec![
            pref("music", PrefValue::Bool(false)),
            pref("music", PrefValue::Bool(true)),
        ]);
        assert_eq!(keys(&table), vec!["fullscreen", "music", "volume"]);
        let music = table
            .iter()
            .find(|row| row.key == "music")
            .expect("music row");
        assert_eq!(music.value, PrefValue::Bool(true));
    }
}
