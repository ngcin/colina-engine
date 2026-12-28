//! Package runner: manifest boot, frame loop and script-driven save/prefs pump.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "kira")]
use colina_audio::KiraSink;
use colina_audio::{AudioSink, SilentSink};
use colina_binding::app::SaveRequest;
use colina_engine::{AssetGuid, EngineWorld, OverlayQuad};
use colina_host::{parse_manifest, BuildManifest, FrameHooks, Runtime, View};
use serde_json::{json, Value};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::audio_gate::{GateHandle, GatedSink};
use crate::input;
use crate::probe::{Probe, ProbeOptions};
use crate::storage::{select_storage, Storage};
use crate::surface::{HostServices, Surface};
use crate::window::{capped_scale, safe_scale, surface_size};

/// Logical window size.
const WINDOW_W: f64 = 1280.0;
const WINDOW_H: f64 = 720.0;
/// A frame gap longer than this is a host suspend, not a slow frame.
const SUSPEND_GAP_SECONDS: f64 = 1.0;
/// The longest fixed step a frame hands the simulation.
const MAX_FRAME_STEP: f64 = 0.05;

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
fn report_errors(report: &str, label: &str, failure: &str, emit: &mut dyn FnMut(String)) {
    match serde_json::from_str::<Value>(report) {
        Ok(value) => {
            if let Some(errors) = value.get("errors").and_then(Value::as_array) {
                for line in errors {
                    match line.as_str() {
                        Some(text) => emit(format!("{label}: {text}")),
                        None => emit(format!("{label}: {line}")),
                    }
                }
            }
        }
        Err(error) => emit(format!("{failure}: {error}")),
    }
}

/// What the non-window boot steps leave behind for the steps after them.
pub(crate) struct Booted;

/// Steps 1 and 3..9 of the boot sequence over the package files: the
/// manifest, font, asset index, textures, packs, clips, tables, prefabs and
/// tile sets, sets, audio, entry scene and project script. An `Err` is one fatal boot line; the
/// non-fatal lines are printed here as they are met.
pub(crate) fn boot_package(
    runtime: &mut Runtime,
    view: &mut dyn View,
    dir: &Path,
) -> Result<Booted, String> {
    boot_package_emit(runtime, view, dir, &mut |line| eprintln!("{line}"))
}

/// The same steps as [`boot_package`], with the non-fatal lines appended to
/// `lines` instead of printed, so `check` can report every problem at once.
pub(crate) fn boot_package_lines(
    runtime: &mut Runtime,
    view: &mut dyn View,
    dir: &Path,
    lines: &mut Vec<String>,
) -> Result<Booted, String> {
    boot_package_emit(runtime, view, dir, &mut |line| lines.push(line))
}

/// The shared boot steps with a line sink: [`boot_package`] prints each line
/// as it is met, while [`boot_package_lines`] collects them.
fn boot_package_emit(
    runtime: &mut Runtime,
    view: &mut dyn View,
    dir: &Path,
    emit: &mut dyn FnMut(String),
) -> Result<Booted, String> {
    // 1. The manifest, read from the package directory.
    let manifest_path = dir.join("build.cln");
    let manifest_text = std::fs::read_to_string(&manifest_path)
        .map_err(|error| format!("manifest read failed: {error}"))?;
    let check = parse_manifest(&manifest_text)?;
    if !check.fatal.is_empty() {
        return Err(check.fatal.join("; "));
    }
    let Some(manifest) = check.manifest else {
        return Err("manifest is missing".to_owned());
    };

    // 3. The font: labels wait for it, the package does not.
    match read_package_bytes(dir, &manifest.font.file) {
        Ok(bytes) => {
            if let Err(error) = runtime.load_font(&bytes) {
                emit(format!("font load failed: {error}"));
            }
        }
        Err(error) => emit(format!("font load failed: {error}")),
    }

    // 4. The asset index.
    let rows: Vec<Value> = manifest
        .index
        .iter()
        .map(|row| json!({ "path": &row.key, "meta": &row.meta }))
        .collect();
    let report = runtime.rebuild_asset_index(&Value::Array(rows).to_string());
    report_errors(&report, "asset index", "asset index failed", emit);

    // 5. Textures, one file at a time.
    for row in &manifest.textures {
        let guid = match parse_guid(&row.guid) {
            Ok(guid) => guid,
            Err(error) => {
                emit(format!("texture {}: {error}", row.key));
                continue;
            }
        };
        if let Err(error) = runtime.begin_texture_load(guid) {
            emit(format!("texture {}: {error}", row.key));
            continue;
        }
        let bytes = match read_package_bytes(dir, &row.file) {
            Ok(bytes) => bytes,
            Err(error) => {
                let reason = format!("read failed: {error}");
                let _ = runtime.fail_texture_load(guid, &reason);
                emit(format!("texture {}: {reason}", row.key));
                continue;
            }
        };
        if let Err(error) = runtime.finish_texture_load(guid, &bytes, view) {
            emit(format!("texture {}: {error}", row.key));
        }
    }

    // 5. Packed atlases, one file at a time.
    for row in &manifest.packs {
        let guids: Vec<AssetGuid> = match row
            .guids
            .iter()
            .map(|guid| parse_guid(guid))
            .collect::<Result<Vec<AssetGuid>, String>>()
        {
            Ok(guids) => guids,
            Err(error) => {
                emit(format!("texture pack {}: {error}", row.file));
                continue;
            }
        };
        if let Err(error) = runtime.begin_texture_pack_load(guids.clone()) {
            emit(format!("texture pack {}: {error}", row.file));
            continue;
        }
        let bytes = match read_package_bytes(dir, &row.file) {
            Ok(bytes) => bytes,
            Err(error) => {
                let reason = format!("read failed: {error}");
                let _ = runtime.fail_texture_pack_load(guids, &reason);
                emit(format!("texture pack {}: {reason}", row.file));
                continue;
            }
        };
        if let Err(error) = runtime.finish_texture_pack_load(guids, &bytes, view) {
            emit(format!("texture pack {}: {error}", row.file));
        }
    }

    // 6. Clips, tables, prefabs and animation sets.
    let rows: Vec<Value> = manifest
        .clips
        .iter()
        .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
        .collect();
    let report = runtime.load_clips(&Value::Array(rows).to_string());
    report_errors(&report, "clips", "clips failed", emit);
    let rows: Vec<Value> = manifest
        .tables
        .iter()
        .map(|row| json!({ "path": &row.key, "text": &row.text }))
        .collect();
    let report = runtime.load_tables(&Value::Array(rows).to_string());
    report_errors(&report, "tables", "tables failed", emit);
    let rows: Vec<Value> = manifest
        .prefabs
        .iter()
        .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
        .collect();
    let report = runtime.load_prefabs(&Value::Array(rows).to_string(), false);
    report_errors(&report, "prefabs", "prefabs failed", emit);
    let rows: Vec<Value> = manifest
        .tilesets
        .iter()
        .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
        .collect();
    let report = runtime.load_tilesets(&Value::Array(rows).to_string());
    report_errors(&report, "tilesets", "tilesets failed", emit);
    let mut scene_rows: Vec<Value> = Vec::with_capacity(manifest.scenes.len());
    for row in &manifest.scenes {
        match read_package_text(dir, &row.file) {
            Ok(text) => scene_rows.push(json!({ "path": &row.key, "text": text })),
            Err(error) => {
                emit(format!("scene {}: read failed: {error}", row.key));
                continue;
            }
        }
    }
    let report = runtime.load_scenes(&Value::Array(scene_rows).to_string());
    report_errors(&report, "scenes", "scenes failed", emit);
    let rows: Vec<Value> = manifest
        .sets
        .iter()
        .map(|row| json!({ "path": &row.key, "guid": &row.guid, "text": &row.text }))
        .collect();
    let report = runtime.load_sets(&Value::Array(rows).to_string());
    report_errors(&report, "sets", "sets failed", emit);

    // 7. The audio index, then one file per row.
    let rows: Vec<Value> = manifest
        .audio
        .iter()
        .map(|row| json!({ "guid": &row.guid, "path": &row.key }))
        .collect();
    let report = runtime.set_audio_index(&Value::Array(rows).to_string());
    report_errors(&report, "audio index", "audio index failed", emit);
    for row in &manifest.audio {
        let bytes = match read_package_bytes(dir, &row.file) {
            Ok(bytes) => bytes,
            Err(error) => {
                emit(format!("audio {}: read failed: {error}", row.key));
                continue;
            }
        };
        if let Err(error) = runtime.load_audio(&row.guid, &bytes) {
            emit(format!("audio {}: {error}", row.key));
        }
    }

    // 8. The entry scene.
    let text = read_package_text(dir, &manifest.entry_scene.file)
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
                        emit(format!("entry scene: {text}"));
                    }
                }
            }
        }
    }

    // 9. The project script.
    let text = read_package_text(dir, &manifest.script.file)
        .map_err(|error| format!("script read failed: {error}"))?;
    runtime
        .set_script(&text)
        .map_err(|error| format!("script rejected: {error}"))?;

    Ok(Booted)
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

/// Boot a package from its directory. `user_dir` overrides the platform user
/// data root; `escape_closes` keeps Escape closing the window (true for a
/// command-line run, false inside a desktop bundle where it reaches the
/// script). Returns the process exit code.
pub fn run(
    package_dir: PathBuf,
    repl: Vec<String>,
    probe_options: Option<ProbeOptions>,
    user_dir: Option<PathBuf>,
    escape_closes: bool,
) -> u8 {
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
    let storage = select_storage(
        manifest
            .project
            .as_ref()
            .map(|project| project.name.as_str()),
        user_dir.as_deref(),
    );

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
        storage,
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
        occluded: false,
        audio_gate: None,
        scale: 1.0,
        escape_closes,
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
    storage: Box<dyn Storage>,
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
    /// The window is completely hidden: no frames are taken until it is
    /// visible again.
    occluded: bool,
    /// The runner's handle to the audio gate wrapping the runtime's sink.
    audio_gate: Option<GateHandle>,
    /// The window's scale factor as last seen; the logical size is measured
    /// with it when the platform reports a new one.
    scale: f64,
    /// Escape closes the window in a command-line run; a bundle launch
    /// forwards it to the script and leaves closing to the window button.
    escape_closes: bool,
}

impl PackageApp {
    /// Steps 3..12 of the boot sequence, synchronous over the package files.
    /// An `Err` is one fatal boot line; non-fatal lines are printed here.
    fn boot_steps(&mut self, runtime: &mut Runtime, surface: &mut Surface) -> Result<(), String> {
        boot_package(runtime, surface, &self.package_dir)?;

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
        match runtime.start_session(false, surface, None) {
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
        safe_scale(self.window.map_or(1.0, |window| window.scale_factor()))
    }

    /// Mirror a physical surface point into the script's pointer: the world
    /// and screen points when it resolves to finite coordinates, else clear
    /// both.
    fn forward_pointer(&mut self, x: f64, y: f64) {
        let Some(surface) = self.surface.as_ref() else {
            return;
        };
        let (width, height) = surface.size();
        let Some(runtime) = self.runtime.as_mut() else {
            return;
        };
        match runtime.screen_to_world(x as f32, y as f32, width as f32, height as f32) {
            Some(point) if point.x.is_finite() && point.y.is_finite() => {
                runtime.set_pointer(x as f32, y as f32, width as f32, height as f32);
            }
            _ => runtime.clear_pointer(),
        }
    }

    /// One physical key event: in a command-line run Escape keeps closing the
    /// window (not forwarded); a bundle launch forwards it to the script.
    /// The rest follow the shared key rule.
    fn key_event(&mut self, event_loop: &ActiveEventLoop, event: KeyEvent) {
        if self.escape_closes && matches!(event.physical_key, PhysicalKey::Code(KeyCode::Escape)) {
            if event.state == ElementState::Pressed {
                self.drain_storage();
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

    /// Whether a redraw should take a frame: an occluded window waits until
    /// it is visible again.
    fn accepts_redraw(&self) -> bool {
        !self.occluded
    }

    /// Compute this frame's clamped delta and settle a long suspend gap.
    fn begin_frame(&mut self) -> f32 {
        let now = Instant::now();
        let gap = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        if gap > SUSPEND_GAP_SECONDS {
            if let Some(runtime) = self.runtime.as_mut() {
                let _ = runtime.settle_suspended(gap);
            }
            if let Some(probe) = self.probe.as_mut() {
                probe.settle();
            }
            0.0
        } else {
            gap.min(MAX_FRAME_STEP) as f32
        }
    }

    /// Draw one frame into `view`, drain script lines, service storage,
    /// sample the probe and schedule the next redraw. Never runs while the
    /// window is occluded. Returns true when the probe finished sampling.
    fn redraw_view(&mut self, dt: f32, view: &mut dyn View) -> bool {
        if !self.accepts_redraw() {
            return false;
        }
        let probe_done = {
            let Some(runtime) = self.runtime.as_mut() else {
                return false;
            };
            let mut overlay = |_: &EngineWorld, _: f32| -> Option<OverlayQuad> { None };
            if let Err(error) = runtime.frame(
                dt,
                view,
                FrameHooks {
                    follow_script_camera: true,
                    overlay: &mut overlay,
                },
            ) {
                eprintln!("frame failed: {error}");
            }
            let mut probe_done = false;
            if self.probe.is_some() {
                let stats = runtime.stats(&*view);
                let dpr = self
                    .window
                    .map_or(1.0, |window| capped_scale(window.scale_factor()));
                let size = view.size();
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
            probe_done
        };
        self.service_storage();
        if probe_done {
            self.exit_code = 0;
        } else if let Some(window) = self.window {
            window.request_redraw();
        }
        probe_done
    }

    /// One redraw: advance and draw, drain script lines, service one save
    /// request, merge prefs, sample the probe, schedule the next redraw.
    /// Returns true when the probe finished sampling and the loop should exit.
    fn redraw(&mut self) -> bool {
        if !self.accepts_redraw() || self.runtime.is_none() {
            return false;
        }
        let Some(mut surface) = self.surface.take() else {
            return false;
        };
        let dt = self.begin_frame();
        let _ = surface.acquire();
        let probe_done = self.redraw_view(dt, &mut surface);
        self.surface = Some(surface);
        probe_done
    }

    /// Service one queued save request and merge pending prefs writes.
    fn service_storage(&mut self) {
        let Some(runtime) = self.runtime.as_mut() else {
            return;
        };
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
    }

    /// Flush the save and prefs queues completely before the loop exits: each
    /// `service_storage` call drains the prefs queue, so the loop ends once
    /// the save queue is empty after a full pass.
    fn drain_storage(&mut self) {
        loop {
            if self.runtime.is_none() {
                break;
            }
            self.service_storage();
            if self.save_queue.is_empty() {
                break;
            }
        }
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
                    .map_or(1.0, |window| capped_scale(window.scale_factor()));
                let size = self
                    .surface
                    .as_ref()
                    .map_or((0, 0), |surface| surface.size());
                let timed_out = probe.timed_out();
                let (report, samples) = probe.finish(state_hash, dpr, size);
                if timed_out {
                    eprintln!(
                        "probe timed out after {} sampled frames before reaching the target",
                        samples.len()
                    );
                }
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
        let scale = safe_scale(window.scale_factor());
        self.scale = scale;
        let logical = window.inner_size().to_logical::<f64>(scale);
        let (width, height) = surface_size((logical.width, logical.height), scale);
        surface.resize(width, height);
        let gate = GateHandle::new(GatedSink::new(audio_sink()));
        let mut runtime = Runtime::new(
            Box::new(HostServices { start: self.start }),
            Box::new(gate.clone()),
        );
        runtime.set_ui_scale(capped_scale(scale));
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
        self.audio_gate = Some(gate);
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
            WindowEvent::CloseRequested => {
                self.drain_storage();
                event_loop.exit();
            }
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
                self.forward_pointer(x, y);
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
                            self.forward_pointer(x, y);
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
                let scale = self.pointer_scale();
                let logical = size.to_logical::<f64>(scale);
                let (width, height) = surface_size((logical.width, logical.height), scale);
                if let Some(surface) = self.surface.as_mut() {
                    surface.resize(width, height);
                }
            }
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                mut inner_size_writer,
            } => {
                let new_scale = safe_scale(scale_factor);
                // The logical size is measured with the scale the window had
                // until now; the platform may have kept either size.
                if let Some(window) = self.window {
                    let logical = window.inner_size().to_logical::<f64>(self.scale);
                    let requested = logical.to_physical::<u32>(new_scale);
                    let _ = inner_size_writer.request_inner_size(requested);
                    let (width, height) = surface_size((logical.width, logical.height), new_scale);
                    if let Some(surface) = self.surface.as_mut() {
                        surface.resize(width, height);
                    }
                }
                if let Some(runtime) = self.runtime.as_mut() {
                    runtime.set_ui_scale(capped_scale(new_scale));
                }
                self.scale = new_scale;
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if occluded {
                    if let Some(gate) = &self.audio_gate {
                        gate.close();
                    }
                } else {
                    if let Some(gate) = &self.audio_gate {
                        gate.open();
                    }
                    if let Some(window) = self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested if self.redraw() => {
                self.drain_storage();
                event_loop.exit();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use colina_asset::TextureFilterSetting;
    use colina_engine::{
        Camera2d, Fit, GpuCounts, ParticleCols, ScaleCols, SpriteCols, TextCols, UiCols,
    };
    use colina_host::Services;

    use super::*;
    use crate::storage::MemoryStorage;
    use colina_binding::app::{PrefValue, PrefWrite, SaveSlotInfo};

    struct TestServices;

    impl Services for TestServices {
        fn now_ms(&self) -> f64 {
            0.0
        }

        fn sim_clock(&self) -> Box<dyn FnMut() -> f64> {
            Box::new(|| 0.0)
        }

        fn error(&self, _line: &str) {}
    }

    struct RecordingView {
        renders: Rc<RefCell<u32>>,
    }

    impl View for RecordingView {
        fn size(&self) -> (u32, u32) {
            (1280, 720)
        }

        fn visible_sprites(&self) -> u32 {
            0
        }

        fn gpu_counts(&self) -> GpuCounts {
            GpuCounts::default()
        }

        fn upload_texture(
            &mut self,
            _slot: u32,
            _width: u32,
            _height: u32,
            _rgba: &[u8],
            _filter: TextureFilterSetting,
        ) -> Result<(), String> {
            Ok(())
        }

        fn release_texture(&mut self, _slot: u32) {}

        fn upload_text_atlas(
            &mut self,
            _page: u32,
            _width: u32,
            _height: u32,
            _rgba: &[u8],
        ) -> Result<(), String> {
            Ok(())
        }

        fn set_camera(&mut self, _camera: Camera2d, _fit: Fit) {}

        fn render(
            &mut self,
            _cols: SpriteCols<'_>,
            _overlay: Option<OverlayQuad>,
            _particles: Option<ParticleCols<'_>>,
            _text: Option<TextCols<'_>>,
            _ui: Option<UiCols<'_>>,
            _scale: Option<ScaleCols<'_>>,
        ) -> Result<(), String> {
            *self.renders.borrow_mut() += 1;
            Ok(())
        }
    }

    fn test_manifest() -> BuildManifest {
        let text = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "test"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "script.js"},
            "font": {"file": "font.ttf"}
        }"#;
        parse_manifest(text)
            .expect("manifest parses")
            .manifest
            .expect("manifest validates")
    }

    fn test_app() -> PackageApp {
        PackageApp {
            package_dir: PathBuf::from("."),
            manifest: test_manifest(),
            repl: Vec::new(),
            storage: Box::new(MemoryStorage::new()),
            saves_enabled: true,
            start: Instant::now(),
            window: None,
            surface: None,
            runtime: Some(Runtime::new(
                Box::new(TestServices),
                Box::new(SilentSink::new()),
            )),
            probe: None,
            last_frame: Instant::now(),
            save_queue: VecDeque::new(),
            prefs_write_warned: false,
            exit_code: 0,
            started: false,
            modifiers: ModifiersState::empty(),
            ui_pressed: false,
            last_pointer: None,
            occluded: false,
            audio_gate: None,
            scale: 1.0,
            escape_closes: true,
        }
    }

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

    #[test]
    fn service_storage_processes_one_request_per_call_and_drain_flushes_the_rest() {
        let mut app = test_app();
        for slot in 1..=3 {
            app.save_queue.push_back(SaveRequest::Store {
                slot,
                label: format!("slot {slot}"),
                bytes: vec![slot as u8],
            });
        }
        app.service_storage();
        assert_eq!(app.storage.list().len(), 1, "one save request per frame");
        app.drain_storage();
        let slots: Vec<u32> = app.storage.list().iter().map(|row| row.slot).collect();
        assert_eq!(slots, vec![1, 2, 3]);
        assert_eq!(app.storage.read(3).expect("slot 3"), vec![3]);
        assert!(app.save_queue.is_empty());
    }

    #[test]
    fn an_occluded_app_takes_no_frames_until_visible() {
        let mut app = test_app();
        let renders = Rc::new(RefCell::new(0u32));
        let mut view = RecordingView {
            renders: Rc::clone(&renders),
        };
        app.occluded = true;
        assert!(!app.redraw_view(1.0 / 60.0, &mut view));
        assert_eq!(*renders.borrow(), 0, "an occluded window takes no frame");

        app.occluded = false;
        assert!(!app.redraw_view(1.0 / 60.0, &mut view));
        assert_eq!(*renders.borrow(), 1, "a visible window draws one frame");
    }

    fn write_package_file(dir: &Path, name: &str, bytes: &[u8]) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create fixture directory");
        }
        std::fs::write(path, bytes).expect("write fixture file");
    }

    #[test]
    fn a_broken_package_table_is_one_boot_problem_and_a_missing_tables_field_passes() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "colina-boot-tables-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp package");
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        write_package_file(
            &dir,
            "scene.scene",
            &std::fs::read(assets.join("scenes/boot.scene")).expect("boot scene fixture"),
        );
        write_package_file(
            &dir,
            "boot.js",
            &std::fs::read(assets.join("scripts/boot.js")).expect("boot script fixture"),
        );
        write_package_file(
            &dir,
            "font.ttf",
            &std::fs::read(assets.join("fonts/colina-placeholder.ttf")).expect("font fixture"),
        );
        let base = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "boot-tables"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "boot.js"},
            "font": {"file": "font.ttf"}
        }"#;
        write_package_file(&dir, "build.cln", base.as_bytes());
        let files = crate::check::check_package(&dir)
            .expect("an old manifest without tables passes the check");
        assert_eq!(files, 4);

        let broken = base.replace(
            "\"font\": {\"file\": \"font.ttf\"}",
            r#""font": {"file": "font.ttf"},
            "tables": [
                {"key": "data/demo.asset", "guid": "0189a000-0000-7000-8000-000000000008", "text": "not a table"}
            ]"#,
        );
        assert_ne!(broken, base, "the manifest replacement matches");
        write_package_file(&dir, "build.cln", broken.as_bytes());
        let problems =
            crate::check::check_package(&dir).expect_err("a broken package table fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("tables: "),
            "the broken table is one problem line: {problems:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_broken_package_prefab_and_a_missing_prefab_reference_are_check_problems() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        const PREFAB_GUID: &str = "0189a000-0000-7000-8000-000000000041";
        const MISSING_GUID: &str = "0189a000-0000-7000-8000-000000000042";
        let dir = std::env::temp_dir().join(format!(
            "colina-boot-prefabs-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp package");
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let scene_with_prefab = |guid: &str| {
            serde_json::json!({
                "format": "colina",
                "version": 1,
                "kind": "scene",
                "next_local_id": 2,
                "nodes": [{
                    "id": 1,
                    "parent": null,
                    "order": 0,
                    "name": "Instance",
                    "components": {},
                    "prefab": { "guid": guid, "overrides": [] }
                }]
            })
            .to_string()
        };
        write_package_file(
            &dir,
            "boot.js",
            &std::fs::read(assets.join("scripts/boot.js")).expect("boot script fixture"),
        );
        write_package_file(
            &dir,
            "font.ttf",
            &std::fs::read(assets.join("fonts/colina-placeholder.ttf")).expect("font fixture"),
        );
        let base = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "boot-prefabs"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "boot.js"},
            "font": {"file": "font.ttf"}
        }"#;
        write_package_file(&dir, "build.cln", base.as_bytes());
        write_package_file(
            &dir,
            "scene.scene",
            scene_with_prefab(MISSING_GUID).as_bytes(),
        );
        let problems = crate::check::check_package(&dir)
            .expect_err("an instance whose prefab is missing fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("entry scene: ") && problems[0].contains(MISSING_GUID),
            "the missing prefab is one entry scene problem: {problems:?}"
        );

        let prefab = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "prefab",
            "next_local_id": 2,
            "nodes": [{
                "id": 1,
                "parent": null,
                "order": 0,
                "name": "Turret",
                "components": { "Transform": { "translation": [0.0, 0.0] } }
            }]
        })
        .to_string();
        let manifest_with_prefab = |text: &str| {
            serde_json::json!({
                "format": "colina",
                "kind": "desktop",
                "version": 1,
                "project": {"name": "boot-prefabs"},
                "entryScene": {"file": "scene.scene"},
                "script": {"file": "boot.js"},
                "font": {"file": "font.ttf"},
                "prefabs": [{
                    "key": "prefabs/turret.prefab",
                    "guid": PREFAB_GUID,
                    "text": text
                }]
            })
            .to_string()
        };
        write_package_file(&dir, "build.cln", manifest_with_prefab(&prefab).as_bytes());
        write_package_file(
            &dir,
            "scene.scene",
            scene_with_prefab(PREFAB_GUID).as_bytes(),
        );
        assert_eq!(
            crate::check::check_package(&dir),
            Ok(4),
            "a package prefab loads before the entry scene resolves it"
        );

        let broken_structural = serde_json::json!({
            "format": "colina",
            "version": 1,
            "kind": "scene",
            "next_local_id": 2,
            "nodes": [{
                "id": 1,
                "parent": null,
                "order": 0,
                "name": "Instance",
                "components": {},
                "prefab": {
                    "guid": PREFAB_GUID,
                    "overrides": [],
                    "addedComponents": [{"node": 99, "component": "SpriteColor", "value": {"r": 1, "g": 2, "b": 3, "a": 4}}]
                }
            }]
        })
        .to_string();
        write_package_file(&dir, "scene.scene", broken_structural.as_bytes());
        let problems = crate::check::check_package(&dir)
            .expect_err("a broken structural override entry fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("entry scene: ")
                && problems[0].contains("structural override dropped"),
            "the bad structural entry is one entry scene problem: {problems:?}"
        );
        write_package_file(
            &dir,
            "scene.scene",
            scene_with_prefab(PREFAB_GUID).as_bytes(),
        );

        let broken_prefab = prefab.replace("\"kind\":\"prefab\"", "\"kind\":\"scene\"");
        assert_ne!(broken_prefab, prefab);
        write_package_file(
            &dir,
            "build.cln",
            manifest_with_prefab(&broken_prefab).as_bytes(),
        );
        let problems =
            crate::check::check_package(&dir).expect_err("a bad prefab row fails the check");
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(
            problems[0].starts_with("prefabs: ") && problems[0].contains("prefabs/turret.prefab"),
            "the broken prefab is one problem line: {problems:?}"
        );
        assert!(
            problems[1].starts_with("entry scene: ") && problems[1].contains(PREFAB_GUID),
            "the refused prefab leaves its entry scene instance missing: {problems:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_package_with_two_scenes_boots_with_every_scene_loaded() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "colina-boot-scenes-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp package");
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let scene = std::fs::read(assets.join("scenes/boot.scene")).expect("boot scene fixture");
        write_package_file(&dir, "scene.scene", &scene);
        write_package_file(&dir, "scenes/extra.scene", &scene);
        write_package_file(
            &dir,
            "boot.js",
            &std::fs::read(assets.join("scripts/boot.js")).expect("boot script fixture"),
        );
        write_package_file(
            &dir,
            "font.ttf",
            &std::fs::read(assets.join("fonts/colina-placeholder.ttf")).expect("font fixture"),
        );
        let manifest = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "boot-scenes"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "boot.js"},
            "font": {"file": "font.ttf"},
            "scenes": [
                {"key": "scene.scene", "file": "scene.scene"},
                {"key": "scenes/extra.scene", "file": "scenes/extra.scene"}
            ]
        }"#;
        write_package_file(&dir, "build.cln", manifest.as_bytes());
        let mut runtime = Runtime::new(Box::new(TestServices), Box::new(SilentSink::new()));
        let mut view = RecordingView {
            renders: Rc::new(RefCell::new(0)),
        };
        let mut lines = Vec::new();
        let booted = boot_package_lines(&mut runtime, &mut view, &dir, &mut lines);
        assert!(
            booted.is_ok(),
            "boot failed: {:?} lines={lines:?}",
            booted.err()
        );
        assert!(
            lines.is_empty(),
            "both scenes load without a problem line: {lines:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
