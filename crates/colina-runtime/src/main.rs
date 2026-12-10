use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use colina_binding::AppSim;
use colina_engine::SpriteCols;
use colina_render::{Renderer, Target};

const ARENA_W: f32 = 1280.0;
const ARENA_H: f32 = 720.0;

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let headless = args.iter().any(|a| a == "--headless" || a == "-h");
    if headless {
        run_headless();
    } else if let Err(error) = run_window() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run_headless() {
    let mut sim = AppSim::new();
    println!("== colina headless sim ==");
    for frame in 0..600u64 {
        sim.tick(1.0 / 60.0);
        if frame % 120 == 0 {
            println!(
                "frame {frame:>4}: entities={} monsters={} players={}",
                sim.entities(),
                sim.monsters(),
                sim.players()
            );
        }
    }
    sim.call_script("report");
}

/// The window's surface and device, plus the sprite renderer they feed.
struct Viewport {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

impl Viewport {
    async fn new(window: &'static Window) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(window)
            .map_err(|error| format!("create window surface: {error}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| format!("request adapter: {error}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("colina device"),
                ..Default::default()
            })
            .await
            .map_err(|error| format!("request device: {error}"))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| "window surface format is unsupported by the adapter".to_string())?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let renderer = Renderer::new(device.clone(), queue.clone(), config.format)?;
        Ok(Self {
            surface,
            device,
            queue,
            config,
            renderer,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    fn render(&mut self, cols: SpriteCols<'_>) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(format!("acquire surface: {other:?}")),
        };
        {
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            // The native shell has no view, no overlay and no panel layer: the
            // whole arena in the fixed 1280x720 orthographic projection.
            self.renderer.render(
                Target {
                    view: &view,
                    width: self.config.width,
                    height: self.config.height,
                },
                cols,
                None,
                None,
                None,
            )?;
        }
        self.queue.present(frame);
        Ok(())
    }
}

/// Render errors repeat every frame while the surface stays bad; the log
/// keeps one line per state change instead of one line per frame.
#[derive(Default)]
struct RenderErrorLog {
    last: Option<String>,
}

impl RenderErrorLog {
    /// True when `error` differs from the last logged one, i.e. when it is
    /// worth a line; a repeated identical error stays quiet.
    fn is_new(&mut self, error: &str) -> bool {
        if self.last.as_deref() == Some(error) {
            return false;
        }
        self.last = Some(error.to_owned());
        true
    }

    /// A clean frame ends the streak, so a later failure logs again.
    fn clear(&mut self) {
        self.last = None;
    }
}

struct WindowApp {
    window: Option<&'static Window>,
    viewport: Option<Viewport>,
    sim: AppSim,
    last_frame: Instant,
    frame: u64,
    render_errors: RenderErrorLog,
    /// Rendering setup failure; the event loop stops and `main` exits non-zero.
    fatal: Option<String>,
}

impl WindowApp {
    fn new() -> Self {
        let mut sim = AppSim::new();
        // The native shell is not the simulation: the wall clock only feeds the
        // host-side `script_frame_ms` meter.
        let start = Instant::now();
        sim.set_clock(Box::new(move || start.elapsed().as_secs_f64() * 1000.0));
        Self {
            window: None,
            viewport: None,
            sim,
            last_frame: Instant::now(),
            frame: 0,
            render_errors: RenderErrorLog::default(),
            fatal: None,
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: String) {
        self.fatal = Some(error);
        event_loop.exit();
    }
}

impl ApplicationHandler for WindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("colina — Rust route skeleton")
            .with_inner_size(winit::dpi::LogicalSize::new(ARENA_W as f64, ARENA_H as f64));
        let window = match event_loop.create_window(attrs) {
            Ok(window) => window,
            Err(error) => {
                let message = format!("create window: {error}");
                self.fail(event_loop, message);
                return;
            }
        };
        let window: &'static Window = Box::leak(Box::new(window));
        window.request_redraw();
        match pollster::block_on(Viewport::new(window)) {
            Ok(viewport) => {
                self.window = Some(window);
                self.viewport = Some(viewport);
            }
            Err(error) => self.fail(event_loop, error),
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                // These keys are shell shortcuts only: this skeleton never
                // feeds InputState or the pointer, so a script's input API
                // answers false/null here. The wasm host is the complete
                // input surface.
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                        PhysicalKey::Code(KeyCode::KeyM) => {
                            let mut engine = self.sim.engine.borrow_mut();
                            engine.spawn_monster(ARENA_W * 0.5, ARENA_H * 0.5);
                        }
                        PhysicalKey::Code(KeyCode::KeyC) => {
                            self.sim.engine.borrow_mut().clear_monsters();
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(viewport) = self.viewport.as_mut() {
                    viewport.resize(size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(viewport), Some(window)) = (self.viewport.as_mut(), self.window.as_ref())
                else {
                    return;
                };
                let now = Instant::now();
                let gap = (now - self.last_frame).as_secs_f64();
                self.last_frame = now;
                // A gap past one second is a host suspend (hidden window,
                // sleep), not a slow frame: hand the raw gap to the script's
                // `settle(seconds)` once, then advance by the usual clamped step.
                if gap > 1.0 {
                    self.sim.settle_suspended(gap);
                }
                let dt = (gap as f32).min(0.05);

                self.sim.advance(dt);
                // No panel layer in this shell: a script's UI commands are
                // taken and dropped, so the queue never fills up.
                let _ = self.sim.drain_ui_commands();

                self.frame += 1;
                if self.frame.is_multiple_of(120) {
                    println!(
                        "frame {:>6}: entities={} monsters={}",
                        self.frame,
                        self.sim.entities(),
                        self.sim.monsters()
                    );
                }

                if let Err(error) = self.sim.with_sprite_columns(|cols| viewport.render(cols)) {
                    if self.render_errors.is_new(&error) {
                        eprintln!("render error: {error}");
                    }
                } else {
                    self.render_errors.clear();
                }
                // A failed frame is retried on the next redraw; AutoVsync
                // paces acquisition, so this is not a hot spin.
                window.request_redraw();
            }
            _ => {}
        }
    }
}

fn run_window() -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|error| format!("create event loop: {error}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = WindowApp::new();
    event_loop
        .run_app(&mut app)
        .map_err(|error| format!("event loop: {error}"))?;
    match app.fatal {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::RenderErrorLog;

    #[test]
    fn render_errors_log_once_per_state_change() {
        let mut log = RenderErrorLog::default();
        assert!(log.is_new("device lost"));
        assert!(
            !log.is_new("device lost"),
            "an unchanged error stays silent"
        );
        assert!(log.is_new("surface lost"), "a changed error logs again");
        log.clear();
        assert!(
            log.is_new("device lost"),
            "a clean frame makes the next failure new"
        );
    }
}
