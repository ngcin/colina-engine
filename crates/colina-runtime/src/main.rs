use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use colina_binding::AppSim;

use crate::renderer::Renderer;

mod renderer;

const ARENA_W: f32 = 1280.0;
const ARENA_H: f32 = 720.0;

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let headless = args.iter().any(|a| a == "--headless" || a == "-h");
    if headless {
        run_headless();
    } else {
        run_window();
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

struct WindowApp {
    window: Option<&'static Window>,
    renderer: Option<Renderer>,
    sim: AppSim,
    last_frame: Instant,
    frame: u64,
}

impl WindowApp {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            sim: AppSim::new(),
            last_frame: Instant::now(),
            frame: 0,
        }
    }
}

impl ApplicationHandler for WindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("colina — Rust route skeleton")
            .with_inner_size(winit::dpi::LogicalSize::new(ARENA_W as f64, ARENA_H as f64));
        let window = event_loop
            .create_window(attrs)
            .expect("create_window failed");
        // Leak the window: wgpu's Surface is 'static, and the window must
        // outlive it. One window per app run, freed at process exit.
        let window: &'static Window = Box::leak(Box::new(window));
        window.request_redraw();
        let renderer = pollster::block_on(Renderer::new(window));
        self.window = Some(window);
        self.renderer = Some(renderer);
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
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(renderer), Some(window)) = (self.renderer.as_mut(), self.window.as_ref())
                else {
                    return;
                };
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.05);
                self.last_frame = now;

                self.sim.advance(dt);

                self.frame += 1;
                if self.frame.is_multiple_of(120) {
                    println!(
                        "frame {:>6}: entities={} monsters={}",
                        self.frame,
                        self.sim.entities(),
                        self.sim.monsters()
                    );
                }

                if let Err(err) = self
                    .sim
                    .with_sprite_columns(|cols| renderer.render(cols, None))
                {
                    eprintln!("render error: {err}");
                }
                window.request_redraw();
            }
            _ => {}
        }
    }
}

fn run_window() {
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = WindowApp::new();
    event_loop.run_app(&mut app).expect("event loop run failed");
}
