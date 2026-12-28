//! Native window surface and platform services for the shared host runtime.

use std::time::Instant;

use colina_asset::TextureFilterSetting;
use colina_engine::{
    Camera2d, Fit, GpuCounts, OverlayQuad, ParticleCols, ScaleCols, SpriteCols, TextCols, TileCols,
    UiCols,
};
use colina_host::{Services, View};
use colina_render::{Renderer, Target, TextureFilter};
use winit::window::Window;

/// The window's surface and device, plus the sprite renderer they feed.
pub struct Surface {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    pending: Option<wgpu::SurfaceTexture>,
}

impl Surface {
    pub async fn new(window: &'static Window) -> Result<Self, String> {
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
            pending: None,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Acquire the next surface texture ahead of the frame so its vsync wait
    /// stays outside the runtime's frame timing.
    pub fn acquire(&mut self) -> Result<(), String> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                self.pending = Some(texture);
                Ok(())
            }
            other => {
                self.pending = None;
                Err(format!("acquire surface: {other:?}"))
            }
        }
    }
}

impl View for Surface {
    fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    fn visible_sprites(&self) -> u32 {
        self.renderer.visible_sprites()
    }

    fn draw_runs(&self) -> u32 {
        self.renderer.draw_runs()
    }

    fn gpu_counts(&self) -> GpuCounts {
        self.renderer.gpu_counts()
    }

    fn upload_texture(
        &mut self,
        slot: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
        filter: TextureFilterSetting,
    ) -> Result<(), String> {
        let filter = match filter {
            TextureFilterSetting::Nearest => TextureFilter::Nearest,
            TextureFilterSetting::Linear => TextureFilter::Linear,
        };
        self.renderer
            .upload_texture(slot, width, height, rgba, filter)
    }

    fn release_texture(&mut self, slot: u32) {
        self.renderer.release_texture(slot);
    }

    fn upload_text_atlas(
        &mut self,
        page: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        self.renderer.upload_text_atlas(page, width, height, rgba)
    }

    fn set_camera(&mut self, camera: Camera2d, fit: Fit) {
        self.renderer.set_camera(camera, fit);
    }

    fn render(
        &mut self,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        self.render_with_tiles(cols, None, overlay, particles, text, ui, scale)
    }

    fn render_with_tiles(
        &mut self,
        cols: SpriteCols<'_>,
        tiles: Option<TileCols<'_>>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        let frame = match self.pending.take() {
            Some(texture) => texture,
            None => match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(texture)
                | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
                wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                other => return Err(format!("acquire surface: {other:?}")),
            },
        };
        {
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.renderer.render_with_tiles(
                Target {
                    view: &view,
                    width: self.config.width,
                    height: self.config.height,
                },
                cols,
                tiles,
                overlay,
                particles,
                text,
                ui,
                scale,
            )?;
        }
        self.queue.present(frame);
        Ok(())
    }
}

/// Native implementations of the runtime's platform services.
pub struct HostServices {
    pub start: Instant,
}

impl Services for HostServices {
    fn now_ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }

    fn sim_clock(&self) -> Box<dyn FnMut() -> f64> {
        let start = self.start;
        Box::new(move || start.elapsed().as_secs_f64() * 1000.0)
    }

    fn error(&self, line: &str) {
        eprintln!("{line}");
    }
}
