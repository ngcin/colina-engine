//! wgpu viewport bound to an HTML `<canvas>`: the host's surface, device and
//! present path around the shared sprite renderer.
//!
//! This module is host glue only. Every drawing rule — packing, team colours,
//! overlay order, view and letterbox, buffer growth — lives in
//! `colina_render::Renderer`, so the canvas viewport and the native shell
//! cannot drift apart.

use colina_engine::{GpuCounts, OverlayQuad, SpriteCols};
use colina_render::{Renderer, Target};
use web_sys::HtmlCanvasElement;

pub struct CanvasRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

impl CanvasRenderer {
    pub async fn new(canvas: HtmlCanvasElement, width: u32, height: u32) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("create canvas surface: {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("request adapter: {e}"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("colina wasm device"),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request device: {e}"))?;

        let mut config = surface
            .get_default_config(&adapter, width.max(1), height.max(1))
            .ok_or_else(|| "canvas surface unsupported by adapter".to_string())?;
        config.present_mode = wgpu::PresentMode::AutoVsync;

        let renderer = Renderer::new(device.clone(), queue.clone(), config.format)?;
        surface.configure(&device, &config);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            renderer,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// GPU objects the renderer created and still owns, by kind.
    pub fn gpu_counts(&self) -> GpuCounts {
        self.renderer.gpu_counts()
    }

    /// Set the world rectangle the viewport shows and the surface-pixel rectangle
    /// it draws into (letterbox). See [`Renderer::set_view`].
    // Eight flat numbers on purpose: this is the wasm-bindgen surface the host
    // application calls (one world rectangle, one letterbox rectangle).
    #[allow(clippy::too_many_arguments)]
    pub fn set_view(
        &mut self,
        world_left: f32,
        world_top: f32,
        world_w: f32,
        world_h: f32,
        surface_x: f32,
        surface_y: f32,
        surface_w: f32,
        surface_h: f32,
    ) {
        self.renderer.set_view(
            world_left, world_top, world_w, world_h, surface_x, surface_y, surface_w, surface_h,
        );
    }

    pub fn render(
        &mut self,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
    ) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(format!("acquire surface: {other:?}")),
        };
        {
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.renderer.render(
                Target {
                    view: &view,
                    width: self.config.width,
                    height: self.config.height,
                },
                cols,
                overlay,
            )?;
        }
        self.queue.present(frame);
        Ok(())
    }

    /// The device the viewport runs on; the capture entry draws on it too.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue the viewport submits on.
    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}
