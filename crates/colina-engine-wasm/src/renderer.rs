//! wgpu viewport bound to an HTML `<canvas>`: the host's surface, device and
//! present path around the shared sprite renderer.
//!
//! This module is host glue only. Every drawing rule — packing, team colours,
//! overlay order, view and letterbox, buffer growth — lives in
//! `colina_render::Renderer`, so the canvas viewport and the native shell
//! cannot drift apart.

use colina_asset::TextureFilterSetting;
use colina_engine::{
    Camera2d, Fit, GpuCounts, OverlayQuad, ParticleCols, ScaleCols, SpriteCols, TextCols, TileCols,
    UiCols,
};
use colina_host::View;
use colina_render::{Renderer, Target, TextureFilter};
use web_sys::HtmlCanvasElement;

/// Which graphics backend the canvas viewport acquires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    /// WebGPU first; WebGL2 only when no WebGPU adapter can be obtained.
    Auto,
    /// WebGPU only: an acquisition failure is an error, never a fallback.
    WebGpu,
    /// WebGL2 only: an acquisition failure is an error, never a fallback.
    WebGl2,
}

impl BackendChoice {
    /// Parse the selector the JS surface carries: `auto`, `webgpu` or `webgl2`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "webgpu" => Ok(Self::WebGpu),
            "webgl2" => Ok(Self::WebGl2),
            other => Err(format!(
                "unknown backend {other:?}: expected auto, webgpu or webgl2"
            )),
        }
    }
}

/// A canvas surface and the adapter that will draw into it. `gl` marks the
/// browser's GL backend, whose device needs the WebGL2 limit set.
struct Acquired {
    surface: wgpu::Surface<'static>,
    adapter: wgpu::Adapter,
    gl: bool,
}

/// Request a WebGPU adapter from a WebGPU-only instance. No canvas is touched:
/// a canvas holds one context type, and this may still fail into a WebGL2
/// fallback that needs the same canvas.
async fn webgpu_adapter() -> Result<(wgpu::Instance, wgpu::Adapter), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::BROWSER_WEBGPU,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| format!("request webgpu adapter: {e}"))?;
    Ok((instance, adapter))
}

/// Bind the canvas to the WebGPU adapter. Only called once an adapter exists.
fn webgpu_surface(
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    canvas: HtmlCanvasElement,
) -> Result<Acquired, String> {
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| format!("create webgpu canvas surface: {e}"))?;
    Ok(Acquired {
        surface,
        adapter,
        gl: false,
    })
}

/// Build a GL-only instance, bind the canvas to it and request its adapter.
/// The GL backend enumerates an adapter only from a surface that already holds
/// a webgl2 context, so here the surface comes first.
async fn webgl2_target(canvas: HtmlCanvasElement) -> Result<Acquired, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        // WebGL cannot block on a GPU fence (the browser clamps the client
        // wait to zero), and the capture readback polls for its map callback
        // with a wait, so its fences complete once the work is submitted.
        backend_options: wgpu::BackendOptions {
            gl: wgpu::GlBackendOptions {
                fence_behavior: wgpu::GlFenceBehavior::AutoFinish,
                ..Default::default()
            },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| format!("create webgl2 canvas surface: {e}"))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| format!("request webgl2 adapter: {e}"))?;
    Ok(Acquired {
        surface,
        adapter,
        gl: true,
    })
}

/// Pick the backend and give it a surface on `canvas`.
async fn acquire(backend: BackendChoice, canvas: HtmlCanvasElement) -> Result<Acquired, String> {
    match backend {
        BackendChoice::WebGpu => {
            let (instance, adapter) = webgpu_adapter().await?;
            webgpu_surface(instance, adapter, canvas)
        }
        BackendChoice::WebGl2 => webgl2_target(canvas).await,
        BackendChoice::Auto => match webgpu_adapter().await {
            Ok((instance, adapter)) => webgpu_surface(instance, adapter, canvas),
            Err(webgpu_error) => webgl2_target(canvas).await.map_err(|webgl2_error| {
                format!("{webgpu_error}; webgl2 fallback also failed: {webgl2_error}")
            }),
        },
    }
}

pub struct CanvasRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

impl CanvasRenderer {
    /// Build the viewport on one backend. A forced backend never falls back:
    /// if it cannot produce an adapter, a device or a surface configuration,
    /// the error is returned.
    pub async fn with_backend(
        canvas: HtmlCanvasElement,
        width: u32,
        height: u32,
        backend: BackendChoice,
    ) -> Result<Self, String> {
        let acquired = acquire(backend, canvas).await?;

        let mut descriptor = wgpu::DeviceDescriptor {
            label: Some("colina wasm device"),
            ..Default::default()
        };
        if acquired.gl {
            // WebGL2 has no compute, so the stock limits are rejected, and its
            // stock texture limit (2048) is below a high-DPI canvas; take the
            // adapter's resolutions and the WebGL2 floor for everything else.
            descriptor.required_limits = wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(acquired.adapter.limits());
        }
        let (device, queue) = acquired
            .adapter
            .request_device(&descriptor)
            .await
            .map_err(|e| format!("request device: {e}"))?;

        let mut config = acquired
            .surface
            .get_default_config(&acquired.adapter, width.max(1), height.max(1))
            .ok_or_else(|| "canvas surface unsupported by adapter".to_string())?;
        config.present_mode = wgpu::PresentMode::AutoVsync;

        let renderer = Renderer::new(device.clone(), queue.clone(), config.format)?;
        acquired.surface.configure(&device, &config);

        Ok(Self {
            surface: acquired.surface,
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

    /// Sprites the last drawn frame kept after view culling.
    pub fn visible_sprites(&self) -> u32 {
        self.renderer.visible_sprites()
    }

    /// Sprite texture draw runs submitted by the last drawn frame.
    pub fn draw_runs(&self) -> u32 {
        self.renderer.draw_runs()
    }

    /// Upload RGBA8 sRGB pixels into a texture slot; the asset loader calls
    /// this once per finished bake. Every rule (slot bounds, size, row stride)
    /// stays in the shared renderer.
    pub fn upload_texture(
        &mut self,
        slot: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
        filter: TextureFilter,
    ) -> Result<(), String> {
        self.renderer
            .upload_texture(slot, width, height, rgba, filter)
    }

    /// Drop a texture slot the loader unloaded. Sprites that still name the
    /// slot draw the white texture until they are rebound (see
    /// [`Renderer::release_texture`]).
    pub fn release_texture(&mut self, slot: u32) {
        self.renderer.release_texture(slot);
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

    /// Draw through a camera framed onto the surface (see [`Renderer::set_camera`]).
    pub fn set_camera(&mut self, camera: Camera2d, fit: Fit) {
        self.renderer.set_camera(camera, fit);
    }

    /// Upload one host glyph page (see [`Renderer::upload_text_atlas`]).
    pub fn upload_text_atlas(
        &mut self,
        page: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        self.renderer.upload_text_atlas(page, width, height, rgba)
    }

    /// The surface size in pixels: what a frame draws into, and what the
    /// panel layer computes its logical viewport from.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Draw one frame and present it (see [`Renderer::render_with_tiles`]).
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_tiles(
        &mut self,
        cols: SpriteCols<'_>,
        tiles: Option<TileCols<'_>>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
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

    /// Draw one frame and present it (see [`Renderer::render_with_scale`]).
    pub fn render(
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

    /// The device the viewport runs on; the capture entry draws on it too.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue the viewport submits on.
    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

impl View for CanvasRenderer {
    fn size(&self) -> (u32, u32) {
        CanvasRenderer::size(self)
    }

    fn visible_sprites(&self) -> u32 {
        CanvasRenderer::visible_sprites(self)
    }

    fn draw_runs(&self) -> u32 {
        CanvasRenderer::draw_runs(self)
    }

    fn gpu_counts(&self) -> GpuCounts {
        CanvasRenderer::gpu_counts(self)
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
        CanvasRenderer::upload_texture(self, slot, width, height, rgba, filter)
    }

    fn release_texture(&mut self, slot: u32) {
        CanvasRenderer::release_texture(self, slot);
    }

    fn upload_text_atlas(
        &mut self,
        page: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        CanvasRenderer::upload_text_atlas(self, page, width, height, rgba)
    }

    fn set_camera(&mut self, camera: Camera2d, fit: Fit) {
        CanvasRenderer::set_camera(self, camera, fit);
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
        CanvasRenderer::render(self, cols, overlay, particles, text, ui, scale)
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
        CanvasRenderer::render_with_tiles(self, cols, tiles, overlay, particles, text, ui, scale)
    }
}
