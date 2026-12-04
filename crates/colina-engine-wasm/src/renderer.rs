//! wgpu 2D sprite viewport bound to an HTML `<canvas>`.
//!
//! Same pipeline as `crates/runtime/src/renderer.rs` (one instanced quad, one
//! camera uniform), but the surface comes from a canvas instead of a winit
//! window, so the editor's viewport is the *same* renderer the game ships with.

use colina_engine::{OverlayQuad, SpriteCols};
use web_sys::HtmlCanvasElement;

const CAMERA_BINDING: u32 = 0;
const MAX_INSTANCES: u64 = 1 << 16;
const STRIDE: u64 = 7 * 4; // vec2 pos, f32 scale, vec4 color

/// team -> rgb (team 2 is reserved for the editor selection outline ring).
pub fn team_color(team: u8) -> (f32, f32, f32) {
    match team {
        0 => (0.212, 0.541, 0.867),
        1 => (0.886, 0.294, 0.290),
        _ => (1.0, 0.827, 0.239),
    }
}

pub struct CanvasRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    capacity: u64,
    /// Column-store -> GPU interleaved packing buffer (persistent reuse: no per-frame alloc).
    pack: Vec<f32>,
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

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("camera layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: CAMERA_BINDING,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "../../../assets/shaders/sprite.wgsl"
            ))),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprite layout"),
            bind_group_layouts: &[Some(&camera_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprite pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2,
                        1 => Float32,
                        2 => Float32x4,
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            cache: None,
            multiview_mask: None,
        });

        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: CAMERA_BINDING,
                resource: camera.as_entire_binding(),
            }],
        });
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: MAX_INSTANCES * STRIDE,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let renderer = Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            camera,
            camera_bind_group,
            instance_buffer,
            capacity: MAX_INSTANCES,
            pack: Vec::new(),
        };
        renderer
            .surface
            .configure(&renderer.device, &renderer.config);
        Ok(renderer)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Column-store rendering: pack `SpriteCols` in one pass into persistent scratch
    /// (f64 -> f32); overlay at the bottom (selection ring: larger quad covered, leaving the outline).
    /// Rows follow `render_index` (row order if missing); out-of-range rows are skipped.
    pub fn render(
        &mut self,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
    ) -> Result<(), String> {
        // Defense in depth: clamp to aligned column lengths (mismatch draws fewer, never out-of-bounds panic)
        let n = cols
            .size
            .len()
            .min(cols.x.len())
            .min(cols.y.len())
            .min(cols.team.len());
        let upper = (n + usize::from(overlay.is_some())) as u64;
        if upper > self.capacity {
            let capacity = upper.next_power_of_two();
            self.instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: capacity * STRIDE,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = capacity;
        }

        let mut count = 0u64;
        if upper > 0 {
            self.pack.clear();
            self.pack.reserve(upper as usize * 7);
            if let Some(o) = overlay {
                let (r, g, b) = team_color(o.team);
                self.pack
                    .extend_from_slice(&[o.x, o.y, o.size, r, g, b, 1.0]);
            }
            let indexed = cols.render_index.len() == n;
            for position in 0..n {
                // Sort permutation maps pack position → SoA row; a bad index is skipped.
                let row = if indexed {
                    cols.render_index[position] as usize
                } else {
                    position
                };
                if row >= n {
                    continue;
                }
                let (r, g, b) = team_color(cols.team[row]);
                self.pack.extend_from_slice(&[
                    cols.x[row] as f32,
                    cols.y[row] as f32,
                    cols.size[row],
                    r,
                    g,
                    b,
                    1.0,
                ]);
            }
            count = (self.pack.len() / 7) as u64;
            if count > 0 {
                self.queue
                    .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.pack));
            }
        }

        // top-left origin, y down, 1280x720 world units
        let proj = glam::camera::rh::proj::opengl::orthographic(0.0, 1280.0, 720.0, 0.0, -1.0, 1.0);
        let cols = proj.to_cols_array();
        self.queue
            .write_buffer(&self.camera, 0, bytemuck::cast_slice(&cols[..]));

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(format!("acquire surface: {other:?}")),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.055,
                            g: 0.063,
                            b: 0.078,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            if count > 0 {
                pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
                pass.draw(0..6, 0..count as u32);
            }
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }
}
