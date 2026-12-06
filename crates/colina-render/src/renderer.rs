//! The surface-agnostic sprite renderer: one instanced quad pipeline, one
//! camera uniform, the column-store packing and the letterbox draw rules.
//!
//! Every sprite is drawn as its `size` quad carried by the linear part of its
//! global transform — the placement the host pick hit-tests.
//!
//! The renderer creates no surface and requests no adapter. A host acquires a
//! device, a queue and a target, then hands them in: the surface frame of a
//! window or canvas, or an offscreen texture for a capture.

use colina_engine::{GpuCounts, OverlayQuad, SpriteCols};
use glam::Mat2;

use crate::ledger::{GpuKind, GpuLedger, Tracked};
use crate::palette;

const CAMERA_BINDING: u32 = 0;
const MAX_INSTANCES: u64 = 1 << 16;
/// Floats per instance: centre (2), the two axis vectors (4), size (1), colour (4).
const INSTANCE_FLOATS: usize = 11;
const STRIDE: u64 = INSTANCE_FLOATS as u64 * 4;

/// One frame's destination: a texture view and its size in pixels.
pub struct Target<'a> {
    pub view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

/// The world rectangle a frame shows and the surface-pixel rectangle it is
/// drawn into (the letterbox). The caller keeps both aspect ratios equal.
#[derive(Clone, Copy)]
struct ViewSpec {
    world_left: f32,
    world_top: f32,
    world_w: f32,
    world_h: f32,
    surface_x: f32,
    surface_y: f32,
    surface_w: f32,
    surface_h: f32,
}

/// The sprite pipeline and its per-frame state.
pub struct Renderer {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) format: wgpu::TextureFormat,
    /// Every object the renderer keeps is counted in `ledger` for as long as
    /// it lives, so a host can tell that nothing leaks across a play session.
    ledger: GpuLedger,
    pipeline: Tracked<wgpu::RenderPipeline>,
    camera: Tracked<wgpu::Buffer>,
    camera_bind_group: Tracked<wgpu::BindGroup>,
    instance_buffer: Tracked<wgpu::Buffer>,
    capacity: u64,
    /// Column-store -> GPU interleaved packing buffer (persistent reuse: no per-frame alloc).
    pack: Vec<f32>,
    view: Option<ViewSpec>,
}

impl Renderer {
    /// Create the pipeline for `format`. Every GPU object this creates is
    /// counted, including the layout and shader module that live only during
    /// construction, so the ledger covers the renderer's whole footprint.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let largest_buffer = MAX_INSTANCES * STRIDE;
        let limit = device.limits().max_buffer_size;
        if limit < largest_buffer {
            return Err(format!(
                "instance buffer needs {largest_buffer} bytes but the device allows {limit}"
            ));
        }

        let ledger = GpuLedger::default();
        let camera_bind_group_layout = ledger.clone().track(
            GpuKind::BindGroupLayout,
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
            }),
        );

        let shader = ledger.clone().track(
            GpuKind::ShaderModule,
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sprite shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                    "../../../assets/shaders/sprite.wgsl"
                ))),
            }),
        );

        let pipeline_layout = ledger.clone().track(
            GpuKind::PipelineLayout,
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sprite layout"),
                bind_group_layouts: &[Some(&camera_bind_group_layout)],
                immediate_size: 0,
            }),
        );

        let pipeline = ledger.clone().track(
            GpuKind::RenderPipeline,
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
                            1 => Float32x4,
                            2 => Float32,
                            3 => Float32x4,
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
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                cache: None,
                multiview_mask: None,
            }),
        );

        let camera = ledger.clone().track(
            GpuKind::Buffer,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("camera"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );
        let camera_bind_group = ledger.clone().track(
            GpuKind::BindGroup,
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("camera bind group"),
                layout: &camera_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: CAMERA_BINDING,
                    resource: camera.as_entire_binding(),
                }],
            }),
        );
        let instance_buffer = ledger.clone().track(
            GpuKind::Buffer,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: largest_buffer,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );

        Ok(Self {
            device,
            queue,
            format,
            ledger,
            pipeline,
            camera,
            camera_bind_group,
            instance_buffer,
            capacity: MAX_INSTANCES,
            pack: Vec::new(),
            view: None,
        })
    }

    /// The queue the frame is submitted on; a host presents its surface frame
    /// after `render` returns.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// GPU objects the renderer created and still owns, by kind.
    pub fn gpu_counts(&self) -> GpuCounts {
        self.ledger.counts()
    }

    /// Set the world rectangle the viewport shows and the surface-pixel rectangle
    /// it draws into (letterbox). Non-finite or non-positive rectangles are
    /// ignored: the last valid view stays (a bad host value must not blank or
    /// kill the viewport). The rectangle is clipped to the surface at draw time.
    // Mirrors the host-facing signature: one world rectangle and one letterbox
    // rectangle as eight flat numbers.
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
        let finite = [
            world_left, world_top, world_w, world_h, surface_x, surface_y, surface_w, surface_h,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite || world_w <= 0.0 || world_h <= 0.0 || surface_w <= 0.0 || surface_h <= 0.0 {
            return;
        }
        self.view = Some(ViewSpec {
            world_left,
            world_top,
            world_w,
            world_h,
            surface_x,
            surface_y,
            surface_w,
            surface_h,
        });
    }

    /// Column-store rendering: pack `SpriteCols` in one pass into persistent scratch
    /// (f64 -> f32); overlay at the bottom (selection ring: larger quad carried by the
    /// same placement as its sprite, covered by it, leaving the outline).
    /// Rows come only from `render_index` (visible rows in draw order): an empty index draws
    /// no sprites while the overlay still draws, and out-of-range rows are skipped.
    pub fn render(
        &mut self,
        target: Target<'_>,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
    ) -> Result<(), String> {
        if target.width == 0 || target.height == 0 {
            return Err("frame target has a zero dimension".to_owned());
        }
        // Defense in depth: clamp to aligned column lengths (mismatch draws fewer, never out-of-bounds panic)
        let n = cols
            .size
            .len()
            .min(cols.x.len())
            .min(cols.y.len())
            .min(cols.linear.len())
            .min(cols.team.len());
        let upper = (n + usize::from(overlay.is_some())) as u64;
        if upper > self.capacity {
            let capacity = upper.next_power_of_two();
            // the larger buffer replaces the old one, which drops with the
            // assignment: the instance buffer stays one live object
            let grown = self.ledger.clone().track(
                GpuKind::Buffer,
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instances"),
                    size: capacity * STRIDE,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
            self.instance_buffer = grown;
            self.capacity = capacity;
        }

        let mut count = 0u64;
        if upper > 0 {
            self.pack.clear();
            self.pack.reserve(upper as usize * INSTANCE_FLOATS);
            if let Some(o) = overlay {
                let (r, g, b) = palette::team_color(o.team);
                push_instance(&mut self.pack, o.x, o.y, o.linear, o.size, (r, g, b));
            }
            for &packed in cols.render_index {
                // Sort permutation maps pack position → SoA row; a bad index is skipped.
                let row = packed as usize;
                if row >= n {
                    continue;
                }
                let (r, g, b) = palette::team_color(cols.team[row]);
                push_instance(
                    &mut self.pack,
                    cols.x[row] as f32,
                    cols.y[row] as f32,
                    cols.linear[row],
                    cols.size[row],
                    (r, g, b),
                );
            }
            count = (self.pack.len() / INSTANCE_FLOATS) as u64;
            if count > 0 {
                self.queue
                    .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.pack));
            }
        }

        // top-left origin, y down; no view set keeps the fixed whole-arena ortho
        let (left, right, bottom, top) = match self.view {
            Some(v) => (
                v.world_left,
                v.world_left + v.world_w,
                v.world_top + v.world_h,
                v.world_top,
            ),
            None => (0.0, 1280.0, 720.0, 0.0),
        };
        let proj =
            glam::camera::rh::proj::opengl::orthographic(left, right, bottom, top, -1.0, 1.0);
        let cols = proj.to_cols_array();
        self.queue
            .write_buffer(&self.camera, 0, bytemuck::cast_slice(&cols[..]));

        let letterbox = self
            .view
            .and_then(|v| clamp_letterbox(v, target.width, target.height));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        {
            let clear = palette::CLEAR_COLOR;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear.0,
                            g: clear.1,
                            b: clear.2,
                            a: clear.3,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            // The bind group sits behind a generic parameter, where no
            // auto-deref applies; the other handles deref on their own.
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &*self.camera_bind_group, &[]);
            if let Some((x, y, w, h)) = letterbox {
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, w, h);
            }
            if count > 0 && (self.view.is_none() || letterbox.is_some()) {
                pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
                pass.draw(0..6, 0..count as u32);
            }
        }

        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

/// Append one opaque instance: the quad of full `size` centred on `(x, y)`,
/// its corners placed by `linear`, the global linear transform.
fn push_instance(
    pack: &mut Vec<f32>,
    x: f32,
    y: f32,
    linear: Mat2,
    size: f32,
    rgb: (f32, f32, f32),
) {
    pack.extend_from_slice(&[
        x,
        y,
        linear.x_axis.x,
        linear.x_axis.y,
        linear.y_axis.x,
        linear.y_axis.y,
        size,
        rgb.0,
        rgb.1,
        rgb.2,
        1.0,
    ]);
}

/// Clamp the letterbox to the surface in integer pixels; empty => None.
fn clamp_letterbox(view: ViewSpec, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    let max_w = width as f32;
    let max_h = height as f32;
    let x0 = view.surface_x.clamp(0.0, max_w).floor();
    let y0 = view.surface_y.clamp(0.0, max_h).floor();
    let x1 = (view.surface_x + view.surface_w).clamp(0.0, max_w).ceil();
    let y1 = (view.surface_y + view.surface_h).clamp(0.0, max_h).ceil();
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
}
