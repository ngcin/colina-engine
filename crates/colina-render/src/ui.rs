//! The UI pass: screen-space quads drawn after the world and its text, in
//! the same render pass.
//!
//! A UI quad is a rectangle in surface pixels that samples one texture — the
//! white one, an asset slot or a glyph page — between a fill colour and a
//! border, cut to a clip rectangle and (for a rounded one) to its rounded
//! box. It carries its own pipeline because a sprite instance has no clip,
//! and its own small uniform because it is placed in pixels, not through the
//! camera.
//!
//! Instances are packed in draw order and split into runs at every texture
//! change: the list is never sorted, so overlapping quads keep the order the
//! host gave them. A glyph quad whose page is not uploaded is skipped without
//! leaving a hole in a run.

use colina_engine::{UiQuad, UiTexture};

use crate::ledger::{GpuKind, GpuLedger, Tracked};

/// Floats per UI instance: the rect (4), the uv rectangle (4), the fill (4),
/// the border (4), the clip (4) and the radius with the border width and two
/// spare floats (4).
pub const UI_INSTANCE_FLOATS: usize = 24;

/// Bytes per UI instance; the vertex layout advances by this stride.
const UI_INSTANCE_BYTES: u64 = UI_INSTANCE_FLOATS as u64 * 4;

/// Instances the UI instance buffer starts with; it grows by powers of two.
const INITIAL_UI_INSTANCES: u64 = 1024;

const SCREEN_BINDING: u32 = 0;
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Which texture a run of UI instances samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiTextureKey {
    /// The built-in white texture: a solid quad.
    White,
    /// An asset texture slot.
    Image(u32),
    /// A host glyph page.
    Glyph(u32),
}

/// One draw of consecutive instances that sample the same texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiRun {
    pub texture: UiTextureKey,
    /// Instance range `start..end`.
    pub start: u32,
    pub end: u32,
}

/// Append `quads` to `pack`, in order, as [`UI_INSTANCE_FLOATS`] floats each
/// and with a glyph's texel rectangle divided by the size `atlas_size`
/// answers for its page; append the runs they split into to `runs`. A glyph
/// quad whose page has no size is skipped and starts no run.
pub fn pack_ui_quads(
    quads: &[UiQuad],
    atlas_size: &mut impl FnMut(u32) -> Option<(u32, u32)>,
    pack: &mut Vec<f32>,
    runs: &mut Vec<UiRun>,
) {
    for quad in quads {
        let (texture, uv) = match quad.texture {
            UiTexture::White => (UiTextureKey::White, FULL_UV),
            UiTexture::Image { slot, uv } => (UiTextureKey::Image(slot), uv),
            UiTexture::Glyph { page, texels } => {
                // A page that is not uploaded has no size to normalize
                // against; the quad is skipped and starts no run.
                let Some((width, height)) = atlas_size(page) else {
                    continue;
                };
                if width == 0 || height == 0 {
                    continue;
                }
                let (width, height) = (width as f32, height as f32);
                (
                    UiTextureKey::Glyph(page),
                    [
                        texels[0] / width,
                        texels[1] / height,
                        texels[2] / width,
                        texels[3] / height,
                    ],
                )
            }
        };
        let start = (pack.len() / UI_INSTANCE_FLOATS) as u32;
        match runs.last_mut() {
            Some(last) if last.texture == texture => last.end = start + 1,
            _ => runs.push(UiRun {
                texture,
                start,
                end: start + 1,
            }),
        }
        pack.extend_from_slice(&[
            quad.rect[0],
            quad.rect[1],
            quad.rect[2],
            quad.rect[3],
            uv[0],
            uv[1],
            uv[2],
            uv[3],
            quad.fill[0],
            quad.fill[1],
            quad.fill[2],
            quad.fill[3],
            quad.border[0],
            quad.border[1],
            quad.border[2],
            quad.border[3],
            quad.clip[0],
            quad.clip[1],
            quad.clip[2],
            quad.clip[3],
            quad.radius,
            quad.border_width,
            0.0,
            0.0,
        ]);
    }
}

/// The UI pipeline and its per-frame state: the screen uniform, the instance
/// buffer the packed quads are uploaded into and the runs of the last frame.
///
/// The pipeline is the same shape as the sprite one — no vertex buffer read
/// through `vertex_index`, one instance buffer, the texture bind group shared
/// with the sprite pass — but its instances are placed in surface pixels and
/// its fragment masks the quad's clip and rounded box.
pub(crate) struct UiRenderer {
    pipeline: Tracked<wgpu::RenderPipeline>,
    screen: Tracked<wgpu::Buffer>,
    screen_bind_group: Tracked<wgpu::BindGroup>,
    instance_buffer: Tracked<wgpu::Buffer>,
    /// Instances `instance_buffer` holds.
    capacity: u64,
    ledger: GpuLedger,
    /// Packed instances of the last frame (persistent reuse).
    pack: Vec<f32>,
    /// Draw runs of the last frame (persistent reuse).
    runs: Vec<UiRun>,
}

impl UiRenderer {
    /// Create the screen uniform with its bind group, the pipeline and the
    /// initial instance buffer. The shader module, the pipeline layout and the
    /// screen bind-group layout live only during construction, so the ledger
    /// counts them while it runs and not a moment longer.
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        ledger: GpuLedger,
        texture_layout: &wgpu::BindGroupLayout,
    ) -> Result<Self, String> {
        let screen_layout = ledger.clone().track(
            GpuKind::BindGroupLayout,
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ui screen layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: SCREEN_BINDING,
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
                label: Some("ui shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                    "../../../assets/shaders/ui.wgsl"
                ))),
            }),
        );
        let pipeline_layout = ledger.clone().track(
            GpuKind::PipelineLayout,
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ui layout"),
                bind_group_layouts: &[Some(&screen_layout), Some(texture_layout)],
                immediate_size: 0,
            }),
        );
        // The same split as the sprite pipeline: an sRGB target lets the
        // hardware encode linear output; the capture target is plain unorm.
        let fragment_entry = if format.is_srgb() {
            "fs_main"
        } else {
            "fs_main_srgb"
        };
        let pipeline = ledger.clone().track(
            GpuKind::RenderPipeline,
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ui pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: UI_INSTANCE_BYTES,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x4,
                            1 => Float32x4,
                            2 => Float32x4,
                            3 => Float32x4,
                            4 => Float32x4,
                            5 => Float32x4,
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
                    entry_point: Some(fragment_entry),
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
        let screen = ledger.clone().track(
            GpuKind::Buffer,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui screen"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );
        let screen_bind_group = ledger.clone().track(
            GpuKind::BindGroup,
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ui screen bind group"),
                layout: &screen_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: SCREEN_BINDING,
                    resource: screen.as_entire_binding(),
                }],
            }),
        );
        let instance_buffer = ledger.clone().track(
            GpuKind::Buffer,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui instances"),
                size: INITIAL_UI_INSTANCES * UI_INSTANCE_BYTES,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );

        // screen_layout, pipeline_layout and shader drop here: the pipeline
        // and the bind group keep the GPU objects they were built from.
        Ok(Self {
            pipeline,
            screen,
            screen_bind_group,
            instance_buffer,
            capacity: INITIAL_UI_INSTANCES,
            ledger,
            pack: Vec::new(),
            runs: Vec::new(),
        })
    }

    /// Pack `quads` into the instance buffer and return the instance count.
    /// The buffer grows to the next power of two when the frame needs more
    /// than it holds; the larger buffer replaces the old one.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &[UiQuad],
        atlas_size: &mut impl FnMut(u32) -> Option<(u32, u32)>,
    ) -> Result<u32, String> {
        self.pack.clear();
        self.runs.clear();
        pack_ui_quads(quads, atlas_size, &mut self.pack, &mut self.runs);
        let count = (self.pack.len() / UI_INSTANCE_FLOATS) as u32;
        if count == 0 {
            return Ok(0);
        }
        let needed = u64::from(count);
        if needed > self.capacity {
            let capacity = needed.next_power_of_two();
            let size = capacity * UI_INSTANCE_BYTES;
            let limit = device.limits().max_buffer_size;
            if size > limit {
                return Err(format!(
                    "ui instance buffer needs {size} bytes but the device allows {limit}"
                ));
            }
            let grown = self.ledger.clone().track(
                GpuKind::Buffer,
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ui instances"),
                    size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
            // The assignment drops the old buffer: one live instance buffer.
            self.instance_buffer = grown;
            self.capacity = capacity;
        }
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.pack));
        Ok(count)
    }

    /// Upload the surface size the vertex stage turns pixels into clip space.
    pub(crate) fn write_screen(&self, queue: &wgpu::Queue, width: u32, height: u32) {
        let screen = [width as f32, height as f32, 0.0, 0.0];
        queue.write_buffer(&self.screen, 0, bytemuck::cast_slice(&screen));
    }

    pub(crate) fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    pub(crate) fn screen_bind_group(&self) -> &wgpu::BindGroup {
        &self.screen_bind_group
    }

    pub(crate) fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instance_buffer
    }

    pub(crate) fn runs(&self) -> &[UiRun] {
        &self.runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(texture: UiTexture) -> UiQuad {
        UiQuad {
            rect: [1.0, 2.0, 3.0, 4.0],
            clip: [5.0, 6.0, 7.0, 8.0],
            fill: [0.1, 0.2, 0.3, 0.4],
            border: [0.5, 0.6, 0.7, 0.8],
            radius: 4.0,
            border_width: 2.0,
            texture,
        }
    }

    #[test]
    fn instances_keep_the_field_order_and_stride() {
        let mut pack = Vec::new();
        let mut runs = Vec::new();
        pack_ui_quads(
            &[quad(UiTexture::White)],
            &mut |_| None,
            &mut pack,
            &mut runs,
        );
        assert_eq!(pack.len(), UI_INSTANCE_FLOATS);
        assert_eq!(pack.len() * 4, 96, "one instance is 96 bytes");
        assert_eq!(&pack[0..4], &[1.0, 2.0, 3.0, 4.0], "rect");
        assert_eq!(&pack[4..8], &[0.0, 0.0, 1.0, 1.0], "white uv");
        assert_eq!(&pack[8..12], &[0.1, 0.2, 0.3, 0.4], "fill");
        assert_eq!(&pack[12..16], &[0.5, 0.6, 0.7, 0.8], "border");
        assert_eq!(&pack[16..20], &[5.0, 6.0, 7.0, 8.0], "clip");
        assert_eq!(&pack[20..24], &[4.0, 2.0, 0.0, 0.0], "radius and width");
        assert_eq!(
            runs,
            vec![UiRun {
                texture: UiTextureKey::White,
                start: 0,
                end: 1,
            }]
        );
    }

    #[test]
    fn runs_split_at_every_texture_change_without_reordering() {
        let image = UiTexture::Image {
            slot: 2,
            uv: [0.25, 0.5, 0.75, 1.0],
        };
        let quads = [
            quad(UiTexture::White),
            quad(image),
            quad(UiTexture::White),
            quad(UiTexture::Glyph {
                page: 1,
                texels: [0.0, 0.0, 4.0, 2.0],
            }),
            quad(image),
            quad(UiTexture::Glyph {
                page: 1,
                texels: [2.0, 1.0, 4.0, 2.0],
            }),
        ];
        let mut pack = Vec::new();
        let mut runs = Vec::new();
        pack_ui_quads(
            &quads,
            &mut |page| (page == 1).then_some((8, 4)),
            &mut pack,
            &mut runs,
        );
        assert_eq!(
            runs,
            vec![
                UiRun {
                    texture: UiTextureKey::White,
                    start: 0,
                    end: 1,
                },
                UiRun {
                    texture: UiTextureKey::Image(2),
                    start: 1,
                    end: 2,
                },
                UiRun {
                    texture: UiTextureKey::White,
                    start: 2,
                    end: 3,
                },
                UiRun {
                    texture: UiTextureKey::Glyph(1),
                    start: 3,
                    end: 4,
                },
                UiRun {
                    texture: UiTextureKey::Image(2),
                    start: 4,
                    end: 5,
                },
                UiRun {
                    texture: UiTextureKey::Glyph(1),
                    start: 5,
                    end: 6,
                },
            ]
        );
        assert_eq!(pack.len(), 6 * UI_INSTANCE_FLOATS);
        // The glyph texels are divided by the page size: 4x2 texels on an
        // 8x4 page become half the texture.
        assert_eq!(
            &pack[3 * UI_INSTANCE_FLOATS + 4..3 * UI_INSTANCE_FLOATS + 8],
            &[0.0, 0.0, 0.5, 0.5]
        );
        assert_eq!(
            &pack[5 * UI_INSTANCE_FLOATS + 4..5 * UI_INSTANCE_FLOATS + 8],
            &[0.25, 0.25, 0.5, 0.5]
        );
    }

    #[test]
    fn a_glyph_without_a_page_is_skipped_without_a_hole() {
        let quads = [
            quad(UiTexture::White),
            quad(UiTexture::Glyph {
                page: 9,
                texels: [0.0, 0.0, 1.0, 1.0],
            }),
            quad(UiTexture::White),
            quad(UiTexture::Glyph {
                page: 8,
                texels: [0.0, 0.0, 1.0, 1.0],
            }),
            quad(UiTexture::Image {
                slot: 3,
                uv: [0.0, 0.0, 1.0, 1.0],
            }),
        ];
        let mut pack = Vec::new();
        let mut runs = Vec::new();
        pack_ui_quads(
            &quads,
            &mut |page| (page == 8).then_some((0, 4)),
            &mut pack,
            &mut runs,
        );
        // The two white quads stay adjacent in one run; the skipped glyph
        // quads leave no empty instance and no second run.
        assert_eq!(
            runs,
            vec![
                UiRun {
                    texture: UiTextureKey::White,
                    start: 0,
                    end: 2,
                },
                UiRun {
                    texture: UiTextureKey::Image(3),
                    start: 2,
                    end: 3,
                },
            ]
        );
        assert_eq!(pack.len(), 3 * UI_INSTANCE_FLOATS);
    }
}
