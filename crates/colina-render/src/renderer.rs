//! The surface-agnostic sprite renderer: one instanced quad pipeline, one
//! camera uniform, the column-store packing and the letterbox draw rules.
//!
//! Every sprite is drawn as its base pixel rectangle carried by the linear
//! part of its global transform — the placement the host pick hit-tests. The
//! quad samples a texture rectangle and multiplies it by a linear tint; solid
//! sprites use a built-in 1x1 white texture, so the same pipeline paints both.
//!
//! Text is the same pipeline one step further: a host lays out glyph quads
//! (`TextCols`) against its own glyph atlas, and the renderer packs them after
//! the sprites, so text draws on top of every sprite without a second shader,
//! pipeline or buffer.
//!
//! Particles (`ParticleCols`) are one more run between sprites and text: the
//! same shader, layout and instance buffer, drawn through a second pipeline
//! whose blend state adds light instead of covering what is under it.
//!
//! The renderer creates no surface and requests no adapter. A host acquires a
//! device, a queue and a target, then hands them in: the surface frame of a
//! window or canvas, or an offscreen texture for a capture.

use colina_engine::{
    Camera2d, Fit, GpuCounts, OverlayQuad, ParticleCols, QuadCols, ScaleCols, SpriteCols, TextCols,
    TileChunk, TileCols, UiCols, TILE_ROW_FLAG, TILE_ROW_MASK,
};
use glam::{Mat2, Mat4, Vec2};

use crate::ledger::{GpuKind, GpuLedger, Tracked};
use crate::palette;
use crate::ui::{UiRenderer, UiTextureKey};

const CAMERA_BINDING: u32 = 0;
const TEXTURE_BINDING: u32 = 0;
const SAMPLER_BINDING: u32 = 1;
const MAX_INSTANCES: u64 = 1 << 16;
/// Floats per instance: centre (2), the two axis vectors (4), width and height
/// (2), colour (4), uv (4), white-flash amount (1).
const INSTANCE_FLOATS: usize = 17;
const STRIDE: u64 = INSTANCE_FLOATS as u64 * 4;
/// Slot 0 is the built-in white texture every solid sprite samples.
const DEFAULT_TEXTURE_SLOT: u32 = 0;
const MAX_TEXTURE_SLOTS: u32 = 1 << 12;
/// Most glyph pages the renderer accepts; the host atlas is bounded well
/// below this, and an out-of-range page is an error, not a large allocation.
const MAX_TEXT_PAGES: u32 = 64;
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE_TINT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Particle blend: rgb adds in proportion to the source alpha, so a fading
/// particle fades out instead of covering with black; the destination alpha
/// is left alone, so the canvas composite is not disturbed.
const ADDITIVE_BLENDING: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// How a texture is sampled. Per texture for now; an atlas page owns one
/// sampler, so a page never mixes filter modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFilter {
    Nearest,
    Linear,
}

impl TextureFilter {
    fn mode(self) -> wgpu::FilterMode {
        match self {
            Self::Nearest => wgpu::FilterMode::Nearest,
            Self::Linear => wgpu::FilterMode::Linear,
        }
    }
}

/// The pixels and sampling mode one upload carries.
struct TextureUpload<'a> {
    width: u32,
    height: u32,
    rgba: &'a [u8],
    filter: TextureFilter,
}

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

/// What the renderer draws through: an explicit world/letterbox pair (the
/// pre-camera host API) or a [`Camera2d`] framed onto the target size.
#[derive(Clone, Copy)]
enum View {
    Rect(ViewSpec),
    Camera { camera: Camera2d, fit: Fit },
}

/// A texture and the bind group that samples it. The texture, view and
/// sampler stay alive with the entry so the bind group never points at a
/// dropped resource; every one of them is counted by the ledger.
struct TextureEntry {
    bind_group: Tracked<wgpu::BindGroup>,
    _texture: Tracked<wgpu::Texture>,
    _view: Tracked<wgpu::TextureView>,
    _sampler: Tracked<wgpu::Sampler>,
    width: u32,
    height: u32,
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
    /// The same quad pipeline with the additive blend state particles draw
    /// through; sprites keep the alpha-blended pipeline.
    additive_pipeline: Tracked<wgpu::RenderPipeline>,
    camera: Tracked<wgpu::Buffer>,
    camera_bind_group: Tracked<wgpu::BindGroup>,
    /// Kept so uploaded textures can create their bind groups after `new`.
    texture_layout: Tracked<wgpu::BindGroupLayout>,
    textures: Vec<Option<TextureEntry>>,
    /// The glyph pages text quads sample. They belong to the renderer, not to
    /// the asset slot table: text is display data, not an asset identity.
    text_atlases: Vec<Option<TextureEntry>>,
    instance_buffer: Tracked<wgpu::Buffer>,
    capacity: u64,
    /// Column-store -> GPU interleaved packing buffer (persistent reuse: no per-frame alloc).
    pack: Vec<f32>,
    /// Draw runs `(texture slot, first instance)` of the last frame (persistent
    /// reuse: no per-frame alloc).
    runs: Vec<(u32, u32)>,
    /// Text draw runs `(page, first instance)` of the last frame (persistent
    /// reuse: no per-frame alloc).
    text_runs: Vec<(u32, u32)>,
    /// Visible-row scratch for the sprite pass: `render_index` minus the rows
    /// culled against the frame's world rectangle, in draw order (persistent
    /// reuse: no per-frame alloc).
    cull: Vec<u32>,
    /// The UI pipeline, its screen uniform and its own instance buffer. UI
    /// quads are placed in surface pixels, not through the camera, so they
    /// cannot share the sprite instance buffer.
    ui: UiRenderer,
    view: Option<View>,
    /// The last frame a camera framed successfully. A camera that cannot
    /// frame falls back to it, so a bad host value keeps the previous view
    /// instead of blanking the world.
    last_frame: Option<FrameView>,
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

        let texture_layout = ledger.clone().track(
            GpuKind::BindGroupLayout,
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sprite texture layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: TEXTURE_BINDING,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: SAMPLER_BINDING,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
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
                bind_group_layouts: &[Some(&camera_bind_group_layout), Some(&texture_layout)],
                immediate_size: 0,
            }),
        );

        // An sRGB target lets the hardware encode linear shader output; the
        // capture target is plain unorm, so that end encodes in the fragment.
        let fragment_entry = if format.is_srgb() {
            "fs_main"
        } else {
            "fs_main_srgb"
        };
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
                            2 => Float32x2,
                            3 => Float32x4,
                            4 => Float32x4,
                            5 => Float32,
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

        let additive_pipeline = ledger.clone().track(
            GpuKind::RenderPipeline,
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particle pipeline"),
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
                            2 => Float32x2,
                            3 => Float32x4,
                            4 => Float32x4,
                            5 => Float32,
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
                        blend: Some(ADDITIVE_BLENDING),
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

        let ui = UiRenderer::new(&device, format, ledger.clone(), &texture_layout)?;

        let default_texture = make_texture(
            &device,
            &queue,
            &ledger,
            &texture_layout,
            TextureUpload {
                width: 1,
                height: 1,
                rgba: &[255, 255, 255, 255],
                filter: TextureFilter::Nearest,
            },
        )?;
        let textures = vec![Some(default_texture)];

        Ok(Self {
            device,
            queue,
            format,
            ledger,
            pipeline,
            additive_pipeline,
            camera,
            camera_bind_group,
            texture_layout,
            textures,
            text_atlases: Vec::new(),
            instance_buffer,
            capacity: MAX_INSTANCES,
            pack: Vec::new(),
            runs: Vec::new(),
            text_runs: Vec::new(),
            cull: Vec::new(),
            ui,
            view: None,
            last_frame: None,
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

    /// Sprites the last `render` call kept after view culling — the visible
    /// set of the frame that was drawn. Zero before the first frame and for an
    /// empty world (the empty branch clears the buffer instead of keeping the
    /// previous frame's rows).
    pub fn visible_sprites(&self) -> u32 {
        visible_sprite_rows(&self.cull)
    }

    /// Sprite texture draw runs `(texture slot, first instance)` of the last
    /// drawn frame. Zero before the first frame and for an empty frame.
    pub fn draw_runs(&self) -> u32 {
        self.runs.len() as u32
    }

    /// Upload RGBA8 sRGB pixels into a texture slot. Slot 0 is the built-in
    /// white texture and cannot be replaced. A bad size or a short buffer is
    /// an error that leaves the previous texture in place.
    pub fn upload_texture(
        &mut self,
        slot: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
        filter: TextureFilter,
    ) -> Result<(), String> {
        if slot == DEFAULT_TEXTURE_SLOT {
            return Err("texture slot 0 is the built-in white texture".to_owned());
        }
        if slot >= MAX_TEXTURE_SLOTS {
            return Err(format!(
                "texture slot {slot} is outside the {MAX_TEXTURE_SLOTS}-slot table"
            ));
        }
        let entry = make_texture(
            &self.device,
            &self.queue,
            &self.ledger,
            &self.texture_layout,
            TextureUpload {
                width,
                height,
                rgba,
                filter,
            },
        )?;
        let slot = slot as usize;
        if self.textures.len() <= slot {
            self.textures.resize_with(slot + 1, || None);
        }
        self.textures[slot] = Some(entry);
        Ok(())
    }

    /// Drop a texture slot (slot 0 stays). Sprites that still name the slot
    /// fall back to the white texture until they are updated.
    pub fn release_texture(&mut self, slot: u32) {
        if slot == DEFAULT_TEXTURE_SLOT {
            return;
        }
        if let Some(entry) = self.textures.get_mut(slot as usize) {
            *entry = None;
        }
    }

    /// Upload one glyph page (RGBA8, nearest sampling). The previous page is
    /// replaced in place, so a growing atlas never leaks GPU objects; a bad
    /// page index, size or buffer is an error that keeps the old page.
    pub fn upload_text_atlas(
        &mut self,
        page: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        if page >= MAX_TEXT_PAGES {
            return Err(format!(
                "text page {page} is outside the {MAX_TEXT_PAGES}-page table"
            ));
        }
        let entry = make_texture(
            &self.device,
            &self.queue,
            &self.ledger,
            &self.texture_layout,
            TextureUpload {
                width,
                height,
                rgba,
                filter: TextureFilter::Nearest,
            },
        )?;
        let index = page as usize;
        if self.text_atlases.len() <= index {
            self.text_atlases.resize_with(index + 1, || None);
        }
        self.text_atlases[index] = Some(entry);
        Ok(())
    }

    /// Size of one glyph page, if that page is uploaded.
    pub fn text_atlas_size(&self, page: u32) -> Option<(u32, u32)> {
        self.text_atlases
            .get(page as usize)
            .and_then(Option::as_ref)
            .map(|atlas| (atlas.width, atlas.height))
    }

    fn texture_entry(&self, slot: u32) -> Option<&TextureEntry> {
        self.textures
            .get(slot as usize)
            .and_then(Option::as_ref)
            .or_else(|| self.textures.first().and_then(Option::as_ref))
    }

    fn resolve_texture_slot(&self, slot: u32) -> u32 {
        if self
            .textures
            .get(slot as usize)
            .and_then(Option::as_ref)
            .is_some()
        {
            slot
        } else {
            DEFAULT_TEXTURE_SLOT
        }
    }

    /// The texture entry a UI run samples. A glyph page belongs to the text
    /// atlas table (no asset fallback); an image slot falls back to the
    /// built-in white texture exactly like a sprite.
    fn ui_texture_entry(&self, key: UiTextureKey) -> Option<&TextureEntry> {
        match key {
            UiTextureKey::White => self.texture_entry(DEFAULT_TEXTURE_SLOT),
            UiTextureKey::Image(slot) => self.texture_entry(slot),
            UiTextureKey::Glyph(page) => self
                .text_atlases
                .get(page as usize)
                .and_then(Option::as_ref),
        }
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
        self.view = Some(View::Rect(ViewSpec {
            world_left,
            world_top,
            world_w,
            world_h,
            surface_x,
            surface_y,
            surface_w,
            surface_h,
        }));
    }

    /// Draw through a camera framed onto the target size. The renderer keeps
    /// the camera, computes its world rectangle and letterbox every frame (a
    /// resize changes them), and turns the world about its centre. An invalid
    /// camera is ignored: the last valid view stays.
    pub fn set_camera(&mut self, camera: Camera2d, fit: Fit) {
        if !camera.is_valid() {
            return;
        }
        self.view = Some(View::Camera { camera, fit });
    }

    /// Column-store rendering: pack `SpriteCols` in one pass into persistent scratch
    /// (f64 -> f32, positions interpolated by `cols.alpha` between the previous and the
    /// current tick); overlay at the bottom (selection ring: larger quad carried by the
    /// same placement as its sprite, covered by it, leaving the outline).
    /// Sprites come only from `render_index` (visible rows in draw order), filtered by
    /// the frame's world rectangle before packing — culling never reorders, so the
    /// visible set keeps the order the index gave it. Text, UI quads and particles
    /// are not culled.
    /// An empty index draws no sprites while the overlay still draws, and out-of-range
    /// rows are skipped.
    ///
    /// Sprites with different textures are not re-sorted: the draw list is split
    /// into contiguous runs at each texture change, so overlapping sprites keep
    /// the order `render_index` gave them. Particles follow every sprite run as
    /// one additive run on the built-in white texture, so they add light over
    /// the sprites without hiding them. Text quads follow the particles, split
    /// into contiguous runs at each glyph page change, so text draws on top in
    /// quad order; quads whose page is not uploaded are skipped.
    ///
    /// UI quads come last, over the whole surface: the viewport and scissor
    /// go back to the full target, so the letterbox stops at the world and a
    /// UI scrim covers its bars. An empty list draws nothing and touches no
    /// viewport.
    pub fn render(
        &mut self,
        target: Target<'_>,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
    ) -> Result<(), String> {
        self.render_with_tiles(target, cols, None, overlay, particles, text, ui, None)
    }

    /// Draw one frame including the optional scale layer: fading corpses
    /// under every sprite and health bars over every particle, both through
    /// the same pipeline and instance buffer. `None` or empty runs add no
    /// instances and no draws, so the frame matches [`Self::render`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_scale(
        &mut self,
        target: Target<'_>,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        self.render_with_tiles(target, cols, None, overlay, particles, text, ui, scale)
    }

    /// Draw one frame with the tile chunk plane beside the sprite columns.
    /// `tiles` carries the merged draw index of sprite rows and tagged chunk
    /// rows; chunk rows are culled by their world bounds and every visible
    /// chunk pushes its baked quads through the same instance path.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_tiles(
        &mut self,
        target: Target<'_>,
        cols: SpriteCols<'_>,
        tiles: Option<TileCols<'_>>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
        ui: Option<UiCols<'_>>,
        scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        if target.width == 0 || target.height == 0 {
            return Err("frame target has a zero dimension".to_owned());
        }
        // Defense in depth: clamp to aligned column lengths (mismatch draws fewer, never out-of-bounds panic)
        let n = cols
            .width
            .len()
            .min(cols.height.len())
            .min(cols.x.len())
            .min(cols.y.len())
            .min(cols.linear.len())
            .min(cols.team.len());
        // Render interpolation: the frame draws this far between the previous
        // tick and the current one. A missing or hostile value falls back to
        // the current tick rather than blanking every sprite.
        let alpha = frame_alpha(cols.alpha);
        // Resolve the view before packing: culling filters rows against its
        // world rectangle, and the draw below uses the same frame.
        let frame = resolve_view(self.view, &mut self.last_frame, target.width, target.height);
        let particle_rows = particles.map_or(0, |particles| {
            particles
                .x
                .len()
                .min(particles.y.len())
                .min(particles.size.len())
                .min(particles.color.len())
        });
        let text_quads = text.map_or(&[][..], |text| text.quads);
        let ui_quads = ui.map_or(&[][..], |ui| ui.quads);
        let ghost_rows = scale.map_or(0, |scale| quad_rows(scale.ghosts));
        let bar_rows = scale.map_or(0, |scale| quad_rows(scale.bars));
        // Visible rows in draw order: the merged sprite+chunk index (or the
        // sprite index alone when no tile plane is handed in) filtered by the
        // frame's world rectangle. Culling never reorders.
        let mut cull = std::mem::take(&mut self.cull);
        build_cull_index(&mut cull, &cols, tiles, n, alpha, frame.rect);
        let visible_tile_quads: u64 = tiles.map_or(0, |tiles| {
            cull.iter()
                .filter(|&&packed| packed & TILE_ROW_FLAG != 0)
                .map(|&packed| {
                    let row = (packed & TILE_ROW_MASK) as usize;
                    tiles
                        .rows
                        .get(row)
                        .map_or(0, |row| u64::from(row.quad_count))
                })
                .sum()
        });
        let upper = (n + usize::from(overlay.is_some()) + ghost_rows + particle_rows + bar_rows)
            as u64
            + text_quads.len() as u64
            + visible_tile_quads;
        if upper > self.capacity {
            let capacity = upper.next_power_of_two();
            let size = capacity * STRIDE;
            // A growth past the device cap would be a wgpu validation error,
            // which reaches the default handler as a panic; report it instead.
            let limit = self.device.limits().max_buffer_size;
            if !buffer_within(size, limit) {
                self.cull = cull;
                return Err(format!(
                    "instance buffer needs {size} bytes but the device allows {limit}"
                ));
            }
            // the larger buffer replaces the old one, which drops with the
            // assignment: the instance buffer stays one live object
            let grown = self.ledger.clone().track(
                GpuKind::Buffer,
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instances"),
                    size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
            self.instance_buffer = grown;
            self.capacity = capacity;
        }

        let mut count = 0u32;
        let mut sprite_count = 0u32;
        let mut particle_start = 0u32;
        let mut particle_count = 0u32;
        let mut overlay_count = 0u32;
        let mut ghost_start = 0u32;
        let mut ghost_count = 0u32;
        let mut bar_start = 0u32;
        let mut bar_count = 0u32;
        if upper > 0 {
            self.pack.clear();
            self.runs.clear();
            self.text_runs.clear();
            self.pack.reserve(upper as usize * INSTANCE_FLOATS);
            if let Some(o) = overlay {
                let (r, g, b) = palette::team_color_linear(o.team);
                overlay_count = 1;
                push_instance(
                    &mut self.pack,
                    o.x,
                    o.y,
                    o.linear,
                    o.size,
                    [r, g, b, 1.0],
                    FULL_UV,
                    0.0,
                );
            }
            // Corpses draw after the selection overlay and before the
            // sprites. When they are present they split the overlay into its
            // own draw, so the overlay keeps its slot-0 sprite run only when
            // no corpse segment precedes the sprites.
            if let Some(scale) = scale {
                ghost_start = (self.pack.len() / INSTANCE_FLOATS) as u32;
                ghost_count = push_quad_group(&mut self.pack, scale.ghosts);
            }
            if overlay_count > 0 && ghost_count == 0 {
                self.runs.push((DEFAULT_TEXTURE_SLOT, 0));
            }
            for &packed in &cull {
                if packed & TILE_ROW_FLAG != 0 {
                    let row_index = (packed & TILE_ROW_MASK) as usize;
                    let Some(row) = tiles.and_then(|tiles| tiles.rows.get(row_index)) else {
                        continue;
                    };
                    let first = row.first_quad as usize;
                    let end = first.saturating_add(row.quad_count as usize);
                    let Some(quads) = tiles.and_then(|tiles| tiles.quads.get(first..end)) else {
                        continue;
                    };
                    for quad in quads {
                        let texture = self.resolve_texture_slot(quad.texture);
                        let start = self.pack.len() as u32 / INSTANCE_FLOATS as u32;
                        match self.runs.last() {
                            Some((last, _)) if *last == texture => {}
                            _ => self.runs.push((texture, start)),
                        }
                        push_instance(
                            &mut self.pack,
                            quad.x,
                            quad.y,
                            row.linear,
                            Vec2::splat(quad.size),
                            WHITE_TINT,
                            quad.uv,
                            0.0,
                        );
                    }
                    continue;
                }
                let row = packed as usize;
                if row >= n {
                    continue;
                }
                let texture = self.resolve_texture_slot(
                    cols.texture
                        .get(row)
                        .copied()
                        .unwrap_or(DEFAULT_TEXTURE_SLOT),
                );
                let uv = cols.uv.get(row).copied().unwrap_or(FULL_UV);
                // The tint column already carries the final linear colour:
                // the authoring color, white for a textured sprite without
                // one, the team color for a solid sprite.
                let color = cols.tint.get(row).copied().unwrap_or(WHITE_TINT);
                let flash = flash_amount(cols.flash.get(row).copied().unwrap_or(0.0));
                let start = self.pack.len() as u32 / INSTANCE_FLOATS as u32;
                match self.runs.last() {
                    Some((last, _)) if *last == texture => {}
                    _ => self.runs.push((texture, start)),
                }
                let (x, y) = sprite_center(&cols, row, alpha);
                push_instance(
                    &mut self.pack,
                    x,
                    y,
                    cols.linear[row],
                    Vec2::new(cols.width[row], cols.height[row]),
                    color,
                    uv,
                    flash,
                );
            }
            self.cull = cull;
            sprite_count = (self.pack.len() / INSTANCE_FLOATS) as u32;
            // Particles are one contiguous run after every sprite and before
            // the text: axis-aligned white-textured quads whose colour fades
            // with age. A row whose centre, size or colour is not finite is
            // skipped, the same rule out-of-range sprite rows follow.
            particle_start = sprite_count;
            if let Some(particles) = particles {
                for row in 0..particle_rows {
                    let (x, y) = (particles.x[row], particles.y[row]);
                    let size = particles.size[row];
                    let color = particles.color[row];
                    let finite = x.is_finite()
                        && y.is_finite()
                        && size.is_finite()
                        && color.iter().all(|channel| channel.is_finite());
                    if !finite {
                        continue;
                    }
                    push_instance(
                        &mut self.pack,
                        x,
                        y,
                        Mat2::IDENTITY,
                        Vec2::splat(size),
                        color,
                        FULL_UV,
                        0.0,
                    );
                    particle_count += 1;
                }
            }
            // Health bars are one contiguous run after the particles and
            // before the world text, on the built-in white texture.
            bar_start = (self.pack.len() / INSTANCE_FLOATS) as u32;
            if let Some(scale) = scale {
                bar_count = push_quad_group(&mut self.pack, scale.bars);
            }
            for quad in text_quads {
                // A quad whose page is not uploaded is skipped; it must not
                // leave an empty run or make the next run start in the gap.
                let Some(atlas) = self
                    .text_atlases
                    .get(quad.page as usize)
                    .and_then(Option::as_ref)
                else {
                    continue;
                };
                let page_w = atlas.width.max(1) as f32;
                let page_h = atlas.height.max(1) as f32;
                let width = quad.x1 - quad.x0;
                let height = quad.y1 - quad.y0;
                let start = self.pack.len() as u32 / INSTANCE_FLOATS as u32;
                match self.text_runs.last() {
                    Some((last, _)) if *last == quad.page => {}
                    _ => self.text_runs.push((quad.page, start)),
                }
                push_instance(
                    &mut self.pack,
                    quad.x0 + width / 2.0,
                    quad.y0 + height / 2.0,
                    Mat2::from_cols(glam::Vec2::new(width, 0.0), glam::Vec2::new(0.0, height)),
                    Vec2::ONE,
                    quad.color,
                    [
                        quad.atlas[0] / page_w,
                        quad.atlas[1] / page_h,
                        quad.atlas[2] / page_w,
                        quad.atlas[3] / page_h,
                    ],
                    0.0,
                );
            }
            count = (self.pack.len() / INSTANCE_FLOATS) as u32;
            if count > 0 {
                self.queue
                    .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.pack));
            }
        } else {
            // An empty frame draws nothing: drop the previous frame's visible
            // rows and runs so `visible_sprites` and `draw_runs` report zero,
            // not stale data.
            self.cull = cull;
            self.cull.clear();
            self.runs.clear();
            self.text_runs.clear();
        }

        // UI quads are packed into their own instance buffer: their rects are
        // surface pixels and need no camera, and a glyph page that is not
        // uploaded is skipped here before any run is recorded.
        let mut ui_count = 0u32;
        if !ui_quads.is_empty() {
            let atlases = &self.text_atlases;
            let mut atlas_size = |page: u32| {
                atlases
                    .get(page as usize)
                    .and_then(Option::as_ref)
                    .map(|atlas| (atlas.width, atlas.height))
            };
            ui_count = self
                .ui
                .prepare(&self.device, &self.queue, ui_quads, &mut atlas_size)?;
            if ui_count > 0 {
                self.ui
                    .write_screen(&self.queue, target.width, target.height);
            }
        }

        // top-left origin, y down; no view set keeps the fixed whole-arena ortho
        let cols = frame.proj.to_cols_array();
        self.queue
            .write_buffer(&self.camera, 0, bytemuck::cast_slice(&cols[..]));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        {
            // An sRGB target takes linear clear values and encodes them; the
            // capture target is unorm and takes the display values directly.
            let clear = if self.format.is_srgb() {
                palette::clear_color_linear()
            } else {
                palette::CLEAR_COLOR
            };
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
            if let Some((x, y, w, h)) = frame.letterbox {
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, w, h);
            }
            if count > 0 && frame.draw_world {
                pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
                if ghost_count > 0 {
                    if overlay_count > 0 {
                        if let Some(entry) = self.texture_entry(DEFAULT_TEXTURE_SLOT) {
                            pass.set_bind_group(1, &*entry.bind_group, &[]);
                            pass.draw(0..6, 0..overlay_count);
                        }
                    }
                    if let Some(entry) = self.texture_entry(DEFAULT_TEXTURE_SLOT) {
                        pass.set_bind_group(1, &*entry.bind_group, &[]);
                        pass.draw(0..6, ghost_start..ghost_start + ghost_count);
                    }
                }
                for (index, &(texture, start)) in self.runs.iter().enumerate() {
                    // The last sprite run ends where the text instances start.
                    let end = self
                        .runs
                        .get(index + 1)
                        .map_or(sprite_count, |(_, next_start)| *next_start);
                    if end <= start {
                        continue;
                    }
                    if let Some(entry) = self.texture_entry(texture) {
                        pass.set_bind_group(1, &*entry.bind_group, &[]);
                        pass.draw(0..6, start..end);
                    }
                }
                if particle_count > 0 {
                    // The particle run adds over the sprites on the built-in
                    // white texture: rebind slot 0, switch to the additive
                    // pipeline, draw, then come back for the text runs.
                    pass.set_pipeline(&self.additive_pipeline);
                    if let Some(entry) = self.texture_entry(DEFAULT_TEXTURE_SLOT) {
                        pass.set_bind_group(1, &*entry.bind_group, &[]);
                        pass.draw(0..6, particle_start..particle_start + particle_count);
                    }
                    pass.set_pipeline(&self.pipeline);
                }
                if bar_count > 0 {
                    if let Some(entry) = self.texture_entry(DEFAULT_TEXTURE_SLOT) {
                        pass.set_bind_group(1, &*entry.bind_group, &[]);
                        pass.draw(0..6, bar_start..bar_start + bar_count);
                    }
                }
                for (index, &(page, start)) in self.text_runs.iter().enumerate() {
                    // Text runs sit after every sprite and are contiguous, so
                    // the last run ends at the instance count.
                    let end = self
                        .text_runs
                        .get(index + 1)
                        .map_or(count, |(_, next_start)| *next_start);
                    if end <= start {
                        continue;
                    }
                    if let Some(atlas) = self
                        .text_atlases
                        .get(page as usize)
                        .and_then(Option::as_ref)
                    {
                        pass.set_bind_group(1, &*atlas.bind_group, &[]);
                        pass.draw(0..6, start..end);
                    }
                }
            }
            if ui_count > 0 {
                // UI quads cover the whole surface: take the viewport and the
                // scissor back from the letterbox before switching pipelines,
                // so a UI scrim paints over the bars too.
                pass.set_viewport(
                    0.0,
                    0.0,
                    target.width as f32,
                    target.height as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(0, 0, target.width, target.height);
                pass.set_pipeline(self.ui.pipeline());
                pass.set_bind_group(0, self.ui.screen_bind_group(), &[]);
                pass.set_vertex_buffer(0, self.ui.instance_buffer().slice(..));
                for run in self.ui.runs() {
                    if run.end <= run.start {
                        continue;
                    }
                    if let Some(entry) = self.ui_texture_entry(run.texture) {
                        pass.set_bind_group(1, &*entry.bind_group, &[]);
                        pass.draw(0..6, run.start..run.end);
                    }
                }
            }
        }

        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

/// Whether an allocation of `bytes` fits the device `limit`: equal fits, one
/// byte over does not. Pure so the boundary is pinned without a device.
pub(crate) fn buffer_within(bytes: u64, limit: u64) -> bool {
    bytes <= limit
}

/// Whether a `width` x `height` texture fits the device's per-dimension cap:
/// equal fits, one pixel over does not.
pub(crate) fn texture_within(width: u32, height: u32, limit: u32) -> bool {
    width <= limit && height <= limit
}

/// Create one sampled texture and its bind group. The texture is RGBA8 sRGB;
/// the sampler clamps to the edge and this first path has no mipmaps.
fn make_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ledger: &GpuLedger,
    layout: &wgpu::BindGroupLayout,
    upload: TextureUpload<'_>,
) -> Result<TextureEntry, String> {
    let TextureUpload {
        width,
        height,
        rgba,
        filter,
    } = upload;
    if width == 0 || height == 0 {
        return Err(format!(
            "texture is {width}x{height}, both dimensions must be positive"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "texture dimensions overflow".to_owned())?;
    if rgba.len() != expected {
        return Err(format!(
            "texture is {} bytes, {width}x{height} RGBA8 needs {expected}",
            rgba.len()
        ));
    }
    let max = device.limits().max_texture_dimension_2d;
    if width > max || height > max {
        return Err(format!(
            "texture is {width}x{height}, the device allows at most {max} per dimension"
        ));
    }
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| "texture row is too wide".to_owned())?;
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = ledger.clone().track(
        GpuKind::Texture,
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite texture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
    );
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(height),
        },
        extent,
    );
    let view = ledger.clone().track(
        GpuKind::TextureView,
        texture.create_view(&wgpu::TextureViewDescriptor::default()),
    );
    let filter = filter.mode();
    // Nearest is the asset filter setting's default and the safe choice:
    // `TextureBinding::uv` in colina-engine's assets.rs notes that region UVs
    // carry no half-texel inset, so a Linear sampler bleeds neighbouring
    // cells across a packed atlas' seams. A host that opts into Linear owns
    // that artifact.
    let sampler = ledger.clone().track(
        GpuKind::Sampler,
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sprite sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        }),
    );
    let bind_group = ledger.clone().track(
        GpuKind::BindGroup,
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprite texture bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: TEXTURE_BINDING,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        }),
    );
    Ok(TextureEntry {
        bind_group,
        _texture: texture,
        _view: view,
        _sampler: sampler,
        width,
        height,
    })
}

/// Rows one quad group can contribute at most: the shortest of its five
/// columns (the same defense the sprite columns apply).
fn quad_rows(cols: QuadCols<'_>) -> usize {
    cols.x
        .len()
        .min(cols.y.len())
        .min(cols.width.len())
        .min(cols.height.len())
        .min(cols.color.len())
}

/// Append every finite row of `cols` as an upright solid quad instance and
/// answer how many rows were appended. A row with a non-finite centre, size
/// or colour is skipped, the bubble rule particle rows already follow.
fn push_quad_group(pack: &mut Vec<f32>, cols: QuadCols<'_>) -> u32 {
    let rows = quad_rows(cols);
    let mut added = 0u32;
    for row in 0..rows {
        let (x, y) = (cols.x[row], cols.y[row]);
        let width = cols.width[row];
        let height = cols.height[row];
        let color = cols.color[row];
        let finite = x.is_finite()
            && y.is_finite()
            && width.is_finite()
            && height.is_finite()
            && color.iter().all(|channel| channel.is_finite());
        if !finite {
            continue;
        }
        push_instance(
            pack,
            x,
            y,
            Mat2::IDENTITY,
            Vec2::new(width, height),
            color,
            FULL_UV,
            0.0,
        );
        added += 1;
    }
    added
}

/// Append one instance: the quad of full `size` (width, height) centred on
/// `(x, y)`, its corners placed by `linear`, the global linear transform.
#[allow(clippy::too_many_arguments)]
fn push_instance(
    pack: &mut Vec<f32>,
    x: f32,
    y: f32,
    linear: Mat2,
    size: Vec2,
    color: [f32; 4],
    uv: [f32; 4],
    flash: f32,
) {
    pack.extend_from_slice(&[
        x,
        y,
        linear.x_axis.x,
        linear.x_axis.y,
        linear.y_axis.x,
        linear.y_axis.y,
        size.x,
        size.y,
        color[0],
        color[1],
        color[2],
        color[3],
        uv[0],
        uv[1],
        uv[2],
        uv[3],
        flash,
    ]);
}

/// The frame's white-flash amount: finite values clamp to `0..=1`; anything
/// else reads as no flash, so a hostile column cannot extrapolate the mix.
fn flash_amount(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The frame's interpolation factor: finite values clamp to the one-tick
/// window; anything else draws the current tick.
fn frame_alpha(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// This frame's position of one column row: the current tick at `alpha >= 1`
/// or when the previous columns do not cover the row, otherwise the point
/// `alpha` of the way from the previous tick to the current one.
fn row_position(cols: &SpriteCols<'_>, row: usize, alpha: f32) -> (f32, f32) {
    let x = cols.x[row] as f32;
    let y = cols.y[row] as f32;
    if alpha >= 1.0 {
        return (x, y);
    }
    let (Some(&prev_x), Some(&prev_y)) = (cols.prev_x.get(row), cols.prev_y.get(row)) else {
        return (x, y);
    };
    let prev_x = prev_x as f32;
    let prev_y = prev_y as f32;
    (prev_x + (x - prev_x) * alpha, prev_y + (y - prev_y) * alpha)
}

/// The sprite quad's centre in world space: the row's interpolated position
/// (the point on the anchor) moved by the anchor offset, so a bottom-anchored
/// quad stands above its entity position.
fn sprite_center(cols: &SpriteCols<'_>, row: usize, alpha: f32) -> (f32, f32) {
    let (x, y) = row_position(cols, row, alpha);
    let (offset_x, offset_y) = anchor_offset(cols, row);
    (x + offset_x, y + offset_y)
}

/// World-space offset from the entity position to the quad centre:
/// `linear * ((0.5 - anchor) * size)` with `size` the row's width and height.
/// A missing anchor row means the centre.
fn anchor_offset(cols: &SpriteCols<'_>, row: usize) -> (f32, f32) {
    let anchor = cols.anchor.get(row).copied().unwrap_or([0.5, 0.5]);
    let offset = cols.linear[row]
        * glam::Vec2::new(
            (0.5 - anchor[0]) * cols.width[row],
            (0.5 - anchor[1]) * cols.height[row],
        );
    (offset.x, offset.y)
}

/// A world rectangle a frame shows; culling drops sprites wholly outside it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct WorldRect {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

/// The fixed whole-arena frame used when no host view is set. It is the
/// default framing of the design resolution, not a world boundary: a host
/// view replaces it and entities outside it draw normally when framed.
const WHOLE_ARENA: WorldRect = WorldRect {
    left: 0.0,
    top: 0.0,
    right: 1280.0,
    bottom: 720.0,
};

/// One frame's resolved view: the projection, the letterbox (empty when the
/// surface rectangle clips away), the world rectangle culling filters against
/// and whether the sprite and text passes draw at all.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FrameView {
    proj: Mat4,
    letterbox: Option<(u32, u32, u32, u32)>,
    rect: WorldRect,
    /// False when the surface rectangle clips away entirely: the world is off
    /// screen, so the pass draws UI only. A camera that cannot frame reuses
    /// the last framed view instead of resolving to such a frame.
    draw_world: bool,
}

/// Resolve the host view into a frame. For a rotated camera the world
/// rectangle is the unrotated frame, a conservative bound: a sprite outside
/// it cannot reach the turned frame either.
///
/// A camera that cannot frame falls back to `last`, the last camera frame
/// that did frame, so a bad camera value never blanks the world; with no such
/// frame the fixed whole-arena frame draws instead. The reused letterbox is
/// dropped when the target changed size, and `last` is refreshed only by
/// camera frames that frame successfully.
fn resolve_view(
    view: Option<View>,
    last: &mut Option<FrameView>,
    width: u32,
    height: u32,
) -> FrameView {
    match view {
        Some(View::Rect(view)) => {
            let letterbox = clamp_letterbox(view, width, height);
            FrameView {
                proj: rect_view_proj(view),
                letterbox,
                rect: WorldRect {
                    left: view.world_left,
                    top: view.world_top,
                    right: view.world_left + view.world_w,
                    bottom: view.world_top + view.world_h,
                },
                draw_world: letterbox.is_some(),
            }
        }
        Some(View::Camera { camera, fit }) => match camera_view(camera, fit, width, height) {
            Some((view, proj)) => {
                let letterbox = clamp_letterbox(view, width, height);
                let frame = FrameView {
                    proj,
                    letterbox,
                    rect: WorldRect {
                        left: view.world_left,
                        top: view.world_top,
                        right: view.world_left + view.world_w,
                        bottom: view.world_top + view.world_h,
                    },
                    draw_world: letterbox.is_some(),
                };
                *last = Some(frame);
                frame
            }
            // Framing failed: drawing this frame would leave only the UI on a
            // blank world, so keep the last view that framed instead. wgpu
            // checks the scissor against the attachment extent (the viewport
            // only against the device limit), so a letterbox saved at another
            // target size is dropped rather than reused as-is: it would be an
            // invalid scissor on the current target.
            None => {
                let mut frame = (*last).unwrap_or(FrameView {
                    proj: whole_arena_view_proj(),
                    letterbox: None,
                    rect: WHOLE_ARENA,
                    draw_world: true,
                });
                frame.letterbox = frame.letterbox.filter(|&(x, y, w, h)| {
                    x.saturating_add(w) <= width && y.saturating_add(h) <= height
                });
                frame
            }
        },
        None => FrameView {
            proj: whole_arena_view_proj(),
            letterbox: None,
            rect: WHOLE_ARENA,
            draw_world: true,
        },
    }
}

/// Filter the draw index into the rows this frame draws: draw order is kept
/// (the output is a subsequence of the index), out-of-range rows and rows
/// whose interpolated quad is wholly outside `rect` are dropped. With a tile
/// plane the index is the merged sprite + tagged chunk sequence; chunk rows
/// are culled by their world bounds and kept tagged for the pack pass.
fn build_cull_index(
    out: &mut Vec<u32>,
    cols: &SpriteCols<'_>,
    tiles: Option<TileCols<'_>>,
    n: usize,
    alpha: f32,
    rect: WorldRect,
) {
    out.clear();
    if let Some(tiles) = tiles {
        out.reserve(tiles.draw_index.len());
        for &packed in tiles.draw_index {
            if packed & TILE_ROW_FLAG != 0 {
                let row = (packed & TILE_ROW_MASK) as usize;
                if let Some(chunk) = tiles.rows.get(row) {
                    if !chunk_culled(chunk, rect) {
                        out.push(packed);
                    }
                }
                continue;
            }
            let row = packed as usize;
            if row >= n {
                continue;
            }
            let (x, y) = sprite_center(cols, row, alpha);
            let size = Vec2::new(cols.width[row], cols.height[row]);
            if !sprite_culled(x, y, cols.linear[row], size, rect) {
                out.push(packed);
            }
        }
        return;
    }
    out.reserve(cols.render_index.len());
    for &packed in cols.render_index {
        let row = packed as usize;
        if row >= n {
            continue;
        }
        let (x, y) = sprite_center(cols, row, alpha);
        let size = Vec2::new(cols.width[row], cols.height[row]);
        if !sprite_culled(x, y, cols.linear[row], size, rect) {
            out.push(packed);
        }
    }
}

/// Sprite rows in a culled draw list: chunk rows carry [`TILE_ROW_FLAG`] and
/// are not sprites, so the sprite meter counts only plain row numbers.
fn visible_sprite_rows(cull: &[u32]) -> u32 {
    cull.iter()
        .filter(|&&packed| packed & TILE_ROW_FLAG == 0)
        .count() as u32
}

/// Whether a chunk's world rectangle is wholly outside the view rectangle.
/// Non-finite bounds draw rather than silently disappearing.
fn chunk_culled(chunk: &TileChunk, rect: WorldRect) -> bool {
    let [min_x, min_y, max_x, max_y] = chunk.bounds;
    if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
        return false;
    }
    max_x < rect.left || min_x > rect.right || max_y < rect.top || min_y > rect.bottom
}

/// Whether the quad is wholly outside the rectangle. The bounds are the
/// transformed quad's axis-aligned box (conservative for rotation, mirror and
/// shear), so a quad that can touch the frame is never dropped; a transform
/// that is not finite is drawn rather than silently lost.
fn sprite_culled(x: f32, y: f32, linear: Mat2, size: Vec2, rect: WorldRect) -> bool {
    if !(x.is_finite() && y.is_finite() && size.is_finite()) {
        return false;
    }
    let x_axis = linear.x_axis;
    let y_axis = linear.y_axis;
    if !(x_axis.is_finite() && y_axis.is_finite()) {
        return false;
    }
    let half = size.abs() * 0.5;
    let extent_x = x_axis.x.abs() * half.x + y_axis.x.abs() * half.y;
    let extent_y = x_axis.y.abs() * half.x + y_axis.y.abs() * half.y;
    x + extent_x < rect.left
        || x - extent_x > rect.right
        || y + extent_y < rect.top
        || y - extent_y > rect.bottom
}

/// The y-down orthographic projection over a world/letterbox pair.
fn rect_view_proj(view: ViewSpec) -> Mat4 {
    orthographic(
        view.world_left,
        view.world_left + view.world_w,
        view.world_top + view.world_h,
        view.world_top,
    )
}

/// The fixed whole-arena projection used when no host view is set: default
/// framing for the reference frame and legacy callers, not a world boundary.
fn whole_arena_view_proj() -> Mat4 {
    orthographic(0.0, 1280.0, 720.0, 0.0)
}

fn orthographic(left: f32, right: f32, bottom: f32, top: f32) -> Mat4 {
    glam::camera::rh::proj::opengl::orthographic(left, right, bottom, top, -1.0, 1.0)
}

/// A camera framed onto a target: the world/letterbox pair the draw rules
/// expect plus the world rotation matrix. `None` when the camera or target
/// cannot produce a frame (the caller keeps its last valid view).
fn camera_view(camera: Camera2d, fit: Fit, width: u32, height: u32) -> Option<(ViewSpec, Mat4)> {
    let framing = camera.framing(Vec2::new(width as f32, height as f32), fit)?;
    let view = ViewSpec {
        world_left: framing.world.x,
        world_top: framing.world.y,
        world_w: framing.world.w,
        world_h: framing.world.h,
        surface_x: framing.surface.x,
        surface_y: framing.surface.y,
        surface_w: framing.surface.w,
        surface_h: framing.surface.h,
    };
    Some((view, camera.view_proj(framing.world)))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-3
    }

    /// Columns for the interpolation and culling tests, without textures.
    #[allow(clippy::too_many_arguments)]
    fn lerp_cols<'a>(
        x: &'a [f64],
        y: &'a [f64],
        prev_x: &'a [f64],
        prev_y: &'a [f64],
        linear: &'a [Mat2],
        size: &'a [f32],
        team: &'a [u8],
        alpha: f32,
    ) -> SpriteCols<'a> {
        SpriteCols {
            x,
            y,
            prev_x,
            prev_y,
            linear,
            width: size,
            height: size,
            team,
            texture: &[],
            uv: &[],
            anchor: &[],
            tint: &[],
            flash: &[],
            render_index: &[],
            generation: 0,
            alpha,
        }
    }

    #[test]
    fn an_anchor_places_the_entity_position_on_the_quad_not_the_centre() {
        let linear = [Mat2::IDENTITY];
        let size = [20.0];
        let team = [0];
        let base = lerp_cols(&[100.0], &[100.0], &[], &[], &linear, &size, &team, 1.0);

        // No anchor row and an explicit centre draw the same quad: the
        // pre-anchor picture is unchanged.
        assert_eq!(sprite_center(&base, 0, 1.0), (100.0, 100.0));
        let centred = SpriteCols {
            anchor: &[[0.5, 0.5]],
            ..base
        };
        assert_eq!(sprite_center(&centred, 0, 1.0), (100.0, 100.0));

        // A foot anchor stands half a size above the entity position.
        let footed = SpriteCols {
            anchor: &[[0.5, 1.0]],
            ..base
        };
        assert_eq!(sprite_center(&footed, 0, 1.0), (100.0, 90.0));

        // A turned sprite moves the offset through the same linear part the
        // corners are placed by.
        let turned = Mat2::from_angle(std::f32::consts::FRAC_PI_4);
        let cols = SpriteCols {
            linear: &[turned],
            anchor: &[[0.5, 0.0]],
            ..base
        };
        let offset = turned * Vec2::new(0.0, 10.0);
        let (x, y) = sprite_center(&cols, 0, 1.0);
        assert!(close(x, 100.0 + offset.x));
        assert!(close(y, 100.0 + offset.y));
    }

    #[test]
    fn culling_follows_the_anchor_offset() {
        let rect = arena();
        // Position y = 115 is outside a quad centred there, but a foot-anchored
        // 20 px quad stands from 95 to 115 and reaches the frame.
        let x = [50.0];
        let y = [115.0];
        let linear = [Mat2::IDENTITY];
        let size = [20.0];
        let team = [0];
        let render_index = [0];
        let cols = SpriteCols {
            anchor: &[[0.5, 1.0]],
            render_index: &render_index,
            ..lerp_cols(&x, &y, &[], &[], &linear, &size, &team, 1.0)
        };
        let mut out = Vec::new();
        build_cull_index(&mut out, &cols, None, 1, 1.0, rect);
        assert_eq!(out, vec![0], "the anchored quad reaches the frame");

        let centred = SpriteCols {
            anchor: &[],
            ..cols
        };
        let mut out = Vec::new();
        build_cull_index(&mut out, &centred, None, 1, 1.0, rect);
        assert!(
            out.is_empty(),
            "the same position without the anchor is outside"
        );
    }

    #[test]
    fn a_frame_draws_between_the_ticks() {
        let linear = [Mat2::IDENTITY];
        let size = [4.0];
        let team = [0];
        let cols = lerp_cols(
            &[20.0],
            &[20.0],
            &[10.0],
            &[10.0],
            &linear,
            &size,
            &team,
            0.5,
        );
        assert_eq!(
            row_position(&cols, 0, frame_alpha(cols.alpha)),
            (15.0, 15.0)
        );

        let cols = lerp_cols(
            &[20.0],
            &[20.0],
            &[10.0],
            &[10.0],
            &linear,
            &size,
            &team,
            0.0,
        );
        assert_eq!(
            row_position(&cols, 0, frame_alpha(cols.alpha)),
            (10.0, 10.0)
        );

        let cols = lerp_cols(
            &[20.0],
            &[20.0],
            &[10.0],
            &[10.0],
            &linear,
            &size,
            &team,
            1.0,
        );
        assert_eq!(
            row_position(&cols, 0, frame_alpha(cols.alpha)),
            (20.0, 20.0)
        );
    }

    #[test]
    fn interpolation_without_previous_columns_draws_the_current_tick() {
        let linear = [Mat2::IDENTITY];
        let size = [4.0];
        let team = [0];
        let cols = lerp_cols(&[20.0], &[20.0], &[], &[], &linear, &size, &team, 0.5);
        assert_eq!(
            row_position(&cols, 0, frame_alpha(cols.alpha)),
            (20.0, 20.0)
        );
    }

    #[test]
    fn a_hostile_alpha_draws_the_current_tick() {
        assert_eq!(frame_alpha(f32::NAN), 1.0);
        assert_eq!(frame_alpha(f32::INFINITY), 1.0);
        assert_eq!(frame_alpha(-2.0), 0.0);
        assert_eq!(frame_alpha(3.0), 1.0);
        assert_eq!(frame_alpha(0.25), 0.25);
    }

    #[test]
    fn an_instance_carries_the_white_flash_amount_last() {
        let mut pack = Vec::new();
        push_instance(
            &mut pack,
            1.0,
            2.0,
            Mat2::IDENTITY,
            Vec2::splat(4.0),
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            0.5,
        );
        assert_eq!(pack.len(), INSTANCE_FLOATS);
        assert_eq!(INSTANCE_FLOATS, 17);
        assert_eq!(pack.last(), Some(&0.5), "the flash is the last float");
    }

    #[test]
    fn push_quad_group_packs_solid_instance_layout_and_skips_non_finite() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = [10.0, f32::NAN, 30.0, 40.0, 50.0, 60.0];
        let width = [16.0, 8.0, f32::INFINITY, 10.0, 11.0, 12.0];
        let height = [2.0, 2.0, 2.0, f32::NEG_INFINITY, 2.0, 2.0];
        let color = [
            [0.25, 0.5, 0.75, 0.5],
            [1.0; 4],
            [1.0; 4],
            [1.0; 4],
            [f32::NAN, 0.0, 0.0, 1.0],
            [0.5, 0.25, 0.125, 1.0],
        ];
        let cols = QuadCols {
            x: &x,
            y: &y,
            width: &width,
            height: &height,
            color: &color,
        };
        let mut pack = Vec::new();
        assert_eq!(push_quad_group(&mut pack, cols), 2, "rows 0 and 5 survive");
        assert_eq!(pack.len(), 2 * INSTANCE_FLOATS);
        assert_eq!(
            &pack[..INSTANCE_FLOATS],
            &[
                1.0, 10.0, 1.0, 0.0, 0.0, 1.0, 16.0, 2.0, 0.25, 0.5, 0.75, 0.5, 0.0, 0.0, 1.0, 1.0,
                0.0,
            ],
            "centre, identity axes, size, colour, full uv, no flash"
        );
        assert_eq!(
            &pack[INSTANCE_FLOATS..],
            &[
                6.0, 60.0, 1.0, 0.0, 0.0, 1.0, 12.0, 2.0, 0.5, 0.25, 0.125, 1.0, 0.0, 0.0, 1.0,
                1.0, 0.0,
            ]
        );

        // A short column clamps the row count: the last row is out of range.
        let short = QuadCols {
            x: &x,
            y: &y,
            width: &width[..1],
            height: &height,
            color: &color,
        };
        pack.clear();
        assert_eq!(push_quad_group(&mut pack, short), 1);

        // A fully non-finite group appends nothing.
        let bad = QuadCols {
            x: &[f32::NAN],
            y: &[0.0],
            width: &[1.0],
            height: &[1.0],
            color: &[[1.0; 4]],
        };
        pack.clear();
        assert_eq!(push_quad_group(&mut pack, bad), 0);
        assert!(pack.is_empty());
    }

    #[test]
    fn a_hostile_flash_amount_reads_as_no_flash() {
        assert_eq!(flash_amount(f32::NAN), 0.0);
        assert_eq!(flash_amount(f32::INFINITY), 0.0);
        assert_eq!(flash_amount(-2.0), 0.0);
        assert_eq!(flash_amount(3.0), 1.0);
        assert_eq!(flash_amount(0.25), 0.25);
    }

    fn arena() -> WorldRect {
        WorldRect {
            left: 0.0,
            top: 0.0,
            right: 100.0,
            bottom: 100.0,
        }
    }

    #[test]
    fn culling_drops_only_quads_wholly_outside() {
        let rect = arena();
        assert!(
            !sprite_culled(50.0, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "a centred quad is visible"
        );
        assert!(
            !sprite_culled(95.0, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "touching the edge is visible"
        );
        assert!(
            !sprite_culled(0.0, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "straddling the edge is visible"
        );
        assert!(
            sprite_culled(110.0, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "wholly right is out"
        );
        assert!(
            sprite_culled(50.0, -20.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "wholly above is out"
        );
    }

    #[test]
    fn culling_bounds_follow_the_transformed_quad() {
        let rect = arena();
        // A 20 px diamond turned 45 degrees reaches 14.1 px either way; the
        // upright quad of the same size reaches 10 px and would be culled.
        let turned = Mat2::from_angle(std::f32::consts::FRAC_PI_4);
        assert!(
            !sprite_culled(111.0, 50.0, turned, Vec2::splat(20.0), rect),
            "the turned corner reaches into the frame"
        );
        assert!(
            sprite_culled(111.0, 50.0, Mat2::IDENTITY, Vec2::splat(20.0), rect),
            "the upright quad of the same size is outside"
        );
        // Twice as wide, half as tall: the width reaches the frame, the
        // upright square of the same size does not.
        let stretched = Mat2::from_diagonal(Vec2::new(2.0, 0.5));
        assert!(
            !sprite_culled(108.0, 50.0, stretched, Vec2::splat(10.0), rect),
            "the stretched arm reaches into the frame"
        );
        assert!(
            sprite_culled(108.0, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "the upright quad of the same size is outside"
        );
        assert!(
            !sprite_culled(f32::NAN, 50.0, Mat2::IDENTITY, Vec2::splat(10.0), rect),
            "an unusable transform is drawn, never silently dropped"
        );
    }

    #[test]
    fn culling_is_a_filter_over_the_render_index() {
        let rect = arena();
        // Rows: 0 inside, 1 outside, 2 touching, 3 turned reach, 4 outside.
        let x = [50.0, 200.0, 95.0, 111.0, -50.0];
        let y = [50.0, 50.0, 50.0, 50.0, 50.0];
        let prev_x = [50.0; 5];
        let prev_y = [50.0; 5];
        let linear = [
            Mat2::IDENTITY,
            Mat2::IDENTITY,
            Mat2::IDENTITY,
            Mat2::from_angle(std::f32::consts::FRAC_PI_4),
            Mat2::IDENTITY,
        ];
        let size = [10.0, 10.0, 10.0, 20.0, 10.0];
        let team = [0; 5];
        let render_index = [4, 3, 1, 0, 2];
        let cols = SpriteCols {
            render_index: &render_index,
            ..lerp_cols(&x, &y, &prev_x, &prev_y, &linear, &size, &team, 1.0)
        };
        let mut out = Vec::new();
        build_cull_index(&mut out, &cols, None, 5, 1.0, rect);
        assert_eq!(
            out,
            vec![3, 0, 2],
            "visible rows keep the render_index order"
        );
    }

    #[test]
    fn culling_uses_the_interpolated_position() {
        let rect = arena();
        // The current tick is outside, but the frame draws the midpoint, which
        // straddles the edge: culling on the current position would pop it.
        let x = [130.0];
        let y = [50.0];
        let prev_x = [70.0];
        let prev_y = [50.0];
        let linear = [Mat2::IDENTITY];
        let size = [10.0];
        let team = [0];
        let render_index = [0];
        let cols = SpriteCols {
            render_index: &render_index,
            ..lerp_cols(&x, &y, &prev_x, &prev_y, &linear, &size, &team, 0.5)
        };
        let mut out = Vec::new();
        build_cull_index(&mut out, &cols, None, 1, 0.5, rect);
        assert_eq!(out, vec![0], "the interpolated midpoint is inside");
    }

    #[test]
    fn off_view_chunks_are_absent_from_the_merged_submit_list() {
        use colina_engine::Entity;
        let rect = arena();
        let cols = lerp_cols(&[], &[], &[], &[], &[], &[], &[], 1.0);
        let chunks = [
            TileChunk {
                layer: Entity::PLACEHOLDER,
                sublayer: 0,
                chunk_index: 0,
                first_quad: 0,
                quad_count: 1,
                linear: Mat2::IDENTITY,
                bounds: [0.0, 0.0, 16.0, 16.0],
            },
            TileChunk {
                layer: Entity::PLACEHOLDER,
                sublayer: 0,
                chunk_index: 1,
                first_quad: 1,
                quad_count: 1,
                linear: Mat2::IDENTITY,
                bounds: [200.0, 0.0, 216.0, 16.0],
            },
        ];
        let draw_index = [TILE_ROW_FLAG, TILE_ROW_FLAG | 1];
        let tiles = TileCols {
            rows: &chunks,
            quads: &[],
            draw_index: &draw_index,
        };
        let mut out = Vec::new();
        build_cull_index(&mut out, &cols, Some(tiles), 0, 1.0, rect);
        assert_eq!(
            out,
            vec![TILE_ROW_FLAG],
            "the off-view chunk is not submitted"
        );
    }

    #[test]
    fn a_camera_without_rotation_matches_the_rect_view() {
        let camera = Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.0, Vec2::new(1280.0, 720.0));
        let (view, proj) = camera_view(camera, Fit::Contain, 1280, 720).unwrap();
        let rect = ViewSpec {
            world_left: 0.0,
            world_top: 0.0,
            world_w: 1280.0,
            world_h: 720.0,
            surface_x: 0.0,
            surface_y: 0.0,
            surface_w: 1280.0,
            surface_h: 720.0,
        };
        assert!(close(view.world_left, rect.world_left));
        assert!(close(view.world_top, rect.world_top));
        assert!(close(view.world_w, rect.world_w));
        assert!(close(view.world_h, rect.world_h));
        assert!(close(view.surface_w, rect.surface_w));
        assert_eq!(proj, rect_view_proj(rect));
    }

    #[test]
    fn cover_fills_the_surface_and_crops_the_world() {
        let camera = Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.0, Vec2::new(1280.0, 720.0));
        let (view, _) = camera_view(camera, Fit::Cover, 1000, 1000).unwrap();
        assert!(close(view.surface_x, 0.0));
        assert!(close(view.surface_w, 1000.0));
        assert!(close(view.surface_h, 1000.0));
        assert!(close(view.world_w, 720.0));
        assert!(close(view.world_h, 720.0));
        assert!(close(view.world_left, 280.0));
    }

    #[test]
    fn an_invalid_camera_has_no_frame() {
        let camera = Camera2d::new(Vec2::new(0.0, 0.0), 0.0, 0.0, Vec2::new(1280.0, 720.0));
        assert!(camera_view(camera, Fit::Contain, 1280, 720).is_none());
    }

    fn whole_view_spec() -> ViewSpec {
        ViewSpec {
            world_left: 0.0,
            world_top: 0.0,
            world_w: 64.0,
            world_h: 32.0,
            surface_x: 0.0,
            surface_y: 8.0,
            surface_w: 64.0,
            surface_h: 16.0,
        }
    }

    fn arena_camera() -> Camera2d {
        Camera2d::new(Vec2::new(640.0, 360.0), 1.0, 0.0, Vec2::new(1280.0, 720.0))
    }

    /// The camera the renderer accepts but cannot frame: `viewport / zoom`
    /// overflows, so the framing scale is zero. `set_camera` keeps it, and
    /// `camera_view` must report no frame.
    fn unframeable_camera() -> Camera2d {
        Camera2d::new(
            Vec2::new(640.0, 360.0),
            f32::MIN_POSITIVE,
            0.0,
            Vec2::new(1280.0, 720.0),
        )
    }

    #[test]
    fn a_frame_draws_the_world_unless_its_surface_rectangle_clips_away() {
        let mut last = None;
        let no_view = resolve_view(None, &mut last, 64, 32);
        assert!(no_view.draw_world, "no host view draws the whole arena");
        assert_eq!(no_view.rect, WHOLE_ARENA);
        assert_eq!(no_view.letterbox, None);

        let letterboxed = resolve_view(Some(View::Rect(whole_view_spec())), &mut last, 64, 32);
        assert_eq!(letterboxed.letterbox, Some((0, 8, 64, 16)));
        assert!(letterboxed.draw_world, "a letterboxed rect draws the world");

        let clipped = View::Rect(ViewSpec {
            surface_x: 128.0,
            ..whole_view_spec()
        });
        let mut last = None;
        let clipped = resolve_view(Some(clipped), &mut last, 64, 32);
        assert_eq!(clipped.letterbox, None);
        assert!(
            !clipped.draw_world,
            "a surface rectangle wholly outside the target still skips the world"
        );

        let mut last = None;
        let framed = resolve_view(
            Some(View::Camera {
                camera: arena_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            1280,
            720,
        );
        assert_eq!(framed.letterbox, Some((0, 0, 1280, 720)));
        assert!(framed.draw_world, "a framed camera draws the world");
        assert_eq!(last, Some(framed), "a framed camera is remembered");
    }

    #[test]
    fn a_camera_that_cannot_frame_reuses_the_last_framed_view() {
        let mut last = None;
        let framed = resolve_view(
            Some(View::Camera {
                camera: arena_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            1280,
            720,
        );
        assert!(camera_view(unframeable_camera(), Fit::Contain, 1280, 720).is_none());
        let fallback = resolve_view(
            Some(View::Camera {
                camera: unframeable_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            1280,
            720,
        );
        assert!(
            fallback.draw_world,
            "a framing failure keeps drawing the world"
        );
        assert_eq!(fallback.proj, framed.proj);
        assert_eq!(fallback.letterbox, framed.letterbox);
        assert_eq!(fallback.rect, framed.rect);
        assert_eq!(
            last,
            Some(framed),
            "the failure does not overwrite the saved frame"
        );
    }

    #[test]
    fn a_fallback_letterbox_from_another_target_size_is_dropped() {
        let mut last = None;
        let framed = resolve_view(
            Some(View::Camera {
                camera: arena_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            1280,
            720,
        );
        assert_eq!(framed.letterbox, Some((0, 0, 1280, 720)));
        // The same camera state resolved on a smaller target after a resize:
        // the saved letterbox would exceed the scissor's attachment extent.
        let fallback = resolve_view(
            Some(View::Camera {
                camera: unframeable_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            800,
            600,
        );
        assert_eq!(
            fallback.letterbox, None,
            "a letterbox saved at another target size must not become an invalid scissor"
        );
        assert!(
            fallback.draw_world,
            "the previous projection still draws over the whole target"
        );
        assert_eq!(fallback.proj, framed.proj);
        assert_eq!(fallback.rect, framed.rect);
        assert_eq!(last, Some(framed), "the saved frame itself is unchanged");
    }

    #[test]
    fn a_camera_that_cannot_frame_without_a_saved_view_draws_the_whole_arena() {
        let mut last = None;
        let frame = resolve_view(
            Some(View::Camera {
                camera: unframeable_camera(),
                fit: Fit::Contain,
            }),
            &mut last,
            1280,
            720,
        );
        assert!(frame.draw_world);
        assert_eq!(frame.proj, whole_arena_view_proj());
        assert_eq!(frame.letterbox, None);
        assert_eq!(frame.rect, WHOLE_ARENA);
        assert_eq!(last, None, "a failure is not remembered as a frame");
    }

    #[test]
    fn visible_sprites_ignores_chunk_rows() {
        let cull = [3, TILE_ROW_FLAG, 7, TILE_ROW_FLAG | 1, 0];
        assert_eq!(visible_sprite_rows(&cull), 3, "chunk rows are not sprites");
        assert_eq!(visible_sprite_rows(&[TILE_ROW_FLAG | 2]), 0);
        assert_eq!(visible_sprite_rows(&[]), 0);
    }

    #[test]
    fn a_buffer_of_exactly_the_device_limit_fits() {
        let limit = 1 << 20;
        assert!(buffer_within(limit, limit));
        assert!(!buffer_within(limit + 1, limit));
        assert!(buffer_within(0, limit));
    }

    #[test]
    fn a_texture_at_exactly_the_device_dimension_fits() {
        let limit = 8192;
        assert!(texture_within(limit, limit, limit));
        assert!(!texture_within(limit + 1, limit, limit));
        assert!(!texture_within(limit, limit + 1, limit));
        assert!(texture_within(1, limit, limit));
    }
}
