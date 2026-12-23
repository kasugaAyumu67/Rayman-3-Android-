//! HDR post-processing: 5-mip progressive bloom + ACES filmic tone mapping and
//! subtle colour grading (`post.wgsl`).
//!
//! When *Modern materials* is switched off, the final pass becomes a pure
//! passthrough blit so the classic renderer output stays unchanged.

use std::time::Instant;

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use super::CameraUniform;

/// Duration of the cinematic Classic 2003 ↔ Remastered visual morph.
pub const ERA_TRANSITION_SECS: f32 = 0.85;

/// Number of bloom mip levels (half-res down to 1/32-res).
const MIPS: usize = 5;
/// Tent-filter upsample spread in texels.
const FILTER_RADIUS: f32 = 1.15;
/// Bloom intensity added into the HDR scene before tone mapping (Modern).
const BLOOM_STRENGTH: f32 = 0.24;
/// Subtle Classic 2003 Rayman 3 hardware Overlight glow on overbright lamps/windows/gems.
const CLASSIC_OVERLIGHT_STRENGTH: f32 = 0.13;
/// Maximum simultaneous screen-space heat-haze emitters (lava/cauldron/flames/rocket).
pub const MAX_HEAT_EMITTERS: usize = 12;

/// Optional per-frame cinematic overrides (Photo Mode, Matuvu look zoom, cutscenes,
/// and Teensie Highway music-reactive screen pulse).
#[derive(Debug, Clone, Copy, Default)]
pub struct PostOverrides {
    /// Bokeh DoF focus distance in world units (`<= 0` auto-focuses center pixel).
    pub dof_focus: f32,
    /// Bokeh DoF aperture blur radius (`0` = disabled, zero GPU cost during normal gameplay).
    pub dof_aperture: f32,
    /// Optional custom sun direction override from Photo Mode (normalized vector TOWARD sun).
    pub sun_override: Option<Vec3>,
    /// Beat-synced kick/transient pulse (`0.0..=1.0`, drives bloom & chroma surge).
    pub music_beat: f32,
    /// Continuous low-end groove energy (`0.0..=1.0`, drives ambient disco glow).
    pub music_bass: f32,
    /// Overall music-reactive post-FX intensity (`0.0` off on normal levels, `0.0..=1.0` on Teensie Highway).
    pub music_fx: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostUniform {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TonemapExtras {
    inv_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    dof_heat: [f32; 4],
    screen: [f32; 4],
    /// `x = beat_pulse`, `y = bass_energy`, `z = chroma_strength`, `w = radial_zoom`
    music_fx: [f32; 4],
    heat_emitters: [[f32; 4]; MAX_HEAT_EMITTERS],
}

struct Mip {
    size: (u32, u32),
    view: wgpu::TextureView,
}

struct Chain {
    full_size: (u32, u32),
    depth_msaa: bool,
    targets_gen: u64,
    mips: Vec<Mip>,
    /// Lazily allocated only when FXAA is active (`modern && !skip_fxaa`).
    ldr: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    bright_group: wgpu::BindGroup,
    down_groups: Vec<wgpu::BindGroup>,
    up_groups: Vec<wgpu::BindGroup>,
    tonemap_src_group: wgpu::BindGroup,
    bloom_group: wgpu::BindGroup,
}

/// Active Classic 2003 ↔ Remastered cinematic reveal state.
#[derive(Debug, Clone, Copy)]
pub struct EraTransition {
    pub started: Instant,
    pub to_modern: bool,
    pub duration: f32,
    /// Optional frozen progress (`0.0..=1.0`) for deterministic dev screenshots (`--era-transition`).
    pub fixed_t: Option<f32>,
}

impl EraTransition {
    pub fn progress(&self, now: Instant) -> f32 {
        if let Some(t) = self.fixed_t {
            return t.clamp(0.0, 1.0);
        }
        (now.saturating_duration_since(self.started).as_secs_f32() / self.duration.max(0.05)).clamp(0.0, 1.0)
    }
}

struct EraTargets {
    size: (u32, u32),
    prev_tex: wgpu::Texture,
    prev_view: wgpu::TextureView,
    _curr_tex: wgpu::Texture,
    curr_view: wgpu::TextureView,
    blend_tex: wgpu::Texture,
    blend_view: wgpu::TextureView,
    group: wgpu::BindGroup,
}

pub struct PostPass {
    surface_format: wgpu::TextureFormat,
    hdr_format: wgpu::TextureFormat,
    src_layout: wgpu::BindGroupLayout,
    bloom_layout: wgpu::BindGroupLayout,
    bloom_layout_1x: wgpu::BindGroupLayout,
    era_layout: wgpu::BindGroupLayout,
    bright_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_ldr_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline_1x: wgpu::RenderPipeline,
    tonemap_ldr_pipeline_1x: wgpu::RenderPipeline,
    fxaa_pipeline: wgpu::RenderPipeline,
    era_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    /// Per-pass uniform buffers so queued draws within one command buffer do
    /// not overwrite each other's parameters before execution.
    bright_u: wgpu::Buffer,
    down_u: Vec<wgpu::Buffer>,
    up_u: Vec<wgpu::Buffer>,
    tonemap_u: wgpu::Buffer,
    era_u: wgpu::Buffer,
    extras_u: wgpu::Buffer,
    chain: Option<Chain>,
    era_targets: Option<EraTargets>,
    era_transition: Option<EraTransition>,
    /// True between `prepare_era_snapshot` and `commit_era_snapshot` so the
    /// snapshot render pass never discards `era_targets` before the transition starts.
    era_capturing: bool,
}

impl PostPass {
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat, hdr_format: wgpu::TextureFormat) -> PostPass {
        let src_wgsl = include_str!("post.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.into()),
        });
        let shader_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post 1x"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()),
        });

        let src_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post src"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let make_bloom_layout = |label, multisampled| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                ],
            })
        };
        let bloom_layout = make_bloom_layout("post bloom", true);
        let bloom_layout_1x = make_bloom_layout("post bloom 1x", false);

        let era_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post era transition"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });

        let single_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post single"),
            bind_group_layouts: &[Some(&src_layout)],
            immediate_size: 0,
        });
        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post tonemap"),
            bind_group_layouts: &[Some(&src_layout), Some(&bloom_layout)],
            immediate_size: 0,
        });
        let composite_layout_1x = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post tonemap 1x"),
            bind_group_layouts: &[Some(&src_layout), Some(&bloom_layout_1x)],
            immediate_size: 0,
        });
        let era_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post era transition"),
            bind_group_layouts: &[Some(&era_layout)],
            immediate_size: 0,
        });

        let make_pipe = |label, module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry, format, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let additive = Some(wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::OVER,
        });

        let bright_pipeline = make_pipe("post bright", &shader, &single_layout, "fs_bright", hdr_format, None);
        let down_pipeline = make_pipe("post down", &shader, &single_layout, "fs_down", hdr_format, None);
        let up_pipeline = make_pipe("post up", &shader, &single_layout, "fs_up", hdr_format, additive);
        let tonemap_pipeline = make_pipe("post tonemap direct", &shader, &composite_layout, "fs_tonemap", surface_format, None);
        let tonemap_ldr_pipeline = make_pipe("post tonemap ldr", &shader, &composite_layout, "fs_tonemap", wgpu::TextureFormat::Rgba8Unorm, None);
        let tonemap_pipeline_1x = make_pipe("post tonemap direct 1x", &shader_1x, &composite_layout_1x, "fs_tonemap", surface_format, None);
        let tonemap_ldr_pipeline_1x = make_pipe("post tonemap ldr 1x", &shader_1x, &composite_layout_1x, "fs_tonemap", wgpu::TextureFormat::Rgba8Unorm, None);
        let fxaa_pipeline = make_pipe("post fxaa", &shader, &single_layout, "fs_fxaa", surface_format, None);
        let era_pipeline = make_pipe("post era transition", &shader, &era_pipe_layout, "fs_era_transition", surface_format, None);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let make_u = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<PostUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let extras_u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post extras u"),
            size: std::mem::size_of::<TonemapExtras>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        PostPass {
            surface_format,
            hdr_format,
            src_layout,
            bloom_layout,
            bloom_layout_1x,
            era_layout,
            bright_pipeline,
            down_pipeline,
            up_pipeline,
            tonemap_pipeline,
            tonemap_ldr_pipeline,
            tonemap_pipeline_1x,
            tonemap_ldr_pipeline_1x,
            fxaa_pipeline,
            era_pipeline,
            sampler,
            bright_u: make_u("post bright u"),
            down_u: (0..MIPS - 1).map(|_| make_u("post down u")).collect(),
            up_u: (0..MIPS - 1).map(|_| make_u("post up u")).collect(),
            tonemap_u: make_u("post tonemap u"),
            era_u: make_u("post era u"),
            extras_u,
            chain: None,
            era_targets: None,
            era_transition: None,
            era_capturing: false,
        }
    }

    fn ensure_era_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.era_targets.as_ref().is_some_and(|e| e.size == size) {
            return;
        }
        let make = |label, usage| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surface_format,
                usage,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (prev_tex, prev_view) = make(
            "era transition prev",
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let (curr_tex, curr_view) = make(
            "era transition curr",
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (blend_tex, blend_view) = make(
            "era transition blend",
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post era transition"),
            layout: &self.era_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.era_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&prev_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&curr_view) },
            ],
        });
        self.era_targets = Some(EraTargets {
            size,
            prev_tex,
            prev_view,
            _curr_tex: curr_tex,
            curr_view,
            blend_tex,
            blend_view,
            group,
        });
    }

    /// Returns whether a cinematic Classic ↔ Remastered transition is currently running.
    pub fn era_transition_active(&self) -> bool {
        self.era_transition.is_some()
    }

    /// Prepares the snapshot target view for capturing the outgoing graphics era
    /// right before `scene.set_modern(to_modern)` flips materials/meshes.
    /// Returns `(target_view, copy_blend_to_prev)` — when a previous transition was
    /// already mid-flight, rendering into `blend_view` captures the exact blended
    /// in-between frame so reversing mid-transition never pops.
    pub fn prepare_era_snapshot(&mut self, device: &wgpu::Device, size: (u32, u32)) -> (wgpu::TextureView, bool) {
        self.ensure_era_targets(device, size);
        self.era_capturing = true;
        let et = self.era_targets.as_ref().unwrap();
        if self.era_transition.is_some() {
            (et.blend_view.clone(), true)
        } else {
            (et.prev_view.clone(), false)
        }
    }

    /// Finalizes a mid-transition snapshot by copying `blend_tex -> prev_tex` and
    /// arms the new cinematic transition toward `to_modern`.
    pub fn commit_era_snapshot(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        copy_blend_to_prev: bool,
        to_modern: bool,
        fixed_t: Option<f32>,
    ) {
        self.era_capturing = false;
        if copy_blend_to_prev {
            if let Some(et) = self.era_targets.as_ref() {
                encoder.copy_texture_to_texture(
                    et.blend_tex.as_image_copy(),
                    et.prev_tex.as_image_copy(),
                    wgpu::Extent3d { width: et.size.0.max(1), height: et.size.1.max(1), depth_or_array_layers: 1 },
                );
            }
        }
        self.era_transition = Some(EraTransition {
            started: Instant::now(),
            to_modern,
            duration: ERA_TRANSITION_SECS,
            fixed_t,
        });
    }

    pub fn cancel_era_transition(&mut self) {
        self.era_capturing = false;
        self.era_transition = None;
        self.era_targets = None;
    }

    pub fn vram_bytes(&self) -> u64 {
        let hdr_bpp = super::hdr_format_bpp(self.hdr_format);
        let chain = match self.chain.as_ref() {
            Some(c) => {
                let mips: u64 = c.mips.iter().map(|m| m.size.0 as u64 * m.size.1 as u64 * hdr_bpp).sum();
                let ldr = if c.ldr.is_some() { c.full_size.0 as u64 * c.full_size.1 as u64 * 4 } else { 0 };
                mips + ldr
            }
            None => 0,
        };
        let era = match self.era_targets.as_ref() {
            Some(e) => e.size.0 as u64 * e.size.1 as u64 * 4 * 3,
            None => 0,
        };
        chain + era
    }

    fn ensure_chain(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        depth_msaa: bool,
        need_fxaa: bool,
        scene_depth: &wgpu::TextureView,
        hdr_scene: &wgpu::TextureView,
        targets_gen: u64,
    ) {
        let rebuild = self.chain.as_ref().is_none_or(|c| c.full_size != size || c.depth_msaa != depth_msaa || c.targets_gen != targets_gen);
        if rebuild {
            let mut mips = Vec::with_capacity(MIPS);
            // Start the Kawase bloom pyramid at quarter-res (4× fewer bloom pixels & softer halos)
            let (mut w, mut h) = ((size.0 / 2).max(1), (size.1 / 2).max(1));
            for i in 0..MIPS {
                w = (w / 2).max(1);
                h = (h / 2).max(1);
                let view = device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(&format!("bloom mip {i}")),
                        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.hdr_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default());
                mips.push(Mip { size: (w, h), view });
            }
            let bright_group = self.src_group(device, &self.bright_u, hdr_scene);
            let down_groups: Vec<_> = (0..MIPS - 1).map(|i| self.src_group(device, &self.down_u[i], &mips[i].view)).collect();
            let up_groups: Vec<_> = (0..MIPS - 1).map(|i| self.src_group(device, &self.up_u[i], &mips[i + 1].view)).collect();
            let tonemap_src_group = self.src_group(device, &self.tonemap_u, hdr_scene);
            let bloom_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post bloom"),
                layout: if depth_msaa { &self.bloom_layout } else { &self.bloom_layout_1x },
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&mips[0].view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.extras_u.as_entire_binding() },
                ],
            });
            self.chain = Some(Chain {
                full_size: size,
                depth_msaa,
                targets_gen,
                mips,
                ldr: None,
                bright_group,
                down_groups,
                up_groups,
                tonemap_src_group,
                bloom_group,
            });
        }
        let need_alloc_ldr = need_fxaa && self.chain.as_ref().is_some_and(|c| c.ldr.is_none());
        if need_alloc_ldr {
            let ldr_view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("post tonemap ldr"),
                    size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let fxaa_group = self.src_group(device, &self.tonemap_u, &ldr_view);
            if let Some(c) = self.chain.as_mut() {
                c.ldr = Some((ldr_view, fxaa_group));
            }
        } else if !need_fxaa {
            if let Some(c) = self.chain.as_mut() {
                c.ldr = None;
            }
        }
    }

    fn src_group(&self, device: &wgpu::Device, uniform: &wgpu::Buffer, tex: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post src"),
            layout: &self.src_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tex) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        depth_size: (u32, u32),
        depth_msaa: bool,
        linear_input: bool,
        skip_fxaa: bool,
        camera: &CameraUniform,
        scene_depth: &wgpu::TextureView,
        hdr_scene: &wgpu::TextureView,
        targets_gen: u64,
        target: &wgpu::TextureView,
        modern: bool,
        overrides: PostOverrides,
        heat_emitters: &[[f32; 4]],
    ) {
        let need_fxaa = modern && !skip_fxaa;
        self.ensure_chain(device, size, depth_msaa, need_fxaa, scene_depth, hdr_scene, targets_gen);

        // Evaluate active cinematic Classic ↔ Remastered transition (zero cost & zero VRAM when idle).
        // Never release `era_targets` while `era_capturing` is true (between `prepare_era_snapshot`
        // and `commit_era_snapshot`), otherwise the outgoing snapshot render would discard the targets
        // before the transition even begins.
        let era_step = if let Some(tr) = self.era_transition {
            let t = tr.progress(Instant::now());
            if t >= 1.0 && tr.fixed_t.is_none() {
                self.era_transition = None;
                if !self.era_capturing {
                    self.era_targets = None;
                }
                None
            } else if self.era_targets.as_ref().is_some_and(|e| e.size == size) {
                Some((t, tr.to_modern))
            } else {
                // Window resized mid-transition: cancel cleanly and release stale snapshots.
                self.era_transition = None;
                if !self.era_capturing {
                    self.era_targets = None;
                }
                None
            }
        } else {
            if !self.era_capturing {
                self.era_targets = None;
            }
            None
        };

        let chain = self.chain.as_ref().unwrap();
        let mips = &chain.mips;
        let mode_flag = if !modern {
            0.0
        } else if linear_input {
            2.0
        } else {
            1.0
        };

        // Run bloom mip chain for both Modern bloom and Classic 2003 Overlight glow
        // (Classic uses a strictly higher overbright threshold in `fs_bright`).
        {
            // 1. Bright-pass extraction into mip 0
            let u = PostUniform { params: [1.0 / size.0 as f32, 1.0 / size.1 as f32, 0.0, mode_flag] };
            queue.write_buffer(&self.bright_u, 0, bytemuck::bytes_of(&u));
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom bright"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &mips[0].view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bright_pipeline);
                pass.set_bind_group(0, &chain.bright_group, &[]);
                pass.draw(0..3, 0..1);
            }

            // 2. Progressive downsample chain (mip[i] -> mip[i+1])
            for i in 0..MIPS - 1 {
                let (sw, sh) = mips[i].size;
                let u = PostUniform { params: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 1.0] };
                queue.write_buffer(&self.down_u[i], 0, bytemuck::bytes_of(&u));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom down"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &mips[i + 1].view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.down_pipeline);
                pass.set_bind_group(0, &chain.down_groups[i], &[]);
                pass.draw(0..3, 0..1);
            }

            // 3. Progressive tent-filter additive upsample (mip[i+1] -> mip[i])
            for i in (0..MIPS - 1).rev() {
                let (sw, sh) = mips[i + 1].size;
                let u = PostUniform { params: [1.0 / sw as f32, 1.0 / sh as f32, FILTER_RADIUS, 1.0] };
                queue.write_buffer(&self.up_u[i], 0, bytemuck::bytes_of(&u));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom up"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &mips[i].view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.up_pipeline);
                pass.set_bind_group(0, &chain.up_groups[i], &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // 4. Tonemap + heat haze + optional bokeh DoF + bloom composite (or Classic 2003 Overlight composite)
        let m_fx = overrides.music_fx.clamp(0.0, 1.0);
        let m_beat = overrides.music_beat.clamp(0.0, 1.0) * m_fx;
        let m_bass = overrides.music_bass.clamp(0.0, 1.0) * m_fx;
        let bloom_strength = if modern {
            BLOOM_STRENGTH * (1.0 + m_bass * 0.45 + m_beat * 0.95)
        } else {
            CLASSIC_OVERLIGHT_STRENGTH * (1.0 + m_bass * 0.30 + m_beat * 0.75)
        };
        let u = PostUniform {
            params: [
                1.0 / size.0 as f32,
                1.0 / size.1 as f32,
                bloom_strength,
                mode_flag,
            ],
        };
        queue.write_buffer(&self.tonemap_u, 0, bytemuck::bytes_of(&u));

        let mut emitters = [[0.0f32; 4]; MAX_HEAT_EMITTERS];
        let heat_count = if modern { heat_emitters.len().min(MAX_HEAT_EMITTERS) } else { 0 };
        for (i, &e) in heat_emitters.iter().take(heat_count).enumerate() {
            emitters[i] = e;
        }
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let dof_active = modern && overrides.dof_aperture > 0.001;
        let extras = TonemapExtras {
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            eye_time: [camera.eye[0], camera.eye[1], camera.eye[2], camera.time[0]],
            dof_heat: [
                overrides.dof_focus,
                overrides.dof_aperture.clamp(0.0, 2.0),
                if dof_active { 1.0 } else { 0.0 },
                heat_count as f32,
            ],
            // `screen.xy` gives depth buffer pixel dimensions (render size under DLSS, display size otherwise);
            // `screen.w = 1.0` packs luma into alpha for FXAA, `0.0` outputs opaque `alpha = 1.0` directly to swapchain.
            screen: [
                depth_size.0 as f32,
                depth_size.1 as f32,
                size.0 as f32 / size.1.max(1) as f32,
                if need_fxaa { 1.0 } else { 0.0 },
            ],
            music_fx: [m_beat, m_bass, m_fx, (m_beat * 0.011 + m_bass * 0.0035) * m_fx],
            heat_emitters: emitters,
        };
        queue.write_buffer(&self.extras_u, 0, bytemuck::bytes_of(&extras));

        let final_dest = if era_step.is_some() {
            &self.era_targets.as_ref().unwrap().curr_view
        } else {
            target
        };
        let tonemap_direct = if depth_msaa { &self.tonemap_pipeline } else { &self.tonemap_pipeline_1x };
        let tonemap_ldr = if depth_msaa { &self.tonemap_ldr_pipeline } else { &self.tonemap_ldr_pipeline_1x };

        if need_fxaa {
            let (ldr_view, fxaa_group) = chain.ldr.as_ref().unwrap();
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tonemap ldr"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ldr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(tonemap_ldr);
                pass.set_bind_group(0, &chain.tonemap_src_group, &[]);
                pass.set_bind_group(1, &chain.bloom_group, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fxaa"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: final_dest,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.fxaa_pipeline);
                pass.set_bind_group(0, fxaa_group, &[]);
                pass.draw(0..3, 0..1);
            }
        } else {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if modern { "tonemap dlss" } else { "tonemap classic" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: final_dest,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(tonemap_direct);
            pass.set_bind_group(0, &chain.tonemap_src_group, &[]);
            pass.set_bind_group(1, &chain.bloom_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 5. Optional cinematic Classic ↔ Remastered energy-wave crossfade
        if let Some((t, to_modern)) = era_step {
            let et = self.era_targets.as_ref().unwrap();
            let era_u = PostUniform {
                params: [
                    t,
                    if to_modern { 1.0 } else { 0.0 },
                    size.0 as f32 / size.1.max(1) as f32,
                    camera.time[0],
                ],
            };
            queue.write_buffer(&self.era_u, 0, bytemuck::bytes_of(&era_u));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("era transition"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.era_pipeline);
            pass.set_bind_group(0, &et.group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_uniform_matches_shader_size() {
        assert_eq!(std::mem::size_of::<PostUniform>(), 16);
        assert_eq!(std::mem::size_of::<TonemapExtras>(), 64 + 16 * 4 + 16 * MAX_HEAT_EMITTERS);
    }

    #[test]
    fn era_transition_progress_clamps_and_honors_fixed_override() {
        let now = Instant::now();
        let fixed = EraTransition { started: now, to_modern: true, duration: ERA_TRANSITION_SECS, fixed_t: Some(0.42) };
        assert!((fixed.progress(now) - 0.42).abs() < 1e-6);
        let live = EraTransition { started: now, to_modern: false, duration: 0.85, fixed_t: None };
        assert!(live.progress(now) >= 0.0 && live.progress(now) <= 0.1);
    }

    #[test]
    fn era_transition_snapshot_preserves_targets_through_capture_and_live_render() {
        let instance = crate::gpu::create_instance();
        let Ok(adapter) = crate::gpu::request_adapter(&instance, None) else { return };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else { return };

        let size = (64, 64);
        let fmt = wgpu::TextureFormat::Rgba8Unorm;
        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let mut post = PostPass::new(&device, fmt, hdr_fmt);

        let make = |label, format, sample_count, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let hdr_view = make("t hdr", hdr_fmt, 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let depth_view = make("t depth", wgpu::TextureFormat::Depth32Float, 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let out_view = make("t out", fmt, 1, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let mut cam: CameraUniform = bytemuck::Zeroable::zeroed();
        cam.view_proj = Mat4::IDENTITY.to_cols_array_2d();

        // 1. Snapshot outgoing era (`era_transition` is None, `era_capturing` is true).
        let (snap_view, copy_blend) = post.prepare_era_snapshot(&device, size);
        assert!(!copy_blend);
        assert!(post.era_capturing);
        let mut enc = device.create_command_encoder(&Default::default());
        post.render(&device, &queue, &mut enc, size, size, false, false, true, &cam, &depth_view, &hdr_view, 1, &snap_view, false, PostOverrides::default(), &[]);
        assert!(post.era_targets.is_some(), "snapshot render must NOT release era_targets before commit_era_snapshot");
        post.commit_era_snapshot(&mut enc, copy_blend, true, Some(0.45));
        assert!(!post.era_capturing);
        assert!(post.era_transition_active());
        queue.submit([enc.finish()]);

        // 2. First live transition frame must keep `era_transition` active & composite `era_targets`.
        let mut enc2 = device.create_command_encoder(&Default::default());
        post.render(&device, &queue, &mut enc2, size, size, false, false, true, &cam, &depth_view, &hdr_view, 1, &out_view, true, PostOverrides::default(), &[]);
        assert!(post.era_transition_active(), "era transition must remain active on live frames");
        assert!(post.era_targets.is_some());
        queue.submit([enc2.finish()]);
    }
}
