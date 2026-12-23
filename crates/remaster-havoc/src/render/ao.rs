//! Screen-space ambient occlusion (SSAO), screen-space contact shadows,
//! 1-bounce screen-space global illumination (SSGI), and glossy floor
//! screen-space reflections (SSR) over the opaque scene depth buffer.
//!
//! Runs right after the opaque pass and before blended/crystal/water passes:
//! 0. Half-resolution Normal + R32Float Depth + L2-hot HDR-encoded Color pre-pass
//!    (`Rgba8Unorm` + `R32Float` + `Rgba8Unorm`, 11 MB total vs 88 MB full-res
//!    4× MSAA depth + HDR color) — shared across SSAO, SSGI, SSR, volumetric
//!    flames, and god rays.
//! 1. Fused half-resolution MRT pass: 12-tap hemisphere SSAO + 8-step contact
//!    shadows (`R8Unorm`) + 8-tap 1-bounce diffuse SSGI (`Rgba8Unorm`, 2× linear).
//! 1b/1c. Half-resolution separable 9-tap plane+normal cross-bilateral blur
//!    (`ao_blur_view` + `gi_blur_view` ping-pong back into `ao_view` + `gi_view`)
//!    so IGN jitter dissolves cleanly with zero checkerboarding or edge bleed.
//! 2. Optional half-resolution upward-floor-gated SSR (`Rgba8Unorm`).
//! 3. Unified full-resolution 4-tap exact joint bilateral upsample onto `scene_color`.

use egui_wgpu::wgpu;
use glam::{DVec4, Mat4, Vec3};

use super::{CameraUniform, SAMPLES};

/// World-space AO sample radius (units; Rayman is ~2 units tall).
const RADIUS: f32 = 1.65;
/// Self-occlusion depth bias (world units).
const BIAS: f32 = 0.09;
/// Maximum darkening strength (0..1).
const STRENGTH: f32 = 0.68;
/// Distance where AO fades completely out (world units).
const FADE_END: f32 = 140.0;
/// Contact shadow darkening strength (0..1).
const CONTACT_SHADOW_STRENGTH: f32 = 0.72;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AoUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    /// Fast exact reverse-Z infinite-perspective world-ray basis at `d = 1`:
    /// `world_pos(uv, d) = eye + (ray_tl + uv.x * ray_dx + uv.y * ray_dy) / d`.
    ray_tl: [f32; 4],
    ray_dx: [f32; 4],
    ray_dy: [f32; 4],
    screen: [f32; 4],
    params: [f32; 4],
    sun_dir: [f32; 4],
    ssr: [f32; 4],
}

/// Computes the exact reverse-Z world-ray basis `(ray_tl, ray_dx, ray_dy)` at `d = 1`
/// in `f64` from the `(d = 0.01) - (d = 1.0)` ray difference (eliminating `eye` ULP
/// cancellation at large world coordinates) so shaders reconstruct world position in
/// 3 scalar ops instead of a 4×4 matrix multiply.
pub(crate) fn compute_world_ray_basis(vp: Mat4, _eye: Vec3) -> (Vec3, Vec3, Vec3) {
    let inv_vp = vp.as_dmat4().inverse();
    let ray_at = |nx: f64, ny: f64| {
        let h_near = inv_vp * DVec4::new(nx, ny, 1.0, 1.0);
        let h_far = inv_vp * DVec4::new(nx, ny, 0.01, 1.0);
        let p_near = h_near.truncate() / h_near.w;
        let p_far = h_far.truncate() / h_far.w;
        (p_far - p_near) / 99.0
    };
    let tl = ray_at(-1.0, 1.0);
    let tr = ray_at(1.0, 1.0);
    let bl = ray_at(-1.0, -1.0);
    (tl.as_vec3(), (tr - tl).as_vec3(), (bl - tl).as_vec3())
}

struct Target {
    size: (u32, u32),
    samples: u32,
    targets_gen: u64,
    rain_gen: u64,
    half_depth_gen: u64,
    half_normal_view: wgpu::TextureView,
    half_depth_view: wgpu::TextureView,
    half_color_view: wgpu::TextureView,
    ao_view: wgpu::TextureView,
    gi_view: wgpu::TextureView,
    ao_blur_view: wgpu::TextureView,
    gi_blur_view: wgpu::TextureView,
    ssr_view: wgpu::TextureView,
    depth_group: wgpu::BindGroup,
    half_gbuf_group: wgpu::BindGroup,
    bg_group: wgpu::BindGroup,
    half_bg_group: wgpu::BindGroup,
    blur_h_group: wgpu::BindGroup,
    blur_v_group: wgpu::BindGroup,
    composite_group: wgpu::BindGroup,
}

pub struct AoPass {
    depth_layout: wgpu::BindGroupLayout,
    depth_layout_1x: wgpu::BindGroupLayout,
    half_gbuf_layout: wgpu::BindGroupLayout,
    tex_layout: wgpu::BindGroupLayout,
    blur_tex_layout: wgpu::BindGroupLayout,
    composite_tex_layout: wgpu::BindGroupLayout,
    half_gbuf_pipeline: wgpu::RenderPipeline,
    half_gbuf_pipeline_1x: wgpu::RenderPipeline,
    ao_ssgi_pipeline: wgpu::RenderPipeline,
    ao_blur_h_pipeline: wgpu::RenderPipeline,
    ao_blur_v_pipeline: wgpu::RenderPipeline,
    ssr_pipeline: wgpu::RenderPipeline,
    combined_composite_pipeline: wgpu::RenderPipeline,
    combined_composite_pipeline_1x: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    target: Option<Target>,
    half_depth_seq: u64,
}

impl AoPass {
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> AoPass {
        let src_wgsl = include_str!("ao.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.into()),
        });
        let shader_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao 1x"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()),
        });

        let make_depth_layout = |label, multisampled| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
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
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
                        count: None,
                    },
                ],
            })
        };
        let depth_layout = make_depth_layout("ssao depth", true);
        let depth_layout_1x = make_depth_layout("ssao depth 1x", false);

        let half_gbuf_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao half gbuf"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao tex"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blur_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao+ssgi blur tex"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let composite_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao+ssgi+ssr composite tex"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let make_gbuf_pipe = |label, sh: &wgpu::ShaderModule, d_layout: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(d_layout), Some(&tex_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: sh, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: sh,
                    entry_point: Some("fs_half_gbuf"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                        Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R32Float, blend: None, write_mask: wgpu::ColorWrites::RED }),
                        Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let half_gbuf_pipeline = make_gbuf_pipe("ssao half gbuf", &shader, &depth_layout);
        let half_gbuf_pipeline_1x = make_gbuf_pipe("ssao half gbuf 1x", &shader_1x, &depth_layout_1x);

        let dual_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao+ssgi / ssr half"),
            bind_group_layouts: &[Some(&half_gbuf_layout), Some(&tex_layout)],
            immediate_size: 0,
        });

        let ao_ssgi_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssao+ssgi fused half"),
            layout: Some(&dual_pipe_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ao_ssgi"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R8Unorm, blend: None, write_mask: wgpu::ColorWrites::RED }),
                    Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        let blur_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao+ssgi blur half"),
            bind_group_layouts: &[Some(&half_gbuf_layout), Some(&blur_tex_layout)],
            immediate_size: 0,
        });
        let make_blur_pipe = |label, entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&blur_pipe_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R8Unorm, blend: None, write_mask: wgpu::ColorWrites::RED }),
                        Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let ao_blur_h_pipeline = make_blur_pipe("ssao+ssgi blur h", "fs_ao_blur_h");
        let ao_blur_v_pipeline = make_blur_pipe("ssao+ssgi blur v", "fs_ao_blur_v");

        let ssr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssr half"),
            layout: Some(&dual_pipe_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ssr"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let make_comp_pipe = |label, sh: &wgpu::ShaderModule, d_layout: &wgpu::BindGroupLayout, samples| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(d_layout), Some(&composite_tex_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: sh, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: sh,
                    entry_point: Some("fs_combined_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let combined_composite_pipeline = make_comp_pipe("ssao+ssgi+ssr composite", &shader, &depth_layout, SAMPLES);
        let combined_composite_pipeline_1x = make_comp_pipe("ssao+ssgi+ssr composite 1x", &shader_1x, &depth_layout_1x, 1);

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao"),
            size: std::mem::size_of::<AoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssao"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        AoPass {
            depth_layout,
            depth_layout_1x,
            half_gbuf_layout,
            tex_layout,
            blur_tex_layout,
            composite_tex_layout,
            half_gbuf_pipeline,
            half_gbuf_pipeline_1x,
            ao_ssgi_pipeline,
            ao_blur_h_pipeline,
            ao_blur_v_pipeline,
            ssr_pipeline,
            combined_composite_pipeline,
            combined_composite_pipeline_1x,
            uniform,
            sampler,
            target: None,
            half_depth_seq: 0,
        }
    }

    /// Exposes the half-resolution `R32Float` opaque scene depth buffer produced by
    /// `AoPass::render` alongside a monotonic generation bumped on every reallocation
    /// (including `rain_gen` changes across rainy ↔ dry levels), so volumetric flames
    /// and god rays never keep a stale `half_depth_view` bind group across scenes.
    pub fn half_depth_view(&self) -> Option<(&wgpu::TextureView, u64)> {
        self.target.as_ref().map(|t| (&t.half_depth_view, t.half_depth_gen))
    }

    pub fn vram_bytes(&self) -> u64 {
        let Some(t) = self.target.as_ref() else { return 0 };
        let px = t.size.0 as u64 * t.size.1 as u64;
        // half_normal (4) + half_depth (4) + half_color (4) + ao (1) + gi (4) + ao_blur (1) + gi_blur (4) + ssr (4)
        px * (4 + 4 + 4 + 1 + 4 + 1 + 4 + 4)
    }

    /// Releases half-res AO/SSGI/SSR buffers when running in Classic 2003 mode.
    pub fn release_targets(&mut self) {
        self.target = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        camera: &CameraUniform,
        sun_to_light: Vec3,
        ssr_strength: f32,
        scene_depth: &wgpu::TextureView,
        scene_color: &wgpu::TextureView,
        opaque_resolved: &wgpu::TextureView,
        rain: &super::rain::RainSystem,
        targets_gen: u64,
        samples: u32,
        need_opaque_resolve: bool,
    ) {
        let half = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        let rain_gen = rain.generation();
        if self
            .target
            .as_ref()
            .is_none_or(|t| t.size != half || t.samples != samples || t.targets_gen != targets_gen || t.rain_gen != rain_gen)
        {
            let make_half = |label, format| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: half.0, height: half.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let half_normal_view = make_half("ssao half normal", wgpu::TextureFormat::Rgba8Unorm);
            let half_depth_view = make_half("ssao half depth", wgpu::TextureFormat::R32Float);
            let half_color_view = make_half("ssao half color", wgpu::TextureFormat::Rgba8Unorm);
            let ao_view = make_half("ssao half", wgpu::TextureFormat::R8Unorm);
            let gi_view = make_half("ssgi half", wgpu::TextureFormat::Rgba8Unorm);
            let ao_blur_view = make_half("ssao half blur", wgpu::TextureFormat::R8Unorm);
            let gi_blur_view = make_half("ssgi half blur", wgpu::TextureFormat::Rgba8Unorm);
            let ssr_view = make_half("ssr half", wgpu::TextureFormat::Rgba8Unorm);
            let depth_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao depth"),
                layout: if samples == 1 { &self.depth_layout_1x } else { &self.depth_layout },
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_depth) },
                ],
            });
            let half_gbuf_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao half gbuf"),
                layout: &self.half_gbuf_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rain.info_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(rain.rain_map_view()) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&half_depth_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&half_normal_view) },
                ],
            });
            let bg_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao full scene bg"),
                layout: &self.tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(opaque_resolved) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            let half_bg_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssgi/ssr half color"),
                layout: &self.tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&half_color_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            let blur_h_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao+ssgi blur h"),
                layout: &self.blur_tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ao_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&gi_view) },
                ],
            });
            let blur_v_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao+ssgi blur v"),
                layout: &self.blur_tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ao_blur_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&gi_blur_view) },
                ],
            });
            let composite_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao+ssgi+ssr composite"),
                layout: &self.composite_tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ao_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&gi_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ssr_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&half_depth_view) },
                ],
            });
            self.half_depth_seq = self.half_depth_seq.wrapping_add(1);
            self.target = Some(Target {
                size: half,
                samples,
                targets_gen,
                rain_gen,
                half_depth_gen: self.half_depth_seq,
                half_normal_view,
                half_depth_view,
                half_color_view,
                ao_view,
                gi_view,
                ao_blur_view,
                gi_blur_view,
                ssr_view,
                depth_group,
                half_gbuf_group,
                bg_group,
                half_bg_group,
                blur_h_group,
                blur_v_group,
                composite_group,
            });
        }

        let run_ssr = ssr_strength > 0.01;
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let eye = Vec3::from_slice(&camera.eye[..3]);
        let (ray_tl, ray_dx, ray_dy) = compute_world_ray_basis(vp, eye);
        let sun = sun_to_light.normalize_or(Vec3::new(0.26, 0.22, 0.94));
        let u = AoUniform {
            view_proj: camera.view_proj,
            eye: camera.eye,
            ray_tl: [ray_tl.x, ray_tl.y, ray_tl.z, 0.0],
            ray_dx: [ray_dx.x, ray_dx.y, ray_dx.z, 0.0],
            ray_dy: [ray_dy.x, ray_dy.y, ray_dy.z, 0.0],
            screen: [size.0 as f32, size.1 as f32, half.0 as f32, half.1 as f32],
            params: [RADIUS, BIAS, STRENGTH, FADE_END],
            sun_dir: [sun.x, sun.y, sun.z, CONTACT_SHADOW_STRENGTH],
            ssr: [ssr_strength, camera.time[2], camera.time[3], camera.time[0]],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        let target = self.target.as_ref().unwrap();
        // 0. Half-res normal + single-sample depth + L2-hot HDR-encoded color pre-pass.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao half gbuf"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.half_normal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.half_depth_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.half_color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if samples == 1 { &self.half_gbuf_pipeline_1x } else { &self.half_gbuf_pipeline });
            pass.set_bind_group(0, &target.depth_group, &[]);
            pass.set_bind_group(1, &target.bg_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 1. Fused half-res SSAO + Contact Shadows + 1-bounce diffuse SSGI (1 MRT pass)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao+ssgi fused"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.ao_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.gi_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ao_ssgi_pipeline);
            pass.set_bind_group(0, &target.half_gbuf_group, &[]);
            pass.set_bind_group(1, &target.half_bg_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 1b. Half-res horizontal plane+normal cross-bilateral blur (ao_view/gi_view -> ao_blur_view/gi_blur_view)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao+ssgi blur h"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.ao_blur_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.gi_blur_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ao_blur_h_pipeline);
            pass.set_bind_group(0, &target.half_gbuf_group, &[]);
            pass.set_bind_group(1, &target.blur_h_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 1c. Half-res vertical plane+normal cross-bilateral blur (ao_blur_view/gi_blur_view -> ao_view/gi_view)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao+ssgi blur v"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.ao_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.gi_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ao_blur_v_pipeline);
            pass.set_bind_group(0, &target.half_gbuf_group, &[]);
            pass.set_bind_group(1, &target.blur_v_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 2. Optional half-res Glossy Floor SSR (reads L2-hot half_color)
        if run_ssr {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssr half"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.ssr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssr_pipeline);
            pass.set_bind_group(0, &target.half_gbuf_group, &[]);
            pass.set_bind_group(1, &target.half_bg_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 4. Single unified full-res bilateral composite (AO + SSGI + SSR in one pass)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao+ssgi+ssr composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_color,
                    depth_slice: None,
                    resolve_target: (samples > 1 && need_opaque_resolve).then_some(opaque_resolved),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if samples == 1 { &self.combined_composite_pipeline_1x } else { &self.combined_composite_pipeline });
            pass.set_bind_group(0, &target.depth_group, &[]);
            pass.set_bind_group(1, &target.composite_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ao_uniform_matches_shader_size() {
        assert_eq!(std::mem::size_of::<AoUniform>(), 192);
    }

    #[test]
    fn world_ray_basis_matches_inv_view_proj() {
        let cam = super::super::camera::FlyCamera::new(Vec3::new(15.6, 125.7, 18.1), 339.0f32.to_radians(), -20.0f32.to_radians());
        let vp = cam.view_proj(16.0 / 9.0);
        let inv_vp64 = vp.as_dmat4().inverse();
        let (tl, dx, dy) = compute_world_ray_basis(vp, cam.position);
        for &(u, v, d) in &[(0.5, 0.5, 0.05), (0.12, 0.87, 0.004), (0.91, 0.19, 0.35), (0.25, 0.65, 0.012)] {
            let fast = cam.position + (tl + u * dx + v * dy) / d;
            let ndc = DVec4::new(u as f64 * 2.0 - 1.0, 1.0 - v as f64 * 2.0, d as f64, 1.0);
            let h = inv_vp64 * ndc;
            let exact = (h.truncate() / h.w).as_vec3();
            let dist = (exact - cam.position).length().max(1.0);
            assert!((fast - exact).length() < dist * 1e-5, "mismatch at uv=({u},{v}) d={d}: fast={fast:?} exact={exact:?}");
        }
    }
}
