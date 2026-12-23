//! Modern water: the ripple simulation, the reflection target and the water
//! surface's pipeline. See `water.wgsl` for how a surface is shaded and
//! `ripples.wgsl` for the simulation.
//!
//! Anything that touches water calls [`Water::drop`]-style disturbances
//! through [`WaterInput`]: the viewer's camera and debug splashes now,
//! characters and projectiles once they move (step 5).

use std::collections::HashMap;

use egui_wgpu::wgpu;
use glam::{Mat4, Vec2, Vec3};

use super::level::GpuVertex;
use super::{CameraUniform, DEPTH_FORMAT, SAMPLES};

/// Texels along each side of the ripple field.
const FIELD_TEXELS: u32 = 256;
/// Size of a ripple texel in game units (the field covers 64 × 64 units).
const FIELD_CELL: f32 = 0.25;
/// Simulation steps per second.
const STEPS_PER_SECOND: f32 = 60.0;
const MAX_DROPS: usize = 16;

/// Something disturbing the water this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drop {
    pub position: Vec2,
    /// Radius of the disturbed area, in units.
    pub radius: f32,
    /// How far the surface is pushed down, in units.
    pub depth: f32,
}

/// What the water needs from the frame.
#[derive(Debug, Clone, Default)]
pub struct WaterInput {
    /// Seconds since the last frame.
    pub dt: f32,
    /// Where the ripple field is centred.
    pub focus: Vec2,
    pub drops: Vec<Drop>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimUniform {
    shift: [i32; 2],
    size: u32,
    drop_count: u32,
    origin: [f32; 2],
    cell: f32,
    c2: f32,
    damping: f32,
    _pad: [f32; 3],
    drops: [[f32; 4]; MAX_DROPS],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WaterUniform {
    inv_view_proj: [[f32; 4]; 4],
    reflect_plane: [f32; 4],
    ripples: [f32; 4],
    screen: [f32; 4],
}

struct Ripples {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    textures: [wgpu::TextureView; 2],
    /// Uniform buffers, one per step of a frame (each step has its own values).
    uniforms: Vec<wgpu::Buffer>,
    /// The texture holding the latest heights.
    current: usize,
    /// Texel coordinates of the field's corner.
    origin: [i32; 2],
    /// Simulation time not yet stepped.
    pending: f32,
    /// Drops waiting for the next step.
    queued: Vec<Drop>,
}

struct Reflection {
    size: (u32, u32),
    samples: u32,
    /// Present only when `samples > 1` (full-res MSAA solid mirrors);
    /// rippled half-res water renders directly into `resolved` at 1× MSAA.
    color: Option<wgpu::TextureView>,
    resolved: wgpu::TextureView,
    depth: wgpu::TextureView,
}

pub struct Water {
    layout: wgpu::BindGroupLayout,
    layout_1x: wgpu::BindGroupLayout,
    mirror_layout: wgpu::BindGroupLayout,
    pipelines: HashMap<(bool, u32), wgpu::RenderPipeline>,
    mirror_pipelines: HashMap<(bool, u32), wgpu::RenderPipeline>,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    ripples: Ripples,
    reflection: Option<Reflection>,
    refl_gen: u64,
    cached_bg: Option<(u64, u64, usize, u32, wgpu::BindGroup)>,
    cached_mirror_bg: Option<(u64, wgpu::BindGroup)>,
    /// Whether the reflection target holds this frame's reflection.
    reflected: bool,
    format: wgpu::TextureFormat,
}

impl Water {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, camera_layout: &wgpu::BindGroupLayout, material_layout: &wgpu::BindGroupLayout) -> Water {
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let make_layout = |label, multisampled| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: fragment,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: fragment,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: fragment,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: fragment,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry { binding: 4, visibility: fragment, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: fragment,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                ],
            })
        };
        let layout = make_layout("water", true);
        let layout_1x = make_layout("water 1x", false);
        let mirror_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solid mirror"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fragment,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: fragment, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let src_wgsl = include_str!("water.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water"), source: wgpu::ShaderSource::Wgsl(src_wgsl.into()) });
        let src_wgsl_1x = src_wgsl
            .replace("\r\n", "\n")
            .replace("texture_depth_multisampled_2d", "texture_depth_2d")
            .replace("for (var i = 1; i < 4; i++) {\n        d = min(d, textureLoad(scene_depth, cpx, i));\n    }", "");
        let shader_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water 1x"), source: wgpu::ShaderSource::Wgsl(src_wgsl_1x.into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water"),
            bind_group_layouts: &[Some(camera_layout), Some(material_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline_layout_1x = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water 1x"),
            bind_group_layouts: &[Some(camera_layout), Some(material_layout), Some(&layout_1x)],
            immediate_size: 0,
        });
        let mirror_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("solid mirror"),
            bind_group_layouts: &[Some(camera_layout), Some(material_layout), Some(&mirror_layout)],
            immediate_size: 0,
        });
        let mut pipelines = HashMap::new();
        let mut mirror_pipelines = HashMap::new();
        for samples in [1, SAMPLES] {
            let (sh, pl) = if samples == 1 { (&shader_1x, &pipeline_layout_1x) } else { (&shader, &pipeline_layout) };
            for cull in [false, true] {
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if samples == 1 { "water 1x" } else { "water" }),
                    layout: Some(pl),
                    vertex: wgpu::VertexState {
                        module: sh,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<GpuVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: GpuVertex::ATTRIBUTES,
                        })],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: super::level::FRONT_FACE,
                        cull_mode: cull.then_some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                    fragment: Some(wgpu::FragmentState {
                        module: sh,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                pipelines.insert((cull, samples), pipeline);

                let mirror_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if samples == 1 { "solid mirror 1x" } else { "solid mirror" }),
                    layout: Some(&mirror_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<GpuVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: GpuVertex::ATTRIBUTES,
                        })],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: super::level::FRONT_FACE,
                        cull_mode: cull.then_some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_solid_mirror"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                mirror_pipelines.insert((cull, samples), mirror_pipeline);
            }
        }
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water"),
            size: std::mem::size_of::<WaterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Water {
            layout,
            layout_1x,
            mirror_layout,
            pipelines,
            mirror_pipelines,
            uniform,
            sampler,
            ripples: Ripples::new(device),
            reflection: None,
            refl_gen: 0,
            cached_bg: None,
            cached_mirror_bg: None,
            reflected: false,
            format,
        }
    }

    pub fn pipeline(&self, cull: bool, samples: u32) -> &wgpu::RenderPipeline {
        &self.pipelines[&(cull, samples)]
    }

    pub fn mirror_pipeline(&self, cull: bool, samples: u32) -> &wgpu::RenderPipeline {
        &self.mirror_pipelines[&(cull, samples)]
    }

    /// Steps the ripples by the frame's time and applies its drops.
    pub fn simulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, input: &WaterInput) {
        self.ripples.simulate(device, queue, encoder, input);
    }

    /// The target to render this frame's reflection into: half-resolution 1× single-sample
    /// for rippled water (saves 4× reflection VRAM & fragment fillrate with zero MSAA resolve)
    /// or full-resolution 4× MSAA for razor-sharp planar solid mirrors (`Flash_30`).
    /// Returns `(color_attachment, optional_resolve_target, depth_attachment)`.
    pub fn reflection_target(&mut self, device: &wgpu::Device, size: (u32, u32), full_res: bool) -> (&wgpu::TextureView, Option<&wgpu::TextureView>, &wgpu::TextureView) {
        let target_size = if full_res {
            size
        } else {
            ((size.0 / 2).max(1), (size.1 / 2).max(1))
        };
        let samples = if full_res { SAMPLES } else { 1 };
        if self.reflection.as_ref().is_none_or(|r| r.size != target_size || r.samples != samples) {
            let make = |format, samples, usage, label| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: target_size.0, height: target_size.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: samples,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
            let color = (samples > 1).then(|| make(self.format, samples, attachment, "reflection"));
            let resolved = make(self.format, 1, attachment | wgpu::TextureUsages::TEXTURE_BINDING, "reflection resolved");
            let depth = make(DEPTH_FORMAT, samples, attachment, "reflection depth");
            self.reflection = Some(Reflection { size: target_size, samples, color, resolved, depth });
            self.refl_gen = self.refl_gen.wrapping_add(1);
        }
        self.reflected = true;
        let r = self.reflection.as_ref().unwrap();
        match r.color.as_ref() {
            Some(msaa) => (msaa, Some(&r.resolved), &r.depth),
            None => (&r.resolved, None, &r.depth),
        }
    }

    pub fn no_reflection(&mut self) {
        self.reflected = false;
    }

    /// Frees the reflection render target when switching to a level with no water/mirrors
    /// (prevents full-res 4× MSAA mirror buffers from staying resident forever).
    pub fn release_reflection(&mut self) {
        self.reflected = false;
        if self.reflection.take().is_some() {
            self.cached_bg = None;
            self.cached_mirror_bg = None;
            self.refl_gen = self.refl_gen.wrapping_add(1);
        }
    }

    /// Prepares and caches the bind group for drawing water this frame.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &CameraUniform,
        plane: Option<(Vec3, f32)>,
        size: (u32, u32),
        scene_depth: &wgpu::TextureView,
        scene_color: &wgpu::TextureView,
        targets_gen: u64,
        samples: u32,
    ) {
        let view_proj = Mat4::from_cols_array_2d(&camera.view_proj);
        let field = self.ripples.field_rect();
        let reflect_plane = match plane.filter(|_| self.reflected) {
            Some((n, d)) => [n.x, n.y, n.z, d],
            None => [0.0; 4],
        };
        let u = WaterUniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            reflect_plane,
            ripples: [field.0.x, field.0.y, field.1, 1.0 / FIELD_TEXELS as f32],
            screen: [size.0 as f32, size.1 as f32, if self.reflected { 1.0 } else { 0.0 }, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if self.reflection.is_none() {
            // a placeholder, so the layout is always satisfied
            self.reflection_target(device, (2, 2), true);
            self.reflected = false;
        }
        let key = (targets_gen, self.refl_gen, self.ripples.current, samples);
        if self.cached_bg.as_ref().is_none_or(|(tg, rg, rc, sm, _)| (*tg, *rg, *rc, *sm) != key) {
            let reflection = &self.reflection.as_ref().unwrap().resolved;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water"),
                layout: if samples == 1 { &self.layout_1x } else { &self.layout },
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(reflection) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.ripples.textures[self.ripples.current]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(scene_color) },
                ],
            });
            self.cached_bg = Some((key.0, key.1, key.2, key.3, bg));
        }
        if self.cached_mirror_bg.as_ref().is_none_or(|(rg, _)| *rg != self.refl_gen) {
            let reflection = &self.reflection.as_ref().unwrap().resolved;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("solid mirror"),
                layout: &self.mirror_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(reflection) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.cached_mirror_bg = Some((self.refl_gen, bg));
        }
    }

    pub fn active_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_bg.as_ref().map(|(_, _, _, _, bg)| bg)
    }

    pub fn active_mirror_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_mirror_bg.as_ref().map(|(_, bg)| bg)
    }

    pub fn vram_bytes(&self) -> u64 {
        let ripples = 2 * FIELD_TEXELS as u64 * FIELD_TEXELS as u64 * 8;
        let hdr_bpp = super::hdr_format_bpp(self.format);
        let refl = match self.reflection.as_ref() {
            Some(r) => {
                let px = r.size.0 as u64 * r.size.1 as u64;
                let msaa_col = if r.color.is_some() { px * hdr_bpp * r.samples as u64 } else { 0 };
                let resolved_col = px * hdr_bpp;
                let depth = px * 4 * r.samples as u64;
                msaa_col + resolved_col + depth
            }
            None => 0,
        };
        ripples + refl
    }
}

/// The camera mirrored in a plane, for rendering what the water reflects;
/// geometry below the plane is cut away.
pub fn mirrored_camera(camera: &CameraUniform, plane: (Vec3, f32)) -> CameraUniform {
    let (n, d) = plane;
    let reflect = Mat4::from_cols_array_2d(&[
        [1.0 - 2.0 * n.x * n.x, -2.0 * n.y * n.x, -2.0 * n.z * n.x, 0.0],
        [-2.0 * n.x * n.y, 1.0 - 2.0 * n.y * n.y, -2.0 * n.z * n.y, 0.0],
        [-2.0 * n.x * n.z, -2.0 * n.y * n.z, 1.0 - 2.0 * n.z * n.z, 0.0],
        [2.0 * d * n.x, 2.0 * d * n.y, 2.0 * d * n.z, 1.0],
    ]);
    let view_proj = Mat4::from_cols_array_2d(&camera.view_proj) * reflect;
    let eye = Vec3::from_slice(&camera.eye[..3]);
    let mirrored_eye = eye - 2.0 * (n.dot(eye) - d) * n;
    let mut out = *camera;
    out.view_proj = view_proj.to_cols_array_2d();
    out.eye = [mirrored_eye.x, mirrored_eye.y, mirrored_eye.z, 1.0];
    // a little below the surface, so the shore meets its reflection
    out.clip = [n.x, n.y, n.z, d - 0.05];
    out
}

impl Ripples {
    fn new(device: &wgpu::Device) -> Ripples {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ripples"), source: wgpu::ShaderSource::Wgsl(include_str!("ripples.wgsl").into()) });
        let compute = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ripples"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: compute,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ripples"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ripples"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let texture = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: FIELD_TEXELS, height: FIELD_TEXELS, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Ripples { pipeline, layout, textures: [texture("ripples a"), texture("ripples b")], uniforms: Vec::new(), current: 0, origin: [0, 0], pending: 0.0, queued: Vec::new() }
    }

    /// The field's corner in world units and its size.
    fn field_rect(&self) -> (Vec2, f32) {
        (Vec2::new(self.origin[0] as f32, self.origin[1] as f32) * FIELD_CELL, FIELD_TEXELS as f32 * FIELD_CELL)
    }

    fn simulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, input: &WaterInput) {
        self.queued.extend_from_slice(&input.drops);
        self.queued.truncate(MAX_DROPS);
        self.pending = (self.pending + input.dt).min(4.0 / STEPS_PER_SECOND);
        let steps = (self.pending * STEPS_PER_SECOND) as usize;
        if steps == 0 {
            return;
        }
        self.pending -= steps as f32 / STEPS_PER_SECOND;
        // keep the focus in the middle, moving in whole texels
        let half = FIELD_TEXELS as i32 / 2;
        let origin = [(input.focus.x / FIELD_CELL).floor() as i32 - half, (input.focus.y / FIELD_CELL).floor() as i32 - half];
        let mut shift = [origin[0] - self.origin[0], origin[1] - self.origin[1]];
        self.origin = origin;
        while self.uniforms.len() < steps {
            self.uniforms.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ripples"),
                size: std::mem::size_of::<SimUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        for step in 0..steps {
            let mut u = SimUniform {
                shift,
                size: FIELD_TEXELS,
                drop_count: 0,
                origin: [origin[0] as f32 * FIELD_CELL, origin[1] as f32 * FIELD_CELL],
                cell: FIELD_CELL,
                c2: 0.16,
                damping: 0.972,
                _pad: [0.0; 3],
                drops: [[0.0; 4]; MAX_DROPS],
            };
            if step == 0 {
                for (slot, d) in u.drops.iter_mut().zip(self.queued.drain(..)) {
                    *slot = [d.position.x, d.position.y, d.radius, d.depth];
                    u.drop_count += 1;
                }
            }
            shift = [0, 0];
            queue.write_buffer(&self.uniforms[step], 0, bytemuck::bytes_of(&u));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ripples"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniforms[step].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.textures[self.current]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.textures[1 - self.current]) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ripples"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(FIELD_TEXELS.div_ceil(8), FIELD_TEXELS.div_ceil(8), 1);
            drop(pass);
            self.current = 1 - self.current;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_camera_reflects_the_eye_and_cuts_below() {
        let mut camera: CameraUniform = bytemuck::Zeroable::zeroed();
        camera.view_proj = Mat4::IDENTITY.to_cols_array_2d();
        camera.eye = [1.0, 2.0, 5.0, 1.0];
        let m = mirrored_camera(&camera, (Vec3::Z, 1.0));
        assert_eq!(&m.eye[..3], &[1.0, 2.0, -3.0]);
        // a point above the plane maps to its mirror image
        let p = Mat4::from_cols_array_2d(&m.view_proj).transform_point3(Vec3::new(0.0, 0.0, 3.0));
        assert!((p - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);
        assert_eq!(m.clip, [0.0, 0.0, 1.0, 0.95]);
    }

    #[test]
    fn water_shader_validates_on_gpu() {
        let instance = wgpu::Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok() else {
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let src_wgsl = include_str!("water.wgsl");
        let _water = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water test"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.into()),
        });
        let src_wgsl_1x = src_wgsl
            .replace("\r\n", "\n")
            .replace("texture_depth_multisampled_2d", "texture_depth_2d")
            .replace("for (var i = 1; i < 4; i++) {\n        d = min(d, textureLoad(scene_depth, cpx, i));\n    }", "");
        let _water_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water 1x test"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl_1x.into()),
        });
        let _ripples = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ripples test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ripples.wgsl").into()),
        });
        let _crystal = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crystal test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("crystal.wgsl").into()),
        });
        let _level = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("level test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("level.wgsl").into()),
        });
        let _tessellate = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tessellate test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tessellate.wgsl").into()),
        });
        let _ao = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ao test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ao.wgsl").into()),
        });
        let _deform = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deform test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("deform.wgsl").into()),
        });
        let _shells = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shells test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shells.wgsl").into()),
        });
        let _godrays = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("godrays test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("godrays.wgsl").into()),
        });
        let _particles = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });
        let _post = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "WGSL validation error: {err:?}");
    }
}
