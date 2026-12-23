//! Half-resolution single-pass 3D volumetric raymarched torch/brazier flames
//! and Teensie portal vortexes (`flame.wgsl`).
//!
//! Renders all visible flames ONCE per frame into a half-resolution single-sample
//! `Rgba16Float` buffer (`rgb` = additive HDR radiance, `a` = nearest front reverse-Z
//! depth via `BlendOperation::Max`) reading the shared L2-hot half-res `R32Float`
//! opaque depth buffer. Then composites cheaply into `opaque_resolved` (for
//! crystal/bubble refraction when crystals are visible) and into `targets.color`
//! (depth-aware against crystal front depth via hardware `textureGather`).

use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt;
use glam::{Mat4, Vec3};
use r3_data::level::scene::NodeId;

use super::ao::compute_world_ray_basis;
use super::{CameraUniform, DEPTH_FORMAT, SAMPLES};

/// One volumetric torch flame extracted from a level's static fire billboards.
#[derive(Debug, Clone, Copy)]
pub struct FlameInstance {
    pub center: Vec3,
    pub radius: f32,
    pub half_height: f32,
    /// `0` = fiery orange, `1` = mystic blue, `2` = toxic green,
    /// `3` = Teensie level-entry portal vortex (swirling aurora + 3D helical energy + 3D stardust orbs),
    /// `4` = standalone 3D volumetric stardust orb cluster (e.g. `ship_map`),
    /// `5` = Teensie cage conjuration orb,
    /// `6` = premultiplied-alpha 3D volumetric industrial furnace smoke plume (e.g. `Fact_55`),
    /// `7` = turquoise-cyan / electric-blue hearth fire (e.g. `Tower_10` `tow_fire_spritegen`),
    /// `8` = warm amber-white glowing factory lamp bulb (e.g. `Fact_40` hanging lamps),
    /// `9` = crimson-red glowing factory furnace lantern bulb (e.g. `Fact_40` red cage lanterns).
    pub palette: u32,
    pub seed: f32,
    pub sector: Option<NodeId>,
    /// Scene node this flame originated from so moving SPO lanterns (e.g.
    /// `Swamp_83` `FRG_Barque_C` child `node=280`) track their parent boat's
    /// live `spo.delta()` and visibility instead of floating over empty water.
    pub node: Option<NodeId>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuFlameInstance {
    center_radius: [f32; 4],
    height_seed_palette: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlameSceneUniform {
    ray_tl: [f32; 4],
    ray_dx: [f32; 4],
    ray_dy: [f32; 4],
    /// xy: full-res viewport (px), zw: half-res flame target (px)
    screen: [f32; 4],
}

/// Unit cube `[-1, 1]^3` (36 vertices, CCW outward winding).
fn unit_cube_vertices() -> [[f32; 3]; 36] {
    let p = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let idx = [
        // -Z
        0, 2, 1, 0, 3, 2,
        // +Z
        4, 5, 6, 4, 6, 7,
        // -Y
        0, 1, 5, 0, 5, 4,
        // +Y
        3, 7, 6, 3, 6, 2,
        // -X
        0, 4, 7, 0, 7, 3,
        // +X
        1, 2, 6, 1, 6, 5,
    ];
    std::array::from_fn(|i| p[idx[i]])
}

/// Half-resolution flame/smoke scratch buffers need an alpha channel (nearest reverse-Z
/// depth for additive flames; premultiplied transmittance for smoke plumes), so they stay
/// `Rgba16Float` even when the main HDR scene buffer uses `Rg11b10Ufloat`.
const FLAME_HALF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

struct FlameTarget {
    size: (u32, u32),
    samples: u32,
    targets_gen: u64,
    half_depth_gen: u64,
    scene_bg: wgpu::BindGroup,
    flame: Option<(wgpu::TextureView, wgpu::BindGroup, wgpu::BindGroup)>,
    smoke: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

pub struct FlamePass {
    half_pipeline: wgpu::RenderPipeline,
    smoke_half_pipeline: wgpu::RenderPipeline,
    comp_bg_plain_pipeline: wgpu::RenderPipeline,
    comp_bg_depth_pipeline: wgpu::RenderPipeline,
    comp_bg_depth_pipeline_1x: wgpu::RenderPipeline,
    comp_msaa_plain_pipeline: wgpu::RenderPipeline,
    comp_msaa_depth_pipeline: wgpu::RenderPipeline,
    comp_1x_plain_pipeline: wgpu::RenderPipeline,
    comp_1x_depth_pipeline: wgpu::RenderPipeline,
    smoke_comp_bg_pipeline: wgpu::RenderPipeline,
    smoke_comp_msaa_pipeline: wgpu::RenderPipeline,
    smoke_comp_1x_pipeline: wgpu::RenderPipeline,
    scene_layout: wgpu::BindGroupLayout,
    comp_plain_layout: wgpu::BindGroupLayout,
    comp_depth_layout: wgpu::BindGroupLayout,
    comp_depth_layout_1x: wgpu::BindGroupLayout,
    scene_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cube_buffer: wgpu::Buffer,
    instance_buffer: Option<wgpu::Buffer>,
    instance_capacity: usize,
    staging: Vec<GpuFlameInstance>,
    smoke_instance_buffer: Option<wgpu::Buffer>,
    smoke_instance_capacity: usize,
    smoke_staging: Vec<GpuFlameInstance>,
    has_flames: bool,
    has_smoke: bool,
    last_scene_id: u64,
    target: Option<FlameTarget>,
}

impl FlamePass {
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, camera_layout: &wgpu::BindGroupLayout) -> Self {
        let src_wgsl = include_str!("flame.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flame"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.into()),
        });
        let shader_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flame 1x"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()),
        });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flame scene"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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
        let comp_plain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flame comp plain"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let make_comp_depth_layout = |label, multisampled| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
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
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled,
                        },
                        count: None,
                    },
                ],
            })
        };
        let comp_depth_layout = make_comp_depth_layout("flame comp depth", true);
        let comp_depth_layout_1x = make_comp_depth_layout("flame comp depth 1x", false);

        let half_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame half"),
            bind_group_layouts: &[Some(camera_layout), Some(&scene_layout)],
            immediate_size: 0,
        });
        let cube_attrs = wgpu::vertex_attr_array![0 => Float32x3];
        let inst_attrs = wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4];
        let half_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flame volumetric half"),
            layout: Some(&half_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_flame"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &cube_attrs,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GpuFlameInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &inst_attrs,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // Render back faces so the raymarcher works even when the camera
                // flies inside a flame's bounding box.
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_flame"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FLAME_HALF_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        // Store nearest flame front reverse-Z depth across overlapping boxes.
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Max,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let smoke_half_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smoke volumetric half"),
            layout: Some(&half_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_flame"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &cube_attrs,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GpuFlameInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &inst_attrs,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_smoke"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FLAME_HALF_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let comp_plain_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame comp plain"),
            bind_group_layouts: &[Some(&comp_plain_layout)],
            immediate_size: 0,
        });
        let comp_depth_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame comp depth"),
            bind_group_layouts: &[Some(&comp_depth_layout)],
            immediate_size: 0,
        });
        let comp_depth_pipe_layout_1x = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame comp depth 1x"),
            bind_group_layouts: &[Some(&comp_depth_layout_1x)],
            immediate_size: 0,
        });
        let make_comp = |label: &str, module: &wgpu::ShaderModule, pipe_layout: &wgpu::PipelineLayout, entry: &str, samples: u32, with_depth: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pipe_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let comp_bg_plain_pipeline = make_comp("flame comp bg plain", &shader, &comp_plain_pipe_layout, "fs_flame_comp_plain", 1, false);
        let comp_bg_depth_pipeline = make_comp("flame comp bg depth", &shader, &comp_depth_pipe_layout, "fs_flame_comp_depth", 1, false);
        let comp_bg_depth_pipeline_1x = make_comp("flame comp bg depth 1x", &shader_1x, &comp_depth_pipe_layout_1x, "fs_flame_comp_depth", 1, false);
        let comp_msaa_plain_pipeline = make_comp("flame comp msaa plain", &shader, &comp_plain_pipe_layout, "fs_flame_comp_plain", SAMPLES, true);
        let comp_msaa_depth_pipeline = make_comp("flame comp msaa depth", &shader, &comp_depth_pipe_layout, "fs_flame_comp_depth", SAMPLES, true);
        let comp_1x_plain_pipeline = make_comp("flame comp 1x plain", &shader_1x, &comp_plain_pipe_layout, "fs_flame_comp_plain", 1, true);
        let comp_1x_depth_pipeline = make_comp("flame comp 1x depth", &shader_1x, &comp_depth_pipe_layout_1x, "fs_flame_comp_depth", 1, true);
        let make_smoke_comp = |label: &str, samples: u32, with_depth: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&comp_plain_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_smoke_comp"),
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
        let smoke_comp_bg_pipeline = make_smoke_comp("smoke comp bg", 1, false);
        let smoke_comp_msaa_pipeline = make_smoke_comp("smoke comp msaa", SAMPLES, true);
        let smoke_comp_1x_pipeline = make_smoke_comp("smoke comp 1x", 1, true);

        let scene_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flame scene uniform"),
            size: std::mem::size_of::<FlameSceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("flame linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let cube_verts = unit_cube_vertices();
        let cube_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flame unit cube"),
            contents: bytemuck::cast_slice(&cube_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self {
            half_pipeline,
            smoke_half_pipeline,
            comp_bg_plain_pipeline,
            comp_bg_depth_pipeline,
            comp_bg_depth_pipeline_1x,
            comp_msaa_plain_pipeline,
            comp_msaa_depth_pipeline,
            comp_1x_plain_pipeline,
            comp_1x_depth_pipeline,
            smoke_comp_bg_pipeline,
            smoke_comp_msaa_pipeline,
            smoke_comp_1x_pipeline,
            scene_layout,
            comp_plain_layout,
            comp_depth_layout,
            comp_depth_layout_1x,
            scene_buffer,
            sampler,
            cube_buffer,
            instance_buffer: None,
            instance_capacity: 0,
            staging: Vec::with_capacity(64),
            smoke_instance_buffer: None,
            smoke_instance_capacity: 0,
            smoke_staging: Vec::with_capacity(16),
            has_flames: false,
            has_smoke: false,
            last_scene_id: 0,
            target: None,
        }
    }

    pub fn release_targets(&mut self) {
        self.has_flames = false;
        self.has_smoke = false;
        self.target = None;
    }

    /// Uploads visible flames and raymarches ALL of them ONCE into the half-resolution
    /// `Rgba16Float` buffer (`rgb` = radiance, `a` = nearest front reverse-Z depth).
    /// Returns `true` when flames were rendered and need compositing.
    #[allow(clippy::too_many_arguments)]
    pub fn render_half(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera_group: &wgpu::BindGroup,
        camera: &CameraUniform,
        size: (u32, u32),
        scene_depth: &wgpu::TextureView,
        half_depth: &wgpu::TextureView,
        targets_gen: u64,
        half_depth_gen: u64,
        samples: u32,
        scene_id: u64,
        flames: &[FlameInstance],
    ) -> bool {
        if scene_id != self.last_scene_id {
            self.last_scene_id = scene_id;
            // Free half-res flame/smoke targets from the previous level if unused here.
            self.target = None;
        }
        if flames.is_empty() {
            self.has_flames = false;
            self.has_smoke = false;
            return false;
        }
        let half = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let eye = Vec3::from_slice(&camera.eye[..3]);
        let (ray_tl, ray_dx, ray_dy) = compute_world_ray_basis(vp, eye);
        let uniform = FlameSceneUniform {
            ray_tl: [ray_tl.x, ray_tl.y, ray_tl.z, 0.0],
            ray_dx: [ray_dx.x, ray_dx.y, ray_dx.z, 0.0],
            ray_dy: [ray_dy.x, ray_dy.y, ray_dy.z, 0.0],
            screen: [size.0 as f32, size.1 as f32, half.0 as f32, half.1 as f32],
        };
        queue.write_buffer(&self.scene_buffer, 0, bytemuck::bytes_of(&uniform));

        self.staging.clear();
        self.smoke_staging.clear();
        let mut smoke_sorted: Vec<(f32, GpuFlameInstance)> = Vec::new();
        for f in flames {
            let gpu = GpuFlameInstance {
                center_radius: [f.center.x, f.center.y, f.center.z, f.radius],
                height_seed_palette: [f.half_height, f.seed, f.palette as f32, 0.0],
            };
            if f.palette == 6 {
                smoke_sorted.push((f.center.distance_squared(eye), gpu));
            } else {
                self.staging.push(gpu);
            }
        }
        // Sort premultiplied-alpha volumetric smoke plumes back-to-front for clean overlap.
        smoke_sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.smoke_staging.extend(smoke_sorted.into_iter().map(|(_, g)| g));
        self.has_flames = !self.staging.is_empty();
        self.has_smoke = !self.smoke_staging.is_empty();

        if self.has_flames {
            if self.instance_capacity < self.staging.len() {
                let cap = self.staging.len().next_power_of_two().max(16);
                self.instance_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("flame instances"),
                    size: (cap * std::mem::size_of::<GpuFlameInstance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.instance_capacity = cap;
            }
            queue.write_buffer(self.instance_buffer.as_ref().unwrap(), 0, bytemuck::cast_slice(&self.staging));
        }
        if self.has_smoke {
            if self.smoke_instance_capacity < self.smoke_staging.len() {
                let cap = self.smoke_staging.len().next_power_of_two().max(16);
                self.smoke_instance_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("smoke instances"),
                    size: (cap * std::mem::size_of::<GpuFlameInstance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.smoke_instance_capacity = cap;
            }
            queue.write_buffer(self.smoke_instance_buffer.as_ref().unwrap(), 0, bytemuck::cast_slice(&self.smoke_staging));
        }

        if self
            .target
            .as_ref()
            .is_none_or(|t| t.size != half || t.samples != samples || t.targets_gen != targets_gen || t.half_depth_gen != half_depth_gen)
        {
            let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flame scene"),
                layout: &self.scene_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.scene_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(half_depth) },
                ],
            });
            self.target = Some(FlameTarget {
                size: half,
                samples,
                targets_gen,
                half_depth_gen,
                scene_bg,
                flame: None,
                smoke: None,
            });
        }
        let make_half = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: half.0, height: half.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FLAME_HALF_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let target = self.target.as_mut().unwrap();
        if self.has_flames && target.flame.is_none() {
            let half_view = make_half("flame half");
            let comp_plain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flame comp plain"),
                layout: &self.comp_plain_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&half_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            let comp_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flame comp depth"),
                layout: if samples == 1 { &self.comp_depth_layout_1x } else { &self.comp_depth_layout },
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&half_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(scene_depth) },
                ],
            });
            target.flame = Some((half_view, comp_plain_bg, comp_depth_bg));
        }
        if self.has_smoke && target.smoke.is_none() {
            let smoke_half_view = make_half("smoke half");
            let smoke_comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smoke comp"),
                layout: &self.comp_plain_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&smoke_half_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            target.smoke = Some((smoke_half_view, smoke_comp_bg));
        }

        let target = self.target.as_ref().unwrap();
        if self.has_flames {
            let (half_view, _, _) = target.flame.as_ref().unwrap();
            let instances = self.instance_buffer.as_ref().unwrap();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("flame volumetric half"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: half_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.half_pipeline);
            pass.set_bind_group(0, camera_group, &[]);
            pass.set_bind_group(1, &target.scene_bg, &[]);
            pass.set_vertex_buffer(0, self.cube_buffer.slice(..));
            pass.set_vertex_buffer(1, instances.slice(..));
            pass.draw(0..36, 0..self.staging.len() as u32);
        }
        if self.has_smoke {
            let (smoke_half_view, _) = target.smoke.as_ref().unwrap();
            let instances = self.smoke_instance_buffer.as_ref().unwrap();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smoke volumetric half"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: smoke_half_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.smoke_half_pipeline);
            pass.set_bind_group(0, camera_group, &[]);
            pass.set_bind_group(1, &target.scene_bg, &[]);
            pass.set_vertex_buffer(0, self.cube_buffer.slice(..));
            pass.set_vertex_buffer(1, instances.slice(..));
            pass.draw(0..36, 0..self.smoke_staging.len() as u32);
        }
        self.has_flames || self.has_smoke
    }

    /// Cheaply composites the pre-rendered half-res smoke & flame buffers into
    /// a 1× single-sample HDR backdrop (`targets.opaque_resolved` for crystal/glass refraction).
    pub fn composite_bg<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, depth_clip: bool, samples: u32) {
        let Some(t) = self.target.as_ref() else { return };
        if self.has_smoke {
            if let Some((_, smoke_comp_bg)) = t.smoke.as_ref() {
                pass.set_pipeline(&self.smoke_comp_bg_pipeline);
                pass.set_bind_group(0, smoke_comp_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        if self.has_flames {
            if let Some((_, comp_plain_bg, comp_depth_bg)) = t.flame.as_ref() {
                if depth_clip {
                    pass.set_pipeline(if samples == 1 { &self.comp_bg_depth_pipeline_1x } else { &self.comp_bg_depth_pipeline });
                    pass.set_bind_group(0, comp_depth_bg, &[]);
                } else {
                    pass.set_pipeline(&self.comp_bg_plain_pipeline);
                    pass.set_bind_group(0, comp_plain_bg, &[]);
                }
                pass.draw(0..3, 0..1);
            }
        }
    }

    /// Cheaply composites the pre-rendered half-res smoke & flame buffers into
    /// the `level blended` color target (`samples == 1` or `SAMPLES`, depth-clipped
    /// against crystal front depth when `depth_clip == true`).
    pub fn composite_scene<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, depth_clip: bool, samples: u32) {
        let Some(t) = self.target.as_ref() else { return };
        if self.has_smoke {
            if let Some((_, smoke_comp_bg)) = t.smoke.as_ref() {
                pass.set_pipeline(if samples == 1 { &self.smoke_comp_1x_pipeline } else { &self.smoke_comp_msaa_pipeline });
                pass.set_bind_group(0, smoke_comp_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        if self.has_flames {
            if let Some((_, comp_plain_bg, comp_depth_bg)) = t.flame.as_ref() {
                if depth_clip {
                    pass.set_pipeline(if samples == 1 { &self.comp_1x_depth_pipeline } else { &self.comp_msaa_depth_pipeline });
                    pass.set_bind_group(0, comp_depth_bg, &[]);
                } else {
                    pass.set_pipeline(if samples == 1 { &self.comp_1x_plain_pipeline } else { &self.comp_msaa_plain_pipeline });
                    pass.set_bind_group(0, comp_plain_bg, &[]);
                }
                pass.draw(0..3, 0..1);
            }
        }
    }

    pub fn vram_bytes(&self) -> u64 {
        let tgt = match self.target.as_ref() {
            Some(t) => {
                let count = u64::from(t.flame.is_some()) + u64::from(t.smoke.is_some());
                t.size.0 as u64 * t.size.1 as u64 * 8 * count
            }
            None => 0,
        };
        let bufs = self.instance_buffer.as_ref().map_or(0, |b| b.size())
            + self.smoke_instance_buffer.as_ref().map_or(0, |b| b.size());
        tgt + bufs
    }
}

/// Identifies torch/brazier flame textures and returns their volumetric color
/// palette (`0` = orange/gold, `1` = Knaaren blue, `2` = toxic green,
/// `7` = Tower turquoise-cyan hearth fire).
pub fn flame_palette(tex_path: &str) -> Option<u32> {
    if tex_path.contains("fire_spritegen") {
        Some(7)
    } else if tex_path.contains("ago_firefx_blue") {
        Some(1)
    } else if tex_path.contains("ago_firefx_green") {
        Some(2)
    } else if tex_path.contains("ago_firefx_red")
        || tex_path.contains("flamp_")
        || tex_path.ends_with("/flammes.gf")
        || tex_path.contains("fac_flame")
    {
        Some(0)
    } else {
        None
    }
}

/// Identifies flat 2D Teensie portal vortex & stardust sprite textures that
/// should be upgraded to true 3D volumetric raymarched portal vortexes (`3`)
/// or volumetric stardust orb clusters (`4`) in Modern mode.
///
/// Excludes Teensie Highway track tunnel walls (`sk8_*`), tall lightning
/// columns (`box_h > 45.0`, e.g. `moor_60`), giant skyboxes (`box_w > 36.0`),
/// and small `look_at != 0` billboards.
pub fn portal_palette(level_name: &str, tex_path: &str, box_w: f32, box_h: f32, look_at: u32) -> Option<u32> {
    if level_name.to_ascii_lowercase().starts_with("sk8") || look_at != 0 || box_w > 36.0 || box_h > 45.0 || box_w < 2.0 {
        return None;
    }
    if tex_path.contains("game_shootingstar1") || tex_path.contains("game_shootingstar2") {
        Some(3)
    } else if tex_path.contains("ptz_sparkle_spritegen")
        || tex_path.contains("ptz_sparkle2_spritegen")
        || tex_path.contains("astro_sparkle_spritegen")
    {
        Some(4)
    } else {
        None
    }
}
