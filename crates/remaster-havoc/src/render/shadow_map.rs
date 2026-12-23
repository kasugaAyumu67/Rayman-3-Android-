//! Dual-cascade sun shadow maps on the GPU:
//! 1. High-resolution character shadow map (`2048²`, fitted tightly around nearby characters).
//! 2. Wide texel-snapped static world + wind-swaying foliage shadow cascade (`1024²`,
//!    Modern mode only) so Clearleaf trees, arches, boulders, and scaffolds cast soft
//!    dappled sun shadows across the terrain, grass, and characters.

use egui_wgpu::wgpu;
use glam::Vec3;

use super::deform::DeformField;
use super::environment::VisibleSectors;
use super::rain::RainSystem;
use super::shadow::{fit_world, ShadowUniform, WorldShadowPassUniform, MAP_SIZE, WORLD_BOX_SIZE, WORLD_MAP_SIZE};
use super::{level, Blend, CameraUniform, LevelScene, SHADOW_DEPTH_FORMAT};

pub struct ShadowMap {
    view: wgpu::TextureView,
    world_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    buffer: wgpu::Buffer,
    world_pass_buffer: wgpu::Buffer,
    /// The sun's camera for the character shadow pass.
    pass_group: wgpu::BindGroup,
    /// The sun's camera for the static world + foliage shadow pass.
    world_pass_group: wgpu::BindGroup,
    /// What the level/shell/scatter shaders bind (group 2: shadow maps + deform field).
    pub receive_layout: wgpu::BindGroupLayout,
    receive_groups: [wgpu::BindGroup; 2],
    deform_gen: u64,
    rain_gen: u64,
    casters: Casters,
    /// Cached scene ID & world shadow cascade matrix so static world depth only
    /// re-renders when the texel-snapped cascade moves or wind sways foliage.
    last_world_scene: u64,
    last_world_vp: [[f32; 4]; 4],
    last_mover_ver: u64,
}

/// The pipelines that draw casters into a depth map (the sun's and the
/// point lights'): opaque parts, and cut-out parts that test their alpha.
pub struct Casters {
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
}

impl Casters {
    pub fn new(device: &wgpu::Device, camera_layout: &wgpu::BindGroupLayout, material_layout: &wgpu::BindGroupLayout) -> Casters {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("shadow"), source: wgpu::ShaderSource::Wgsl(include_str!("shadow.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadow"), bind_group_layouts: &[Some(camera_layout), Some(material_layout)], immediate_size: 0 });
        let make = |cutout: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if cutout { "shadow cutout" } else { "shadow opaque" }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<level::GpuVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: level::GpuVertex::SHADOW_ATTRIBUTES,
                    })],
                },
                // no culling: both sides of a thin part or leaf card block the light
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SHADOW_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: cutout.then_some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_cutout"), compilation_options: Default::default(), targets: &[] }),
                multiview_mask: None,
                cache: None,
            })
        };
        Casters { opaque: make(false), cutout: make(true) }
    }

    pub fn pipeline(&self, cutout: bool) -> &wgpu::RenderPipeline {
        if cutout {
            &self.cutout
        } else {
            &self.opaque
        }
    }
}

impl ShadowMap {
    pub fn new(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
        mover_buf: &wgpu::Buffer,
        deform: &DeformField,
        rain: &RainSystem,
    ) -> ShadowMap {
        let make_depth = |label, sz| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: SHADOW_DEPTH_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let view = make_depth("shadow map", MAP_SIZE);
        let world_view = make_depth("world shadow map", WORLD_MAP_SIZE);

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow uniform"),
            size: std::mem::size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let world_pass_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world shadow pass uniform"),
            size: std::mem::size_of::<WorldShadowPassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow camera"),
            layout: camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: mover_buf.as_entire_binding() },
            ],
        });
        let world_pass_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world shadow camera"),
            layout: camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: world_pass_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: mover_buf.as_entire_binding() },
            ],
        });
        let receive_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow receive"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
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
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let deform_views = deform.views();
        let rain_view = rain.rain_map_view();
        let make_receive = |idx: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow receive"),
                layout: &receive_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: deform.info_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(deform_views[idx]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&deform.sampler) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&world_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: rain.info_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(rain_view) },
                ],
            })
        };
        let receive_groups = [make_receive(0), make_receive(1)];

        let casters = Casters::new(device, camera_layout, material_layout);
        ShadowMap {
            view,
            world_view,
            sampler,
            buffer,
            world_pass_buffer,
            pass_group,
            world_pass_group,
            receive_layout,
            receive_groups,
            deform_gen: deform.generation(),
            rain_gen: rain.generation(),
            casters,
            last_world_scene: 0,
            last_world_vp: [[0.0; 4]; 4],
            last_mover_ver: u64::MAX,
        }
    }

    /// Rebuilds the shared shadow/deform/rain receive bind groups only when lazy
    /// deform or rain heightmaps are allocated or freed on level switches.
    pub fn sync_receive_groups(&mut self, device: &wgpu::Device, deform: &DeformField, rain: &RainSystem) {
        let (dg, rg) = (deform.generation(), rain.generation());
        if self.deform_gen == dg && self.rain_gen == rg {
            return;
        }
        self.deform_gen = dg;
        self.rain_gen = rg;
        let deform_views = deform.views();
        let rain_view = rain.rain_map_view();
        let make = |idx: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow receive"),
                layout: &self.receive_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: deform.info_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(deform_views[idx]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&deform.sampler) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.world_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: rain.info_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(rain_view) },
                ],
            })
        };
        self.receive_groups = [make(0), make(1)];
    }

    pub fn receive_group(&self, deform_idx: usize) -> &wgpu::BindGroup {
        &self.receive_groups[deform_idx & 1]
    }

    pub fn vram_bytes(&self) -> u64 {
        let bpp = 2u64; // Depth16Unorm
        (MAP_SIZE as u64 * MAP_SIZE as u64 + WORLD_MAP_SIZE as u64 * WORLD_MAP_SIZE as u64) * bpp
    }

    /// Uploads this frame's character + static world shadow uniforms and renders both depth maps.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &LevelScene,
        camera: &CameraUniform,
        eye: Vec3,
        vis: Option<&VisibleSectors>,
        time: f32,
    ) {
        let mut uniform = match &scene.shadow {
            Some(shadow) if scene.dynamic_buffer.is_some() => shadow.fit.uniform,
            _ => ShadowUniform::OFF,
        };

        // 1. Fit & render static world + wind-swaying foliage cascade in Modern mode
        let world_focus = scene.shadow_focus(eye);
        let world_sun = scene.sun_at(world_focus);
        let world_fit = if scene.modern() && scene.world_shadows_enabled() {
            fit_world(world_focus, world_sun)
        } else {
            None
        };
        if let Some((w_vp, w_params)) = world_fit {
            uniform.world_view_proj = w_vp;
            uniform.world_params = w_params;
            if uniform.params[0] <= 0.0 {
                uniform.sun = [world_sun.travel.x, world_sun.travel.y, world_sun.travel.z, w_params[3]];
            }
            let scene_id = scene.lights.id;
            let mover_ver = scene.mover_version();
            let wind_active = camera.wind.steady[3] > 0.5;
            let moved = scene_id != self.last_world_scene || w_vp != self.last_world_vp || mover_ver != self.last_mover_ver;
            let max_r_sq = (WORLD_BOX_SIZE * 0.72) * (WORLD_BOX_SIZE * 0.72);
            let casters = scene.world_shadow_casters();
            let has_nearby_foliage = wind_active
                && !moved
                && casters.iter().any(|&(idx, is_foliage)| {
                    if !is_foliage {
                        return false;
                    }
                    let d = &scene.draws[idx];
                    if let (Some(set), Some(sec)) = (vis, d.sector) {
                        if !set.contains(sec) {
                            return false;
                        }
                    }
                    world_focus.clamp(d.lo, d.hi).distance_squared(world_focus) <= max_r_sq
                });
            // Re-render when the level, cascade box, or moving SPOs change, or when
            // wind sways overhead canopies inside the active shadow cascade box.
            if moved || has_nearby_foliage {
                self.last_world_scene = scene_id;
                self.last_world_vp = w_vp;
                self.last_mover_ver = mover_ver;
                let pass_u = WorldShadowPassUniform {
                    view_proj: w_vp,
                    params: [
                        camera.wind.steady[0] * camera.wind.steady[2],
                        camera.wind.steady[1] * camera.wind.steady[2],
                        time,
                        if wind_active { 1.0 } else { 0.0 },
                    ],
                };
                queue.write_buffer(&self.world_pass_buffer, 0, bytemuck::bytes_of(&pass_u));

                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world shadow map"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.world_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.world_pass_group, &[]);
                pass.set_vertex_buffer(0, scene.vertex_buffer.slice(..));
                let mut current = None;
                let mut current_mat = None;
                for &(idx, _) in casters {
                    let d = &scene.draws[idx];
                    if let (Some(set), Some(sec)) = (vis, d.sector) {
                        if !set.contains(sec) {
                            continue;
                        }
                    }
                    if world_focus.clamp(d.lo, d.hi).distance_squared(world_focus) > max_r_sq {
                        continue;
                    }
                    let cutout = d.blend == Blend::Cutout;
                    if current != Some(cutout) {
                        pass.set_pipeline(self.casters.pipeline(cutout));
                        current = Some(cutout);
                    }
                    if current_mat != Some(d.material) {
                        pass.set_bind_group(1, scene.materials[d.material].bind_group(time), &[]);
                        current_mat = Some(d.material);
                    }
                    pass.draw(d.vertices.clone(), d.mover_slot..(d.mover_slot + 1));
                }
            }
        }

        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&uniform));

        // 2. Render near high-resolution character shadow cascade
        let Some(shadow) = &scene.shadow else { return };
        let Some(vertices) = scene.dynamic_buffer.as_ref() else { return };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow map"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.pass_group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        let mut current = None;
        let mut current_mat = None;
        for &i in &shadow.casters {
            let d = &scene.draws[i];
            let cutout = d.blend == Blend::Cutout;
            if current != Some(cutout) {
                pass.set_pipeline(self.casters.pipeline(cutout));
                current = Some(cutout);
            }
            if current_mat != Some(d.material) {
                pass.set_bind_group(1, scene.materials[d.material].bind_group(time), &[]);
                current_mat = Some(d.material);
            }
            pass.draw(d.vertices.clone(), 0..1);
        }
    }
}
