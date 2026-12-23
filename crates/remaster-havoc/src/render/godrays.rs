//! Half-resolution Volumetric God Rays & Biome Light Shafts (`godrays.wgsl`).
//!
//! Renders crepuscular sun shafts + 3D world-space volumetric dust/stained-glass/furnace
//! beams at half resolution (`w/2 × h/2`), then bilaterally upsamples additively into
//! the resolved HDR scene buffer right before bloom & tone mapping.

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use super::CameraUniform;

/// Biome-tuned volumetric light shaft parameters.
#[derive(Debug, Clone, Copy)]
pub struct GodRayPreset {
    pub tint: [f32; 3],
    pub strength: f32,
    pub stained_glass: f32,
    pub world_weight: f32,
    pub sun_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GodRayUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_strength: [f32; 4],
    tint_glass: [f32; 4],
    dims: [f32; 4],
    weights_wind: [f32; 4],
}

pub struct GodRayPass {
    hdr_format: wgpu::TextureFormat,
    ray_layout: wgpu::BindGroupLayout,
    comp_layout: wgpu::BindGroupLayout,
    comp_layout_1x: wgpu::BindGroupLayout,
    ray_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    composite_pipeline_1x: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    half_size: (u32, u32),
    half_view: Option<wgpu::TextureView>,
    cached_bgs: Option<(u64, u64, u32, wgpu::BindGroup, wgpu::BindGroup)>,
}

impl GodRayPass {
    pub fn new(device: &wgpu::Device, hdr_format: wgpu::TextureFormat) -> Self {
        let src_wgsl = include_str!("godrays.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("godrays"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.into()),
        });
        let shader_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("godrays 1x"),
            source: wgpu::ShaderSource::Wgsl(src_wgsl.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()),
        });
        let ray_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("godrays ray"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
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
        let make_comp_layout = |label, multisampled| {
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled,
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            })
        };
        let comp_layout = make_comp_layout("godrays composite", true);
        let comp_layout_1x = make_comp_layout("godrays composite 1x", false);
        let ray_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("godrays ray"),
            bind_group_layouts: &[Some(&ray_layout)],
            immediate_size: 0,
        });
        let comp_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("godrays composite"),
            bind_group_layouts: &[Some(&comp_layout)],
            immediate_size: 0,
        });
        let comp_pipe_layout_1x = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("godrays composite 1x"),
            bind_group_layouts: &[Some(&comp_layout_1x)],
            immediate_size: 0,
        });
        let ray_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("godrays half"),
            layout: Some(&ray_pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_godrays"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let make_comp_pipe = |label, module: &wgpu::ShaderModule, pl: &wgpu::PipelineLayout| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pl),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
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
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let composite_pipeline = make_comp_pipe("godrays composite", &shader, &comp_pipe_layout);
        let composite_pipeline_1x = make_comp_pipe("godrays composite 1x", &shader_1x, &comp_pipe_layout_1x);

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("godrays uniform"),
            size: std::mem::size_of::<GodRayUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("godrays linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            hdr_format,
            ray_layout,
            comp_layout,
            comp_layout_1x,
            ray_pipeline,
            composite_pipeline,
            composite_pipeline_1x,
            uniform,
            sampler,
            half_size: (0, 0),
            half_view: None,
            cached_bgs: None,
        }
    }

    fn ensure_target(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        scene_depth: &wgpu::TextureView,
        half_depth: &wgpu::TextureView,
        targets_gen: u64,
        half_depth_gen: u64,
        samples: u32,
    ) {
        // Volumetric light shafts are low-frequency and bilinearly upsampled; quarter-res
        // cuts raymarch GPU work and VRAM by 4× with smooth, noise-free shafts.
        let half = ((size.0 / 4).max(1), (size.1 / 4).max(1));
        if self.half_size != half || self.half_view.is_none() {
            self.half_size = half;
            self.half_view = Some(
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("godrays half"),
                        size: wgpu::Extent3d { width: half.0, height: half.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.hdr_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default()),
            );
            self.cached_bgs = None;
        }
        if self.cached_bgs.as_ref().is_none_or(|(g, hg, s, _, _)| *g != targets_gen || *hg != half_depth_gen || *s != samples) {
            let half_view = self.half_view.as_ref().unwrap();
            let ray_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("godrays half"),
                layout: &self.ray_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(half_depth) },
                ],
            });
            let comp_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("godrays composite"),
                layout: if samples == 1 { &self.comp_layout_1x } else { &self.comp_layout },
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(half_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.cached_bgs = Some((targets_gen, half_depth_gen, samples, ray_group, comp_group));
        }
    }

    /// Evaluates quarter-res volumetric light shafts (reading L2-hot half-res R32Float depth)
    /// and bilaterally composites them onto `hdr_resolved`.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        camera: &CameraUniform,
        sun_to_light: Vec3,
        preset: GodRayPreset,
        scene_depth: &wgpu::TextureView,
        half_depth: &wgpu::TextureView,
        hdr_resolved: &wgpu::TextureView,
        targets_gen: u64,
        half_depth_gen: u64,
        samples: u32,
    ) {
        if preset.strength <= 0.001 {
            return;
        }
        self.ensure_target(device, size, scene_depth, half_depth, targets_gen, half_depth_gen, samples);
        let half_view = self.half_view.as_ref().unwrap();
        let (_, _, _, ray_group, comp_group) = self.cached_bgs.as_ref().unwrap();
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let u = GodRayUniform {
            view_proj: camera.view_proj,
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            eye_time: [camera.eye[0], camera.eye[1], camera.eye[2], camera.time[0]],
            sun_strength: [sun_to_light.x, sun_to_light.y, sun_to_light.z, preset.strength],
            tint_glass: [preset.tint[0], preset.tint[1], preset.tint[2], preset.stained_glass],
            dims: [size.0 as f32, size.1 as f32, self.half_size.0 as f32, self.half_size.1 as f32],
            weights_wind: [
                preset.world_weight,
                preset.sun_weight,
                camera.wind.steady[0] * camera.wind.steady[2],
                camera.wind.steady[1] * camera.wind.steady[2],
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("godrays half"),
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
            pass.set_pipeline(&self.ray_pipeline);
            pass.set_bind_group(0, ray_group, &[]);
            pass.draw(0..3, 0..1);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("godrays composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_resolved,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if samples == 1 { &self.composite_pipeline_1x } else { &self.composite_pipeline });
            pass.set_bind_group(0, comp_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub fn release_targets(&mut self) {
        self.half_view = None;
        self.cached_bgs = None;
    }

    pub fn vram_bytes(&self) -> u64 {
        if self.half_view.is_some() {
            self.half_size.0 as u64 * self.half_size.1 as u64 * super::hdr_format_bpp(self.hdr_format)
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn godray_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<GodRayUniform>(), 64 + 64 + 16 * 5);
    }
}
