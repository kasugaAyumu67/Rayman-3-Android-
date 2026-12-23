//! Modern faceted crystal / gem renderer (`crystal.wgsl`).
//!
//! Renders collectible gems with crisp faceted normals, screen-space optical
//! refraction (sampling the resolved opaque+AO scene behind each gem with
//! subtle RGB chromatic dispersion), glassy Beer-Lambert transmission,
//! Fresnel reflections, and HDR multi-lobe specular highlights.

use std::collections::HashMap;

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3, Vec4};

use super::level::GpuVertex;
use super::{CameraUniform, DEPTH_FORMAT, SAMPLES};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CrystalUniform {
    /// xy: viewport size in pixels, zw: 1 / viewport size
    screen: [f32; 4],
    /// Camera right axis in world space
    view_right: [f32; 4],
    /// Camera up axis in world space
    view_up: [f32; 4],
    /// Camera forward axis in world space
    view_fwd: [f32; 4],
}

pub struct Crystal {
    layout: wgpu::BindGroupLayout,
    pipelines: HashMap<(bool, bool, u32), wgpu::RenderPipeline>,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cached_bg: Option<(u64, wgpu::BindGroup)>,
}

impl Crystal {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        camera_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
    ) -> Crystal {
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crystal"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crystal"),
            source: wgpu::ShaderSource::Wgsl(include_str!("crystal.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crystal"),
            bind_group_layouts: &[Some(camera_layout), Some(material_layout), Some(&layout)],
            immediate_size: 0,
        });
        let mut pipelines = HashMap::new();
        for samples in [1, SAMPLES] {
            for cull in [false, true] {
                for depth_write in [false, true] {
                    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("crystal"),
                        layout: Some(&pipeline_layout),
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
                        // Gems and solid glass write front-facet depth; large refractive
                        // shells (shockwaves, Reflux's 25u soap-bubble shield, arcane rune
                        // walls) disable depth writes so additive glows & fireballs inside
                        // them are never depth-clipped.
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(depth_write),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                        fragment: Some(wgpu::FragmentState {
                            module: &shader,
                            entry_point: Some("fs_main"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });
                    pipelines.insert((cull, depth_write, samples), pipeline);
                }
            }
        }

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crystal"),
            size: std::mem::size_of::<CrystalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("crystal bg"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Crystal { layout, pipelines, uniform, sampler, cached_bg: None }
    }

    pub fn pipeline(&self, cull: bool, depth_write: bool, samples: u32) -> &wgpu::RenderPipeline {
        &self.pipelines[&(cull, depth_write, samples)]
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &CameraUniform,
        size: (u32, u32),
        scene_bg: &wgpu::TextureView,
        targets_gen: u64,
    ) {
        let (right, up, fwd) = camera_basis(camera);
        let w = size.0.max(1) as f32;
        let h = size.1.max(1) as f32;
        let u = CrystalUniform {
            screen: [w, h, 1.0 / w, 1.0 / h],
            view_right: [right.x, right.y, right.z, 0.0],
            view_up: [up.x, up.y, up.z, 0.0],
            view_fwd: [fwd.x, fwd.y, fwd.z, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if self.cached_bg.as_ref().is_none_or(|(g, _)| *g != targets_gen) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("crystal"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_bg) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.cached_bg = Some((targets_gen, bg));
        }
    }

    pub fn active_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_bg.as_ref().map(|(_, bg)| bg)
    }
}

/// Recovers the camera's world-space right, up, and forward unit axes from `view_proj`.
fn camera_basis(camera: &CameraUniform) -> (Vec3, Vec3, Vec3) {
    let inv = Mat4::from_cols_array_2d(&camera.view_proj).inverse();
    let eye = Vec3::from_slice(&camera.eye[..3]);
    let unproject = |x: f32, y: f32| {
        let h = inv * Vec4::new(x, y, 0.5, 1.0);
        if h.w.abs() > 1e-6 { h.truncate() / h.w } else { eye }
    };
    let center = unproject(0.0, 0.0);
    let fwd = (center - eye).normalize_or(Vec3::Y);
    let right = (unproject(0.5, 0.0) - center).normalize_or(Vec3::X);
    let up = (unproject(0.0, 0.5) - center).normalize_or(Vec3::Z);
    (right, up, fwd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystal_uniform_matches_shader_size() {
        assert_eq!(std::mem::size_of::<CrystalUniform>(), 64);
    }
}
