//! 3D Instanced Shell Grass, Moss & Plush Velvet render pass (`shells.wgsl`).
//!
//! Renders right inside the existing `level opaque` MSAA render pass (zero extra
//! render-pass overhead!) using a single dynamic-offset uniform buffer so every
//! visible turf/carpet batch executes in one instanced draw call with zero
//! per-frame allocations.

use egui_wgpu::wgpu;
use glam::Vec3;

use super::camera::Frustum;
use super::environment::VisibleSectors;
use super::level::GpuVertex;
use super::{LevelScene, DEPTH_FORMAT, SAMPLES};
use crate::modern::ShellLook;

const MAX_DRAWS: usize = 128;
const UNIFORM_STRIDE: usize = 256; // WebGPU/Vulkan minUniformBufferOffsetAlignment <= 256

/// One static upward-facing turf/carpet batch extracted at level load.
pub struct ShellDraw {
    pub vertices: std::ops::Range<u32>,
    pub material: usize,
    pub sector: Option<usize>,
    pub lo: Vec3,
    pub hi: Vec3,
    pub spec: ShellLook,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShellUniform {
    params: [f32; 4],
    tip_velvet: [f32; 4],
    player: [f32; 4],
    sun_sway: [f32; 4],
    flags: [f32; 4],
}

pub struct ShellPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_1x: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_group: wgpu::BindGroup,
    staging: Vec<u8>,
    prepared: Vec<(usize, u32)>,
}

impl ShellPass {
    pub fn new(
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        camera_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
        shadow_receive_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shells"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shells.wgsl").into()),
        });
        let shell_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shell uniform"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<ShellUniform>() as u64),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shells"),
            bind_group_layouts: &[
                Some(camera_layout),
                Some(material_layout),
                Some(shadow_receive_layout),
                Some(&shell_layout),
            ],
            immediate_size: 0,
        });
        let make_pipe = |label, samples, a2c, frag_entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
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
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: a2c },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(frag_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipe("shells", SAMPLES, true, "fs_main");
        let pipeline_1x = make_pipe("shells 1x", 1, false, "fs_main_1x");

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shell uniforms"),
            size: (MAX_DRAWS * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shell uniforms"),
            layout: &shell_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<ShellUniform>() as u64),
                }),
            }],
        });

        Self {
            pipeline,
            pipeline_1x,
            uniform_buf,
            uniform_group,
            staging: vec![0u8; MAX_DRAWS * UNIFORM_STRIDE],
            prepared: Vec::with_capacity(MAX_DRAWS),
        }
    }

    /// Prepares uniform slots for all visible nearby frustum-culled shell draws (zero allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        scene: &LevelScene,
        eye: Vec3,
        sun_to_light: Vec3,
        vis: Option<&VisibleSectors>,
        frustum: &Frustum,
        layer_scale: f32,
    ) {
        self.prepared.clear();
        if !scene.modern() || scene.shell_draws.is_empty() {
            return;
        }
        let (player_xyz, heli, player_active) = scene.player_grass_interaction();
        let pad = Vec3::splat(0.8);
        let layer_scale = layer_scale.clamp(0.25, 1.0);
        let max_dist = 38.0 * (0.55 + 0.45 * layer_scale);
        let max_dist_sq = max_dist * max_dist;

        for (i, d) in scene.shell_draws.iter().enumerate() {
            if self.prepared.len() >= MAX_DRAWS {
                break;
            }
            if d.vertices.is_empty() {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, d.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            let dist_sq = eye.clamp(d.lo, d.hi).distance_squared(eye);
            if dist_sq > max_dist_sq {
                continue;
            }
            if !frustum.intersects_aabb(d.lo - pad, d.hi + pad) {
                continue;
            }
            // Adaptive shell count by distance & quality preset: continuous curved stalks
            // up close while scaling cleanly down on Low/Medium presets.
            let base_layers: u32 = if d.spec.velvet {
                if dist_sq < 14.0 * 14.0 { 4 } else { 2 }
            } else if dist_sq < 15.0 * 15.0 {
                6
            } else if dist_sq < 26.0 * 26.0 {
                4
            } else {
                2
            };
            let layers = ((base_layers as f32 * layer_scale).round() as u32).clamp(2, base_layers);
            self.prepared.push((i, layers));
        }

        if self.prepared.is_empty() {
            return;
        }
        // Sort by material so consecutive draws reuse bind group 1 without rebinding.
        self.prepared.sort_unstable_by_key(|&(i, _)| scene.shell_draws[i].material);
        for (slot, &(i, layers)) in self.prepared.iter().enumerate() {
            let d = &scene.shell_draws[i];
            let u = ShellUniform {
                params: [d.spec.height, d.spec.density, d.spec.taper, layers as f32],
                tip_velvet: [
                    d.spec.tip_tint[0],
                    d.spec.tip_tint[1],
                    d.spec.tip_tint[2],
                    if d.spec.velvet { 1.0 } else { 0.0 },
                ],
                player: [player_xyz.x, player_xyz.y, player_xyz.z, heli],
                sun_sway: [sun_to_light.x, sun_to_light.y, sun_to_light.z, d.spec.sway],
                flags: [if player_active { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            let offset = slot * UNIFORM_STRIDE;
            let bytes = bytemuck::bytes_of(&u);
            self.staging[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        queue.write_buffer(&self.uniform_buf, 0, &self.staging[..self.prepared.len() * UNIFORM_STRIDE]);
    }

    /// Draws all prepared shell grass/moss/velvet batches inside the active opaque pass.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        shadow_group: &'a wgpu::BindGroup,
        scene: &'a LevelScene,
        samples: u32,
        time: f32,
    ) {
        let Some(vb) = scene.shell_buffer.as_ref() else { return };
        if self.prepared.is_empty() {
            return;
        }
        pass.set_pipeline(if samples == 1 { &self.pipeline_1x } else { &self.pipeline });
        pass.set_bind_group(2, shadow_group, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        let mut current_mat = None;
        for (slot, &(draw_idx, layers)) in self.prepared.iter().enumerate() {
            let d = &scene.shell_draws[draw_idx];
            if current_mat != Some(d.material) {
                pass.set_bind_group(1, scene.materials[d.material].bind_group(time), &[]);
                current_mat = Some(d.material);
            }
            pass.set_bind_group(3, &self.uniform_group, &[(slot * UNIFORM_STRIDE) as u32]);
            pass.draw(d.vertices.clone(), 0..layers);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<ShellUniform>(), 80);
        assert!(std::mem::size_of::<ShellUniform>() <= UNIFORM_STRIDE);
    }
}
