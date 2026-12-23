//! 100% GPU Compute Atmospheric Particles (`particles.wgsl`).
//!
//! Simulates 1,536 world-space particles around the camera with zero per-frame
//! CPU loops, wrapping seamlessly as the player moves and rendering inside the
//! existing `level blended` MSAA pass (hardware depth-tested, zero extra pass).

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use super::{CameraUniform, DEPTH_FORMAT, SAMPLES};

pub const PARTICLE_COUNT: u32 = 1536;

/// Biome atmospheric particle preset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticlePreset {
    /// Biome archetype:
    /// - `0` = Swamp wisps & drifting bog spores
    /// - `1` = Indoor / crypt / manor dust motes
    /// - `2` = Molten furnace embers & tumbling dark soot ash
    /// - `3` = Alpine 6-point snowflakes & ice glints
    /// - `4` = Underwater specular micro-bubbles & drifting plankton
    /// - `5` = Enchanted fairy / crystal 4-point glints & sunlit pollen
    /// - `6` = Tumbling woodland leaves & warm sunlit dandelion fluff
    /// - `7` = Wind-swept desert sand streaks & warm arena dust
    /// - `8` = Haunted moorland spectral wisps & cool mist specks
    /// - `9` = Coastal ocean spray & sea mist
    pub kind: u32,
    pub color_a: [f32; 3],
    pub color_b: [f32; 3],
    pub intensity: f32,
    /// Fraction of `PARTICLE_COUNT` rendered (`0.0..=1.0`), tuning visual density per biome.
    pub density: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParticleUniform {
    view_proj: [[f32; 4]; 4],
    eye_dt: [f32; 4],
    right_time: [f32; 4],
    up_kind: [f32; 4],
    wind_box: [f32; 4],
    color_a: [f32; 4],
    color_b: [f32; 4],
}

pub struct AtmosphericParticles {
    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,
    render_pipeline_1x: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    compute_group: wgpu::BindGroup,
    render_group: wgpu::BindGroup,
    initialized: bool,
    last_kind: u32,
    last_scene_id: u64,
}

impl AtmosphericParticles {
    pub fn new(device: &wgpu::Device, hdr_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmospheric particles"),
            size: (PARTICLE_COUNT as usize * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle uniform"),
            size: std::mem::size_of::<ParticleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles compute"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let compute_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles compute"),
            layout: &compute_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer.as_entire_binding() },
            ],
        });
        let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles compute"),
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particles compute"),
            layout: Some(&compute_pl),
            module: &shader,
            entry_point: Some("cs_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles render"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let render_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles render"),
            layout: &render_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffer.as_entire_binding() },
            ],
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles render"),
            bind_group_layouts: &[Some(&render_layout)],
            immediate_size: 0,
        });
        let make_pipe = |label, samples| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&render_pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_render"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_render"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        // Premultiplied alpha: alpha=0 gives pure additive HDR glow (fireflies/embers),
                        // alpha>0 gives crisp soft snow flurries even against bright alpine skies.
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let render_pipeline = make_pipe("particles render", SAMPLES);
        let render_pipeline_1x = make_pipe("particles render 1x", 1);

        Self {
            compute_pipeline,
            render_pipeline,
            render_pipeline_1x,
            uniform,
            compute_group,
            render_group,
            initialized: false,
            last_kind: u32::MAX,
            last_scene_id: 0,
        }
    }

    /// Advances the GPU particle simulation around `camera.eye`.
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &CameraUniform,
        dt: f32,
        scene_id: u64,
        preset: ParticlePreset,
    ) {
        if preset.intensity <= 0.001 {
            return;
        }
        // Extract camera right & up directly from the inverse view-proj so billboards stay rock-steady
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let inv = vp.inverse();
        let unproj = |x: f32, y: f32| {
            let h = inv * glam::Vec4::new(x, y, 0.5, 1.0);
            h.truncate() / h.w
        };
        let eye = Vec3::from_slice(&camera.eye[..3]);
        let fwd = (unproj(0.0, 0.0) - eye).normalize_or_zero();
        let right = (unproj(0.5, 0.0) - unproj(-0.5, 0.0)).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();

        let reset = !self.initialized || self.last_kind != preset.kind || self.last_scene_id != scene_id;
        self.initialized = true;
        self.last_kind = preset.kind;
        self.last_scene_id = scene_id;

        let u = ParticleUniform {
            view_proj: camera.view_proj,
            eye_dt: [eye.x, eye.y, eye.z, dt.clamp(0.0, 0.06)],
            right_time: [right.x, right.y, right.z, camera.time[0]],
            up_kind: [up.x, up.y, up.z, preset.kind as f32],
            wind_box: [
                camera.wind.steady[0] * camera.wind.steady[2],
                camera.wind.steady[1] * camera.wind.steady[2],
                22.0,
                13.0,
            ],
            color_a: [preset.color_a[0], preset.color_a[1], preset.color_a[2], preset.intensity],
            color_b: [preset.color_b[0], preset.color_b[1], preset.color_b[2], if reset { 1.0 } else { 0.0 }],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles step"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, &self.compute_group, &[]);
        pass.dispatch_workgroups(PARTICLE_COUNT.div_ceil(64), 1, 1);
    }

    /// Draws the simulated atmospheric particles inside the active blended pass.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, preset: ParticlePreset, samples: u32) {
        if !self.initialized || preset.intensity <= 0.001 || preset.density <= 0.001 {
            return;
        }
        let count = ((PARTICLE_COUNT as f32) * preset.density.clamp(0.0, 1.0)).round() as u32;
        if count == 0 {
            return;
        }
        pass.set_pipeline(if samples == 1 { &self.render_pipeline_1x } else { &self.render_pipeline });
        pass.set_bind_group(0, &self.render_group, &[]);
        pass.draw(0..6, 0..count.min(PARTICLE_COUNT));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<ParticleUniform>(), 64 + 16 * 6);
    }
}
