//! GPU adaptive Curved PN-Triangle character tessellation (`tessellate.wgsl`).
//!
//! Instead of expanding character triangles on the CPU (and streaming 9× larger
//! vertex payloads over PCIe), `characters.rs` uploads only the posed base
//! triangles (`TessInputTri`) for characters within LOD range (`< 42u`), and
//! this compute pass expands them in parallel directly into `LevelScene`'s
//! `dynamic_buffer` before shadow, reflection, and main rendering run.

use egui_wgpu::wgpu;

/// One posed base triangle submitted to `tessellate.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TessInputTri {
    pub p0_c0: [f32; 4],
    pub p1_c1: [f32; 4],
    pub p2_c2: [f32; 4],
    pub wn0: [f32; 4],
    pub wn1: [f32; 4],
    pub wn2: [f32; 4],
    pub sn0: [f32; 4],
    pub sn1: [f32; 4],
    pub sn2: [f32; 4],
    pub col0: [f32; 4],
    pub col1: [f32; 4],
    pub col2: [f32; 4],
    pub uv01_0: [f32; 4],
    pub uv01_1: [f32; 4],
    pub uv01_2: [f32; 4],
    pub extra: [f32; 4],
    /// `[out_base_vertex, subdiv (2 or 3), 0, 0]`
    pub meta: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TessUniform {
    counts: [u32; 4],
}

pub struct Tessellator {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    cached: Option<((u64, u64), wgpu::BindGroup)>,
}

impl Tessellator {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("character tessellate"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tessellate.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("character tessellate layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("character tessellate pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("character tessellate pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("character tessellate uniform"),
            size: std::mem::size_of::<TessUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { layout, pipeline, uniform, cached: None }
    }

    /// Dispatches the GPU PN-Triangle tessellation pass whenever `tri_count > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        tri_count: u32,
        buf_gens: (u64, u64),
    ) {
        if tri_count == 0 {
            return;
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&TessUniform { counts: [tri_count, 0, 0, 0] }));
        if self.cached.as_ref().is_none_or(|(g, _)| *g != buf_gens) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("character tessellate group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: input.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: output.as_entire_binding() },
                ],
            });
            self.cached = Some((buf_gens, bind_group));
        }
        let bind_group = &self.cached.as_ref().unwrap().1;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("character tessellate"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(tri_count.div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::level::Vertex;

    #[test]
    fn vertex_and_tess_input_layouts_match_wgsl_strides() {
        assert_eq!(std::mem::size_of::<Vertex>(), 20 * 4, "Vertex must be tightly packed 20 f32s for tessellate.wgsl");
        assert_eq!(std::mem::size_of::<TessInputTri>(), 17 * 16, "TessInputTri must be 16-byte aligned (272 bytes)");
        assert_eq!(std::mem::size_of::<TessUniform>(), 16);
    }
}
