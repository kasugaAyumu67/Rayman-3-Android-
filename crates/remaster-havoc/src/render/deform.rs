//! Interactive snow, sand, and mud heightfield deformation (`deform.wgsl`).
//!
//! Maintains a sliding 512×512 `Rgba8Unorm` world-space window anchored around
//! Rayman (or the camera in fly mode) covering `FIELD_SPAN × FIELD_SPAN` units
//! (~18.75 cm/texel over `±48u`) so rolling snowballs carve visible trenches far
//! ahead up the slope. Allocated lazily ONLY in levels that contain deformable
//! snow surfaces and released immediately on dry levels (zero GPU & VRAM cost
//! everywhere else).

use egui_wgpu::wgpu;
use glam::Vec2;

pub const FIELD_TEXELS: u32 = 512;
pub const FIELD_SPAN: f32 = 96.0;
pub const MAX_STAMPS: usize = 32;

/// One footprint / contact stamp in world XY.
#[derive(Debug, Clone, Copy)]
pub struct DeformStamp {
    pub xy: Vec2,
    pub radius: f32,
    pub strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DeformStepUniform {
    origin_span_dt: [f32; 4],
    shift_count: [i32; 4],
    stamps: [[f32; 4]; MAX_STAMPS],
}

/// Uniform sampled by `level.wgsl` (`@group(2) @binding(3)`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeformInfoUniform {
    /// `xy` = field world min corner, `z` = world span, `w` = `1.0` when active else `0.0`.
    pub rect: [f32; 4],
}

struct LiveField {
    views: [wgpu::TextureView; 2],
    step_groups: [wgpu::BindGroup; 2],
}

pub struct DeformField {
    step_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    step_buffer: wgpu::Buffer,
    pub info_buffer: wgpu::Buffer,
    dummy_view: wgpu::TextureView,
    live: Option<LiveField>,
    pub sampler: wgpu::Sampler,
    current: usize,
    origin_tx: Option<[i32; 2]>,
    active: bool,
    gen: u64,
}

impl DeformField {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deform"),
            source: wgpu::ShaderSource::Wgsl(include_str!("deform.wgsl").into()),
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let step_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deform step"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("deform"),
            bind_group_layouts: &[Some(&step_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("deform"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let dummy_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("deform dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let step_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deform step uniform"),
            size: std::mem::size_of::<DeformStepUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let info_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deform info uniform"),
            size: std::mem::size_of::<DeformInfoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("deform sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            step_layout,
            pipeline,
            step_buffer,
            info_buffer,
            dummy_view,
            live: None,
            sampler,
            current: 0,
            origin_tx: None,
            active: false,
            gen: 1,
        }
    }

    pub fn generation(&self) -> u64 {
        self.gen
    }

    pub fn views(&self) -> [&wgpu::TextureView; 2] {
        match self.live.as_ref() {
            Some(l) => [&l.views[0], &l.views[1]],
            None => [&self.dummy_view, &self.dummy_view],
        }
    }

    pub fn current_index(&self) -> usize {
        self.current
    }

    pub fn vram_bytes(&self) -> u64 {
        if self.live.is_some() {
            2 * FIELD_TEXELS as u64 * FIELD_TEXELS as u64 * 4
        } else {
            0
        }
    }

    fn ensure_live(&mut self, device: &wgpu::Device) {
        if self.live.is_some() {
            return;
        }
        let make_tex = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: FIELD_TEXELS, height: FIELD_TEXELS, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let views = [make_tex("deform 0"), make_tex("deform 1")];
        let make_group = |src: usize, dst: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("deform step"),
                layout: &self.step_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.step_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[src]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[dst]) },
                ],
            })
        };
        let step_groups = [make_group(0, 1), make_group(1, 0)];
        self.live = Some(LiveField { views, step_groups });
        self.origin_tx = None;
        self.current = 0;
        self.gen = self.gen.wrapping_add(1);
    }

    /// Disables terrain deformation sampling and frees the 512×512 ping-pong textures
    /// for levels without snow/sand/mud (zero GPU & VRAM cost).
    pub fn set_inactive(&mut self, queue: &wgpu::Queue) {
        if self.active || self.origin_tx.is_some() || self.live.is_some() {
            self.active = false;
            self.origin_tx = None;
            if self.live.take().is_some() {
                self.gen = self.gen.wrapping_add(1);
            }
            let info = DeformInfoUniform { rect: [0.0, 0.0, FIELD_SPAN, 0.0] };
            queue.write_buffer(&self.info_buffer, 0, bytemuck::bytes_of(&info));
        }
    }

    /// Advances the sliding heightfield and stamps new footprints/tracks.
    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        center: Vec2,
        dt: f32,
        stamps: &[DeformStamp],
    ) {
        self.ensure_live(device);
        let texel_world = FIELD_SPAN / FIELD_TEXELS as f32;
        let new_tx = [
            ((center.x - FIELD_SPAN * 0.5) / texel_world).floor() as i32,
            ((center.y - FIELD_SPAN * 0.5) / texel_world).floor() as i32,
        ];
        let (shift, reset) = match self.origin_tx {
            Some(old) => {
                let dx = new_tx[0] - old[0];
                let dy = new_tx[1] - old[1];
                if dx.abs() >= FIELD_TEXELS as i32 || dy.abs() >= FIELD_TEXELS as i32 {
                    ([0, 0], 1)
                } else {
                    ([dx, dy], 0)
                }
            }
            None => ([0, 0], 1),
        };
        self.origin_tx = Some(new_tx);
        self.active = true;

        let origin = Vec2::new(new_tx[0] as f32 * texel_world, new_tx[1] as f32 * texel_world);
        let mut stamp_arr = [[0.0f32; 4]; MAX_STAMPS];
        let count = stamps.len().min(MAX_STAMPS);
        for (i, s) in stamps.iter().take(count).enumerate() {
            stamp_arr[i] = [s.xy.x, s.xy.y, s.radius, s.strength.clamp(0.0, 1.0)];
        }

        let u = DeformStepUniform {
            origin_span_dt: [origin.x, origin.y, FIELD_SPAN, dt.clamp(0.0, 0.1)],
            shift_count: [shift[0], shift[1], count as i32, reset],
            stamps: stamp_arr,
        };
        queue.write_buffer(&self.step_buffer, 0, bytemuck::bytes_of(&u));

        let live = self.live.as_ref().unwrap();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("deform step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &live.step_groups[self.current], &[]);
            pass.dispatch_workgroups(FIELD_TEXELS.div_ceil(8), FIELD_TEXELS.div_ceil(8), 1);
        }
        self.current = 1 - self.current;

        let info = DeformInfoUniform { rect: [origin.x, origin.y, FIELD_SPAN, 1.0] };
        queue.write_buffer(&self.info_buffer, 0, bytemuck::bytes_of(&info));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deform_uniform_layouts_match_wgsl() {
        assert_eq!(std::mem::size_of::<DeformStepUniform>(), 16 + 16 + MAX_STAMPS * 16);
        assert_eq!(std::mem::size_of::<DeformInfoUniform>(), 16);
    }
}
