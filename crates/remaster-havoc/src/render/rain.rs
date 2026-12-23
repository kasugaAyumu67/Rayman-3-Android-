//! Sky-occluded atmospheric rain, impact splashes, and rain-puddle sky-exposure map (`rain.wgsl`).
//!
//! 1. At level load (worker thread), [`SkyHeightMap::build`] rasterizes every solid
//!    static roof, cave ceiling, archway, bridge, overhang, scaffold, and terrain
//!    triangle (excluding skyboxes, foliage cards, water, and glows) into a
//!    `1024 × 1024` world-space `R32Float` max-Z heightmap (`~0.35u/texel`).
//! 2. Any 3D point `(x, y, z)` below `sky_z(x, y)` is sheltered by a ceiling or
//!    obstacle — raindrops never spawn or render indoors/under overhangs, and
//!    puddles/ripples smoothly dry out under archways, bridges, and roofs.
//! 3. On rainy levels (`moor_*`, outdoor `swamp_60/81/82/83`, `sea_10`, `ship_map`),
//!    [`RainSystem`] simulates 2,048 wind-slanted rain streaks + 512 open-sky impact
//!    splashes in compute (`rain.wgsl`) and shares `rain_info` + `rain_map` with
//!    `level.wgsl` (puddles, concentric rain ripples, wet stone) and `ao.wgsl`
//!    (puddle screen-space reflections). Zero GPU cost on dry levels.

use egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use super::level::{LevelScene, LevelSceneData, SectorFogOverride};
use super::texture::AlphaUse;
use super::{CameraUniform, DEPTH_FORMAT, SAMPLES};

/// Side length of the world-space `R32Float` sky-exposure ceiling heightmap.
pub const RAIN_MAP_SIZE: u32 = 1024;
/// Total GPU-simulated rain particles (2,048 falling streaks + 512 ground splash rings).
pub const RAIN_PARTICLE_COUNT: u32 = 2560;
/// Sentinel height stored in uncovered heightmap texels (always below world geometry).
pub const SKY_EMPTY_Z: f32 = -1.0e6;

/// Biome-tuned rain & puddle intensity preset for a level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RainPreset {
    /// Falling rain streak & splash intensity (`0.0` = dry, `0.0..=1.0`).
    pub rain: f32,
    /// Open-sky stone/cobble puddle & rain-ripple strength (`0.0` = dry, `0.0..=1.0`).
    pub puddles: f32,
}

impl RainPreset {
    pub const DRY: Self = Self { rain: 0.0, puddles: 0.0 };

    pub fn active(self) -> bool {
        self.rain > 0.001 || self.puddles > 0.001
    }
}

/// Returns the default Modern-mode rain & puddle preset for `level_name`.
pub fn rain_preset_for_level(level_name: &str) -> RainPreset {
    let n = level_name.to_ascii_lowercase();
    if n == "moor_60" {
        // Land of the Livid Dead (tower courtyard & mossy cobblestones): steady rain + puddles
        RainPreset { rain: 0.82, puddles: 0.90 }
    } else if n.starts_with("moor_") {
        // Land of the Livid Dead: overcast moorland shower & damp puddles
        RainPreset { rain: 0.62, puddles: 0.72 }
    } else if n == "swamp_60" || n.starts_with("swamp_8") {
        // Bog of Murk outdoors: moody night bog drizzle & damp puddles (dry inside huts/caves)
        RainPreset { rain: 0.52, puddles: 0.65 }
    } else if n.starts_with("sea_") || n.starts_with("ship_") {
        // Stormy sea / Hoodlum ship decks: brisk wind-slanted rain & wet deck puddles
        RainPreset { rain: 0.65, puddles: 0.58 }
    } else {
        RainPreset::DRY
    }
}

/// CPU-baked world-space sky-exposure ceiling heightmap (`RAIN_MAP_SIZE × RAIN_MAP_SIZE`).
pub struct SkyHeightMap {
    pub width: u32,
    pub height: u32,
    /// `[min_x, min_y, inv_span_x, inv_span_y]` mapping world XY -> normalized `[0..1]`.
    pub rect: [f32; 4],
    /// Row-major `width × height` highest solid surface Z at each XY texel (`SKY_EMPTY_Z` if none).
    pub heights: Vec<f32>,
}

impl SkyHeightMap {
    /// Builds a sky-exposure heightmap covering all solid static roofs, ceilings,
    /// overhangs, bridges, scaffolds, and ground triangles in `data`.
    pub fn build(data: &LevelSceneData) -> Option<Self> {
        let mut tris: Vec<[Vec3; 3]> = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for d in &data.draws {
            if d.initially_hidden || d.is_cauldron_legacy || d.modern_only || d.reflection_only || d.is_flame {
                continue;
            }
            let Some(mat) = data.materials.get(d.material) else { continue };
            if mat.sector_fog == SectorFogOverride::None
                || mat.glitch_wall
                || mat.water().is_some()
                || mat.foliage().is_some()
                || mat.cobweb().is_some()
                || mat.bubble().is_some()
                || mat.additive
                || mat.weighted
            {
                continue;
            }
            let Some(layer0) = mat.layers.first() else { continue };
            let tex = &data.textures[layer0.texture];
            let is_solid_glass = mat.glass().is_some() || mat.crystal().is_some();
            if tex.light || (!is_solid_glass && !mat.reflective() && tex.transparent && tex.data.alpha == AlphaUse::Blend) {
                continue;
            }
            let p = tex.path.as_str();
            if ["sky", "ciel", "fond", "nuage", "cloud", "horizon", "fog", "halo", "glow", "lens", "sfx/"]
                .iter()
                .any(|k| p.contains(k))
            {
                continue;
            }

            let slice = &data.vertices[d.vertices.start as usize..d.vertices.end as usize];
            for tri in slice.chunks_exact(3) {
                let p0 = Vec3::from(tri[0].position);
                let p1 = Vec3::from(tri[1].position);
                let p2 = Vec3::from(tri[2].position);
                let max_edge = (p1 - p0).length().max((p2 - p1).length()).max((p0 - p2).length());
                // Skip giant horizon/backdrop skirt triangles so the map stays tight around playable geometry.
                if max_edge > 85.0 || max_edge < 1e-3 {
                    continue;
                }
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                // Rasterize both upward-facing roofs/terrain (n.z > 0.12) AND downward-facing
                // single-sided cave ceilings/undersides (n.z < -0.12) so overhangs never leak.
                if n.z.abs() <= 0.12 {
                    continue;
                }
                min_x = min_x.min(p0.x).min(p1.x).min(p2.x);
                max_x = max_x.max(p0.x).max(p1.x).max(p2.x);
                min_y = min_y.min(p0.y).min(p1.y).min(p2.y);
                max_y = max_y.max(p0.y).max(p1.y).max(p2.y);
                tris.push([p0, p1, p2]);
            }
        }

        if tris.is_empty() || !min_x.is_finite() {
            return None;
        }

        let pad = 2.0;
        let x0 = min_x - pad;
        let y0 = min_y - pad;
        let span_x = (max_x - min_x + pad * 2.0).max(16.0);
        let span_y = (max_y - min_y + pad * 2.0).max(16.0);
        let inv_x = 1.0 / span_x;
        let inv_y = 1.0 / span_y;

        let w = RAIN_MAP_SIZE as usize;
        let h = RAIN_MAP_SIZE as usize;
        let wf = w as f32;
        let hf = h as f32;
        let mut heights = vec![SKY_EMPTY_Z; w * h];

        for [a, b, c] in &tris {
            let tmin_x = a.x.min(b.x).min(c.x);
            let tmax_x = a.x.max(b.x).max(c.x);
            let tmin_y = a.y.min(b.y).min(c.y);
            let tmax_y = a.y.max(b.y).max(c.y);

            let ix0 = (((tmin_x - x0) * inv_x * wf).floor() as isize - 1).clamp(0, (w - 1) as isize) as usize;
            let ix1 = (((tmax_x - x0) * inv_x * wf).ceil() as isize + 1).clamp(0, (w - 1) as isize) as usize;
            let iy0 = (((tmin_y - y0) * inv_y * hf).floor() as isize - 1).clamp(0, (h - 1) as isize) as usize;
            let iy1 = (((tmax_y - y0) * inv_y * hf).ceil() as isize + 1).clamp(0, (h - 1) as isize) as usize;

            let det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
            if det.abs() < 1e-6 {
                continue;
            }
            let inv_det = 1.0 / det;
            let eps = -1.5e-3;

            for iy in iy0..=iy1 {
                let wy = y0 + (iy as f32 + 0.5) * span_y / hf;
                let row = iy * w;
                for ix in ix0..=ix1 {
                    let wx = x0 + (ix as f32 + 0.5) * span_x / wf;
                    let w0 = ((b.y - c.y) * (wx - c.x) + (c.x - b.x) * (wy - c.y)) * inv_det;
                    if w0 < eps {
                        continue;
                    }
                    let w1 = ((c.y - a.y) * (wx - c.x) + (a.x - c.x) * (wy - c.y)) * inv_det;
                    if w1 < eps {
                        continue;
                    }
                    let w2 = 1.0 - w0 - w1;
                    if w2 < eps {
                        continue;
                    }
                    let z = a.z * w0 + b.z * w1 + c.z * w2;
                    let slot = &mut heights[row + ix];
                    if z > *slot {
                        *slot = z;
                    }
                }
            }
        }

        Some(Self {
            width: RAIN_MAP_SIZE,
            height: RAIN_MAP_SIZE,
            rect: [x0, y0, inv_x, inv_y],
            heights,
        })
    }

    /// Samples the highest solid surface Z at world `(x, y)` (for CPU tests & diagnostics).
    #[cfg(test)]
    pub fn sample_z(&self, x: f32, y: f32) -> f32 {
        let u = (x - self.rect[0]) * self.rect[2];
        let v = (y - self.rect[1]) * self.rect[3];
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return SKY_EMPTY_Z;
        }
        let ix = ((u * self.width as f32) as u32).min(self.width - 1) as usize;
        let iy = ((v * self.height as f32) as u32).min(self.height - 1) as usize;
        self.heights[iy * self.width as usize + ix]
    }
}

/// Shared sky-exposure & puddle uniform read by `level.wgsl` (`@group(2) @binding(7)`),
/// `ao.wgsl` (`@group(0) @binding(2)`), and `rain.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RainInfoUniform {
    /// `[min_x, min_y, inv_span_x, inv_span_y]` mapping world XY -> `[0..1]` in `rain_map`.
    pub rect: [f32; 4],
    /// `[rain_strength, puddle_strength, map_size_f32, 0.0]`
    pub params: [f32; 4],
}

impl RainInfoUniform {
    pub const OFF: Self = Self {
        rect: [0.0, 0.0, 0.0, 0.0],
        params: [0.0, 0.0, RAIN_MAP_SIZE as f32, 0.0],
    };
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RainPassUniform {
    view_proj: [[f32; 4]; 4],
    /// xyz = camera eye, w = dt seconds
    eye_dt: [f32; 4],
    /// xyz = camera right, w = elapsed time
    right_time: [f32; 4],
    /// xyz = camera up, w = rain intensity (0..1)
    up_strength: [f32; 4],
    /// xy = steady wind push, z = box half XY, w = box half Z
    wind_box: [f32; 4],
    /// rgb = rain streak tint, a = 1.0 on init/reset
    tint_reset: [f32; 4],
}

pub struct RainSystem {
    pub info_buffer: wgpu::Buffer,
    dummy_map_view: wgpu::TextureView,
    live_map: Option<(wgpu::Texture, wgpu::TextureView)>,
    particles_buf: wgpu::Buffer,
    pass_uniform: wgpu::Buffer,
    render_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,
    render_pipeline_1x: wgpu::RenderPipeline,
    compute_group: wgpu::BindGroup,
    render_group: wgpu::BindGroup,
    last_scene_id: u64,
    initialized: bool,
    active_rain: f32,
    gen: u64,
}

impl RainSystem {
    pub fn new(device: &wgpu::Device, hdr_format: wgpu::TextureFormat) -> Self {
        let info_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain info uniform"),
            size: std::mem::size_of::<RainInfoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_map_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rain sky heightmap dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rain"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rain.wgsl").into()),
        });
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain particles"),
            size: (RAIN_PARTICLE_COUNT as usize * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let pass_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain pass uniform"),
            size: std::mem::size_of::<RainPassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain compute"),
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
            label: Some("rain compute"),
            layout: &compute_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pass_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particles_buf.as_entire_binding() },
            ],
        });
        let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rain compute"),
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rain compute"),
            layout: Some(&compute_pl),
            module: &shader,
            entry_point: Some("cs_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain render"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let render_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rain render"),
            layout: &render_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pass_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: particles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: info_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&dummy_map_view) },
            ],
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rain render"),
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
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let render_pipeline = make_pipe("rain render", SAMPLES);
        let render_pipeline_1x = make_pipe("rain render 1x", 1);

        Self {
            info_buffer,
            dummy_map_view,
            live_map: None,
            particles_buf,
            pass_uniform,
            render_layout,
            compute_pipeline,
            render_pipeline,
            render_pipeline_1x,
            compute_group,
            render_group,
            last_scene_id: 0,
            initialized: false,
            active_rain: 0.0,
            gen: 1,
        }
    }

    pub fn generation(&self) -> u64 {
        self.gen
    }

    pub fn rain_map_view(&self) -> &wgpu::TextureView {
        match self.live_map.as_ref() {
            Some((_, v)) => v,
            None => &self.dummy_map_view,
        }
    }

    fn rebuild_render_group(&mut self, device: &wgpu::Device) {
        let view = match self.live_map.as_ref() {
            Some((_, v)) => v,
            None => &self.dummy_map_view,
        };
        self.render_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rain render"),
            layout: &self.render_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.pass_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.particles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.info_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) },
            ],
        });
    }

    /// Uploads the current level's sky-exposure heightmap once per level load (allocating
    /// the 1024×1024 R32Float map lazily on rainy levels and freeing it on dry levels),
    /// updates `info_buffer` for `level.wgsl` + `ao.wgsl`, and steps the GPU rain sim.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &LevelScene,
        camera: &CameraUniform,
        dt: f32,
        underwater: bool,
    ) {
        let level_preset = scene.rain_preset();
        let preset = if underwater { RainPreset::DRY } else { level_preset };
        let sky_map = scene.sky_height_map();
        let need_live = level_preset.active() && sky_map.is_some();

        let scene_changed = scene.scene_id() != self.last_scene_id;
        if scene_changed {
            self.last_scene_id = scene.scene_id();
            self.initialized = false;
        }
        let mut uploaded = false;
        if need_live && self.live_map.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rain sky heightmap"),
                size: wgpu::Extent3d { width: RAIN_MAP_SIZE, height: RAIN_MAP_SIZE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            self.live_map = Some((tex, view));
            self.rebuild_render_group(device);
            self.gen = self.gen.wrapping_add(1);
            uploaded = true;
        } else if !need_live && self.live_map.is_some() {
            self.live_map = None;
            self.rebuild_render_group(device);
            self.gen = self.gen.wrapping_add(1);
        }

        if (scene_changed || uploaded) && need_live {
            if let (Some(map), Some((tex, _))) = (sky_map, self.live_map.as_ref()) {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&map.heights),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(map.width * 4),
                        rows_per_image: Some(map.height),
                    },
                    wgpu::Extent3d { width: map.width, height: map.height, depth_or_array_layers: 1 },
                );
            }
        }

        let info = match sky_map {
            Some(map) if preset.active() => RainInfoUniform {
                rect: map.rect,
                params: [preset.rain, preset.puddles, map.width as f32, 0.0],
            },
            _ => RainInfoUniform::OFF,
        };
        queue.write_buffer(&self.info_buffer, 0, bytemuck::bytes_of(&info));
        self.active_rain = if sky_map.is_some() { preset.rain } else { 0.0 };

        if self.active_rain <= 0.001 {
            return;
        }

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

        let reset = !self.initialized;
        self.initialized = true;
        // Blend subtle overcast fog tint into cool raindrop specular sheen
        let tint = [
            0.78 + camera.fog_color[0] * 0.32,
            0.84 + camera.fog_color[1] * 0.30,
            0.94 + camera.fog_color[2] * 0.28,
        ];
        let u = RainPassUniform {
            view_proj: camera.view_proj,
            eye_dt: [eye.x, eye.y, eye.z, dt.clamp(0.0, 0.05)],
            right_time: [right.x, right.y, right.z, camera.time[0]],
            up_strength: [up.x, up.y, up.z, self.active_rain],
            wind_box: [
                camera.wind.steady[0] * camera.wind.steady[2],
                camera.wind.steady[1] * camera.wind.steady[2],
                20.0,
                13.0,
            ],
            tint_reset: [tint[0], tint[1], tint[2], if reset { 1.0 } else { 0.0 }],
        };
        queue.write_buffer(&self.pass_uniform, 0, bytemuck::bytes_of(&u));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rain step"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, &self.compute_group, &[]);
        pass.dispatch_workgroups(RAIN_PARTICLE_COUNT.div_ceil(64), 1, 1);
    }

    /// Draws the sky-occluded falling rain streaks and ground-impact splash rings
    /// inside the active `level blended` pass.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, samples: u32) {
        if !self.initialized || self.active_rain <= 0.001 {
            return;
        }
        pass.set_pipeline(if samples == 1 { &self.render_pipeline_1x } else { &self.render_pipeline });
        pass.set_bind_group(0, &self.render_group, &[]);
        pass.draw(0..6, 0..RAIN_PARTICLE_COUNT);
    }

    pub fn vram_bytes(&self) -> u64 {
        let map = if self.live_map.is_some() { RAIN_MAP_SIZE as u64 * RAIN_MAP_SIZE as u64 * 4 } else { 0 };
        map + RAIN_PARTICLE_COUNT as u64 * 32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rain_uniform_layouts_match_wgsl() {
        assert_eq!(std::mem::size_of::<RainInfoUniform>(), 32);
        assert_eq!(std::mem::size_of::<RainPassUniform>(), 144);
    }

    #[test]
    fn moor_60_sky_heightmap_occludes_cave_archway_and_exposes_courtyards() {
        let Some(dir) = r3_data::install::guess() else { return };
        let level = r3_data::level::Level::load(&dir, "moor_60").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(&dir);
        let dummy = || super::super::level::TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let map = scene.sky_height_map.as_ref().expect("moor_60 must build a SkyHeightMap");

        // 1. Inside the cave archway at the user's screenshot camera `(78.9, -111.3, -10.3)`,
        //    the overhead rock arch roof must record sky_z well above the cave floor (~-16.5).
        let cave_sky_z = map.sample_z(78.9, -111.3);
        assert!(
            cave_sky_z > -9.5,
            "cave archway at (78.9, -111.3) must be sheltered by its roof (sky_z={cave_sky_z:.2})"
        );

        // 2. Open cobblestone upper courtyard `(102.0, -98.0, z=-16.6)` must be exposed to the sky.
        let upper_sky_z = map.sample_z(102.0, -98.0);
        assert!(
            (upper_sky_z - (-16.6)).abs() < 1.2,
            "open upper cobblestone courtyard (102, -98) must see open sky at ground level, got sky_z={upper_sky_z:.2}"
        );

        // 3. Open lower cobblestone courtyard `(0.0, -20.0, z=-29.3)` must also be exposed to the sky.
        let lower_sky_z = map.sample_z(0.0, -20.0);
        assert!(
            (lower_sky_z - (-29.3)).abs() < 1.2,
            "open lower cobblestone courtyard (0, -20) must see open sky at ground level, got sky_z={lower_sky_z:.2}"
        );
    }
}
