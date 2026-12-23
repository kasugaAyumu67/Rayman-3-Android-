//! The levels' lights on the GPU (see `lights.rs`): the buffers the level
//! shader reads them from, and the shadow maps of the nearest few.
//!
//! A light's shadow map is six depth faces. What stands still (the level) is
//! drawn into a cache once, when the light gets a slot; every frame the cache
//! is copied and the characters near the light are drawn over the copy, so a
//! character's shadow moves while the level costs nothing per frame.

use std::sync::atomic::{AtomicU64, Ordering};

use egui_wgpu::wgpu;
use bytemuck::Zeroable;
use egui_wgpu::wgpu::util::DeviceExt;
use glam::{Mat4, Vec3};

use super::camera::Frustum;
use super::lights::{self, GpuLight, GridUniform, LevelLights, SlotsUniform, BAKED_SHARE, MAP_SIZE, MAX_SLOTS, STRENGTH};
use super::shadow::WorldShadowPassUniform;
use super::shadow_map::Casters;
use super::{Blend, LevelScene, SHADOW_DEPTH_FORMAT};

/// Shadow maps drawn per frame, at most (each is six passes).
const MAKE_PER_FRAME: usize = 2;
/// How far a character reaches from its centre, for the light it shadows.
const CHARACTER_RADIUS: f32 = 10.0;

static NEXT_SCENE: AtomicU64 = AtomicU64::new(1);

struct Slot {
    light: Option<u32>,
    /// The cache holds the level as this light sees it.
    ready: bool,
    /// True when `live` differs from `cache` (characters were drawn or cache just rebuilt).
    live_dirty: bool,
    /// Fingerprint of the dynamic casters last drawn into `live` (`0` = empty/clean).
    last_casters_hash: u64,
    faces: [Mat4; 6],
}

/// One face of a map: its camera, for the passes that draw into it.
struct Face {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct LightPass {
    /// What the level shader binds (group 3).
    pub layout: wgpu::BindGroupLayout,
    cache: wgpu::Texture,
    live: wgpu::Texture,
    cache_layers: Vec<wgpu::TextureView>,
    live_layers: Vec<wgpu::TextureView>,
    live_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    slots_buffer: wgpu::Buffer,
    faces: Vec<Face>,
    casters: Casters,
    slots: Vec<Slot>,
    /// The scene the slots belong to.
    scene: u64,
    casters_scratch: Vec<usize>,
    visible_scratch: Vec<usize>,
    current_scratch: Vec<Option<u32>>,
}

impl LightPass {
    pub fn new(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
        mover_buf: &wgpu::Buffer,
    ) -> LightPass {
        let vf_entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty, count: None };
        let f_entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let storage = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lights"),
            entries: &[
                vf_entry(0, uniform),
                vf_entry(1, storage),
                vf_entry(2, storage),
                vf_entry(3, storage),
                f_entry(4, uniform),
                f_entry(5, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
                f_entry(6, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            ],
        });
        let layers = (MAX_SLOTS * 6) as u32;
        let make = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: MAP_SIZE, height: MAP_SIZE, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHADOW_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let (cache, live) = (make("light shadow cache"), make("light shadows"));
        let layer_views = |texture: &wgpu::Texture| -> Vec<wgpu::TextureView> {
            (0..layers)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let (cache_layers, live_layers) = (layer_views(&cache), layer_views(&live));
        let live_view = live.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("light shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let slots_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light shadow slots"),
            contents: bytemuck::bytes_of(&SlotsUniform::NONE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let faces = (0..MAX_SLOTS * 6)
            .map(|_| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("light face"),
                    size: std::mem::size_of::<WorldShadowPassUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("light face"),
                    layout: camera_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: mover_buf.as_entire_binding() },
                    ],
                });
                Face { buffer, group }
            })
            .collect();
        let slots = (0..MAX_SLOTS)
            .map(|_| Slot { light: None, ready: false, live_dirty: true, last_casters_hash: u64::MAX, faces: [Mat4::IDENTITY; 6] })
            .collect();
        LightPass {
            layout,
            cache,
            live,
            cache_layers,
            live_layers,
            live_view,
            sampler,
            slots_buffer,
            faces,
            casters: Casters::new(device, camera_layout, material_layout),
            slots,
            scene: 0,
            casters_scratch: Vec::with_capacity(64),
            visible_scratch: Vec::with_capacity(64),
            current_scratch: Vec::with_capacity(MAX_SLOTS),
        }
    }

    /// Draws this frame's shadow maps (for `slots` lights at most) and uploads
    /// which light has which.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &LevelScene,
        eye: Vec3,
        frustum: &Frustum,
        refl_frustum: Option<&Frustum>,
        time: f32,
    ) {
        let wanted = if scene.lights.on { scene.lights.shadow_slots.min(MAX_SLOTS) } else { 0 };
        if self.scene != scene.lights.id {
            self.scene = scene.lights.id;
            for s in &mut self.slots {
                s.light = None;
                s.ready = false;
                s.live_dirty = true;
                s.last_casters_hash = u64::MAX;
            }
        }
        // choose the lights; a slot beyond the wanted count stays empty
        self.current_scratch.clear();
        self.current_scratch.extend(self.slots[..wanted].iter().map(|s| s.light));
        let chosen = if wanted > 0 { scene.lights.cpu.choose_shadowed(eye, &self.current_scratch) } else { Vec::new() };
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let light = chosen.get(i).copied().flatten();
            if slot.light != light {
                *slot = Slot { light, ready: false, live_dirty: true, last_casters_hash: u64::MAX, faces: [Mat4::IDENTITY; 6] };
            }
        }

        // level into the caches of the slots that have none yet
        let mut made = 0;
        for i in 0..self.slots.len() {
            if made >= MAKE_PER_FRAME {
                break;
            }
            let Some(light) = self.slots[i].light.filter(|_| !self.slots[i].ready) else { continue };
            self.draw_level(queue, encoder, scene, i, light, time);
            made += 1;
        }

        // caches to the maps, and the characters over them
        let mut uniform = SlotsUniform::NONE;
        let static_draws = scene.static_draw_count();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let (Some(light), true) = (slot.light, slot.ready) else { continue };
            uniform.slots[i] = [light as f32, 1.0, 0.0, 0.0];
            for (f, m) in slot.faces.iter().enumerate() {
                uniform.faces[i * 6 + f] = m.to_cols_array_2d();
            }
            let l = &scene.lights.cpu.lights[light as usize];
            let (position, far) = (l.position(), l.far());
            // Skip per-frame 6 MB dynamic depth copies + character passes for point lights
            // whose entire sphere of influence sits outside both main and reflection frustums.
            let in_view = frustum.intersects_sphere(position, far)
                || refl_frustum.is_some_and(|rf| rf.intersects_sphere(position, far));
            if !in_view && !slot.live_dirty {
                continue;
            }
            let reach_sq = (far + CHARACTER_RADIUS) * (far + CHARACTER_RADIUS);
            self.casters_scratch.clear();
            let mut casters_hash = 0xcbf29ce484222325u64;
            for d in static_draws..scene.draws.len() {
                let draw = &scene.draws[d];
                if matches!(draw.blend, Blend::Opaque | Blend::Cutout) && draw.center.distance_squared(position) < reach_sq {
                    self.casters_scratch.push(d);
                    let mut mix = |v: u64| {
                        casters_hash ^= v;
                        casters_hash = casters_hash.wrapping_mul(0x100000001b3);
                    };
                    mix(((draw.vertices.start as u64) << 32) | (draw.vertices.end as u64));
                    mix(draw.material as u64);
                    mix(((draw.center.x.to_bits() as u64) << 32) | (draw.center.y.to_bits() as u64));
                    mix(((draw.center.z.to_bits() as u64) << 32) | (draw.lo.x.to_bits() as u64));
                    mix(((draw.lo.y.to_bits() as u64) << 32) | (draw.lo.z.to_bits() as u64));
                    mix(((draw.hi.x.to_bits() as u64) << 32) | (draw.hi.y.to_bits() as u64));
                    mix(draw.hi.z.to_bits() as u64);
                }
            }
            let has_casters = !self.casters_scratch.is_empty() && scene.dynamic_buffer.is_some();
            let fingerprint = if has_casters { casters_hash.max(1) } else { 0 };
            // Skip copying all 6 faces (6 MB/slot) when `live` already matches `cache`
            // with 0 casters, or when every character inside this light's sphere has
            // bit-identical posed bounds/centroid since the previous frame.
            if (!has_casters && !slot.live_dirty) || (has_casters && !slot.live_dirty && slot.last_casters_hash == fingerprint) {
                continue;
            }
            let copy = |texture| wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: (i * 6) as u32 }, aspect: wgpu::TextureAspect::DepthOnly };
            encoder.copy_texture_to_texture(copy(&self.cache), copy(&self.live), wgpu::Extent3d { width: MAP_SIZE, height: MAP_SIZE, depth_or_array_layers: 6 });
            slot.live_dirty = false;
            slot.last_casters_hash = fingerprint;
            let Some(buffer) = scene.dynamic_buffer.as_ref().filter(|_| has_casters) else { continue };
            for (f, m) in slot.faces.iter().enumerate() {
                self.visible_scratch.clear();
                for &d in &self.casters_scratch {
                    let c = scene.draws[d].center;
                    if lights::box_in_view(m, c - Vec3::splat(CHARACTER_RADIUS), c + Vec3::splat(CHARACTER_RADIUS)) {
                        self.visible_scratch.push(d);
                    }
                }
                if self.visible_scratch.is_empty() {
                    continue;
                }
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("light shadow characters"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.live_layers[i * 6 + f],
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.faces[i * 6 + f].group, &[]);
                pass.set_vertex_buffer(0, buffer.slice(..));
                let mut current = None;
                let mut current_mat = None;
                for &d in &self.visible_scratch {
                    let draw = &scene.draws[d];
                    let cutout = draw.blend == Blend::Cutout;
                    if current != Some(cutout) {
                        pass.set_pipeline(self.casters.pipeline(cutout));
                        current = Some(cutout);
                    }
                    if current_mat != Some(draw.material) {
                        pass.set_bind_group(1, scene.materials[draw.material].bind_group(time), &[]);
                        current_mat = Some(draw.material);
                    }
                    pass.draw(draw.vertices.clone(), 0..1);
                }
            }
        }
        scene.fill_dynamic_lights(&mut uniform.dyn_pos_radius, &mut uniform.dyn_color_intensity);
        queue.write_buffer(&self.slots_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// Draws the level as `light` sees it into the cache of slot `i`.
    fn draw_level(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, scene: &LevelScene, i: usize, light: u32, time: f32) {
        let l = &scene.lights.cpu.lights[light as usize];
        let (position, far) = (l.position(), l.far());
        let faces = lights::face_matrices(position, far);
        let static_draws = &scene.draws[..scene.static_draw_count()];
        // what can cast: opaque and cut-out parts inside the light's reach
        let near: Vec<&super::level::GpuDraw> = static_draws
            .iter()
            .filter(|d| matches!(d.blend, Blend::Opaque | Blend::Cutout) && lights::box_touches_sphere(d.lo, d.hi, position, far))
            .collect();
        for (f, m) in faces.iter().enumerate() {
            let face = &self.faces[i * 6 + f];
            queue.write_buffer(&face.buffer, 0, bytemuck::bytes_of(&WorldShadowPassUniform { view_proj: m.to_cols_array_2d(), params: [0.0; 4] }));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("light shadow level"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.cache_layers[i * 6 + f],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &face.group, &[]);
            pass.set_vertex_buffer(0, scene.vertex_buffer.slice(..));
            let mut current = None;
            let mut current_mat = None;
            for d in near.iter().filter(|d| lights::box_in_view(m, d.lo, d.hi)) {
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
        self.slots[i].faces = faces;
        self.slots[i].ready = true;
        self.slots[i].live_dirty = true;
        self.slots[i].last_casters_hash = u64::MAX;
    }

    pub fn vram_bytes(&self) -> u64 {
        let layers = (MAX_SLOTS * 6) as u64;
        // cache + live Depth16Unorm shadow textures (2 bytes/texel)
        2 * MAP_SIZE as u64 * MAP_SIZE as u64 * layers * 2
    }
}

/// A level's lights on the GPU.
pub struct SceneLights {
    /// Tells scenes apart: the slots' maps belong to one scene.
    pub id: u64,
    /// The lights (the grid itself lives on the GPU only).
    pub cpu: LevelLights,
    grid_buffer: wgpu::Buffer,
    origin_cell: [f32; 4],
    dims: [u32; 4],
    /// The lights shine on the level (a setting).
    pub on: bool,
    /// How many lights get shadows (a setting), up to [`MAX_SLOTS`].
    pub shadow_slots: usize,
    /// What the shader reads (group 3).
    pub bind_group: wgpu::BindGroup,
}

impl SceneLights {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, pass: &LightPass, mut cpu: LevelLights) -> SceneLights {
        let grid = std::mem::take(&mut cpu.grid);
        // a buffer can't be empty: a dummy entry the grid never points to
        let lights: Vec<GpuLight> = if cpu.lights.is_empty() { vec![GpuLight::zeroed()] } else { cpu.lights.clone() };
        let cells: Vec<[u32; 2]> = if grid.cells.is_empty() { vec![[0, 0]] } else { grid.cells.clone() };
        let indices: Vec<u32> = if grid.indices.is_empty() { vec![0] } else { grid.indices.clone() };
        let storage = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE })
        };
        let lights_buffer = storage("point lights", bytemuck::cast_slice(&lights));
        let cells_buffer = storage("light cells", bytemuck::cast_slice(&cells));
        let indices_buffer = storage("light indices", bytemuck::cast_slice(&indices));
        let origin_cell = if grid.cells.is_empty() { [0.0, 0.0, 0.0, 1.0] } else { [grid.origin.x, grid.origin.y, grid.origin.z, grid.cell] };
        let dims = [grid.dims[0], grid.dims[1], grid.dims[2], 0];
        let grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light grid"),
            size: std::mem::size_of::<GridUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lights"),
            layout: &pass.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lights_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cells_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: indices_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pass.slots_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&pass.live_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&pass.sampler) },
            ],
        });
        let s = &cpu.stats;
        log::info!(
            "lights: {} point lights ({} left out for reaching very far), grid of {} cells with {} entries (fullest cell {}, {} cut)",
            s.lights,
            s.too_far,
            s.cells,
            s.entries,
            s.fullest_cell,
            s.cut
        );
        let scene = SceneLights { id: NEXT_SCENE.fetch_add(1, Ordering::Relaxed), cpu, grid_buffer, origin_cell, dims, on: true, shadow_slots: MAX_SLOTS, bind_group };
        scene.write(queue);
        scene
    }

    /// Switches the lights on or off, and sets how many cast shadows.
    pub fn set(&mut self, queue: &wgpu::Queue, on: bool, shadow_slots: usize) {
        if (self.on, self.shadow_slots) != (on, shadow_slots) {
            self.on = on;
            self.shadow_slots = shadow_slots;
            self.write(queue);
        }
    }

    fn write(&self, queue: &wgpu::Queue) {
        let look = if self.on && !self.cpu.lights.is_empty() { [STRENGTH, BAKED_SHARE, 0.0, 0.0] } else { [0.0, 1.0, 0.0, 0.0] };
        queue.write_buffer(&self.grid_buffer, 0, bytemuck::bytes_of(&GridUniform { origin_cell: self.origin_cell, dims: self.dims, look }));
    }
}
