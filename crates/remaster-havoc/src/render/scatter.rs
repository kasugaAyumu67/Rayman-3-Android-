//! Material-driven procedural 3D surface scatter (`scatter.wgsl`).
//!
//! Deterministically populates opaque static level surfaces at load time with
//! GPU-instanced stylized 3D micro-props (grass/fern tufts, embedded pebble &
//! rock clusters, fairy-forest mushroom clusters, and crystal/ice shards)
//! harmonized to each host triangle's sampled texture albedo and baked lighting.
//!
//! Renders inside the existing `level opaque` MSAA pass with sector culling,
//! distance fade, directional shadows, point lighting, SSAO grounding, and wind
//! sway — zero per-level hand placement and zero Classic-mode overhead.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt;
use glam::{Vec2, Vec3};
use r3_data::level::geometry::Wrap;
use r3_data::level::scene::NodeId;

use super::camera::Frustum;
use super::environment::VisibleSectors;
use super::level::{blend_of, LevelScene, LevelSceneData};
use super::texture::TextureData;
use super::{Blend, DEPTH_FORMAT, SAMPLES};

/// Maximum total 3D scatter instances per level (keeps VRAM < 1.5 MB and frame time < 0.25 ms).
const MAX_SCATTER_INSTANCES: usize = 20_000;

/// Minimum spatial spacing cell size (game units) preventing overlapping rock/mushroom/crystal clumps.
const CELL_SIZE: f32 = 0.62;
/// Tighter organic cluster spacing for 3D grass tufts so blades naturally bunch
/// into irregular meadow drifts rather than locking onto a uniform grid.
const GRASS_CELL_SIZE: f32 = 0.13;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScatterKind {
    GrassTuft = 0,
    RockCluster = 1,
    MushroomCluster = 2,
    CrystalCluster = 3,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterVertex {
    position: [f32; 3],
    normal: [f32; 3],
    /// `[tip_mix, root_ao, wind_flex, crystal_sheen]`
    props: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterInstance {
    pub pos_scale: [f32; 4],
    pub up_yaw: [f32; 4],
    pub base_color: [f32; 4],
    pub tip_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterUniform {
    /// xyz = Rayman world position, w = helicopter downdraft intensity (0..1)
    pub player: [f32; 4],
    /// xyz = Rayman world velocity (u/s), w = 1.0 when player is active
    pub player_vel: [f32; 4],
    /// Up to 4 secondary grass pushers (flying fist, Globox, Hoodlums, plums):
    /// xyz = world position, w = influence radius (<= 0.0 inactive)
    pub movers: [[f32; 4]; 4],
}

impl Default for ScatterUniform {
    fn default() -> Self {
        Self { player: [0.0; 4], player_vel: [0.0; 4], movers: [[0.0; 4]; 4] }
    }
}

/// One contiguous range of instances sharing an archetype and owning sector.
pub struct ScatterBatch {
    pub kind: ScatterKind,
    pub sector: Option<NodeId>,
    pub instances: Range<u32>,
    pub lo: Vec3,
    pub hi: Vec3,
}

pub struct ScatterPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_1x: wgpu::RenderPipeline,
    mesh_buf: wgpu::Buffer,
    mesh_ranges: [Range<u32>; 4],
    uniform_buf: wgpu::Buffer,
    uniform_group: wgpu::BindGroup,
}

impl ScatterPass {
    pub fn new(
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        camera_layout: &wgpu::BindGroupLayout,
        shadow_receive_layout: &wgpu::BindGroupLayout,
        lights_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scatter.wgsl").into()),
        });
        let scatter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter interaction"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter"),
            bind_group_layouts: &[
                Some(camera_layout),
                Some(shadow_receive_layout),
                Some(lights_layout),
                Some(&scatter_layout),
            ],
            immediate_size: 0,
        });
        let vert_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
        ];
        let inst_attrs = wgpu::vertex_attr_array![
            3 => Float32x4,
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
        ];
        let make_pipe = |label, samples| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<ScatterVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &vert_attrs,
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<ScatterInstance>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &inst_attrs,
                        }),
                    ],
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
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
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
        let pipeline = make_pipe("scatter", SAMPLES);
        let pipeline_1x = make_pipe("scatter 1x", 1);

        let (mesh_verts, mesh_ranges) = build_archetype_meshes();
        let mesh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter archetype meshes"),
            contents: bytemuck::cast_slice(&mesh_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter interaction"),
            contents: bytemuck::bytes_of(&ScatterUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scatter interaction"),
            layout: &scatter_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() }],
        });

        Self { pipeline, pipeline_1x, mesh_buf, mesh_ranges, uniform_buf, uniform_group }
    }

    /// Uploads Rayman's live position, velocity, helicopter downdraft, and nearby
    /// moving characters / flying fists for interactive 3D grass bending.
    pub fn prepare(&self, queue: &wgpu::Queue, scene: &LevelScene, eye: Vec3) {
        if !scene.modern() || scene.scatter_batches.is_empty() {
            return;
        }
        let u = scene.scatter_interaction(eye);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Draws all visible nearby frustum-culled 3D scatter batches inside the active opaque pass.
    #[allow(clippy::too_many_arguments)]
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        shadow_group: &'a wgpu::BindGroup,
        scene: &'a LevelScene,
        eye: Vec3,
        vis: Option<&VisibleSectors>,
        frustum: &Frustum,
        samples: u32,
        dist_scale: f32,
    ) {
        if !scene.modern() || scene.scatter_batches.is_empty() {
            return;
        }
        let Some(inst_buf) = scene.scatter_buffer.as_ref() else { return };
        let pad = Vec3::splat(0.6);
        let max_dist = 54.0 * dist_scale.clamp(0.35, 1.5);
        let max_dist_sq = max_dist * max_dist;

        let mut bound = false;
        for b in &scene.scatter_batches {
            if b.instances.is_empty() {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, b.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            if eye.clamp(b.lo, b.hi).distance_squared(eye) > max_dist_sq {
                continue;
            }
            if !frustum.intersects_aabb(b.lo - pad, b.hi + pad) {
                continue;
            }
            if !bound {
                pass.set_pipeline(if samples == 1 { &self.pipeline_1x } else { &self.pipeline });
                pass.set_bind_group(1, shadow_group, &[]);
                pass.set_bind_group(2, &scene.lights.bind_group, &[]);
                pass.set_bind_group(3, &self.uniform_group, &[]);
                pass.set_vertex_buffer(0, self.mesh_buf.slice(..));
                pass.set_vertex_buffer(1, inst_buf.slice(..));
                bound = true;
            }
            let mesh_range = self.mesh_ranges[b.kind as usize].clone();
            pass.draw(mesh_range, b.instances.clone());
        }
    }
}

// ---- Procedural 3D archetype geometry builders -----------------------------

fn push_tri(out: &mut Vec<ScatterVertex>, a: Vec3, b: Vec3, c: Vec3, pa: [f32; 4], pb: [f32; 4], pc: [f32; 4]) {
    let n = (b - a).cross(c - a).normalize_or(Vec3::Z).to_array();
    out.push(ScatterVertex { position: a.into(), normal: n, props: pa });
    out.push(ScatterVertex { position: b.into(), normal: n, props: pb });
    out.push(ScatterVertex { position: c.into(), normal: n, props: pc });
}

fn push_smooth_tri(
    out: &mut Vec<ScatterVertex>,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    pa: [f32; 4],
    pb: [f32; 4],
    pc: [f32; 4],
) {
    out.push(ScatterVertex { position: a.into(), normal: na.normalize_or(Vec3::Z).into(), props: pa });
    out.push(ScatterVertex { position: b.into(), normal: nb.normalize_or(Vec3::Z).into(), props: pb });
    out.push(ScatterVertex { position: c.into(), normal: nc.normalize_or(Vec3::Z).into(), props: pc });
}

/// Archetype 0: 9-blade stylized arching grass / meadow tuft with multi-tier heights
/// and embedded root (replaces tall blurry parallax slices with crisp real 3D geometry).
fn build_grass_tuft(out: &mut Vec<ScatterVertex>) {
    let blades = [
        (0.00f32, 0.52f32, 0.30f32, 0.056f32),
        (0.72, 0.64, 0.38, 0.062),
        (1.42, 0.46, 0.26, 0.052),
        (2.14, 0.58, 0.35, 0.058),
        (2.85, 0.44, 0.25, 0.050),
        (3.56, 0.62, 0.37, 0.060),
        (4.28, 0.48, 0.27, 0.052),
        (4.98, 0.56, 0.33, 0.056),
        (5.68, 0.42, 0.22, 0.048),
    ];
    for (ang, height, reach, half_w) in blades {
        let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
        let side = Vec3::new(-ang.sin(), ang.cos(), 0.0);
        let root_off = dir * 0.03;

        let b_l = root_off - side * half_w - Vec3::Z * 0.07;
        let b_r = root_off + side * half_w - Vec3::Z * 0.07;
        let m_l = root_off + dir * (reach * 0.42) - side * (half_w * 0.65) + Vec3::Z * (height * 0.55);
        let m_r = root_off + dir * (reach * 0.42) + side * (half_w * 0.65) + Vec3::Z * (height * 0.55);
        let tip = root_off + dir * reach + Vec3::Z * height;

        let n_base = (dir * 0.35 + Vec3::Z * 0.93).normalize();
        let n_mid = (dir * 0.55 + Vec3::Z * 0.83).normalize();
        let n_tip = (dir * 0.25 + Vec3::Z * 0.96).normalize();

        let p_base = [0.0, 0.52, 0.0, 0.0];
        let p_mid = [0.48, 0.86, 0.45, 0.0];
        let p_tip = [1.0, 1.0, 1.0, 0.0];

        push_smooth_tri(out, b_l, b_r, m_r, n_base, n_base, n_mid, p_base, p_base, p_mid);
        push_smooth_tri(out, b_l, m_r, m_l, n_base, n_mid, n_mid, p_base, p_mid, p_mid);
        push_smooth_tri(out, m_l, m_r, tip, n_mid, n_mid, n_tip, p_mid, p_mid, p_tip);
    }
}

/// Helper: stylized beveled stone/pebble dome embedded slightly below `z = 0`.
fn push_pebble(out: &mut Vec<ScatterVertex>, offset: Vec3, radii: Vec3, yaw: f32, sides: usize) {
    let c = yaw.cos();
    let s = yaw.sin();
    let rot = |v: Vec3| Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
    let ring = |z_frac: f32, r_scale: f32, phase: f32| -> Vec<Vec3> {
        (0..sides)
            .map(|i| {
                let a = (i as f32 / sides as f32) * std::f32::consts::TAU + phase;
                let jitter = 0.88 + 0.18 * ((i as f32 * 2.3 + phase * 3.0).sin());
                let p = Vec3::new(a.cos() * radii.x * r_scale * jitter, a.sin() * radii.y * r_scale * jitter, z_frac * radii.z);
                offset + rot(p)
            })
            .collect()
    };

    let bot = ring(-0.35, 0.98, 0.0);
    let mid = ring(0.45, 0.82, 0.28);
    let top = offset + rot(Vec3::new(0.08 * radii.x, -0.05 * radii.y, radii.z));

    let p_bot = [0.0, 0.56, 0.0, 0.0];
    let p_mid = [0.45, 0.88, 0.0, 0.0];
    let p_top = [0.95, 1.0, 0.0, 0.0];

    for i in 0..sides {
        let j = (i + 1) % sides;
        push_tri(out, bot[i], bot[j], mid[j], p_bot, p_bot, p_mid);
        push_tri(out, bot[i], mid[j], mid[i], p_bot, p_mid, p_mid);
        push_tri(out, mid[i], mid[j], top, p_mid, p_mid, p_top);
    }
}

/// Archetype 1: 3-stone embedded pebble / rock cluster.
fn build_rock_cluster(out: &mut Vec<ScatterVertex>) {
    push_pebble(out, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.32, 0.25, 0.20), 0.2, 6);
    push_pebble(out, Vec3::new(0.28, 0.14, -0.01), Vec3::new(0.18, 0.15, 0.12), 1.4, 5);
    push_pebble(out, Vec3::new(-0.22, 0.19, -0.01), Vec3::new(0.14, 0.12, 0.10), 2.7, 5);
}

/// Helper: single stylized Rayman 3 forest toadstool (tapered stem + domed cap).
fn push_mushroom(out: &mut Vec<ScatterVertex>, base: Vec3, stem_h: f32, cap_r: f32, cap_h: f32, lean: Vec2) {
    let sides = 6usize;
    let stem_r0 = cap_r * 0.34;
    let stem_r1 = cap_r * 0.24;
    let stem_top = base + Vec3::new(lean.x, lean.y, stem_h);

    let ring = |center: Vec3, r: f32| -> Vec<Vec3> {
        (0..sides)
            .map(|i| {
                let a = (i as f32 / sides as f32) * std::f32::consts::TAU;
                center + Vec3::new(a.cos() * r, a.sin() * r, 0.0)
            })
            .collect()
    };

    let sb = ring(base - Vec3::Z * 0.05, stem_r0);
    let st = ring(stem_top, stem_r1);
    let cr = ring(stem_top - Vec3::Z * (cap_h * 0.15), cap_r);
    let cm = ring(stem_top + Vec3::Z * (cap_h * 0.55), cap_r * 0.62);
    let ct = stem_top + Vec3::Z * cap_h;

    let p_stem_b = [0.0, 0.58, 0.0, 0.0];
    let p_stem_t = [0.10, 0.85, 0.08, 0.0];
    let p_cap_rim = [0.82, 0.82, 0.12, 0.0];
    let p_cap_mid = [0.95, 0.96, 0.14, 0.0];
    let p_cap_top = [1.0, 1.0, 0.15, 0.0];

    for i in 0..sides {
        let j = (i + 1) % sides;
        // Stem
        push_tri(out, sb[i], sb[j], st[j], p_stem_b, p_stem_b, p_stem_t);
        push_tri(out, sb[i], st[j], st[i], p_stem_b, p_stem_t, p_stem_t);
        // Cap underside gills
        push_tri(out, st[i], cr[j], cr[i], p_stem_t, p_stem_b, p_stem_b);
        push_tri(out, st[i], st[j], cr[j], p_stem_t, p_stem_t, p_stem_b);
        // Cap dome
        push_tri(out, cr[i], cr[j], cm[j], p_cap_rim, p_cap_rim, p_cap_mid);
        push_tri(out, cr[i], cm[j], cm[i], p_cap_rim, p_cap_mid, p_cap_mid);
        push_tri(out, cm[i], cm[j], ct, p_cap_mid, p_cap_mid, p_cap_top);
    }
}

/// Archetype 2: 3-toadstool whimsical forest mushroom cluster.
fn build_mushroom_cluster(out: &mut Vec<ScatterVertex>) {
    push_mushroom(out, Vec3::new(0.0, 0.0, 0.0), 0.24, 0.15, 0.11, Vec2::new(0.03, 0.01));
    push_mushroom(out, Vec3::new(0.14, -0.07, 0.0), 0.16, 0.10, 0.075, Vec2::new(0.04, -0.02));
    push_mushroom(out, Vec3::new(-0.11, 0.09, 0.0), 0.12, 0.075, 0.06, Vec2::new(-0.03, 0.02));
}

/// Helper: hexagonal faceted crystal / ice spire embedded below `z = 0`.
fn push_crystal_spire(out: &mut Vec<ScatterVertex>, offset: Vec3, radius: f32, height: f32, tilt: Vec2) {
    let sides = 5usize;
    let axis = Vec3::new(tilt.x, tilt.y, 1.0).normalize();
    let ref_v = if axis.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let t = ref_v.cross(axis).normalize();
    let b = axis.cross(t);

    let ring = |h: f32, r: f32| -> Vec<Vec3> {
        let c = offset + axis * h;
        (0..sides)
            .map(|i| {
                let a = (i as f32 / sides as f32) * std::f32::consts::TAU;
                c + (t * a.cos() + b * a.sin()) * r
            })
            .collect()
    };

    let base = ring(-0.07, radius * 1.08);
    let shoulder = ring(height * 0.72, radius * 0.78);
    let tip = offset + axis * height;

    let p_base = [0.0, 0.62, 0.0, 1.0];
    let p_mid = [0.55, 0.92, 0.0, 1.0];
    let p_tip = [1.0, 1.0, 0.0, 1.0];

    for i in 0..sides {
        let j = (i + 1) % sides;
        push_tri(out, base[i], base[j], shoulder[j], p_base, p_base, p_mid);
        push_tri(out, base[i], shoulder[j], shoulder[i], p_base, p_mid, p_mid);
        push_tri(out, shoulder[i], shoulder[j], tip, p_mid, p_mid, p_tip);
    }
}

/// Archetype 3: 3-point faceted crystal / ice shard cluster.
fn build_crystal_cluster(out: &mut Vec<ScatterVertex>) {
    push_crystal_spire(out, Vec3::new(0.0, 0.0, 0.0), 0.085, 0.42, Vec2::new(0.10, -0.06));
    push_crystal_spire(out, Vec3::new(0.08, 0.05, 0.0), 0.062, 0.28, Vec2::new(0.38, 0.22));
    push_crystal_spire(out, Vec3::new(-0.07, 0.06, 0.0), 0.055, 0.24, Vec2::new(-0.34, 0.28));
}

fn build_archetype_meshes() -> (Vec<ScatterVertex>, [Range<u32>; 4]) {
    let mut verts = Vec::with_capacity(512);
    let s0 = verts.len() as u32;
    build_grass_tuft(&mut verts);
    let e0 = verts.len() as u32;

    let s1 = verts.len() as u32;
    build_rock_cluster(&mut verts);
    let e1 = verts.len() as u32;

    let s2 = verts.len() as u32;
    build_mushroom_cluster(&mut verts);
    let e2 = verts.len() as u32;

    let s3 = verts.len() as u32;
    build_crystal_cluster(&mut verts);
    let e3 = verts.len() as u32;

    (verts, [s0..e0, s1..e1, s2..e2, s3..e3])
}

// ---- Deterministic material-driven scatter placement -----------------------

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_f32(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn smooth_noise2(x: f32, y: f32, salt: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let h = |gx: i32, gy: i32| {
        hash_f32(
            (gx as u32).wrapping_mul(374_761_393)
                ^ (gy as u32).wrapping_mul(668_265_263)
                ^ salt,
        )
    };
    let a = h(ix, iy);
    let b = h(ix + 1, iy);
    let c = h(ix, iy + 1);
    let d = h(ix + 1, iy + 1);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

/// Domain-warped multi-octave rotated world-space meadow clump field (`0..1`) so
/// 3D grass tufts form wild, organic drifts and natural mossy clearings with zero
/// regular lattice periodicity.
fn meadow_clump(x: f32, y: f32) -> f32 {
    // Low-frequency rotated domain warp breaks up any residual grid structure.
    let w1x = x * 0.9397 - y * 0.3420;
    let w1y = x * 0.3420 + y * 0.9397;
    let wx = (smooth_noise2(w1x * 0.15 + 4.3, w1y * 0.15 - 8.1, 0x3a91_c4e5) - 0.5) * 3.4;
    let wy = (smooth_noise2(w1x * 0.15 - 11.2, w1y * 0.15 + 6.7, 0x7c2e_91b3) - 0.5) * 3.4;
    let px = x + wx;
    let py = y + wy;
    // Two irrational rotations eliminate any axis-aligned noise rows
    let r1x = px * 0.8746 - py * 0.4848;
    let r1y = px * 0.4848 + py * 0.8746;
    let r2x = px * 0.2924 - py * 0.9563;
    let r2y = px * 0.9563 + py * 0.2924;
    let macro_n = smooth_noise2(r1x * 0.22 + 3.7, r1y * 0.22 + 9.1, 0x51a7_33c1);
    let mid_n = smooth_noise2(r2x * 0.59 + 17.3, r2y * 0.59 - 5.4, 0x9b31_e827);
    let raw = macro_n * 0.68 + mid_n * 0.32;
    // Contrast-stretch the narrow average (`~0.24..0.76`) to full `0..1` so meadows
    // clearly alternate between open mossy clearings and dense wild clumps.
    let t = ((raw - 0.26) / 0.48).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Samples a true Poisson count with mean `lambda` (capped at `max_n`), so uniform
/// subdivided terrain triangles naturally receive `0, 1, 2, 3, ...` tufts instead of
/// a stratified 0-or-1 grid.
fn sample_poisson(lambda: f32, max_n: u32, mut seed: u32) -> u32 {
    if lambda <= 1e-4 || max_n == 0 {
        return 0;
    }
    let l = (-lambda.min(12.0)).exp();
    let mut k = 0u32;
    let mut p = 1.0f32;
    while k < max_n {
        seed = hash_u32(seed.wrapping_add(0x9e37_79b9));
        let u = hash_f32(seed).max(1e-6);
        p *= u;
        if p <= l {
            break;
        }
        k += 1;
    }
    k
}

fn sample_tex_rgb(tex: &TextureData, uv: Vec2, wrap: Wrap) -> Vec3 {
    let Some(bytes) = tex.mips.first() else { return Vec3::ONE };
    if tex.width == 0 || tex.height == 0 || bytes.len() < (tex.width * tex.height * 4) as usize {
        return Vec3::ONE;
    }
    let wrap_c = |c: f32, rep: bool, mir: bool| -> f32 {
        if mir {
            let t = c.rem_euclid(2.0);
            if t <= 1.0 { t } else { 2.0 - t }
        } else if rep {
            c.rem_euclid(1.0)
        } else {
            c.clamp(0.0, 1.0)
        }
    };
    let u = wrap_c(uv.x, wrap.repeat_u, wrap.mirror_u);
    let v = wrap_c(uv.y, wrap.repeat_v, wrap.mirror_v);
    let x = ((u * tex.width as f32) as u32).min(tex.width - 1) as usize;
    let y = ((v * tex.height as f32) as u32).min(tex.height - 1) as usize;
    let off = (y * tex.width as usize + x) * 4;
    Vec3::new(bytes[off] as f32 / 255.0, bytes[off + 1] as f32 / 255.0, bytes[off + 2] as f32 / 255.0)
}

#[derive(Clone, Copy)]
struct ScatterRule {
    kind: ScatterKind,
    /// Expected instances per square game unit.
    density: f32,
    min_scale: f32,
    max_scale: f32,
    /// Minimum normal.z (or negative max normal.z when `ceiling == true`).
    min_nz: f32,
    ceiling: bool,
}

fn scatter_rules_for(path: &str, is_shell_grass: bool) -> [Option<ScatterRule>; 2] {
    let p = path.to_ascii_lowercase();
    let file = p.rsplit('/').next().unwrap_or(&p);
    if p.is_empty()
        || file.contains("metal")
        || file.contains("steel")
        || file.contains("chrome")
        || file.contains("grille")
        || file.contains("bois")
        || file.contains("plank")
        || file.contains("planche")
        || file.contains("carpet")
        || file.contains("tapis")
        || file.contains("cloth")
        || file.contains("brick")
        || file.contains("brik")
        || file.contains("tile")
        || file.contains("carrel")
        || file.contains("dalle")
        || file.contains("sky")
        || file.contains("ciel")
        || file.contains("fond")
        || file.contains("water")
        || file.contains("eau")
        || file.contains("lava")
        || file.contains("mirror")
        || file.contains("vitrail")
        || file.contains("glass")
        || file.contains("tent")
        || file.contains("door")
        || file.contains("porte")
        || file.contains("pont")
        || file.contains("bridge")
    {
        return [None, None];
    }

    // Lush meadow / grass / moss: arching 3D grass tufts + occasional whimsical mushrooms.
    if is_shell_grass || file.contains("grass") || file.contains("herbe") || file.contains("moss") || file.contains("mousse") {
        let mush_density = if file.contains("moss") || file.contains("mousse") || p.contains("marais") || file.contains("swamp") {
            0.032
        } else {
            0.018
        };
        return [
            Some(ScatterRule {
                kind: ScatterKind::GrassTuft,
                density: 0.72,
                min_scale: 0.38,
                max_scale: 1.38,
                min_nz: 0.68,
                ceiling: false,
            }),
            Some(ScatterRule {
                kind: ScatterKind::MushroomCluster,
                density: mush_density,
                min_scale: 0.72,
                max_scale: 1.32,
                min_nz: 0.78,
                ceiling: false,
            }),
        ];
    }

    // Ice / snow / crystal caves: sparkling 3D crystal/ice shards (floors & ceilings).
    if file.contains("ice") || file.contains("glace") || file.contains("cristal") || file.contains("crystal") {
        return [
            Some(ScatterRule {
                kind: ScatterKind::CrystalCluster,
                density: 0.055,
                min_scale: 0.78,
                max_scale: 1.55,
                min_nz: 0.60,
                ceiling: false,
            }),
            Some(ScatterRule {
                kind: ScatterKind::CrystalCluster,
                density: 0.045,
                min_scale: 0.85,
                max_scale: 1.75,
                min_nz: 0.76,
                ceiling: true,
            }),
        ];
    }

    // Dirt / mud / swamp earth / outdoor forest floors & paths: embedded pebble clusters + sparse mushrooms/tufts.
    if file.contains("terre")
        || file.contains("dirt")
        || file.contains("mud")
        || file.contains("boue")
        || file.contains("path")
        || file.contains("chemin")
        || file.contains("sol")
        || file.contains("ground")
        || (file.contains("floor") && (p.starts_with("wood/") || p.starts_with("marais") || p.starts_with("lande") || p.starts_with("knagrott")))
    {
        let secondary = if file.contains("mud") || file.contains("boue") || p.starts_with("marais") {
            Some(ScatterRule {
                kind: ScatterKind::MushroomCluster,
                density: 0.012,
                min_scale: 0.68,
                max_scale: 1.18,
                min_nz: 0.80,
                ceiling: false,
            })
        } else {
            None
        };
        return [
            Some(ScatterRule {
                kind: ScatterKind::RockCluster,
                density: 0.068,
                min_scale: 0.70,
                max_scale: 1.40,
                min_nz: 0.68,
                ceiling: false,
            }),
            secondary,
        ];
    }

    // Rock / stone / cliff / cave / sand / snow: embedded rock/pebble clusters (+ sparse cave crystals).
    if file.contains("rock")
        || file.contains("roc")
        || file.contains("stone")
        || file.contains("pier")
        || file.contains("cliff")
        || file.contains("falaise")
        || file.contains("cave")
        || file.contains("grot")
        || file.contains("sand")
        || file.contains("sable")
        || file.contains("snow")
        || file.contains("neige")
        || p.starts_with("knagrott/")
    {
        let cave_crystals = if file.contains("cave") || file.contains("grot") || p.starts_with("knagrott/") {
            Some(ScatterRule {
                kind: ScatterKind::CrystalCluster,
                density: 0.022,
                min_scale: 0.75,
                max_scale: 1.40,
                min_nz: 0.66,
                ceiling: false,
            })
        } else {
            None
        };
        return [
            Some(ScatterRule {
                kind: ScatterKind::RockCluster,
                density: 0.062,
                min_scale: 0.72,
                max_scale: 1.45,
                min_nz: 0.66,
                ceiling: false,
            }),
            cave_crystals,
        ];
    }

    [None, None]
}

/// Builds GPU-instanced 3D surface scatter batches from static level geometry.
pub fn build_scatter_batches(device: &wgpu::Device, data: &LevelSceneData) -> (Option<wgpu::Buffer>, Vec<ScatterBatch>) {
    let mut occupied: HashSet<[i32; 3]> = HashSet::with_capacity(4096);
    let mut grass_occupied: HashSet<[i32; 3]> = HashSet::with_capacity(8192);
    let mut grouped: HashMap<(ScatterKind, Option<NodeId>), Vec<ScatterInstance>> = HashMap::new();
    let mut total_count = 0usize;

    for (di, d) in data.draws.iter().enumerate() {
        if total_count >= MAX_SCATTER_INSTANCES {
            break;
        }
        if d.initially_hidden || d.is_flame || d.is_cauldron_legacy || d.modern_only || d.reflection_only {
            continue;
        }
        if data.world.as_ref().is_some_and(|w| w.spo_for_node(d.node).is_some()) {
            continue;
        }
        let mat = &data.materials[d.material];
        if mat.glitch_wall || mat.foliage().is_some() || mat.cloth().is_some() || blend_of(mat, &data.textures, true) != Blend::Opaque {
            continue;
        }
        if mat.shell().is_some_and(|s| s.velvet) {
            continue;
        }
        let Some(layer0) = mat.layers.first() else { continue };
        let tex = &data.textures[layer0.texture];
        let rules = scatter_rules_for(&tex.path, mat.shell().is_some_and(|s| !s.velvet));
        if rules[0].is_none() && rules[1].is_none() {
            continue;
        }

        // Sample the refined Modern geometry so scatter sits flush on curved/displaced terrain!
        let range = d.modern_vertices.as_ref().unwrap_or(&d.vertices);
        let verts = &data.vertices[range.start as usize..range.end as usize];

        for (ti, tri) in verts.chunks_exact(3).enumerate() {
            if total_count >= MAX_SCATTER_INSTANCES {
                break;
            }
            let p0 = Vec3::from(tri[0].position);
            let p1 = Vec3::from(tri[1].position);
            let p2 = Vec3::from(tri[2].position);
            let cross = (p1 - p0).cross(p2 - p0);
            let area = cross.length() * 0.5;
            if area < 0.35 || area > 220.0 {
                continue;
            }
            let face_n = cross / (area * 2.0);
            let tri_seed = hash_u32((di as u32).wrapping_mul(73_856_093) ^ (ti as u32).wrapping_mul(19_349_663));

            for (ri, rule_opt) in rules.iter().enumerate() {
                let Some(rule) = rule_opt else { continue };
                let align_ok = if rule.ceiling { -face_n.z >= rule.min_nz } else { face_n.z >= rule.min_nz };
                if !align_ok {
                    continue;
                }

                let expected = area * rule.density;
                let max_per_tri = if rule.kind == ScatterKind::GrassTuft { 20 } else { 6 };
                let count = if rule.kind == ScatterKind::GrassTuft {
                    // True Poisson count (0, 1, 2, 3, ...) so uniform subdivided
                    // terrain triangles never lock into a 1-per-tile stratified grid.
                    let tri_center = (p0 + p1 + p2) * (1.0 / 3.0);
                    let tri_clump = meadow_clump(tri_center.x, tri_center.y);
                    // Amplify dense clumps and thin bare clearings into organic drifts.
                    let local_lambda = expected * (0.15 + 1.85 * tri_clump);
                    sample_poisson(local_lambda, max_per_tri, tri_seed ^ (ri as u32 + 1).wrapping_mul(0x9e37_79b9))
                } else {
                    let base_n = expected.floor() as u32;
                    let frac = expected - base_n as f32;
                    let extra = if hash_f32(tri_seed ^ (ri as u32 + 1).wrapping_mul(0x9e37_79b9)) < frac { 1 } else { 0 };
                    (base_n + extra).min(max_per_tri)
                };

                for k in 0..count {
                    if total_count >= MAX_SCATTER_INSTANCES {
                        break;
                    }
                    let s0 = hash_u32(tri_seed ^ ((ri as u32) << 16) ^ (k.wrapping_mul(2_654_435_761)));
                    let r1 = hash_f32(s0 ^ 0x1357_9bdf);
                    let r2 = hash_f32(s0 ^ 0x2468_ace0);
                    let (raw_u, raw_v) = if r1 + r2 > 1.0 { (1.0 - r1, 1.0 - r2) } else { (r1, r2) };
                    // Grass tufts scatter freely across the whole triangle (tiny 0.02 margin)
                    // so they never lock onto the centroids of subdivided terrain triangles;
                    // rocks/mushrooms/crystals keep a slightly larger margin from ledge edges.
                    let (base_u, base_v, base_w) = if rule.kind == ScatterKind::GrassTuft {
                        let u = 0.02 + raw_u * 0.94;
                        let v = 0.02 + raw_v * 0.94;
                        (u, v, 1.0 - u - v)
                    } else {
                        let u = 0.14 + raw_u * 0.58;
                        let v = 0.14 + raw_v * 0.58;
                        (u, v, 1.0 - u - v)
                    };
                    if base_w < if rule.kind == ScatterKind::GrassTuft { 0.02 } else { 0.12 } {
                        continue;
                    }

                    let seed_pos = p0 * base_u + p1 * base_v + p2 * base_w;
                    let grass_clump = if rule.kind == ScatterKind::GrassTuft {
                        let c = meadow_clump(seed_pos.x, seed_pos.y);
                        // High-contrast organic meadow clumping: ~45% clean mossy clearings,
                        // ~55% irregular multi-tuft meadow bunches.
                        let keep_prob = ((c - 0.14) / 0.86).clamp(0.0, 1.0);
                        if keep_prob < 0.06 || hash_f32(s0 ^ 0x71c3_95a1) > keep_prob {
                            continue;
                        }
                        c
                    } else {
                        0.5
                    };

                    // Neyman-Scott organic mini-bunches for grass: dense clump seeds sprout
                    // 1..=3 tightly grouped shoots of varied scale right next to each other
                    // instead of isolated singletons spaced across a lattice.
                    let bunch_count = if rule.kind == ScatterKind::GrassTuft {
                        let b_roll = hash_f32(s0 ^ 0x4f1b_bcdc);
                        if grass_clump > 0.62 && b_roll < 0.55 {
                            3u32
                        } else if grass_clump > 0.36 && b_roll < 0.68 {
                            2u32
                        } else {
                            1u32
                        }
                    } else {
                        1u32
                    };

                    for bi in 0..bunch_count {
                        if total_count >= MAX_SCATTER_INSTANCES {
                            break;
                        }
                        let sb = if bi == 0 {
                            s0
                        } else {
                            hash_u32(s0 ^ (bi.wrapping_mul(0x85eb_ca6b)))
                        };
                        let (u, v, w) = if bi == 0 {
                            (base_u, base_v, base_w)
                        } else {
                            // Small irregular barycentric jitter around the parent tuft
                            // (~0.18..0.55u companion shoot), strictly staying inside triangle.
                            let du = (hash_f32(sb ^ 0x1b87_3593) - 0.5) * 0.36;
                            let dv = (hash_f32(sb ^ 0x27d4_eb2f) - 0.5) * 0.36;
                            let nu = (base_u + du).clamp(0.02, 0.96);
                            let nv = (base_v + dv).clamp(0.02, 0.96);
                            let nw = 1.0 - nu - nv;
                            if nw < 0.02 {
                                continue;
                            }
                            (nu, nv, nw)
                        };

                        let pos = p0 * u + p1 * v + p2 * w;
                        if rule.kind == ScatterKind::GrassTuft {
                            let cell = [
                                (pos.x / GRASS_CELL_SIZE).floor() as i32,
                                (pos.y / GRASS_CELL_SIZE).floor() as i32,
                                (pos.z / GRASS_CELL_SIZE).floor() as i32,
                            ];
                            if !grass_occupied.insert(cell) {
                                continue;
                            }
                        } else {
                            let cell = [
                                (pos.x / CELL_SIZE).floor() as i32,
                                (pos.y / CELL_SIZE).floor() as i32,
                                (pos.z / CELL_SIZE).floor() as i32,
                            ];
                            if !occupied.insert(cell) {
                                continue;
                            }
                        }

                        let uv = Vec2::from(tri[0].uv0) * u + Vec2::from(tri[1].uv0) * v + Vec2::from(tri[2].uv0) * w;
                        let mut tex_rgb = sample_tex_rgb(&tex.data, uv, layer0.wrap);
                        // Honor layer-1 vertex blending (`lan_moss30` -> `lan_road30` / `lan_roch30`)
                        // so 3D grass tufts & mushrooms never sprout onto blended rock or stone tiles.
                        if let Some(layer1) = mat.layers.get(1) {
                            if !matches!(mat.operation, 1 | 6 | 9) {
                                let w1 = (tri[0].weights[1] * u + tri[1].weights[1] * v + tri[2].weights[1] * w).clamp(0.0, 1.0);
                                if w1 > 0.001 {
                                    let uv1 = Vec2::from(tri[0].uv1) * u + Vec2::from(tri[1].uv1) * v + Vec2::from(tri[2].uv1) * w;
                                    let t1_rgb = sample_tex_rgb(&data.textures[layer1.texture].data, uv1, layer1.wrap);
                                    tex_rgb = match mat.operation {
                                        4 => tex_rgb * Vec3::ONE.lerp(t1_rgb, w1),
                                        _ => tex_rgb.lerp(t1_rgb, w1),
                                    };
                                }
                            }
                        }
                        // Only sprout 3D grass tufts & forest mushrooms on genuinely green/mossy texels,
                        // with gentle clump-noise edge softening at rock/cobble borders.
                        if matches!(rule.kind, ScatterKind::GrassTuft | ScatterKind::MushroomCluster) {
                            let green_excess = tex_rgb.y - tex_rgb.x.max(tex_rgb.z) * 0.94;
                            let edge_cut = 0.018 + (0.5 - grass_clump) * 0.025;
                            if green_excess < edge_cut || tex_rgb.y < 0.14 {
                                continue;
                            }
                        }
                        let vcol = Vec3::new(
                            tri[0].color[0] * u + tri[1].color[0] * v + tri[2].color[0] * w,
                            tri[0].color[1] * u + tri[1].color[1] * v + tri[2].color[1] * w,
                            tri[0].color[2] * u + tri[1].color[2] * v + tri[2].color[2] * w,
                        )
                        .clamp(Vec3::splat(0.18), Vec3::splat(1.35));
                        let host_rgb = (tex_rgb * vcol).clamp(Vec3::splat(0.05), Vec3::splat(1.25));

                        let yaw = hash_f32(sb ^ 0x517c_c1b7) * std::f32::consts::TAU;
                        let mut scale = rule.min_scale + hash_f32(sb ^ 0x6a09_e667) * (rule.max_scale - rule.min_scale);
                        if rule.kind == ScatterKind::GrassTuft {
                            scale *= 0.72 + 0.42 * grass_clump;
                            if bi > 0 {
                                // Companion shoots in a bunch vary naturally in height
                                scale *= 0.52 + 0.36 * hash_f32(sb ^ 0x94d0_49bb);
                            }
                        }
                        let phase = hash_f32(sb ^ 0xbb67_ae85);

                        let (up, base_rgb, tip_rgb, emissive) = match rule.kind {
                            ScatterKind::GrassTuft => {
                                let up = Vec3::Z.lerp(face_n, 0.48).normalize_or(Vec3::Z);
                                let base = host_rgb * Vec3::new(0.82, 0.92, 0.78);
                                let tip = (host_rgb * Vec3::new(1.18, 1.32, 0.96) + Vec3::new(0.06, 0.10, 0.02)).min(Vec3::splat(1.35));
                                (up, base, tip, 0.0)
                            }
                            ScatterKind::RockCluster => {
                                let up = face_n;
                                let shade = 0.76 + 0.30 * hash_f32(sb ^ 0x3c6e_f372);
                                let base = host_rgb * (0.72 * shade);
                                let tip = (host_rgb * (1.08 * shade) + Vec3::splat(0.04)).min(Vec3::splat(1.2));
                                (up, base, tip, 0.0)
                            }
                            ScatterKind::MushroomCluster => {
                                let up = Vec3::Z.lerp(face_n, 0.30).normalize_or(Vec3::Z);
                                let stem = (vcol * Vec3::new(0.86, 0.80, 0.66)).clamp(Vec3::splat(0.14), Vec3::splat(1.15));
                                // Harmonized Rayman 3 toadstool cap accents (warm amber, rust-red, or twilight plum)
                                let pal_pick = hash_f32(sb ^ 0xa54f_f53a);
                                let cap_tint = if pal_pick < 0.45 {
                                    Vec3::new(0.84, 0.42, 0.24)
                                } else if pal_pick < 0.78 {
                                    Vec3::new(0.76, 0.56, 0.24)
                                } else {
                                    Vec3::new(0.62, 0.34, 0.66)
                                };
                                let cap = (vcol * cap_tint.lerp(host_rgb, 0.28)).clamp(Vec3::splat(0.12), Vec3::splat(1.25));
                                (up, stem, cap, 0.0)
                            }
                            ScatterKind::CrystalCluster => {
                                let up = face_n;
                                let base = host_rgb.lerp(Vec3::new(0.32, 0.62, 0.88) * vcol, 0.45);
                                let tip = (base * 1.45 + Vec3::new(0.18, 0.28, 0.36)).min(Vec3::splat(1.45));
                                (up, base, tip, 0.65)
                            }
                        };

                        grouped.entry((rule.kind, d.sector)).or_default().push(ScatterInstance {
                            pos_scale: [pos.x, pos.y, pos.z, scale],
                            up_yaw: [up.x, up.y, up.z, yaw],
                            base_color: [base_rgb.x, base_rgb.y, base_rgb.z, phase],
                            tip_color: [tip_rgb.x, tip_rgb.y, tip_rgb.z, emissive],
                        });
                        total_count += 1;
                    }
                }
            }
        }
    }

    if grouped.is_empty() {
        return (None, Vec::new());
    }

    let mut keys: Vec<(ScatterKind, Option<NodeId>)> = grouped.keys().copied().collect();
    keys.sort_by_key(|&(k, s)| (k, s));

    let mut all_instances: Vec<ScatterInstance> = Vec::with_capacity(total_count);
    let mut batches: Vec<ScatterBatch> = Vec::with_capacity(keys.len());

    for key in keys {
        let insts = &grouped[&key];
        if insts.is_empty() {
            continue;
        }
        let start = all_instances.len() as u32;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for inst in insts {
            let p = Vec3::from_slice(&inst.pos_scale[..3]);
            let r = Vec3::splat(inst.pos_scale[3] * 0.6);
            lo = lo.min(p - r);
            hi = hi.max(p + r);
            all_instances.push(*inst);
        }
        let end = all_instances.len() as u32;
        batches.push(ScatterBatch { kind: key.0, sector: key.1, instances: start..end, lo, hi });
    }

    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scatter instances"),
        contents: bytemuck::cast_slice(&all_instances),
        usage: wgpu::BufferUsages::VERTEX,
    });
    (Some(buffer), batches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_layouts_and_archetype_meshes_are_valid() {
        assert_eq!(std::mem::size_of::<ScatterVertex>(), 40);
        assert_eq!(std::mem::size_of::<ScatterInstance>(), 64);
        assert_eq!(std::mem::size_of::<ScatterUniform>(), 96);
        let (verts, ranges) = build_archetype_meshes();
        for (i, r) in ranges.iter().enumerate() {
            assert!(!r.is_empty(), "archetype {i} must have non-empty geometry");
            assert_eq!(r.len() % 3, 0, "archetype {i} vertex count must be multiple of 3");
            for v in &verts[r.start as usize..r.end as usize] {
                assert!(v.position.iter().all(|c| c.is_finite()));
                assert!(v.normal.iter().all(|c| c.is_finite()));
            }
        }
    }
}
