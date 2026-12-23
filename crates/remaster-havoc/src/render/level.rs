//! A level's static geometry for drawing: built on the CPU from the level
//! data ([`LevelSceneData::build`], fine on a worker thread), then uploaded
//! ([`LevelScene::upload`]).
//!
//! Every triangle corner becomes its own vertex, because the game indexes
//! positions and texture coordinates separately. Static objects are placed in
//! world space while building, so the whole level is one vertex buffer.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt;
use glam::{Mat4, Vec2, Vec3};
use r3_data::gf::Image;
use r3_data::level::geometry::{transform_point, Material, StaticGeometry, Wrap, ANIMATION_TIME_UNIT};
use r3_data::level::memory::Ptr;
use r3_data::level::scene::NodeId;
use r3_data::level::{Level, TextureInfo};
use r3_sim::collide::{CollisionWorld, Surface};
use r3_sim::{ActorId, World};

use super::camera::{FlyCamera, Frustum};
use super::characters::{CharacterPoseScratch, CharacterRuntime, CharacterSceneData, PosedDraw};
use super::cloth::{self, Cloth};
use super::deform::{DeformStamp, MAX_STAMPS};
use super::environment::{Environment, Fog, VisibleSectors};
use super::godrays::GodRayPreset;
use super::light_pass::SceneLights;
use super::lights::LevelLights;
use super::particles::ParticlePreset;
use super::shells::ShellDraw;
use super::tessellate::TessInputTri;
use crate::modern::{
    BubbleLook, ClothLook, CobwebLook, CrystalLook, FoliageLook, GlassLook, GoldLook, LiquidGlassLook, ModernLook, ModernMaterials, RuneShieldLook,
    ShellLook, ShockwaveLook, SurfaceLook, WaterLook,
};
use super::texture::{AlphaUse, TextureData};
use super::shadow::{self, ShadowFit};
use super::wind::WindUniform;
use super::{Blend, Renderer};

/// Front faces wind counter-clockwise in the engine's right-handed space.
pub const FRONT_FACE: wgpu::FrontFace = wgpu::FrontFace::Ccw;

/// Process-wide monotonic ID for dynamically allocated GPU character/tessellation
/// buffers. Prevents `Renderer::tessellator`'s bind-group cache from colliding
/// across level transitions when a newly loaded `LevelScene` allocates fresh buffers.
static NEXT_GPU_BUF_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_gpu_buf_gen() -> u64 {
    NEXT_GPU_BUF_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Closest point on triangle `(a, b, c)` to point `p` (Christer Ericson).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// True when 2D point `p` lies inside (or within `eps` of) triangle `(a, b, c)` in XY.
fn point_in_tri_xy(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom.abs() < 1e-6 {
        return false;
    }
    let inv = 1.0 / denom;
    let u = (v2.x * v1.y - v1.x * v2.y) * inv;
    let v = (v0.x * v2.y - v2.x * v0.y) * inv;
    const EPS: f32 = 1e-3;
    u >= -EPS && v >= -EPS && (u + v) <= 1.0 + EPS
}

/// Exact 2D Separating Axis Theorem intersection test between XY triangle `(a, b, c)`
/// and axis-aligned rectangle `lo..=hi`.
fn tri_intersects_aabb_xy(a: Vec2, b: Vec2, c: Vec2, lo: Vec2, hi: Vec2) -> bool {
    let tlo = a.min(b).min(c);
    let thi = a.max(b).max(c);
    if thi.x < lo.x || tlo.x > hi.x || thi.y < lo.y || tlo.y > hi.y {
        return false;
    }
    let bc = (lo + hi) * 0.5;
    let bh = (hi - lo) * 0.5;
    for (p0, p1) in [(a, b), (b, c), (c, a)] {
        let e = p1 - p0;
        if e.length_squared() < 1e-12 {
            continue;
        }
        let n = Vec2::new(-e.y, e.x);
        let d0 = n.dot(a);
        let d1 = n.dot(b);
        let d2 = n.dot(c);
        let tmin = d0.min(d1).min(d2);
        let tmax = d0.max(d1).max(d2);
        let c_proj = n.dot(bc);
        let r = n.x.abs() * bh.x + n.y.abs() * bh.y;
        if tmax < c_proj - r || tmin > c_proj + r {
            return false;
        }
    }
    true
}

/// Decomposes a horizontal water mesh's XY triangles into tight axis-aligned sub-boxes
/// so concave / L-shaped exterior water meshes (e.g. `Swamp_60` `draw=144` wrapping
/// around Begoniax's house) never flood dry interior rooms inside the raw mesh AABB
/// with underwater caustics or wet shoreline shading.
///
/// Shared interior boundaries between adjacent occupied sub-boxes are padded by `0.55`
/// units (exceeding `level.wgsl`'s `0.45` soft shoreline feather) so internal splits
/// have zero seam while outer edges adjacent to dry land stay tightly clipped.
fn build_water_volume_boxes(tris: &[[Vec2; 3]], draw_lo: Vec2, draw_hi: Vec2) -> Vec<[f32; 4]> {
    if tris.is_empty() {
        return vec![[draw_lo.x, draw_lo.y, draw_hi.x, draw_hi.y]];
    }
    let mut min_p = Vec2::splat(f32::INFINITY);
    let mut max_p = Vec2::splat(f32::NEG_INFINITY);
    for &[a, b, c] in tris {
        min_p = min_p.min(a).min(b).min(c);
        max_p = max_p.max(a).max(b).max(c);
    }
    let span = (max_p - min_p).max(Vec2::ZERO);
    let max_span = span.x.max(span.y);
    if max_span <= 24.0 {
        return vec![[min_p.x, min_p.y, max_p.x, max_p.y]];
    }
    let cell = (max_span / 32.0).max(16.0);
    let nx = ((span.x / cell).ceil() as usize).clamp(1, 32);
    let ny = ((span.y / cell).ceil() as usize).clamp(1, 32);
    let step_x = if nx == 1 { span.x.max(1e-3) } else { span.x / nx as f32 };
    let step_y = if ny == 1 { span.y.max(1e-3) } else { span.y / ny as f32 };

    let total = nx * ny;
    let mut occ = vec![false; total];
    let mut cell_lo = vec![Vec2::splat(f32::INFINITY); total];
    let mut cell_hi = vec![Vec2::splat(f32::NEG_INFINITY); total];

    for &[a, b, c] in tris {
        let tlo = a.min(b).min(c);
        let thi = a.max(b).max(c);
        let x0 = (((tlo.x - min_p.x) / step_x).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let x1 = (((thi.x - min_p.x) / step_x).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let y0 = (((tlo.y - min_p.y) / step_y).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let y1 = (((thi.y - min_p.y) / step_y).floor() as isize).clamp(0, ny as isize - 1) as usize;
        for cy in y0..=y1 {
            let cy_lo = min_p.y + cy as f32 * step_y;
            let cy_hi = min_p.y + (cy + 1) as f32 * step_y;
            for cx in x0..=x1 {
                let clo = Vec2::new(min_p.x + cx as f32 * step_x, cy_lo);
                let chi = Vec2::new(min_p.x + (cx + 1) as f32 * step_x, cy_hi);
                if tri_intersects_aabb_xy(a, b, c, clo, chi) {
                    let idx = cy * nx + cx;
                    occ[idx] = true;
                    cell_lo[idx] = cell_lo[idx].min(tlo.max(clo));
                    cell_hi[idx] = cell_hi[idx].max(thi.min(chi));
                }
            }
        }
    }

    if !occ.iter().any(|&b| b) {
        return vec![[min_p.x, min_p.y, max_p.x, max_p.y]];
    }
    if occ.iter().all(|&b| b) {
        return vec![[min_p.x, min_p.y, max_p.x, max_p.y]];
    }

    let mut used = vec![false; total];
    let mut boxes = Vec::new();
    const SEAM_PAD: f32 = 0.55;

    for y in 0..ny {
        for x in 0..nx {
            if !occ[y * nx + x] || used[y * nx + x] {
                continue;
            }
            // Orientation A: grow X first, then Y.
            let mut wx = 1usize;
            while x + wx < nx && occ[y * nx + x + wx] && !used[y * nx + x + wx] {
                wx += 1;
            }
            let mut hx = 1usize;
            'grow_y: while y + hx < ny {
                for cx in x..x + wx {
                    if !occ[(y + hx) * nx + cx] || used[(y + hx) * nx + cx] {
                        break 'grow_y;
                    }
                }
                hx += 1;
            }

            // Orientation B: grow Y first, then X; pick the larger area to avoid skinny strips.
            let mut hy = 1usize;
            while y + hy < ny && occ[(y + hy) * nx + x] && !used[(y + hy) * nx + x] {
                hy += 1;
            }
            let mut wy = 1usize;
            'grow_x: while x + wy < nx {
                for cy in y..y + hy {
                    if !occ[cy * nx + x + wy] || used[cy * nx + x + wy] {
                        break 'grow_x;
                    }
                }
                wy += 1;
            }

            let (w, h) = if wy * hy > wx * hx { (wy, hy) } else { (wx, hx) };

            let mut blo = Vec2::splat(f32::INFINITY);
            let mut bhi = Vec2::splat(f32::NEG_INFINITY);
            for cy in y..y + h {
                for cx in x..x + w {
                    let idx = cy * nx + cx;
                    used[idx] = true;
                    blo = blo.min(cell_lo[idx]);
                    bhi = bhi.max(cell_hi[idx]);
                }
            }
            // Pad only shared interior edges adjacent to another occupied cell so adjacent
            // sub-boxes overlap past `level.wgsl`'s 0.45u edge fade with zero internal seam.
            if x > 0 && (y..y + h).any(|cy| occ[cy * nx + (x - 1)]) {
                blo.x = (blo.x - SEAM_PAD).max(min_p.x);
            }
            if x + w < nx && (y..y + h).any(|cy| occ[cy * nx + (x + w)]) {
                bhi.x = (bhi.x + SEAM_PAD).min(max_p.x);
            }
            if y > 0 && (x..x + w).any(|cx| occ[(y - 1) * nx + cx]) {
                blo.y = (blo.y - SEAM_PAD).max(min_p.y);
            }
            if y + h < ny && (x..x + w).any(|cx| occ[(y + h) * nx + cx]) {
                bhi.y = (bhi.y + SEAM_PAD).min(max_p.y);
            }
            boxes.push([blo.x, blo.y, bhi.x, bhi.y]);
        }
    }
    boxes
}

/// Tight XY sub-box of a horizontal static liquid water draw used for GPU underwater
/// caustics, shoreline wetness, and underwater point tests.
#[derive(Debug, Clone, Copy)]
struct WaterVolumeBox {
    draw: usize,
    sector: Option<NodeId>,
    bounds: [f32; 4],
    z: f32,
}

/// A steep / vertical waterfall curtain mesh whose actual triangles are tested
/// for pass-through splashes so dry ground inside a wide multi-waterfall IPO
/// bounding box (e.g. `wood_10` `node=393`) never triggers false splashes.
#[derive(Debug, Clone)]
pub struct WaterCurtain {
    pub lo: Vec3,
    pub hi: Vec3,
    /// Steep curtain triangles `([a, b, c], unit_normal)`.
    pub tris: Vec<([Vec3; 3], Vec3)>,
}

impl WaterCurtain {
    /// Returns `(hit_point, outward_normal)` if the player movement segment
    /// `prev -> curr` actually crosses or grazes a real waterfall curtain
    /// triangle within `radius`.
    pub fn hit_segment(&self, prev: Vec3, curr: Vec3, vel: Vec3, radius: f32) -> Option<(Vec3, Vec3)> {
        let pad = Vec3::splat(radius + 0.15);
        let seg_lo = prev.min(curr);
        let seg_hi = prev.max(curr);
        if seg_hi.x < self.lo.x - pad.x
            || seg_lo.x > self.hi.x + pad.x
            || seg_hi.y < self.lo.y - pad.y
            || seg_lo.y > self.hi.y + pad.y
            || seg_hi.z < self.lo.z - pad.z
            || seg_lo.z > self.hi.z + pad.z
        {
            return None;
        }
        let speed = vel.length();
        let r2 = radius * radius;
        let mut best: Option<(f32, Vec3, Vec3)> = None;
        for &(tri, n) in &self.tris {
            let t_lo = tri[0].min(tri[1]).min(tri[2]) - pad;
            let t_hi = tri[0].max(tri[1]).max(tri[2]) + pad;
            if seg_hi.x < t_lo.x
                || seg_lo.x > t_hi.x
                || seg_hi.y < t_lo.y
                || seg_lo.y > t_hi.y
                || seg_hi.z < t_lo.z
                || seg_lo.z > t_hi.z
            {
                continue;
            }
            let d0 = (prev - tri[0]).dot(n);
            let d1 = (curr - tri[0]).dot(n);
            let crossed = ((d0 <= 0.0 && d1 > 0.0) || (d0 >= 0.0 && d1 < 0.0)) && speed > 1.8;
            let probe = if crossed && (d1 - d0).abs() > 1e-4 {
                let frac = (-d0 / (d1 - d0)).clamp(0.0, 1.0);
                prev.lerp(curr, frac)
            } else if speed > 4.5 && d1.abs() <= radius {
                curr
            } else {
                continue;
            };
            let closest = closest_point_on_triangle(probe, tri[0], tri[1], tri[2]);
            let dist2 = closest.distance_squared(probe);
            if dist2 <= r2 && best.is_none_or(|(bd, _, _)| dist2 < bd) {
                let out_n = if vel.dot(n) < 0.0 { -n } else { n };
                best = Some((dist2, closest, out_n));
            }
        }
        best.map(|(_, pt, n)| (pt, n))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub weights: [f32; 2],
    /// Plants in the wind (see `foliage.rs`); zero for everything that stands still.
    pub wind: [f32; 4],
    /// Smooth world-space vertex normal (zero falls back to geometric face normal in shader).
    pub normal: [f32; 3],
}

/// Compact 56-byte GPU vertex (30% smaller than 80-byte CPU [`Vertex`]):
/// cuts static geometry VRAM, shell grass VRAM, dynamic character VRAM, PCIe upload
/// bytes, and vertex fetch bandwidth by 30% with zero visible precision loss.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3],
    pub color: [u16; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub weights: [u16; 2],
    pub wind: [u16; 4],
    pub normal: [i16; 4],
}

/// Converts finite `f32` to IEEE-754 binary16 (`u16` bits), clamping NaN -> 0
/// and overflow/Inf -> `±65504.0` so GPU shaders never see non-finite attributes.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return if frac != 0 { 0 } else { sign | 0x7bff };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7bff;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let round = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (round as u16);
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded == 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded as u16)
}

#[inline]
pub fn f32_to_snorm16(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

impl GpuVertex {
    pub const ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 20, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 28, shader_location: 3 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x2, offset: 36, shader_location: 4 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 40, shader_location: 5 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm16x4, offset: 48, shader_location: 6 },
    ];

    pub const SHADOW_ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 20, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 40, shader_location: 5 },
    ];

    #[inline]
    pub fn from_parts(
        position: [f32; 3],
        color: [f32; 4],
        uv0: [f32; 2],
        uv1: [f32; 2],
        weights: [f32; 2],
        wind: [f32; 4],
        normal: [f32; 3],
    ) -> Self {
        Self {
            position,
            color: [f32_to_f16(color[0]), f32_to_f16(color[1]), f32_to_f16(color[2]), f32_to_f16(color[3])],
            uv0,
            uv1,
            weights: [f32_to_f16(weights[0]), f32_to_f16(weights[1])],
            wind: [f32_to_f16(wind[0]), f32_to_f16(wind[1]), f32_to_f16(wind[2]), f32_to_f16(wind[3])],
            normal: [f32_to_snorm16(normal[0]), f32_to_snorm16(normal[1]), f32_to_snorm16(normal[2]), 0],
        }
    }

    #[inline]
    pub fn from_vertex(v: &Vertex) -> Self {
        Self::from_parts(v.position, v.color, v.uv0, v.uv1, v.weights, v.wind, v.normal)
    }

    #[cfg(test)]
    pub fn to_vertex(self) -> Vertex {
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = ((h as u32) & 0x8000) << 16;
            let exp = ((h >> 10) & 0x1f) as i32;
            let frac = (h & 0x03ff) as u32;
            if exp == 0 {
                if frac == 0 {
                    f32::from_bits(sign)
                } else {
                    let v = (frac as f32) * (2.0_f32).powi(-24);
                    if sign != 0 { -v } else { v }
                }
            } else if exp == 31 {
                f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
            } else {
                f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
            }
        };
        let snorm16 = |x: i16| (x as f32 / 32767.0).clamp(-1.0, 1.0);
        Vertex {
            position: self.position,
            color: self.color.map(f16_to_f32),
            uv0: self.uv0,
            uv1: self.uv1,
            weights: self.weights.map(f16_to_f32),
            wind: self.wind.map(f16_to_f32),
            normal: [snorm16(self.normal[0]), snorm16(self.normal[1]), snorm16(self.normal[2])],
        }
    }
}

/// A texture of the level, with where it came from so it can be reloaded.
pub struct TextureSlot {
    /// The texture's path in the archives (lower case).
    pub path: String,
    /// Archive and entry index, when the texture exists.
    pub source: Option<(usize, usize)>,
    pub data: TextureData,
    /// The game marks the texture as using its alpha.
    pub transparent: bool,
    /// The game marks the texture as a light (drawn additively).
    pub light: bool,
}

pub struct LayerData {
    pub texture: usize,
    pub wrap: Wrap,
    /// Texture coordinates per second.
    pub scroll: [f32; 2],
    /// DirectX 8 camera-space normal sphere mapping (`uv_map == 4` in CPA:
    /// gems, crowns, bubbles, and chrome trim).
    pub sphere_map: bool,
}

/// Per-material sector fog behavior uploaded in `MaterialUniform.fog_color` / `fog_params`.
/// Keeps distant outdoor sectors (e.g. `flash_10` Sector 288 ocean/rocks/ship) tinted by
/// their own authored daylight mist even when viewed through an indoor doorway whose active
/// camera sector (`Sector 304`) has dark indoor fog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SectorFogOverride {
    /// Inherit the active camera sector's fog (`fog_color.a = 0.0`).
    #[default]
    Inherit,
    /// Disable fog completely (virtual skybox sectors with no fog, `fog_color.a = -1.0`).
    None,
    /// Use the owning sector's authored fog (`fog_color.a = 1.0`), quantized for deduplication.
    Sector {
        color: [u16; 3],
        near: i32,
        far: i32,
        blend_near: u16,
        blend_far: u16,
    },
}

impl SectorFogOverride {
    fn from_fog(f: &r3_data::level::sector::Light) -> Self {
        let q01 = |v: f32| (v.clamp(0.0, 1.0) * 10000.0).round() as u16;
        let qdist = |v: f32| (v.clamp(-100_000.0, 100_000.0) * 10.0).round() as i32;
        Self::Sector {
            color: [q01(f.color[0]), q01(f.color[1]), q01(f.color[2])],
            near: qdist(f.near),
            far: qdist(f.far),
            blend_near: q01(f.fog_blend_near / 255.0),
            blend_far: q01(f.fog_blend_far / 255.0),
        }
    }

    pub fn to_uniform(self) -> ([f32; 4], [f32; 4]) {
        match self {
            Self::Inherit => ([0.0; 4], [0.0; 4]),
            Self::None => ([0.0, 0.0, 0.0, -1.0], [0.0; 4]),
            Self::Sector { color, near, far, blend_near, blend_far } => (
                [color[0] as f32 / 10000.0, color[1] as f32 / 10000.0, color[2] as f32 / 10000.0, 1.0],
                [near as f32 / 10.0, far as f32 / 10.0, blend_near as f32 / 10000.0, blend_far as f32 / 10000.0],
            ),
        }
    }
}

pub struct MaterialData {
    pub layers: Vec<LayerData>,
    /// Layer 0 blend operation from the level file (`2` is opaque even when the
    /// texture carries an alpha mask, e.g. chrome/envmap pipes in `Tower_10`).
    pub layer0_op: u8,
    /// How layer 1 combines with layer 0.
    pub operation: u32,
    /// Additive because of the material's own settings.
    pub additive: bool,
    /// Layer 0 fades by per-vertex weights, so the material needs blending.
    pub weighted: bool,
    pub cull: bool,
    /// Texture animation of layer 0: texture slots with how long each shows
    /// (seconds). Empty when the material doesn't animate.
    pub animation: Vec<(usize, f32)>,
    /// All texture slots in the material's skin/animation list, including when
    /// `animation_locked()` is set or durations are 0 (used by `SkinMaterial` + `SkinIndex`).
    pub skin_textures: Vec<usize>,
    /// A modern look from `materials.toml`, used when modern materials are on.
    pub modern: Option<ModernLook>,
    /// Characters' shadows fall on it (everything but characters).
    pub receives_shadow: bool,
    /// The visual material it was made from, which scripts name.
    pub source: Option<Ptr>,
    /// Owning sector's fog override (so distant outdoor sectors aren't crushed
    /// by an indoor camera sector's dark fog).
    pub sector_fog: SectorFogOverride,
    /// True for no-collision illusory jump-through walls (`DRAW_FLAG_NO_REFLECTION`
    /// non-virtual wall, e.g. `Flash_30` Sector 121 `node=122`): renders a subtle
    /// glitchy chromatic aberration effect in Modern mode to signal passability.
    pub glitch_wall: bool,
}

/// Layer operation of a reflection mask: the layer's alpha is how strongly
/// the surface reflects. The levels fake reflections with mirrored copies of
/// the scene built under such surfaces (lamps, windows, whole houses), and
/// the surface lets them show through by that amount.
pub const REFLECTION_MASK: u32 = 9;

impl MaterialData {
    pub fn reflective(&self) -> bool {
        self.layers.len() > 1 && self.operation == REFLECTION_MASK
    }

    pub fn water(&self) -> Option<WaterLook> {
        match self.modern {
            Some(ModernLook::Water(w)) => Some(w),
            _ => None,
        }
    }

    pub fn foliage(&self) -> Option<FoliageLook> {
        match self.modern {
            Some(ModernLook::Foliage(f)) => Some(f),
            _ => None,
        }
    }

    pub fn cloth(&self) -> Option<ClothLook> {
        match self.modern {
            Some(ModernLook::Cloth(c)) => Some(c),
            _ => None,
        }
    }

    pub fn crystal(&self) -> Option<CrystalLook> {
        match self.modern {
            Some(ModernLook::Crystal(c)) => Some(c),
            _ => None,
        }
    }

    pub fn glass(&self) -> Option<GlassLook> {
        match self.modern {
            Some(ModernLook::Glass(g)) => Some(g),
            _ => None,
        }
    }

    pub fn bubble(&self) -> Option<BubbleLook> {
        match self.modern {
            Some(ModernLook::Bubble(b)) => Some(b),
            _ => None,
        }
    }

    pub fn shockwave(&self) -> Option<ShockwaveLook> {
        match self.modern {
            Some(ModernLook::Shockwave(s)) => Some(s),
            _ => None,
        }
    }

    pub fn rune_shield(&self) -> Option<RuneShieldLook> {
        match self.modern {
            Some(ModernLook::RuneShield(r)) => Some(r),
            _ => None,
        }
    }

    pub fn gold(&self) -> Option<GoldLook> {
        match self.modern {
            Some(ModernLook::Gold(g)) => Some(g),
            _ => None,
        }
    }

    pub fn cobweb(&self) -> Option<CobwebLook> {
        match self.modern {
            Some(ModernLook::Cobweb(c)) => Some(c),
            _ => None,
        }
    }

    pub fn surface(&self) -> Option<SurfaceLook> {
        match self.modern {
            Some(ModernLook::Surface(s)) => Some(s),
            _ => None,
        }
    }

    pub fn liquid_glass(&self) -> Option<LiquidGlassLook> {
        match self.modern {
            Some(ModernLook::LiquidGlass(l)) => Some(l),
            _ => None,
        }
    }

    pub fn shell(&self) -> Option<ShellLook> {
        match self.modern {
            Some(ModernLook::Shell(s)) => Some(s),
            _ => None,
        }
    }

    /// Whether other things can be fixed to a surface with this material
    /// (cloth, water, crystal, glass, bubble, gold, cobweb, liquid_glass, glows and fading cards can't hold anything).
    fn solid(&self) -> bool {
        self.cloth().is_none()
            && self.water().is_none()
            && self.crystal().is_none()
            && self.glass().is_none()
            && self.bubble().is_none()
            && self.shockwave().is_none()
            && self.rune_shield().is_none()
            && self.gold().is_none()
            && self.cobweb().is_none()
            && self.liquid_glass().is_none()
            && !self.reflective()
            && !self.additive
            && !self.weighted
    }
}

/// The shadow of this frame's characters: the fitted map and the draws that
/// cast into it.
pub struct ShadowView {
    pub fit: ShadowFit,
    /// Indices into `LevelScene::draws`.
    pub casters: Vec<usize>,
}

/// Characters farther than this (game units) from the eye cast no shadows.
/// Characters within this distance of the camera (or within
/// `SHADOW_FOCUS_RANGE` of the active shadow focus) cast shadows.
const SHADOW_RANGE: f32 = 120.0;
const SHADOW_FOCUS_RANGE: f32 = 100.0;

/// A piece of cloth in the level: which vertices of the scene's vertex
/// buffer it moves.
pub struct ClothPiece {
    pub cloth: Cloth,
    pub vertices: Range<u32>,
    pub node: NodeId,
}

/// A custom high-resolution circular boiling cauldron liquid waterline
/// (replacing Bégoniax's coarse legacy potion cap in `Swamp_60` when modern
/// materials are enabled) whose 3D vertex geometry swells, boils, pops, and
/// sends physical ripple rings across the brew while staying sealed inside the
/// copper cauldron wall.
pub struct BoilingSurfaceData {
    pub vertices: Range<u32>,
    pub sector: Option<NodeId>,
    pub center_xy: [f32; 2],
    pub base_z: f32,
    pub radius: f32,
}

pub struct DrawData {
    pub vertices: Range<u32>,
    /// Refined Modern-mode geometry range inside `LevelSceneData::vertices`
    /// (crease-aware PN-triangle smoothing, displacement, architectural bevels).
    /// `None` uses `vertices` directly; Classic mode always renders `vertices`.
    pub modern_vertices: Option<Range<u32>>,
    /// The scene node of the static object it belongs to.
    pub node: NodeId,
    /// Owning `NodeKind::Sector` ancestor for graphic-sector visibility culling.
    pub sector: Option<NodeId>,
    pub material: usize,
    pub center: [f32; 3],
    /// Bounding box.
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    /// For reflective floors and water: their plane (normal pointing up,
    /// distance from the origin).
    pub plane: Option<([f32; 3], f32)>,
    /// True when the IPO (or an ancestor super-object) starts with the
    /// `INVISIBLE` flag (`flags & 0x02 != 0`), such as mirror planes and
    /// cutscene reference triangles.
    pub initially_hidden: bool,
    /// True when the IPO super-object clears backface culling bit 10 (`draw_flags & 0x400 != 0`).
    pub double_sided: bool,
    /// True when this static draw is a torch/brazier flame replaced by 3D volumetric flames in modern mode.
    pub is_flame: bool,
    /// True when this draw is the coarse legacy cauldron liquid mesh (`Swamp_60` `node=213`)
    /// replaced by our custom high-resolution 3D-animated waterline & basin in modern mode.
    pub is_cauldron_legacy: bool,
    /// True when this draw is synthesized exclusively for modern mode (e.g. custom cauldron
    /// waterline and sealed interior basin) and hidden when modern materials are toggled off.
    pub modern_only: bool,
    /// True for `DRAW_FLAG_REFLECTION_ONLY` geometry (such as `Flash_30`
    /// mirror-puzzle platforms & reflection-only secret corridor `node=186`).
    pub reflection_only: bool,
    /// True for `DRAW_FLAG_NO_REFLECTION` geometry (such as `Flash_30`
    /// Sector 121 jump-through illusory wall `node=122`): omitted from planar
    /// mirror reflections in both Classic and Modern mode.
    pub no_reflection: bool,
    /// Optional optical crystal glass material used in Modern main pass for
    /// `reflection_only` puzzle platforms (`Flash_30`).
    pub diamond_material: Option<usize>,
}

/// A static IPO with `mesh.look_at != 0` whose quad must face the camera each frame.
pub struct StaticBillboard {
    pub local_vertices: Vec<Vertex>,
    pub transform: Mat4,
    pub look_at: u32,
    pub material: usize,
    pub sector: Option<NodeId>,
    pub node: NodeId,
    pub is_flame: bool,
}

/// What [`LevelSceneData::build`] needs for a texture: its archive entry and
/// images (all mip levels, or one).
pub struct TextureLookup {
    pub source: Option<(usize, usize)>,
    pub images: Option<Vec<Image>>,
}

pub struct LevelSceneData {
    pub vertices: Vec<Vertex>,
    pub draws: Vec<DrawData>,
    pub materials: Vec<MaterialData>,
    pub textures: Vec<TextureSlot>,
    pub bounds: Option<(Vec3, Vec3)>,
    pub triangles: usize,
    /// Active triangle count when Modern refined geometry is rendered.
    pub modern_triangles: usize,
    /// Triangles of plants that move in the wind.
    pub plant_triangles: usize,
    /// Flags, banners, tents and curtains that the wind moves.
    pub cloths: Vec<ClothPiece>,
    /// Texture names that couldn't be found or read.
    pub missing: Vec<String>,
    /// Fog and background colour by sector.
    pub environment: Environment,
    /// What the playing camera can't go through.
    pub camera_collision: CollisionWorld,
    /// Texture slots by archive path.
    texture_slots: HashMap<String, usize>,
    /// Characters, posed each frame.
    pub characters: CharacterSceneData,
    /// The point lights of the sectors (see `lights.rs`).
    pub lights: LevelLights,
    /// The characters' minds and what they do (`r3-sim`).
    pub world: Option<World>,
    /// The materials the scripts' effects can draw with, by their visual
    /// material.
    pub effect_materials: HashMap<Ptr, usize>,
    /// Synthetic iridescent refractive bubble material for Hoodsorcerer
    /// protection domes, cast orbs, and conduits (`LaunchAGO(2021)`).
    pub sorcerer_shield_material: usize,
    /// Synthetic iridescent rainbow soap-bubble barrier material sized for
    /// Reflux's giant 25u flying-phase repel shield in `lept_15`.
    pub boss_bubble_shield_material: usize,
    /// Synthetic refractive expanding blast shockwave dome material (`crystal.wgsl` mode 6)
    /// for `lept_15` floor missile detonations and boss shield bounce ripples.
    pub shockwave_refract_material: usize,
    /// Synthetic unlit HDR additive material for freed Teensie 3D arcane lightning
    /// bolts, spiralling plasma streams, and conjuration halo rings (`LaunchAGO(2026/3500)`).
    pub teensie_magic_material: usize,
    /// Alpha-blended torn-rubber flake material for popped balloons (`LaunchAGO(3500)`).
    pub balloon_shred_material: usize,
    /// Volumetric 3D torch/brazier flames extracted from level fire IPOs.
    pub flames: Vec<super::flame::FlameInstance>,
    /// Static `look_at != 0` billboard IPOs oriented toward the camera per frame.
    pub static_billboards: Vec<StaticBillboard>,
    /// Static boiling cauldron potion surfaces animated directly in 3D geometry.
    pub boiling_surfaces: Vec<BoilingSurfaceData>,
    /// Modern acid/potion material shared by custom cauldron waterlines, rising
    /// 3D translucent potion bubbles, and popping splash droplets.
    pub cauldron_water_material: Option<usize>,
    /// Procedural soft radial cloud material for rising emerald cauldron steam.
    pub cauldron_steam_material: Option<usize>,
    /// Procedural soft translucent droplet material for Rayman's post-swim drips & water splashes.
    pub water_droplet_material: Option<usize>,
    /// Vertical/steep modern waterfall curtains such as `wood_10`'s intro water
    /// stream (`node=320`), storing actual triangles for exact pass-through splash checks.
    pub water_curtains: Vec<WaterCurtain>,
    /// Lowercase level name (`wood_10`, `fact_55`, `mount_4x`, ...) for biome atmosphere presets.
    pub level_name: String,
    /// CPU-baked world-space sky-exposure ceiling heightmap for sky-occluded rain & puddles.
    pub sky_height_map: Option<super::rain::SkyHeightMap>,
}

/// At most this many texture layers are drawn per material.
const MAX_LAYERS: usize = 2;

/// Slot of the plain white texture (materials without textures).
const WHITE: usize = 0;

impl LevelSceneData {
    #[cfg(test)]
    pub fn build(level: &Level, geo: &StaticGeometry, modern: &ModernMaterials, resolve: &mut dyn FnMut(&str) -> TextureLookup) -> LevelSceneData {
        Self::build_with_rework(level, geo, modern, &crate::rework_mesh::MeshReworkIndex::default(), resolve)
    }

    pub fn build_with_rework(
        level: &Level,
        geo: &StaticGeometry,
        modern: &ModernMaterials,
        mesh_rework: &crate::rework_mesh::MeshReworkIndex,
        resolve: &mut dyn FnMut(&str) -> TextureLookup,
    ) -> LevelSceneData {
        let mut out = LevelSceneData {
            vertices: Vec::new(),
            draws: Vec::new(),
            materials: Vec::new(),
            textures: vec![TextureSlot {
                path: String::new(),
                source: None,
                data: TextureData::solid([255; 4]),
                transparent: false,
                light: false,
            }],
            bounds: geo.bounds().map(|(lo, hi)| (Vec3::from(lo), Vec3::from(hi))),
            triangles: 0,
            modern_triangles: 0,
            plant_triangles: 0,
            cloths: Vec::new(),
            missing: Vec::new(),
            environment: Environment::default(),
            camera_collision: CollisionWorld::default(),
            texture_slots: HashMap::new(),
            characters: CharacterSceneData::default(),
            lights: LevelLights::default(),
            world: None,
            effect_materials: HashMap::new(),
            sorcerer_shield_material: 0,
            boss_bubble_shield_material: 0,
            shockwave_refract_material: 0,
            teensie_magic_material: 0,
            balloon_shred_material: 0,
            flames: Vec::new(),
            static_billboards: Vec::new(),
            boiling_surfaces: Vec::new(),
            cauldron_water_material: None,
            cauldron_steam_material: None,
            water_droplet_material: None,
            water_curtains: Vec::new(),
            level_name: level.name.to_ascii_lowercase(),
            sky_height_map: None,
        };
        let mut texture_slots = std::mem::take(&mut out.texture_slots);
        let mut material_slots: HashMap<(Option<Ptr>, SectorFogOverride, bool), usize> = HashMap::new();
        // per draw: a mirrored copy (reflection built into the level)
        let mut mirrored: Vec<bool> = Vec::new();
        let mut legacy_cauldrons: Vec<(NodeId, Option<NodeId>, [f32; 2], f32, f32)> = Vec::new();
        let mut portal_parts: Vec<(Vec3, Vec3, u32, Option<NodeId>)> = Vec::new();

        // Map each sector to its authored fog override so outdoor sectors (e.g.
        // `flash_10` Sector 288 sea/rocks/ship) use their own daylight mist
        // instead of an indoor camera sector's black fog, and virtual skybox
        // sectors with no fog bypass fog cleanly.
        let mut sector_fogs: HashMap<NodeId, SectorFogOverride> = HashMap::new();
        let mut virtual_sectors: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
        let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap_or_default();
        for s in &sectors {
            if s.is_virtual {
                virtual_sectors.insert(s.node);
            }
            let fog_mode = match s.fog() {
                Some(f) => SectorFogOverride::from_fog(f),
                None if s.is_virtual => SectorFogOverride::None,
                None => SectorFogOverride::Inherit,
            };
            sector_fogs.insert(s.node, fog_mode);
        }

        let mut diamond_platform_material: Option<usize> = None;
        let mut mirror_material_slots: HashMap<(Option<Ptr>, SectorFogOverride), usize> = HashMap::new();

        // Pre-load any external `.obj` mesh overrides matching static CPA meshes by content hash.
        let mut static_reworks: HashMap<Ptr, crate::rework_mesh::ReworkedObjMesh> = HashMap::new();
        if !mesh_rework.is_empty() {
            for (&ptr, mesh) in &geo.meshes {
                let hash = crate::rework_mesh::mesh_content_hash(level, mesh, &geo.materials);
                if let Some(res) = mesh_rework.load(hash) {
                    match res {
                        Ok(rw) => {
                            static_reworks.insert(ptr, rw);
                        }
                        Err(err) => log::warn!("rework mesh {:08x}: {err}", hash),
                    }
                }
            }
        }

        for inst in &geo.instances {
            let mesh = &geo.meshes[&inst.mesh];
            let node = &level.scene.nodes[inst.node];
            let is_flash30_refl = inst.reflection_only
                && out.level_name == "flash_30"
                && !node.is_hidden();
            if inst.reflection_only && !is_flash30_refl {
                continue;
            }
            // In `Flash_30`, the 8 invisible floating puzzle platforms (`nodes 174, 177-180,
            // 183-185`) are compact (< 9.5u across), whereas `node=186` in Sector 181 is a
            // 22.8u reflection-only duplicate of the real stone secret corridor behind
            // `node=122`. Only the compact platforms get optical glass in Modern main pass;
            // `node=186` remains pure reflection-only so it never overlaps `node=109`.
            let is_flash30_platform = is_flash30_refl && {
                let (lo, hi) = mesh.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &v| {
                    let p = Vec3::from(transform_point(&inst.transform, v));
                    (lo.min(p), hi.max(p))
                });
                (hi - lo).max_element() < 9.5
            };
            let initially_hidden = if is_flash30_refl {
                false
            } else {
                node_or_ancestor_hidden(&level.scene, inst.node)
            };
            let is_planar_mirror = !initially_hidden
                && out.level_name == "flash_30"
                && node.kind == r3_data::level::scene::NodeKind::Ipo2;
            let sector = owning_sector(&level.scene, inst.node);
            let sector_fog = sector.and_then(|s| sector_fogs.get(&s).copied()).unwrap_or(SectorFogOverride::Inherit);
            let is_illusory_wall = !initially_hidden
                && out.level_name == "flash_30"
                && inst.no_reflection
                && sector.is_some_and(|s| !virtual_sectors.contains(&s));
            let double_sided = node_disables_cull(&level.scene, inst.node);
            let rw_static = static_reworks.get(&inst.mesh);
            let rw_colors: Option<Vec<[f32; 4]>> = rw_static.map(|rw| {
                if let Some(cols) = inst.colors.as_ref() {
                    let orig_v: Vec<Vec3> = mesh.vertices.iter().map(|&v| Vec3::from(v)).collect();
                    let soft = |x: f32| {
                        if x <= 0.0 {
                            0.0
                        } else if x <= 1.0 {
                            x
                        } else {
                            let over = x - 1.0;
                            1.0 + (over / (1.0 + over)) * 0.45
                        }
                    };
                    let orig_c: Vec<[f32; 4]> = cols
                        .iter()
                        .map(|c| [soft(c[0]), soft(c[1]), soft(c[2]), c[3].clamp(0.0, 1.0)])
                        .collect();
                    crate::rework_mesh::transfer_vertex_colors(&orig_v, &orig_c, &rw.vertices)
                } else {
                    vec![[1.0; 4]; rw.vertices.len()]
                }
            });
            for (part_idx, part) in mesh.parts.iter().enumerate() {
                // Skip 1-triangle untextured dummy anchor markers (`Flash_30` nodes 173, 176, 182)
                if is_flash30_refl && part.triangles.len() <= 1 {
                    continue;
                }
                let material = part.material.and_then(|p| geo.materials.get(&p));
                let index = if is_planar_mirror {
                    *mirror_material_slots.entry((part.material, sector_fog)).or_insert_with(|| {
                        let mut data = out.material(level, material, Some(mesh), &mut texture_slots, resolve);
                        data.sector_fog = sector_fog;
                        data.modern = Some(ModernLook::Water(crate::modern::WaterLook {
                            clarity: 100.0,
                            waves: 0.0,
                            color: None,
                            acid: false,
                            lava: false,
                            portal: true,
                            glacier: false,
                        }));
                        out.materials.push(data);
                        out.materials.len() - 1
                    })
                } else {
                    *material_slots.entry((part.material, sector_fog, is_illusory_wall)).or_insert_with(|| {
                        let mut data = out.material(level, material, Some(mesh), &mut texture_slots, resolve);
                        data.sector_fog = sector_fog;
                        data.glitch_wall = is_illusory_wall;
                        data.modern = out.resolve_modern_look(&data, modern);
                        // Virtual water sectors without their own fog light (e.g. `Swamp_82`
                        // Sector 132 swamp ocean) must inherit the active camera sector's fog
                        // so distant water dissolves smoothly into horizon mist instead of
                        // cutting off un-fogged at the world border.
                        if data.sector_fog == SectorFogOverride::None && data.water().is_some() {
                            data.sector_fog = SectorFogOverride::Inherit;
                        }
                        out.materials.push(data);
                        out.materials.len() - 1
                    })
                };
                let draw_diamond_mat = if is_flash30_platform {
                    Some(*diamond_platform_material.get_or_insert_with(|| {
                        out.materials.push(MaterialData {
                            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
                            layer0_op: 2,
                            operation: 0,
                            additive: false,
                            weighted: false,
                            cull: true,
                            animation: Vec::new(),
                            skin_textures: Vec::new(),
                            modern: Some(ModernLook::Crystal(crate::modern::CrystalLook {
                                ior: 2.38,
                                transparency: 0.94,
                                dispersion: 0.88,
                                specular: 1.75,
                                diamond: true,
                            })),
                            receives_shadow: false,
                            source: None,
                            sector_fog: SectorFogOverride::Inherit,
                            glitch_wall: false,
                        });
                        out.materials.len() - 1
                    }))
                } else {
                    None
                };
                let mat_ref = &out.materials[index];
                // In `Rayman3.exe` (`0x47edf3` + `0x4977c8`), layer-0 `operation == 8`
                // enables `D3DRS_ALPHATESTENABLE` with `D3DRS_ALPHAREF = 0xC0` (192)
                // and disables alpha blending. Invisible scroll-carrier meshes such as
                // `templeptz/ptz_sk8_special.gf` (alpha 101..125 < 192) discard 100%
                // of their pixels in the original game and exist solely for `GetScrollSpeed`.
                if mat_ref.layer0_op == 8 {
                    let t0 = &out.textures[mat_ref.layers[0].texture];
                    if t0.transparent && t0.data.max_alpha < 192 {
                        continue;
                    }
                }
                // Dead zero-alpha quarter-UV additive remnants (e.g. `Swamp_60` node 173
                // `mar_cocon_light2.gf` using `[0..0.5, 0..0.5]` and `Fact_40` nodes
                // 272/332/336 `sfx/lens_ad.gf` using `[0..0.5, 0.5..1.0]` with zero baked
                // RLI alpha — invisible under `Rayman3.exe`'s `D3DBLEND_SRCALPHA` — whose
                // UVs crop a single quadrant across the centered radial halo, producing
                // sharp-edged floating rectangles). Checked per-triangle so parts that
                // mix full-UV quads and dead quarter-UV quads (like `Fact_40` nodes 272
                // and 336) drop only the broken quarter-UV triangles.
                let check_dead_quarter_uv = mat_ref.layer0_op == 1
                    && mat_ref.bubble().is_none()
                    && !part.triangles.is_empty()
                    && !part.uv_maps.is_empty()
                    && inst.colors.is_some()
                    && mat_ref.layers.first().is_some_and(|l| {
                        !l.wrap.repeat_u && !l.wrap.repeat_v && !l.wrap.mirror_u && !l.wrap.mirror_v
                    })
                    && !material
                        .and_then(|m| m.layers.first())
                        .and_then(|l| mesh.blend_weights.get(l.blend_index as usize))
                        .and_then(|w| w.as_ref())
                        .is_some_and(|ws| {
                            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                            for tri in &part.triangles {
                                for &vi in tri {
                                    let w = ws[vi as usize];
                                    lo = lo.min(w);
                                    hi = hi.max(w);
                                }
                            }
                            hi - lo > 0.05
                        });
                let diffuse = material.map_or([1.0; 4], |m| m.diffuse);
                let ambient = material.map_or([0.0; 4], |m| m.ambient);
                // In `Rayman3.exe` (`0x47f2ef` / `0x47dd58`), additive layer 0
                // (`operation == 1`) sets `D3DTSS_COLOROP = D3DTOP_SELECTARG1`
                // with `D3DTA_TEXTURE` (ignoring baked RLI RGB and RLI alpha == 0
                // so neon highway rails, flowers, stars, and disco rings stay bright
                // even when baked RLI is 0.01 or negative; fading comes from `blend_weights`).
                let unlit_additive = mat_ref.layer0_op == 1 && mat_ref.bubble().is_none();
                let layers: Vec<_> = material.map(|m| m.layers.iter().take(MAX_LAYERS).collect()).unwrap_or_default();
                let start = out.vertices.len() as u32;
                let mut center = Vec3::ZERO;
                // plants move in the wind; mirrored copies (reflections built into
                // the level, flipped in Z) stay still, as they'd bend the wrong way
                let flipped = mirrors_z(&inst.transform);
                let moves = out.materials[index].foliage().is_some() && !flipped;
                let inst_mat = Mat4::from_cols_array_2d(&inst.transform);
                let mirror_winding = inst_mat.determinant() < 0.0;
                let corner_order = if mirror_winding { [0usize, 2, 1] } else { [0, 1, 2] };
                let normal_mat = glam::Mat3::from_mat4(inst_mat).inverse().transpose();
                // Skip completely transparent zero-weight cutout triangles on weighted
                // lava sheets (`layer0_op == 1`, e.g. `Tower_10` `tower/tow_waterfx.gf`
                // `nodes 236, 367, 369`), where artists built coarse lava quads across
                // walls/crates/pits and painted `blend_weights[0] == 0.0` outside the channel.
                let weighted_lava_bw = (mat_ref.layer0_op == 1 && mat_ref.water().is_some_and(|w| w.lava))
                    .then(|| {
                        material
                            .and_then(|m| m.layers.first())
                            .and_then(|l| mesh.blend_weights.get(l.blend_index as usize))
                            .and_then(|w| w.as_ref())
                    })
                    .flatten();
                let mut emitted_tris = 0usize;
                for (t, tri) in part.triangles.iter().enumerate() {
                    if let Some(bw) = weighted_lava_bw {
                        if tri.iter().all(|&vi| bw[vi as usize] <= 0.01) {
                            continue;
                        }
                    }
                    if check_dead_quarter_uv {
                        let cols = inst.colors.as_ref().unwrap();
                        if tri.iter().all(|&vi| cols[vi as usize][3] <= 1e-3) {
                            let map = &part.uv_maps[0];
                            let in_half = |x: f32, hi: bool| {
                                if hi { (0.499..=1.001).contains(&x) } else { (-0.001..=0.501).contains(&x) }
                            };
                            let quarter_tri = [(false, false), (false, true), (true, false), (true, true)]
                                .into_iter()
                                .any(|(hu, hv)| {
                                    map[t].iter().all(|&ui| {
                                        let [u, v] = part.uvs[ui as usize];
                                        in_half(u, hu) && in_half(v, hv)
                                    })
                                });
                            if quarter_tri {
                                continue;
                            }
                        }
                    }
                    emitted_tris += 1;
                    for corner in corner_order {
                        let vi = tri[corner] as usize;
                        let position = transform_point(&inst.transform, mesh.vertices[vi]);
                        center += Vec3::from(position);
                        let normal = mesh
                            .normals
                            .get(vi)
                            .map(|&n| {
                                let wn = normal_mat * Vec3::from(n);
                                if wn.length_squared() > 1e-8 { wn.normalize().into() } else { [0.0; 3] }
                            })
                            .unwrap_or([0.0; 3]);
                        // Preserve Rayman 3's baked overbright vertex lighting (values > 1.0)
                        // with a gentle shoulder so lit pools retain their depth and contrast.
                        let light = inst.colors.as_ref().map_or([1.0; 4], |c| {
                            let soft = |x: f32| {
                                if x <= 0.0 {
                                    0.0
                                } else if x <= 1.0 {
                                    x
                                } else {
                                    let over = x - 1.0;
                                    1.0 + (over / (1.0 + over)) * 0.45
                                }
                            };
                            let c = c[vi];
                            [soft(c[0]), soft(c[1]), soft(c[2]), c[3].clamp(0.0, 1.0)]
                        });
                        let color = if unlit_additive {
                            [1.0, 1.0, 1.0, diffuse[3]]
                        } else {
                            [
                                (light[0] * diffuse[0]).max(ambient[0]),
                                (light[1] * diffuse[1]).max(ambient[1]),
                                (light[2] * diffuse[2]).max(ambient[2]),
                                light[3] * diffuse[3],
                            ]
                        };
                        let mut uv = [[0.0; 2]; MAX_LAYERS];
                        let mut weights = [1.0; MAX_LAYERS];
                        for (k, layer) in layers.iter().enumerate() {
                            if !part.uv_maps.is_empty() {
                                let map = &part.uv_maps[layer.uv_map as usize % part.uv_maps.len()];
                                let [u, v] = part.uvs[map[t][corner] as usize];
                                // the texture decoder flips rows to top-down
                                uv[k] = [u, 1.0 - v];
                            }
                            if !(k == 0 && layer.operation == 2 && out.materials[index].water().is_none()) {
                                if let Some(w) = mesh.blend_weights.get(layer.blend_index as usize).and_then(|w| w.as_ref()) {
                                    weights[k] = w[vi];
                                }
                            }
                        }
                        out.vertices.push(Vertex { position, color, uv0: uv[0], uv1: uv[1], weights, wind: [0.0; 4], normal });
                    }
                }
                if moves {
                    out.plant_triangles += part.triangles.len();
                    let corners: Vec<(u16, Vec3)> = part
                        .triangles
                        .iter()
                        .flat_map(|tri| corner_order.into_iter().map(|c| tri[c]))
                        .zip(&out.vertices[start as usize..])
                        .map(|(vi, v)| (vi, Vec3::from(v.position)))
                        .collect();
                    let hanging = out.materials[index].foliage().is_some_and(|f| f.hanging);
                    for (v, w) in out.vertices[start as usize..].iter_mut().zip(super::foliage::wind_data(&corners, hanging)) {
                        v.wind = w;
                    }
                }
                let end = out.vertices.len() as u32;
                if end > start {
                    // Seal tiny ~0.10u authored perimeter gaps between `Flash_30`'s horizontal
                    // `Ipo2` mirror floors (`nodes 93, 120, 142`) and their surrounding opaque
                    // room walls so the level's `#000080` clear color never peeks through as a
                    // hairline blue seam along the baseboards.
                    if is_planar_mirror {
                        let (mut mlo, mut mhi) = (Vec3::MAX, Vec3::MIN);
                        for v in &out.vertices[start as usize..end as usize] {
                            let p = Vec3::from(v.position);
                            mlo = mlo.min(p);
                            mhi = mhi.max(p);
                        }
                        if (mhi.z - mlo.z) < 0.25 && (mhi.x - mlo.x) > 4.0 && (mhi.y - mlo.y) > 4.0 {
                            let cx = 0.5 * (mlo.x + mhi.x);
                            let cy = 0.5 * (mlo.y + mhi.y);
                            let sx = 1.0 + 0.36 / (mhi.x - mlo.x);
                            let sy = 1.0 + 0.36 / (mhi.y - mlo.y);
                            for v in &mut out.vertices[start as usize..end as usize] {
                                v.position[0] = cx + (v.position[0] - cx) * sx;
                                v.position[1] = cy + (v.position[1] - cy) * sy;
                            }
                        }
                    }
                    let positions: Vec<Vec3> = out.vertices[start as usize..].iter().map(|v| Vec3::from(v.position)).collect();
                    let (lo, hi) = positions.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
                    let box_w = (hi.x - lo.x).max(hi.y - lo.y);
                    let box_h = hi.z - lo.z;
                    let layer0_path = out.textures[out.materials[index].layers[0].texture].path.as_str();
                    let flame_pal = super::flame::flame_palette(layer0_path);
                    let is_torch_flame = !initially_hidden && !flipped && flame_pal.is_some() && box_w < 6.0 && box_h > 0.12 && box_h < 12.0;
                    let portal_pal = (!initially_hidden && !flipped && !is_torch_flame)
                        .then(|| super::flame::portal_palette(&out.level_name, layer0_path, box_w, box_h, mesh.look_at))
                        .flatten();
                    if let Some(palette) = portal_pal {
                        portal_parts.push((lo, hi, palette, sector));
                    }
                    let is_factory_smoke = !initially_hidden
                        && !flipped
                        && layer0_path.contains("fac_smoke2")
                        && box_h > 4.0;
                    if is_factory_smoke {
                        // Replace flat 2D furnace/spout smoke cards (`factory/fac_smoke2.gf`)
                        // with true 3D raymarched volumetric billowing smoke plumes in Modern mode.
                        // Cluster multi-spout meshes (e.g. `Fact_55` node 162) along Y into
                        // individual plumes so each smelter spout gets its own rising column.
                        let mut sorted_pts = positions.clone();
                        sorted_pts.sort_by(|a, b| a.y.total_cmp(&b.y));
                        let mut clusters: Vec<(Vec3, Vec3)> = Vec::new();
                        if hi.y - lo.y > 16.0 {
                            for p in sorted_pts {
                                if let Some(last) = clusters.last_mut() {
                                    if (p.y - last.1.y).abs() < 4.0 {
                                        last.0 = last.0.min(p);
                                        last.1 = last.1.max(p);
                                        continue;
                                    }
                                }
                                clusters.push((p, p));
                            }
                        } else {
                            clusters.push((lo, hi));
                        }
                        for (clo, chi) in clusters {
                            let ch = (chi.z - clo.z).max(6.0);
                            let cw = (chi.x - clo.x).max(chi.y - clo.y);
                            let (c, radius, half_height) = if ch < 18.0 {
                                // Smelter spout plumes rising above the pouring lava streams.
                                let hh = (ch * 0.58).clamp(6.0, 7.6);
                                let rad = 2.55;
                                let c = Vec3::new(
                                    (clo.x + chi.x) * 0.5 + 0.25,
                                    (clo.y + chi.y) * 0.5,
                                    clo.z + hh * 0.78,
                                );
                                (c, rad, hh)
                            } else {
                                // Tall furnace chimney stacks.
                                let hh = (ch * 0.52).clamp(10.0, 20.0);
                                let rad = (cw * 0.42).clamp(3.2, 5.2);
                                let c = (clo + chi) * 0.5;
                                (c, rad, hh)
                            };
                            let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
                            out.flames.push(super::flame::FlameInstance {
                                center: c,
                                radius,
                                half_height,
                                palette: 6,
                                seed,
                                sector,
                                node: Some(inst.node),
                            });
                        }
                    }
                    let is_tower_fire = !initially_hidden
                        && !flipped
                        && layer0_path.contains("fire_spritegen");
                    if is_tower_fire {
                        // Replace flat 2D `tower/tow_fire_spritegen.gf` hearth/brazier
                        // sprite cards with rich 3D volumetric turquoise-cyan flames in
                        // Modern mode (Classic 2003 keeps the authored sprite quads).
                        // Cluster triangles by 3D AABB proximity so multi-hearth draws
                        // (e.g. `Tower_10` nodes 235, 288, 326) emit per-hearth flames.
                        let mut clusters: Vec<(Vec3, Vec3, Vec<Vec3>)> = Vec::new();
                        for tri in out.vertices[start as usize..end as usize].chunks_exact(3) {
                            let pts = [
                                Vec3::from(tri[0].position),
                                Vec3::from(tri[1].position),
                                Vec3::from(tri[2].position),
                            ];
                            let tc = (pts[0] + pts[1] + pts[2]) / 3.0;
                            if let Some(cl) = clusters.iter_mut().find(|(clo, chi, _)| {
                                tc.x >= clo.x - 5.0
                                    && tc.x <= chi.x + 5.0
                                    && tc.y >= clo.y - 5.0
                                    && tc.y <= chi.y + 5.0
                                    && tc.z >= clo.z - 5.0
                                    && tc.z <= chi.z + 5.0
                            }) {
                                for p in pts {
                                    cl.0 = cl.0.min(p);
                                    cl.1 = cl.1.max(p);
                                    cl.2.push(p);
                                }
                            } else {
                                let lo_t = pts[0].min(pts[1]).min(pts[2]);
                                let hi_t = pts[0].max(pts[1]).max(pts[2]);
                                clusters.push((lo_t, hi_t, pts.to_vec()));
                            }
                        }
                        let pal = flame_pal.unwrap_or(7);
                        for (clo, chi, pts) in clusters {
                            let ch = (chi.z - clo.z).max(1.5);
                            // Find the farthest horizontal pair `(p_a, p_b)` so diagonal
                            // hearth alcoves (e.g. `Tower_10` nodes 268/269/317/326) align
                            // their multi-flame row precisely across the hearth mouth.
                            let mut best_d2 = 0.0f32;
                            let mut p_a = (clo + chi) * 0.5;
                            let mut p_b = p_a;
                            for i in 0..pts.len() {
                                for j in (i + 1)..pts.len() {
                                    let d2 = pts[i].truncate().distance_squared(pts[j].truncate());
                                    if d2 > best_d2 {
                                        best_d2 = d2;
                                        p_a = pts[i];
                                        p_b = pts[j];
                                    }
                                }
                            }
                            let span = best_d2.sqrt();
                            if span > 3.2 {
                                // Wide hearth alcove (~5.8u wide): 3 overlapping volumetric
                                // turquoise-cyan flames spanning the mouth.
                                for &(t, h_scale, r_scale) in &[(0.24f32, 0.56f32, 0.96f32), (0.50, 0.68, 1.12), (0.76, 0.56, 0.96)] {
                                    let xy = p_a.truncate().lerp(p_b.truncate(), t);
                                    let hh = (ch * h_scale).clamp(1.25, 2.35);
                                    let rad = (span * 0.22 * r_scale).clamp(0.95, 1.48);
                                    let c = Vec3::new(xy.x, xy.y, clo.z + hh * 0.80);
                                    let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
                                    out.flames.push(super::flame::FlameInstance {
                                        center: c,
                                        radius: rad,
                                        half_height: hh,
                                        palette: pal,
                                        seed,
                                        sector,
                                        node: Some(inst.node),
                                    });
                                }
                            } else {
                                // Tall brazier / pillar flame (~1.6u wide, 2.1..3.5u high).
                                let hh = (ch * 0.56).clamp(0.95, 2.15);
                                let rad = (span * 0.55).clamp(0.75, 1.20);
                                let c = Vec3::new((clo.x + chi.x) * 0.5, (clo.y + chi.y) * 0.5, clo.z + hh * 0.86);
                                let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
                                out.flames.push(super::flame::FlameInstance {
                                    center: c,
                                    radius: rad,
                                    half_height: hh,
                                    palette: pal,
                                    seed,
                                    sector,
                                    node: Some(inst.node),
                                });
                            }
                        }
                    }
                    let is_volumetric_fx = is_torch_flame || portal_pal.is_some() || is_factory_smoke || is_tower_fire;
                    if let (true, false, Some(palette)) = (is_torch_flame, is_tower_fire, flame_pal) {
                        let (c, half_height, radius) = if box_h > 5.5 {
                            // Tall outdoor campfire billboards (e.g. `Wood_10` nodes 259/296, h≈9.4u):
                            // anchor a natural volumetric fire column to the log base instead of letting
                            // an oversized flame tower through overhead arches.
                            let half_height = (box_h * 0.30).min(2.6);
                            let radius = (box_w * 0.48).clamp(0.85, 1.65);
                            let c = Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z + half_height * 0.92);
                            (c, half_height, radius)
                        } else {
                            let c = (lo + hi) * 0.5;
                            let half_height = (box_h * 0.56).max(0.45);
                            let radius = (box_w * 0.48).clamp(half_height * 0.44, half_height * 0.85);
                            (c, half_height, radius)
                        };
                        let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
                        out.flames.push(super::flame::FlameInstance {
                            center: c,
                            radius,
                            half_height,
                            palette,
                            seed,
                            sector,
                            node: Some(inst.node),
                        });
                    }
                    if mesh.look_at != 0 && !initially_hidden && !flipped {
                        // Keep local-space vertices so we can billboard around the IPO origin each frame.
                        let inv = inst_mat.inverse();
                        let local_vertices: Vec<Vertex> = out.vertices[start as usize..]
                            .iter()
                            .map(|v| {
                                let lp = inv.transform_point3(Vec3::from(v.position));
                                Vertex { position: lp.into(), normal: [0.0; 3], ..*v }
                            })
                            .collect();
                        out.vertices.truncate(start as usize);
                        out.static_billboards.push(StaticBillboard {
                            local_vertices,
                            transform: inst_mat,
                            look_at: mesh.look_at,
                            material: index,
                            sector,
                            node: inst.node,
                            is_flame: is_volumetric_fx,
                        });
                        continue;
                    }
                    out.triangles += emitted_tris;
                    let m = &out.materials[index];
                    let plane = if m.reflective() || m.water().is_some() {
                        horizontal_plane(&positions).or_else(|| {
                            m.water().filter(|w| w.portal).and_then(|_| {
                                let normals: Vec<Vec3> = out.vertices[start as usize..end as usize]
                                    .iter()
                                    .map(|v| Vec3::from(v.normal))
                                    .collect();
                                vertical_plane(&positions, &normals)
                            })
                        })
                    } else {
                        None
                    };
                    if !initially_hidden
                        && !flipped
                        && plane.is_none()
                        && m.water().is_some_and(|w| !w.lava && !w.acid && !w.portal && !w.glacier)
                        && (hi.z - lo.z) > 1.5
                    {
                        let mut tris = Vec::new();
                        let mut c_lo = Vec3::splat(f32::INFINITY);
                        let mut c_hi = Vec3::splat(f32::NEG_INFINITY);
                        for tri in out.vertices[start as usize..end as usize].chunks_exact(3) {
                            let a = Vec3::from(tri[0].position);
                            let b = Vec3::from(tri[1].position);
                            let c = Vec3::from(tri[2].position);
                            let n = (b - a).cross(c - a);
                            let len = n.length();
                            if len > 1e-4 {
                                let unit_n = n / len;
                                if unit_n.z.abs() < 0.72 {
                                    c_lo = c_lo.min(a).min(b).min(c);
                                    c_hi = c_hi.max(a).max(b).max(c);
                                    tris.push(([a, b, c], unit_n));
                                }
                            }
                        }
                        if !tris.is_empty() {
                            out.water_curtains.push(WaterCurtain { lo: c_lo, hi: c_hi, tris });
                        }
                    }
                    let is_cauldron_potion = !initially_hidden
                        && !flipped
                        && (end - start) >= 60
                        && layer0_path.starts_with("sfx/smoke00")
                        && layer0_path.ends_with("txy.gf")
                        && {
                            let dx = hi.x - lo.x;
                            let dy = hi.y - lo.y;
                            let dz = hi.z - lo.z;
                            dx > 3.0 && dy > 3.0 && dx < 16.0 && dy < 16.0 && dz < 3.0 && (dx / dy) > 0.75 && (dx / dy) < 1.35
                        };
                    if is_cauldron_potion {
                        let center_xy = [(lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5];
                        let radius = ((hi.x - lo.x).max(hi.y - lo.y) * 0.5).max(1.0);
                        let mean_z = (lo.z + hi.z) * 0.5;
                        legacy_cauldrons.push((inst.node, sector, center_xy, radius, mean_z));
                    }
                    let mut draw_modern_vertices = None;
                    if let (Some(rw), Some(rcols)) = (rw_static, rw_colors.as_ref()) {
                        if let Some(rw_part) = rw.parts.iter().find(|p| p.part_index == part_idx) {
                            let m_start = out.vertices.len() as u32;
                            for tri in rw_part.corners.chunks_exact(3) {
                                for corner in corner_order {
                                    let (vi, uv0) = tri[corner];
                                    let idx = vi as usize;
                                    let Some(&lp) = rw.vertices.get(idx) else { continue };
                                    let position = transform_point(&inst.transform, lp.into());
                                    let ln = rw.normals.get(idx).copied().unwrap_or(Vec3::Z);
                                    let wn = normal_mat * ln;
                                    let normal = if wn.length_squared() > 1e-8 { wn.normalize().into() } else { [0.0; 3] };
                                    let light = rcols.get(idx).copied().unwrap_or([1.0; 4]);
                                    let color = if unlit_additive {
                            [1.0, 1.0, 1.0, diffuse[3]]
                        } else {
                            [
                                (light[0] * diffuse[0]).max(ambient[0]),
                                (light[1] * diffuse[1]).max(ambient[1]),
                                (light[2] * diffuse[2]).max(ambient[2]),
                                light[3] * diffuse[3],
                            ]
                        };
                                    out.vertices.push(Vertex {
                                        position,
                                        color,
                                        uv0,
                                        uv1: uv0,
                                        weights: [1.0; 2],
                                        wind: [0.0; 4],
                                        normal,
                                    });
                                }
                            }
                            let m_end = out.vertices.len() as u32;
                            if m_end > m_start {
                                draw_modern_vertices = Some(m_start..m_end);
                            }
                        }
                    }
                    // Hide `lept_15`'s legacy low-res green bomb explosion SPO (`node=35`,
                    // `leptys/lep_schok.gf` + `leptys/lep_h_shock.gf`) in Modern mode where
                    // our refractive shockwave dome + volumetric fireball + dynamic light
                    // replace it, while Classic 2003 mode keeps the original SPO untouched.
                    let is_legacy_bomb_shock =
                        layer0_path == "leptys/lep_schok.gf" || layer0_path == "leptys/lep_h_shock.gf";
                    mirrored.push(flipped);
                    out.draws.push(DrawData {
                        vertices: start..end,
                        modern_vertices: draw_modern_vertices,
                        node: inst.node,
                        sector,
                        material: index,
                        center: (center / (end - start) as f32).into(),
                        lo: lo.into(),
                        hi: hi.into(),
                        plane: plane.map(|(n, d)| (n.into(), d)),
                        initially_hidden,
                        double_sided,
                        is_flame: is_volumetric_fx,
                        is_cauldron_legacy: is_cauldron_potion || is_legacy_bomb_shock,
                        modern_only: false,
                        reflection_only: is_flash30_refl,
                        no_reflection: inst.no_reflection,
                        diamond_material: draw_diamond_mat,
                    });
                    // Emit companion additive draws for 3+ layer materials (e.g.
                    // `sk8_00` `node 241` & `sk8_20` `node 277` 3-layer warp/galaxy nebulae)
                    // without inflating `Vertex` for the rest of the engine.
                    if let Some(m) = material.filter(|m| m.layers.len() > MAX_LAYERS) {
                        for extra_layer in &m.layers[MAX_LAYERS..] {
                            if extra_layer.operation != 1 {
                                continue;
                            }
                            let extra_tex = match TextureInfo::read(&level.memory, extra_layer.texture) {
                                Ok(info) if !info.name.is_empty() => out.texture(&info, &mut texture_slots, resolve),
                                _ => continue,
                            };
                            let [su, sv] = extra_layer.scroll_speed();
                            let extra_mat = out.materials.len();
                            out.materials.push(MaterialData {
                                // `Rayman3.exe` (`0x485e20..0x485eaa`): layer scroll speeds are in
                                // UV units per millisecond (`u += dt_ms * su`), so multiply by 1000.
                                layers: vec![LayerData { texture: extra_tex, wrap: extra_layer.wrap(), scroll: [su * 1000.0, -sv * 1000.0], sphere_map: extra_layer.is_sphere_mapped() }],
                                layer0_op: 1,
                                operation: 0,
                                additive: true,
                                weighted: false,
                                cull: false,
                                animation: Vec::new(),
                                skin_textures: Vec::new(),
                                modern: None,
                                receives_shadow: false,
                                source: Some(m.at),
                                sector_fog,
                                glitch_wall: false,
                            });
                            let e_start = out.vertices.len() as u32;
                            for (t, tri) in part.triangles.iter().enumerate() {
                                for corner in corner_order {
                                    let vi = tri[corner] as usize;
                                    let position = transform_point(&inst.transform, mesh.vertices[vi]);
                                    let uv0 = if !part.uv_maps.is_empty() {
                                        let map = &part.uv_maps[extra_layer.uv_map as usize % part.uv_maps.len()];
                                        let [u, v] = part.uvs[map[t][corner] as usize];
                                        [u, 1.0 - v]
                                    } else {
                                        [0.0; 2]
                                    };
                                    let w0 = mesh
                                        .blend_weights
                                        .get(extra_layer.blend_index as usize)
                                        .and_then(|w| w.as_ref())
                                        .map_or(1.0, |w| w[vi]);
                                    out.vertices.push(Vertex {
                                        position,
                                        color: [1.0, 1.0, 1.0, diffuse[3]],
                                        uv0,
                                        uv1: [0.0; 2],
                                        weights: [w0, 1.0],
                                        wind: [0.0; 4],
                                        normal: [0.0; 3],
                                    });
                                }
                            }
                            let e_end = out.vertices.len() as u32;
                            if e_end > e_start {
                                mirrored.push(flipped);
                                out.draws.push(DrawData {
                                    vertices: e_start..e_end,
                                    modern_vertices: None,
                                    node: inst.node,
                                    sector,
                                    material: extra_mat,
                                    center: (center / (end - start) as f32).into(),
                                    lo: lo.into(),
                                    hi: hi.into(),
                                    plane: None,
                                    initially_hidden,
                                    double_sided: true,
                                    is_flame: false,
                                    is_cauldron_legacy: false,
                                    modern_only: false,
                                    reflection_only: is_flash30_refl,
                                    no_reflection: inst.no_reflection,
                                    diamond_material: None,
                                });
                            }
                        }
                    }
                }
            }
        }
        out.texture_slots = texture_slots;
        out.sorcerer_shield_material = out.materials.len();
        out.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: true,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: Some(ModernLook::Bubble(crate::modern::BubbleLook {
                ior: 1.36,
                iridescence: 1.65,
                dispersion: 0.88,
                specular: 1.85,
                arcane: true,
                world_scale: 1.0,
            })),
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        out.boss_bubble_shield_material = out.materials.len();
        out.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: true,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: Some(ModernLook::Bubble(crate::modern::BubbleLook {
                ior: 1.38,
                iridescence: 1.75,
                dispersion: 0.90,
                specular: 1.95,
                arcane: true,
                world_scale: 0.11,
            })),
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        out.shockwave_refract_material = out.materials.len();
        out.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: true,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: Some(ModernLook::Shockwave(ShockwaveLook {
                strength: 1.55,
                dispersion: 0.72,
            })),
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        out.teensie_magic_material = out.materials.len();
        out.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: true,
            weighted: false,
            cull: false,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: None,
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        // Procedural 16x16 soft torn-rubber flake alpha texture for balloon pops (`LaunchAGO(3500)`):
        // guarantees smooth alpha transparency with zero black square corners.
        let shred_tex = {
            let mut rgba = vec![0u8; 16 * 16 * 4];
            for y in 0..16usize {
                for x in 0..16usize {
                    let fx = (x as f32 + 0.5) / 8.0 - 1.0;
                    let fy = (y as f32 + 0.5) / 8.0 - 1.0;
                    let ang = fy.atan2(fx);
                    let r = (fx * fx + fy * fy).sqrt();
                    // Slightly jagged torn-rubber silhouette inside the unit circle.
                    let edge = 0.72 + 0.14 * (ang * 3.0 + 0.6).sin() + 0.08 * (ang * 5.0 - 0.4).cos();
                    let a = ((edge - r) / 0.16).clamp(0.0, 1.0);
                    let shade = (220.0 + 35.0 * (1.0 - r.min(1.0))).round() as u8;
                    let i = (y * 16 + x) * 4;
                    rgba[i] = shade;
                    rgba[i + 1] = shade;
                    rgba[i + 2] = shade;
                    rgba[i + 3] = (a * 255.0).round() as u8;
                }
            }
            let data = TextureData::from_images(vec![Image {
                width: 16,
                height: 16,
                rgba,
            }])
            .expect("16x16 procedural balloon shred texture");
            let idx = out.textures.len();
            out.textures.push(TextureSlot {
                data,
                transparent: true,
                light: false,
                source: None,
                path: "<procedural:balloon_shred>".into(),
            });
            idx
        };
        out.balloon_shred_material = out.materials.len();
        out.materials.push(MaterialData {
            layers: vec![LayerData {
                texture: shred_tex,
                wrap: Wrap { repeat_u: false, repeat_v: false, mirror_u: false, mirror_v: false },
                scroll: [0.0; 2],
                sphere_map: false,
            }],
            layer0_op: 3,
            operation: 0,
            additive: false,
            weighted: false,
            cull: false,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: None,
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        out.build_custom_cauldrons(&legacy_cauldrons, &mut mirrored);
        // Merge co-located flat 2D portal layers (sparkle clouds + shootingstar
        // ribbons + rainbow crown) into one cohesive 3D volumetric portal instance.
        let mut portal_clusters: Vec<(Vec3, Vec3, u32, Option<NodeId>)> = Vec::new();
        for (lo, hi, pal, sec) in portal_parts {
            let c = (lo + hi) * 0.5;
            if let Some(cl) = portal_clusters.iter_mut().find(|(clo, chi, _, csec)| {
                let cc = (*clo + *chi) * 0.5;
                (*csec == sec || csec.is_none() || sec.is_none())
                    && (cc.x - c.x).hypot(cc.y - c.y) < 9.0
                    && hi.z >= clo.z - 10.0
                    && lo.z <= chi.z + 10.0
            }) {
                cl.0 = cl.0.min(lo);
                cl.1 = cl.1.max(hi);
                if pal == 3 {
                    cl.2 = 3;
                }
                if cl.3.is_none() {
                    cl.3 = sec;
                }
            } else {
                portal_clusters.push((lo, hi, pal, sec));
            }
        }
        for (lo, hi, palette, sector) in portal_clusters {
            let c = (lo + hi) * 0.5;
            let span_xy = (hi.x - lo.x).max(hi.y - lo.y);
            let span_z = (hi.z - lo.z).max(2.0);
            let radius = (span_xy * 0.52).clamp(2.2, 11.5);
            let half_height = (span_z * 0.54).clamp(2.2, 11.0);
            let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
            out.flames.push(super::flame::FlameInstance {
                center: c,
                radius,
                half_height,
                palette,
                seed,
                sector,
                node: None,
            });
        }
        // Only allocate the lightweight radial water-droplet material in levels that have liquid water
        // (horizontal swamp oceans using `mar_eau2.gf` + `mar_eau3_reflect` still carry `portal = true`
        // for vertical mirrors like Bégoniax's, so only exclude lava and dry solid mirrors `waves < 0.01`).
        let has_real_water = out
            .materials
            .iter()
            .any(|m| m.water().is_some_and(|w| !w.lava && !w.glacier && !(w.portal && w.waves < 0.01)));
        if has_real_water {
            let drop_tex = out.textures.len();
            out.textures.push(TextureSlot {
                path: "<procedural:water_droplet>".into(),
                source: None,
                data: build_soft_steam_texture(),
                transparent: true,
                light: false,
            });
            let drop_mat = out.materials.len();
            out.materials.push(MaterialData {
                layers: vec![LayerData {
                    texture: drop_tex,
                    wrap: Wrap { repeat_u: false, repeat_v: false, mirror_u: false, mirror_v: false },
                    scroll: [0.0; 2],
                    sphere_map: false,
                }],
                layer0_op: 3,
                operation: 0,
                additive: false,
                weighted: false,
                cull: false,
                animation: Vec::new(),
                skin_textures: Vec::new(),
                modern: None,
                receives_shadow: false,
                source: None,
                sector_fog: SectorFogOverride::Inherit,
                glitch_wall: false,
            });
            out.water_droplet_material = Some(drop_mat);
        }
        out.build_factory_chute_glass(&mut mirrored);
        out.build_factory_lava_pours(&mut mirrored);
        out.build_factory_lamp_glows(&sectors);
        out.recess_coplanar_riverbeds();
        out.build_cloth(&mirrored);
        out.camera_collision = out.solid_surfaces();
        if super::rain::rain_preset_for_level(&out.level_name).active() {
            out.sky_height_map = super::rain::SkyHeightMap::build(&out);
        }
        super::static_geo::refine_static_geometry(&mut out);
        out.pin_deform_boundaries();
        out
    }

    /// Computes a watertight per-vertex snow deformation mask in `v.wind[3]`
    /// (`0.0` = pinned seam/boundary vertex, `1.0` = interior deformable snow)
    /// across ALL static draws so footprint & snowball vertex depression in
    /// `level.wgsl` never tears open gaps along snow-to-ice, snow-to-wood,
    /// snow-to-wall, or sector boundaries (e.g. `mount_50` ice cave floors).
    fn pin_deform_boundaries(&mut self) {
        let has_any_deform = self.draws.iter().any(|d| {
            !d.is_flame
                && !d.reflection_only
                && self.materials[d.material].surface().is_some_and(|sf| sf.deform > 0.01)
        });
        if !has_any_deform {
            return;
        }
        #[inline]
        fn vkey(p: [f32; 3]) -> [i32; 3] {
            [(p[0] * 100.0).round() as i32, (p[1] * 100.0).round() as i32, (p[2] * 100.0).round() as i32]
        }
        let mut pinned: HashSet<[i32; 3]> = HashSet::new();
        let mut deform_edges: HashMap<([i32; 3], [i32; 3]), u16> = HashMap::new();
        let mut deform_draw_indices = Vec::new();
        for (di, d) in self.draws.iter().enumerate() {
            if d.is_flame || d.reflection_only {
                continue;
            }
            let m = &self.materials[d.material];
            let is_deform = m.surface().is_some_and(|sf| sf.deform > 0.01)
                && blend_of(m, &self.textures, true) == Blend::Opaque
                && !m.weighted
                && !m.additive
                && m.foliage().is_none()
                && m.water().is_none();
            let verts = match &d.modern_vertices {
                Some(r) => &self.vertices[r.start as usize..r.end as usize],
                None => &self.vertices[d.vertices.start as usize..d.vertices.end as usize],
            };
            if is_deform {
                deform_draw_indices.push(di);
                for tri in verts.chunks_exact(3) {
                    let ks = [vkey(tri[0].position), vkey(tri[1].position), vkey(tri[2].position)];
                    let p0 = Vec3::from(tri[0].position);
                    let p1 = Vec3::from(tri[1].position);
                    let p2 = Vec3::from(tri[2].position);
                    let fn_z = (p1 - p0).cross(p2 - p0).normalize_or_zero().z;
                    for j in 0..3 {
                        if fn_z <= 0.54 || tri[j].normal[2] <= 0.54 {
                            pinned.insert(ks[j]);
                        }
                    }
                    for &(a, b) in &[(0, 1), (1, 2), (2, 0)] {
                        if ks[a] == ks[b] {
                            continue;
                        }
                        let ekey = if ks[a] < ks[b] { (ks[a], ks[b]) } else { (ks[b], ks[a]) };
                        *deform_edges.entry(ekey).or_insert(0) += 1;
                    }
                }
            } else {
                for v in verts {
                    pinned.insert(vkey(v.position));
                }
            }
        }
        // Any open/boundary edge of the deformable snow sheet (count != 2) must stay pinned.
        for ((ka, kb), count) in deform_edges {
            if count != 2 {
                pinned.insert(ka);
                pinned.insert(kb);
            }
        }
        for di in deform_draw_indices {
            let d = &self.draws[di];
            if let Some(r) = &d.modern_vertices {
                for v in &mut self.vertices[r.start as usize..r.end as usize] {
                    v.wind[3] = if pinned.contains(&vkey(v.position)) { 0.0 } else { 1.0 };
                }
            }
            for v in &mut self.vertices[d.vertices.start as usize..d.vertices.end as usize] {
                v.wind[3] = if pinned.contains(&vkey(v.position)) { 0.0 } else { 1.0 };
            }
        }
    }

    /// Replaces coarse legacy cauldron potion meshes (e.g. `Swamp_60` `node=213`)
    /// with a sealed deep interior cauldron basin liner and a high-resolution
    /// polar "waterline" mesh fitted snugly inside the enclosing copper cauldron
    /// rim (`mar_cauldron4.gf`), ready for real 3D wave/blister geometry
    /// animation, modern acid shading, GPU ripples, rising 3D bubbles, and steam.
    fn build_custom_cauldrons(
        &mut self,
        legacy_cauldrons: &[(NodeId, Option<NodeId>, [f32; 2], f32, f32)],
        mirrored: &mut Vec<bool>,
    ) {
        if legacy_cauldrons.is_empty() {
            return;
        }
        // 1. Opaque dark-jade basin liner material (seals the hollow copper pot underneath
        //    so depth-buffer thickness produces a natural rim meniscus & deep cauldron glow).
        let basin_mat = self.materials.len();
        self.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: false,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: None,
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });

        // 2. Modern witch-potion acid waterline material (shared by the 3D animated
        //    waterline disk, translucent rising 3D bubbles, and popping splash droplets).
        let water_mat = self.materials.len();
        self.materials.push(MaterialData {
            layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: true,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: Some(ModernLook::Water(WaterLook {
                color: Some([0.24, 0.92, 0.08]),
                clarity: 0.42,
                waves: 0.62,
                acid: true,
                portal: false,
                lava: false,
                glacier: false,
            })),
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        self.cauldron_water_material = Some(water_mat);

        // 3. Soft procedural wispy cloud texture for rising luminous cauldron steam.
        let steam_tex = self.textures.len();
        self.textures.push(TextureSlot {
            path: String::from("__cauldron_steam__"),
            source: None,
            data: build_soft_steam_texture(),
            transparent: true,
            light: true,
        });
        let steam_mat = self.materials.len();
        self.materials.push(MaterialData {
            layers: vec![LayerData {
                texture: steam_tex,
                wrap: Wrap { repeat_u: false, repeat_v: false, mirror_u: false, mirror_v: false },
                scroll: [0.0; 2],
                sphere_map: false,
            }],
            layer0_op: 1,
            operation: 0,
            additive: true,
            weighted: false,
            cull: false,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: None,
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });
        self.cauldron_steam_material = Some(steam_mat);

        for &(legacy_node, legacy_sector, fallback_xy, fallback_r, fallback_z) in legacy_cauldrons {
            // Fit directly to the enclosing copper cauldron pot (`mar_cauldron*`) if present.
            let pot_fit = self.draws.iter().find_map(|d| {
                let is_pot = self.materials[d.material]
                    .layers
                    .iter()
                    .any(|l| self.textures[l.texture].path.contains("mar_cauldron"));
                if !is_pot
                    || fallback_xy[0] < d.lo[0]
                    || fallback_xy[0] > d.hi[0]
                    || fallback_xy[1] < d.lo[1]
                    || fallback_xy[1] > d.hi[1]
                {
                    return None;
                }
                let pot_verts = &self.vertices[d.vertices.start as usize..d.vertices.end as usize];
                let approx_xy = [(d.lo[0] + d.hi[0]) * 0.5, (d.lo[1] + d.hi[1]) * 0.5];
                let z_cut = d.lo[2] + (d.hi[2] - d.lo[2]) * 0.65;
                let mut r_min = f32::INFINITY;
                for v in pot_verts {
                    if v.position[2] > z_cut {
                        let r = (v.position[0] - approx_xy[0]).hypot(v.position[1] - approx_xy[1]);
                        if r > 1.0 {
                            r_min = r_min.min(r);
                        }
                    }
                }
                if !r_min.is_finite() {
                    return None;
                }
                // Average unique inner-throat ring vertices for sub-millimeter circle center & rim height.
                let mut seen: HashMap<[i32; 3], [f32; 3]> = HashMap::new();
                for v in pot_verts {
                    if v.position[2] > z_cut {
                        let r = (v.position[0] - approx_xy[0]).hypot(v.position[1] - approx_xy[1]);
                        if r <= r_min + 0.14 {
                            let key = [
                                (v.position[0] * 200.0).round() as i32,
                                (v.position[1] * 200.0).round() as i32,
                                (v.position[2] * 200.0).round() as i32,
                            ];
                            seen.entry(key).or_insert(v.position);
                        }
                    }
                }
                if seen.len() < 8 {
                    return None;
                }
                let n = seen.len() as f32;
                let cx = seen.values().map(|p| p[0]).sum::<f32>() / n;
                let cy = seen.values().map(|p| p[1]).sum::<f32>() / n;
                let z_throat = seen.values().map(|p| p[2]).sum::<f32>() / n;
                let r_throat = seen.values().map(|p| (p[0] - cx).hypot(p[1] - cy)).sum::<f32>() / n;
                Some((d.node, d.sector, [cx, cy], r_throat, z_throat))
            });

            let (owner_node, owner_sector, center_xy, r_throat, z_throat) = pot_fit.unwrap_or((
                legacy_node,
                legacy_sector,
                fallback_xy,
                (fallback_r - 0.28).max(2.0),
                fallback_z - 0.15,
            ));

            // Seat the waterline cleanly inside the copper wall thickness (`r_inner ≈ 4.93..r_outer ≈ 5.47`
            // at `z = z_throat + 0.23 = 3.82`) so there is never a gap or exterior bleed-through.
            let base_z = z_throat + 0.23;
            let radius = r_throat + 0.28;

            // --- Draw A: Recessed dark-emerald interior cauldron basin liner (Opaque, modern_only) ---
            let basin_start = self.vertices.len() as u32;
            let basin_profile: [(f32, f32, [f32; 4]); 6] = [
                (0.0, z_throat - 1.62, [0.06, 0.20, 0.06, 1.0]),
                (r_throat * 0.28, z_throat - 1.50, [0.05, 0.18, 0.05, 1.0]),
                (r_throat * 0.58, z_throat - 1.15, [0.04, 0.14, 0.04, 1.0]),
                (r_throat * 0.85, z_throat - 0.52, [0.03, 0.10, 0.03, 1.0]),
                (r_throat - 0.02, z_throat - 0.03, [0.02, 0.07, 0.02, 1.0]),
                (r_throat + 0.22, z_throat + 0.10, [0.02, 0.06, 0.02, 1.0]),
            ];
            emit_polar_basin(&mut self.vertices, center_xy, &basin_profile, 48);
            let basin_end = self.vertices.len() as u32;
            let basin_r = r_throat + 0.22;
            mirrored.push(false);
            self.draws.push(DrawData {
                vertices: basin_start..basin_end,
                modern_vertices: None,
                node: owner_node,
                sector: owner_sector,
                material: basin_mat,
                center: [center_xy[0], center_xy[1], z_throat - 0.75],
                lo: [center_xy[0] - basin_r, center_xy[1] - basin_r, z_throat - 1.65],
                hi: [center_xy[0] + basin_r, center_xy[1] + basin_r, z_throat + 0.12],
                plane: None,
                initially_hidden: false,
                double_sided: true,
                is_flame: false,
                is_cauldron_legacy: false,
                modern_only: true,
                reflection_only: false,
                no_reflection: false,
                diamond_material: None,
            });

            // --- Draw B: High-resolution 3D-animated cauldron waterline (Blend::Water acid, modern_only) ---
            let wl_start = self.vertices.len() as u32;
            emit_polar_waterline(&mut self.vertices, center_xy, base_z, radius, 24, 64);
            let wl_end = self.vertices.len() as u32;
            mirrored.push(false);
            self.draws.push(DrawData {
                vertices: wl_start..wl_end,
                modern_vertices: None,
                node: owner_node,
                sector: owner_sector,
                material: water_mat,
                center: [center_xy[0], center_xy[1], base_z],
                lo: [center_xy[0] - radius, center_xy[1] - radius, base_z - 0.45],
                hi: [center_xy[0] + radius, center_xy[1] + radius, base_z + 0.85],
                plane: Some(([0.0, 0.0, 1.0], base_z)),
                initially_hidden: false,
                double_sided: false,
                is_flame: false,
                is_cauldron_legacy: false,
                modern_only: true,
                reflection_only: false,
                no_reflection: false,
                diamond_material: None,
            });
            self.boiling_surfaces.push(BoilingSurfaceData {
                vertices: wl_start..wl_end,
                sector: owner_sector,
                center_xy,
                base_z,
                radius,
            });
        }
    }

    /// Detects Hoodlum Headquarters riveted vertical wall-jump chutes (`Fact_22`
    /// `node=153` & `node=181`, composed of `factory/fac_machine4.gf` + `fac_machine6.gf`
    /// with a tall rectangular front viewing slot) and seals each window slot with
    /// a curved industrial blown-glass cylinder pane rendered through our imperfect
    /// refractive glass shader (`ModernLook::Glass`, `modern_only: true`).
    fn build_factory_chute_glass(&mut self, mirrored: &mut Vec<bool>) {
        // Collect nodes that have both `fac_machine4.gf` and `fac_machine6.gf`
        let mut has_m6 = std::collections::HashSet::new();
        for d in &self.draws {
            if d.initially_hidden || d.vertices.is_empty() {
                continue;
            }
            let mat = &self.materials[d.material];
            if mat.layers.iter().any(|l| self.textures[l.texture].path == "factory/fac_machine6.gf") {
                has_m6.insert(d.node);
            }
        }
        if has_m6.is_empty() {
            return;
        }

        // Geometrically extract the 4 inner vertical window-jamb corners for each chute
        struct ChuteWindow {
            node: NodeId,
            sector: Option<NodeId>,
            base_l: [f32; 2],
            base_r: [f32; 2],
            out_dir: [f32; 2],
            z_lo: f32,
            z_hi: f32,
        }
        let mut windows: Vec<ChuteWindow> = Vec::new();
        let mut seen_nodes = std::collections::HashSet::new();

        for d in &self.draws {
            if d.initially_hidden || d.vertices.is_empty() || !has_m6.contains(&d.node) || !seen_nodes.insert(d.node) {
                continue;
            }
            let mat = &self.materials[d.material];
            if !mat.layers.iter().any(|l| self.textures[l.texture].path == "factory/fac_machine4.gf") {
                seen_nodes.remove(&d.node);
                continue;
            }
            let verts = &self.vertices[d.vertices.start as usize..d.vertices.end as usize];
            if verts.len() < 30 {
                continue;
            }
            let inv_n = 1.0 / verts.len() as f32;
            let mut cx = 0.0f32;
            let mut cy = 0.0f32;
            for v in verts {
                cx += v.position[0];
                cy += v.position[1];
            }
            let chute_center = glam::Vec2::new(cx * inv_n, cy * inv_n);

            // Deduplicate long vertical edges (dz in 4.0..8.5, horizontal drift < 0.05)
            let mut vedges: Vec<(glam::Vec2, f32, f32)> = Vec::new();
            for tri in verts.chunks_exact(3) {
                for (ia, ib) in [(0, 1), (1, 2), (2, 0)] {
                    let a = Vec3::from(tri[ia].position);
                    let b = Vec3::from(tri[ib].position);
                    let dz = (a.z - b.z).abs();
                    let dxy = (a.truncate() - b.truncate()).length();
                    if (4.0..=8.5).contains(&dz) && dxy < 0.05 {
                        let xy = (a.truncate() + b.truncate()) * 0.5;
                        let (zlo, zhi) = if a.z < b.z { (a.z, b.z) } else { (b.z, a.z) };
                        if !vedges.iter().any(|&(p, l, h)| {
                            p.distance(xy) < 0.06 && (l - zlo).abs() < 0.08 && (h - zhi).abs() < 0.08
                        }) {
                            vedges.push((xy, zlo, zhi));
                        }
                    }
                }
            }

            // Group vertical edges by shared `(z_lo, z_hi)` and find the 4-corner jamb rectangle
            let mut used = vec![false; vedges.len()];
            for i in 0..vedges.len() {
                if used[i] {
                    continue;
                }
                let (_, z0, z1) = vedges[i];
                let mut group = Vec::new();
                for j in i..vedges.len() {
                    if !used[j] && (vedges[j].1 - z0).abs() < 0.10 && (vedges[j].2 - z1).abs() < 0.10 {
                        used[j] = true;
                        group.push(vedges[j].0);
                    }
                }
                if group.len() != 4 {
                    continue;
                }
                // Identify the jamb rectangle: 2 short depth sides (~0.5..1.0) × 2 long width sides (~1.3..2.5)
                let p0 = group[0];
                let mut others: Vec<(f32, glam::Vec2)> =
                    group[1..].iter().map(|&p| (p.distance(p0), p)).collect();
                others.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (d_depth, p_depth) = others[0];
                let (d_width, p_width) = others[1];
                let (d_diag, p_diag) = others[2];
                if !(0.45..=1.05).contains(&d_depth)
                    || !(1.25..=2.60).contains(&d_width)
                    || (d_diag - d_depth.hypot(d_width)).abs() > 0.16
                {
                    continue;
                }
                // Parallel width spans: `(p0, p_width)` and `(p_depth, p_diag)`.
                // The outer face of the window sits farther from the chute's interior centroid.
                let mid_a = (p0 + p_width) * 0.5;
                let mid_b = (p_depth + p_diag) * 0.5;
                let ((front_a, front_b), (back_a, back_b)) =
                    if mid_a.distance(chute_center) >= mid_b.distance(chute_center) {
                        ((p0, p_width), (p_depth, p_diag))
                    } else {
                        ((p_depth, p_diag), (p0, p_width))
                    };
                let out_dir = (((front_a + front_b) * 0.5) - ((back_a + back_b) * 0.5)).normalize_or_zero();
                if out_dir == glam::Vec2::ZERO {
                    continue;
                }
                // Orient `(left, right)` so `tangent.cross(Z)` points along `+out_dir`
                let tab = (front_b - front_a).normalize_or_zero();
                let cross_z = glam::Vec2::new(tab.y, -tab.x);
                let (front_l, front_r, back_l, back_r) = if cross_z.dot(out_dir) >= 0.0 {
                    (front_a, front_b, back_a, back_b)
                } else {
                    (front_b, front_a, back_b, back_a)
                };
                // Seat the glass edges 34% recessed inside the beveled red metal jambs
                let base_l = front_l.lerp(back_l, 0.34);
                let base_r = front_r.lerp(back_r, 0.34);
                windows.push(ChuteWindow {
                    node: d.node,
                    sector: d.sector,
                    base_l: base_l.to_array(),
                    base_r: base_r.to_array(),
                    out_dir: out_dir.to_array(),
                    z_lo: z0,
                    z_hi: z1,
                });
                break;
            }
        }

        if windows.is_empty() {
            return;
        }

        let glass_tex = self.textures.len();
        self.textures.push(TextureSlot {
            path: String::from("__factory_chute_glass__"),
            source: None,
            data: build_factory_glass_texture(),
            transparent: false,
            light: false,
        });
        let glass_mat = self.materials.len();
        let clamp_wrap = Wrap { repeat_u: false, repeat_v: false, mirror_u: false, mirror_v: false };
        self.materials.push(MaterialData {
            layers: vec![LayerData { texture: glass_tex, wrap: clamp_wrap, scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 0,
            additive: false,
            weighted: false,
            cull: false,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: Some(ModernLook::Glass(crate::modern::GlassLook {
                ior: 1.54,
                transparency: 0.92,
                bump: 0.32,
                specular: 1.85,
                scale: 3.0,
                imperfections: 1.0,
            })),
            receives_shadow: false,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        });

        for w in windows {
            let start = self.vertices.len() as u32;
            let (lo, hi) = emit_curved_chute_glass(
                &mut self.vertices,
                glam::Vec2::from(w.base_l),
                glam::Vec2::from(w.base_r),
                glam::Vec2::from(w.out_dir),
                w.z_lo,
                w.z_hi,
                14,
                20,
            );
            let end = self.vertices.len() as u32;
            mirrored.push(false);
            self.draws.push(DrawData {
                vertices: start..end,
                modern_vertices: None,
                node: w.node,
                sector: w.sector,
                material: glass_mat,
                center: [
                    0.5 * (lo.x + hi.x),
                    0.5 * (lo.y + hi.y),
                    0.5 * (lo.z + hi.z),
                ],
                lo: lo.to_array(),
                hi: hi.to_array(),
                plane: None,
                initially_hidden: false,
                double_sided: true,
                is_flame: false,
                is_cauldron_legacy: false,
                modern_only: true,
                reflection_only: false,
                no_reflection: false,
                diamond_material: None,
            });
        }
    }

    /// Generates flowing 3D parabolic molten lava pour streams and boiling impact
    /// mounds from the five perforated smelter spouts (`factory/fac_tube.gf`) in
    /// `Fact_55` (Modern mode only; Classic 2003 stays untouched).
    fn build_factory_lava_pours(&mut self, mirrored: &mut Vec<bool>) {
        if !self.level_name.eq_ignore_ascii_case("fact_55") {
            return;
        }
        let Some((lava_mat, lava_z, lava_sector)) = self
            .draws
            .iter()
            .filter(|d| !d.initially_hidden && self.materials[d.material].water().is_some_and(|w| w.lava))
            .max_by(|a, b| a.vertices.len().cmp(&b.vertices.len()))
            .map(|d| (d.material, 0.5 * (d.lo[2] + d.hi[2]), d.sector))
        else {
            return;
        };

        let mut spout_pts: Vec<(Vec3, usize, Option<NodeId>)> = Vec::new();
        for d in &self.draws {
            if d.initially_hidden || d.modern_only {
                continue;
            }
            let path = &self.textures[self.materials[d.material].layers[0].texture].path;
            if !path.contains("fac_tube") {
                continue;
            }
            for v in &self.vertices[d.vertices.start as usize..d.vertices.end as usize] {
                spout_pts.push((Vec3::from(v.position), d.node, d.sector));
            }
        }
        if spout_pts.is_empty() {
            return;
        }
        spout_pts.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
        let mut spouts: Vec<(Vec3, Vec3, usize, Option<NodeId>, Vec<Vec3>)> = Vec::new();
        for (p, node, sec) in spout_pts {
            if let Some(last) = spouts.last_mut() {
                if (p.y - last.1.y).abs() < 4.0 {
                    last.0 = last.0.min(p);
                    last.1 = last.1.max(p);
                    last.4.push(p);
                    continue;
                }
            }
            spouts.push((p, p, node, sec, vec![p]));
        }

        // Hide `Fact_55`'s legacy inner spout lava cones (`node=161`, `fac_red.gf` above
        // `lava_z + 2.0`) in Modern mode: their outer ends flare into blocky square trumpets
        // 1u past the open pipe mouths (originally faded to black via vertex weights). Our
        // continuous 3D molten streams replace them cleanly from deep inside each pipe down
        // into the lava lake, while Classic 2003 renders `node=161` untouched.
        for d in &mut self.draws {
            if d.initially_hidden || d.modern_only {
                continue;
            }
            if d.lo[2] > lava_z + 2.0
                && self.materials[d.material]
                    .layers
                    .first()
                    .is_some_and(|l| self.textures[l.texture].path.contains("fac_red"))
            {
                d.is_flame = true;
            }
        }

        const RAD_SEGS: usize = 28;
        const PIPE_SEGS: usize = 14;
        const ARC_SEGS: usize = 22;
        const FILLET_SEGS: usize = 18;
        const TOTAL_SEGS: usize = PIPE_SEGS + ARC_SEGS + FILLET_SEGS;

        // Clip a 3D triangle against a single Y half-space (`y >= bound` or `y <= bound`).
        fn clip_tri_y(poly: &[Vec3], bound: f32, keep_ge: bool) -> Vec<Vec3> {
            let mut out = Vec::with_capacity(poly.len() + 1);
            if poly.is_empty() {
                return out;
            }
            let inside = |p: Vec3| if keep_ge { p.y >= bound } else { p.y <= bound };
            let mut prev = *poly.last().unwrap();
            let mut prev_in = inside(prev);
            for &cur in poly {
                let cur_in = inside(cur);
                if cur_in != prev_in {
                    let dy = cur.y - prev.y;
                    if dy.abs() > 1e-6 {
                        let t = ((bound - prev.y) / dy).clamp(0.0, 1.0);
                        out.push(prev.lerp(cur, t));
                    }
                }
                if cur_in {
                    out.push(cur);
                }
                prev = cur;
                prev_in = cur_in;
            }
            out
        }

        // Minimum 2D distance from point `p` to convex polygon `poly` (0.0 if inside).
        fn dist_point_poly_2d(p: glam::Vec2, poly: &[glam::Vec2]) -> f32 {
            let n = poly.len();
            if n < 3 {
                return f32::INFINITY;
            }
            let mut pos = false;
            let mut neg = false;
            let mut best_sq = f32::INFINITY;
            for i in 0..n {
                let a = poly[i];
                let b = poly[(i + 1) % n];
                let ab = b - a;
                let ap = p - a;
                let cross = ab.x * ap.y - ab.y * ap.x;
                if cross > 1e-5 {
                    pos = true;
                } else if cross < -1e-5 {
                    neg = true;
                }
                let denom = ab.length_squared();
                let t = if denom > 1e-8 { (ap.dot(ab) / denom).clamp(0.0, 1.0) } else { 0.0 };
                let d_sq = (p - (a + ab * t)).length_squared();
                best_sq = best_sq.min(d_sq);
            }
            if !(pos && neg) {
                0.0
            } else {
                best_sq.sqrt()
            }
        }

        // Desired varied reach (`dx = x_land - x_lip`) per spout when multiple clear
        // options exist, so the 5 spouts shoot at visibly different industrial pressures
        // while strictly clearing every floating crate and sloped wall/buttress.
        const TARGET_DX: [f32; 5] = [1.4, 15.0, 9.8, 12.6, 8.6];

        for (si, (slo, shi, node, sec, pts)) in spouts.into_iter().enumerate() {
            // Confirm this spout overhangs the lava lake above `lava_z`.
            if slo.z <= lava_z + 2.0 {
                continue;
            }
            // Measure each curved pipe's actual Y/Z center & radius across 6 slices along X
            // so the inner molten stream tracks the pipe's slight S-bend with generous margin
            // inside the octagonal perforated iron wall (never poking outside the pipe skin).
            const SLICES: usize = 6;
            let x_span = (shi.x - slo.x).max(1.0);
            let mut slice_cy = [0.5 * (slo.y + shi.y); SLICES];
            let mut slice_cz = [0.5 * (slo.z + shi.z); SLICES];
            let mut slice_ry = [0.46f32; SLICES];
            let mut slice_rz = [0.44f32; SLICES];
            for sl in 0..SLICES {
                let x_a = slo.x + x_span * (sl as f32 / SLICES as f32);
                let x_b = slo.x + x_span * ((sl + 1) as f32 / SLICES as f32);
                let (mut ylo, mut yhi) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut zlo, mut zhi) = (f32::INFINITY, f32::NEG_INFINITY);
                for &p in &pts {
                    if p.x >= x_a - 0.15 && p.x <= x_b + 0.15 {
                        ylo = ylo.min(p.y);
                        yhi = yhi.max(p.y);
                        zlo = zlo.min(p.z);
                        zhi = zhi.max(p.z);
                    }
                }
                if yhi > ylo + 0.4 && zhi > zlo + 0.4 {
                    slice_cy[sl] = 0.5 * (ylo + yhi);
                    slice_cz[sl] = 0.5 * (zlo + zhi);
                    // Account for the 8-sided pipe's flat chords (`cos(22.5°) ≈ 0.92`) plus
                    // generous clearance so lava glows through every perforation without
                    // ever clipping through the outer iron skin.
                    slice_ry[sl] = (0.5 * (yhi - ylo) * 0.56).clamp(0.32, 0.54);
                    slice_rz[sl] = (0.5 * (zhi - zlo) * 0.56).clamp(0.32, 0.50);
                }
            }
            let sample_slice = |arr: &[f32; SLICES], u: f32| -> f32 {
                let f = u.clamp(0.0, 1.0) * (SLICES - 1) as f32;
                let idx = (f.floor() as usize).min(SLICES - 2);
                let frac = f - idx as f32;
                arr[idx] + (arr[idx + 1] - arr[idx]) * frac
            };

            let cy_mouth = slice_cy[SLICES - 1];
            let x_back = slo.x + 0.45;
            let x_lip = shi.x - 0.15;
            let z_lip = slo.z + 0.60;
            let dz_total = (z_lip - lava_z).max(2.0);

            // Clip every solid triangle in the level (floating crates + walls/buttresses)
            // into this spout's corridor `|y - cy_mouth| <= 1.65` so we get exact 2D `(x, z)`
            // obstacle silhouettes even for large rotated boxes and diagonal wall buttresses.
            const CORR_HALF_Y: f32 = 1.65;
            let mut crate_boxes: Vec<(f32, f32, f32)> = Vec::new(); // (x_lo, x_hi, z_top)
            let mut wall_polys: Vec<Vec<glam::Vec2>> = Vec::new();
            for d in &self.draws {
                if d.initially_hidden
                    || d.modern_only
                    || d.is_flame
                    || d.node == node
                    || self.materials[d.material].water().is_some()
                {
                    continue;
                }
                if d.hi[1] < cy_mouth - CORR_HALF_Y
                    || d.lo[1] > cy_mouth + CORR_HALF_Y
                    || d.hi[0] < x_lip - 1.0
                    || d.lo[0] > x_lip + 24.0
                    || d.hi[2] < lava_z + 0.05
                    || d.lo[2] > z_lip + 0.8
                {
                    continue;
                }
                // Floating lava crates (`node=126`, `node=128`) top out well below `lava_z + 3.5`
                // and bob up to `+1.65u` in Z; tall architecture extends higher.
                let is_crate = d.hi[2] < lava_z + 3.5;
                let verts = &self.vertices[d.vertices.start as usize..d.vertices.end as usize];
                for tri in verts.chunks_exact(3) {
                    let a = Vec3::from(tri[0].position);
                    let b = Vec3::from(tri[1].position);
                    let c = Vec3::from(tri[2].position);
                    let ty_lo = a.y.min(b.y).min(c.y);
                    let ty_hi = a.y.max(b.y).max(c.y);
                    if ty_hi < cy_mouth - CORR_HALF_Y || ty_lo > cy_mouth + CORR_HALF_Y {
                        continue;
                    }
                    let tx_lo = a.x.min(b.x).min(c.x);
                    let tx_hi = a.x.max(b.x).max(c.x);
                    if tx_hi < x_lip - 0.5 || tx_lo > x_lip + 24.0 {
                        continue;
                    }
                    let tz_lo = a.z.min(b.z).min(c.z);
                    let tz_hi = a.z.max(b.z).max(c.z);
                    if tz_hi < lava_z + 0.05 || tz_lo > z_lip + 0.6 {
                        continue;
                    }
                    let clipped = clip_tri_y(&[a, b, c], cy_mouth - CORR_HALF_Y, true);
                    let clipped = clip_tri_y(&clipped, cy_mouth + CORR_HALF_Y, false);
                    if clipped.len() < 3 {
                        continue;
                    }
                    let (mut px_lo, mut px_hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    let (mut pz_lo, mut pz_hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &p in &clipped {
                        px_lo = px_lo.min(p.x);
                        px_hi = px_hi.max(p.x);
                        pz_lo = pz_lo.min(p.z);
                        pz_hi = pz_hi.max(p.z);
                    }
                    if pz_hi < lava_z + 0.05 || pz_lo > z_lip + 0.5 || px_hi < x_lip - 0.5 {
                        continue;
                    }
                    if is_crate {
                        crate_boxes.push((px_lo, px_hi, pz_hi));
                    } else {
                        wall_polys.push(clipped.into_iter().map(|p| glam::Vec2::new(p.x, p.z)).collect());
                    }
                }
            }

            // Evaluate candidate ballistic reaches `dx_cand ∈ [1.0 .. 19.0]` against every
            // clipped floating crate (accounting for `+1.65u` vertical SPO bobbing + Rayman
            // headroom) and every clipped solid wall/buttress, then pick the clear trajectory
            // closest to this spout's preferred target speed.
            let target_dx = TARGET_DX[si % TARGET_DX.len()];
            let eval_candidate = |dx_cand: f32, rayman_headroom: f32, splash_pad: f32| -> Option<f32> {
                let cand_land = x_lip + dx_cand;
                let short = dx_cand < 3.0;
                let r_b = if short { 1.35 } else { 1.80 };
                let r_f = if short { 1.45 } else { (1.85 + 0.05 * dx_cand).min(2.65) };
                let x_sc = cand_land + if short { 0.0 } else { 0.30 };
                let mut min_clear = f32::INFINITY;

                // 1. Check entire falling parabola (32 samples) against crates & walls.
                for k in 1..=32 {
                    let t = k as f32 / 32.0;
                    let px = x_lip + dx_cand * t;
                    let pz = z_lip - dz_total * t * t;
                    let pt = glam::Vec2::new(px, pz);
                    for &(cx_lo, cx_hi, cz_top) in &crate_boxes {
                        let z_safe = cz_top + 1.65 + rayman_headroom;
                        if px >= cx_lo - 0.85 && px <= cx_hi + 0.85 && pz <= z_safe {
                            return None;
                        }
                        if pz <= cz_top + 2.2 {
                            let h_gap = if px < cx_lo { cx_lo - px } else if px > cx_hi { px - cx_hi } else { 0.0 };
                            min_clear = min_clear.min(h_gap);
                        }
                    }
                    for poly in &wall_polys {
                        let d = dist_point_poly_2d(pt, poly);
                        if d < 1.15 {
                            return None;
                        }
                        min_clear = min_clear.min(d);
                    }
                }

                // 2. Check meniscus splash footprint at `z = lava_z` against crates & walls.
                let sk_lo = x_sc - r_b - splash_pad;
                let sk_hi = x_sc + r_f + splash_pad;
                for &(cx_lo, cx_hi, _) in &crate_boxes {
                    if sk_hi >= cx_lo && sk_lo <= cx_hi {
                        return None;
                    }
                    let gap = if sk_hi < cx_lo { cx_lo - sk_hi } else { sk_lo - cx_hi };
                    min_clear = min_clear.min(gap);
                }
                for poly in &wall_polys {
                    for s in 0..=4 {
                        let fx = sk_lo + (sk_hi - sk_lo) * (s as f32 / 4.0);
                        let d = dist_point_poly_2d(glam::Vec2::new(fx, lava_z + 0.25), poly);
                        if d < 1.15 {
                            return None;
                        }
                        min_clear = min_clear.min(d);
                    }
                }
                Some(min_clear)
            };

            let mut best_dx: Option<(f32, f32)> = None; // (score, dx)
            for (headroom, pad) in [(2.6f32, 0.40f32), (1.4, 0.20), (0.6, 0.05)] {
                for step in 0..=72 {
                    let dx_cand = 1.05 + step as f32 * 0.25;
                    if let Some(clear) = eval_candidate(dx_cand, headroom, pad) {
                        // Prefer close to `target_dx` while rewarding generous clearance.
                        let score = (dx_cand - target_dx).abs() - clear.min(3.5) * 0.45;
                        if best_dx.is_none_or(|(b, _)| score < b) {
                            best_dx = Some((score, dx_cand));
                        }
                    }
                }
                if best_dx.is_some() {
                    break;
                }
            }

            let dx_pour = best_dx.map_or(target_dx, |(_, dx)| dx).max(0.95);
            let x_land = x_lip + dx_pour;
            let flow_speed = (0.85 + dx_pour * 0.055).clamp(0.9, 1.8);
            let is_short = dx_pour < 3.0;

            // Clamp meniscus apron radii cleanly to nearby crates/walls so even cozy gaps
            // produce a wide, buttery smooth liquid transition without touching obstacles.
            let mut gap_back = 4.0f32;
            let mut gap_fwd = 4.0f32;
            let x_skirt_c = x_land + if is_short { 0.0 } else { 0.30 };
            for &(cx_lo, cx_hi, _) in &crate_boxes {
                if cx_hi < x_skirt_c {
                    gap_back = gap_back.min((x_skirt_c - cx_hi - 0.35).max(1.05));
                }
                if cx_lo > x_skirt_c {
                    gap_fwd = gap_fwd.min((cx_lo - x_skirt_c - 0.35).max(1.05));
                }
            }
            for poly in &wall_polys {
                for &pt in poly {
                    if pt.y <= lava_z + 1.5 {
                        if pt.x < x_skirt_c {
                            gap_back = gap_back.min((x_skirt_c - pt.x - 0.45).max(1.05));
                        }
                        if pt.x > x_skirt_c {
                            gap_fwd = gap_fwd.min((pt.x - x_skirt_c - 0.45).max(1.05));
                        }
                    }
                }
            }

            // Segment 1 (pipe interior) + Segment 2 (true ballistic parabola down to `z_join`).
            let z_join = lava_z + 2.55;
            let t_join = ((z_lip - z_join) / dz_total).clamp(0.45, 0.92).sqrt();

            let pipe_center = |u: f32| -> Vec3 {
                let cy_u = sample_slice(&slice_cy, u);
                let cz_u = sample_slice(&slice_cz, u);
                // Glide smoothly from pipe center through the perforated waist down
                // onto the lower mouth lip so the upper half of the mouth reads hollow.
                let drop = ((u - 0.45) / 0.55).clamp(0.0, 1.0);
                let sdrop = drop * drop * (3.0 - 2.0 * drop);
                Vec3::new(
                    x_back + (x_lip - x_back) * u,
                    cy_u,
                    cz_u + (z_lip - cz_u) * sdrop,
                )
            };
            let pipe_radius = |u: f32| -> (f32, f32) {
                let r_pipe_z = sample_slice(&slice_rz, u);
                let r_pipe_y = sample_slice(&slice_ry, u);
                let settle = ((u - 0.50) / 0.50).clamp(0.0, 1.0);
                let ss = settle * settle * (3.0 - 2.0 * settle);
                let r_out = r_pipe_z + (0.44 - r_pipe_z) * ss;
                let r_lat = r_pipe_y + (0.56 - r_pipe_y) * ss;
                (r_out, r_lat)
            };
            let arc_center = |t: f32| -> Vec3 {
                Vec3::new(x_lip + dx_pour * t, cy_mouth, z_lip - dz_total * t * t)
            };
            let arc_tang = |t: f32| -> Vec3 {
                Vec3::new(dx_pour, 0.0, -2.0 * dz_total * t).normalize_or(Vec3::NEG_Z)
            };
            let arc_radius = |t: f32| -> (f32, f32) {
                // Viscous gravity thinning as the stream accelerates downward.
                let thin = 1.0 / (1.0 + 0.72 * t * t).powf(0.32);
                let r_out = 0.44 * thin;
                let r_lat = (0.56 - 0.12 * t) * thin;
                (r_out, r_lat)
            };

            let mut ring_pts = vec![[Vec3::ZERO; RAD_SEGS + 1]; TOTAL_SEGS + 1];
            let mut ring_wy = [2.0f32; TOTAL_SEGS + 1];
            let mut ring_alpha = [1.0f32; TOTAL_SEGS + 1];

            // 1. Pipe interior rings (`0 ..= PIPE_SEGS`).
            for i in 0..=PIPE_SEGS {
                let u = i as f32 / PIPE_SEGS as f32;
                let c = pipe_center(u);
                let tang = if i == PIPE_SEGS {
                    Vec3::X
                } else {
                    let ua = (u - 0.02).max(0.0);
                    let ub = (u + 0.02).min(1.0);
                    (pipe_center(ub) - pipe_center(ua)).normalize_or(Vec3::X)
                };
                let binorm = Vec3::Y;
                let out_n = binorm.cross(tang).normalize_or(Vec3::NEG_Z);
                let (rx, ry) = pipe_radius(u);
                for j in 0..=RAD_SEGS {
                    let ang = (j as f32 / RAD_SEGS as f32) * std::f32::consts::TAU;
                    ring_pts[i][j] = c + out_n * (ang.cos() * rx) + binorm * (ang.sin() * ry);
                }
            }

            // 2. Ballistic free-fall parabola rings (`PIPE_SEGS + 1 ..= PIPE_SEGS + ARC_SEGS`).
            let arc_end = PIPE_SEGS + ARC_SEGS;
            for ai in 1..=ARC_SEGS {
                let i = PIPE_SEGS + ai;
                let t = (ai as f32 / ARC_SEGS as f32) * t_join;
                let c = arc_center(t);
                let tang = arc_tang(t);
                let binorm = Vec3::Y;
                let out_n = binorm.cross(tang).normalize_or(Vec3::NEG_X);
                let (rx, ry) = arc_radius(t);
                for j in 0..=RAD_SEGS {
                    let ang = (j as f32 / RAD_SEGS as f32) * std::f32::consts::TAU;
                    ring_pts[i][j] = c + out_n * (ang.cos() * rx) + binorm * (ang.sin() * ry);
                }
            }

            // 3. Unified C1 Cubic Hermite meniscus bell flaring smoothly from the incoming
            // ballistic stream into the flat horizontal lava plane (`d_out.z = 0.0`),
            // with `pour_w` smoothly dissolving into the lake magma and `color.a` feathering
            // `1.0 -> 0.0` across the flat outer apron so zero edge or angle is ever visible.
            let tang_join = arc_tang(t_join);
            let r_fwd = (if is_short { 1.85 } else { (2.15 + 0.055 * dx_pour).min(2.95) }).min(gap_fwd);
            let r_back = (if is_short { 1.65f32 } else { 2.25f32 }).min(gap_back);
            let r_lat = if is_short { 1.75 } else { 2.25 };

            for fi in 1..=FILLET_SEGS {
                let i = arc_end + fi;
                let f = fi as f32 / FILLET_SEGS as f32;
                let h00 = (2.0 * f - 3.0) * f * f + 1.0;
                let h10 = ((f - 2.0) * f + 1.0) * f;
                let h01 = (-2.0 * f + 3.0) * f * f;
                let h11 = (f - 1.0) * f * f;
                // Keep `wy >= 1.015` so `shade_lava` identifies the pour mesh for outer
                // apron alpha feathering while smoothly fading `pour_w` (`1.0 -> 0.0`)
                // across the curved liquid bell into the flat lava lake pattern.
                let sm = ((f - 0.08) / 0.72).clamp(0.0, 1.0);
                ring_wy[i] = 2.0 - 0.98 * (sm * sm * (3.0 - 2.0 * sm));
                // Premultiplied-alpha feather across the flat outer apron (`f = 0.42..1.00`)
                // so the meniscus blends invisibly into the lava lake with zero hard rim.
                let af = ((f - 0.42) / 0.58).clamp(0.0, 1.0);
                ring_alpha[i] = 1.0 - af * af * (3.0 - 2.0 * af);

                for j in 0..=RAD_SEGS {
                    let ang = (j as f32 / RAD_SEGS as f32) * std::f32::consts::TAU;
                    // Outward horizontal direction matching `out_n = Y × tang` at `ang = 0` (-X):
                    let dx_h = -ang.cos();
                    let dy_h = ang.sin();
                    let organic = 1.0 + 0.06 * (ang * 3.0 + si as f32 * 1.7).sin()
                        + 0.04 * (ang * 5.0 - si as f32 * 0.9).cos();
                    let rx_sk = (if dx_h >= 0.0 { r_fwd } else { r_back }) * organic;
                    let ry_sk = r_lat * organic;
                    let p0 = ring_pts[arc_end][j];
                    let p1 = Vec3::new(x_skirt_c + dx_h * rx_sk, cy_mouth + dy_h * ry_sk, lava_z + 0.025);
                    let drop_j = (p0.z - p1.z).max(0.5);
                    let v0 = tang_join * (drop_j * 0.68);
                    let radial_len = glam::Vec2::new(p1.x - p0.x, p1.y - p0.y).length().max(0.8);
                    let d_out = Vec3::new(dx_h, dy_h, 0.0).normalize();
                    let v1 = d_out * (radial_len * 1.38);
                    let mut pos = p0 * h00 + v0 * h10 + p1 * h01 + v1 * h11;
                    pos.z = pos.z.max(lava_z + 0.02);
                    ring_pts[i][j] = pos;
                }
            }

            // Accumulate physical arc-length UV along every strip so lava streaks flow smoothly
            // through the pipe, over the lip, down the parabola, and radially across the meniscus.
            let mut ring_v = vec![[0.0f32; RAD_SEGS + 1]; TOTAL_SEGS + 1];
            for i in 1..=TOTAL_SEGS {
                for j in 0..=RAD_SEGS {
                    ring_v[i][j] =
                        ring_v[i - 1][j] + (ring_pts[i][j] - ring_pts[i - 1][j]).length() * 0.38;
                }
            }

            // Compute exact smooth outward surface normals directly from the unified grid.
            let mut ring_nrm = vec![[Vec3::Z; RAD_SEGS + 1]; TOTAL_SEGS + 1];
            let mut draw_lo = Vec3::MAX;
            let mut draw_hi = Vec3::MIN;
            for i in 0..=TOTAL_SEGS {
                let i_lo = i.saturating_sub(1);
                let i_hi = (i + 1).min(TOTAL_SEGS);
                for j in 0..RAD_SEGS {
                    let j_prev = (j + RAD_SEGS - 1) % RAD_SEGS;
                    let j_next = (j + 1) % RAD_SEGS;
                    let dp_theta = ring_pts[i][j_next] - ring_pts[i][j_prev];
                    let dp_s = ring_pts[i_hi][j] - ring_pts[i_lo][j];
                    ring_nrm[i][j] = dp_theta.cross(dp_s).normalize_or(Vec3::Z);
                    draw_lo = draw_lo.min(ring_pts[i][j]);
                    draw_hi = draw_hi.max(ring_pts[i][j]);
                }
                ring_nrm[i][RAD_SEGS] = ring_nrm[i][0];
            }

            let start = self.vertices.len() as u32;
            let push_v = |verts: &mut Vec<Vertex>, p: Vec3, n: Vec3, u: f32, v: f32, wy: f32, a: f32| {
                verts.push(Vertex {
                    position: p.to_array(),
                    color: [1.0, 1.0, 1.0, a],
                    uv0: [u, v],
                    uv1: [u, v],
                    weights: [flow_speed, wy],
                    wind: [0.0; 4],
                    normal: n.to_array(),
                });
            };

            for i in 0..TOTAL_SEGS {
                let (wy0, a0) = (ring_wy[i], ring_alpha[i]);
                let (wy1, a1) = (ring_wy[i + 1], ring_alpha[i + 1]);
                for j in 0..RAD_SEGS {
                    let u0 = j as f32 / RAD_SEGS as f32;
                    let u1 = (j + 1) as f32 / RAD_SEGS as f32;
                    let (p00, n00, v00) = (ring_pts[i][j], ring_nrm[i][j], ring_v[i][j]);
                    let (p01, n01, v01) = (ring_pts[i][j + 1], ring_nrm[i][j + 1], ring_v[i][j + 1]);
                    let (p10, n10, v10) = (ring_pts[i + 1][j], ring_nrm[i + 1][j], ring_v[i + 1][j]);
                    let (p11, n11, v11) =
                        (ring_pts[i + 1][j + 1], ring_nrm[i + 1][j + 1], ring_v[i + 1][j + 1]);
                    // Outward CCW winding across pipe, ballistic parabola, and horizontal meniscus.
                    push_v(&mut self.vertices, p00, n00, u0, v00, wy0, a0);
                    push_v(&mut self.vertices, p01, n01, u1, v01, wy0, a0);
                    push_v(&mut self.vertices, p11, n11, u1, v11, wy1, a1);
                    push_v(&mut self.vertices, p00, n00, u0, v00, wy0, a0);
                    push_v(&mut self.vertices, p11, n11, u1, v11, wy1, a1);
                    push_v(&mut self.vertices, p10, n10, u0, v10, wy1, a1);
                }
            }

            let end = self.vertices.len() as u32;
            mirrored.push(false);
            self.draws.push(DrawData {
                vertices: start..end,
                modern_vertices: None,
                node,
                sector: sec.or(lava_sector),
                material: lava_mat,
                center: (0.5 * (draw_lo + draw_hi)).to_array(),
                lo: draw_lo.to_array(),
                hi: draw_hi.to_array(),
                plane: None,
                initially_hidden: false,
                double_sided: false,
                is_flame: false,
                is_cauldron_legacy: false,
                modern_only: true,
                reflection_only: false,
                no_reflection: false,
                diamond_material: None,
            });
        }
    }

    /// Emits centered 3D volumetric glowing light cores inside hanging Factory
    /// cage lanterns (`factory/fac_lantern1.gf`) and hanging pendant lamp shades
    /// (`factory/fac_machine8.gf`) whose dead quarter-UV `sfx/lens_ad.gf` halos
    /// were stripped, matching each fixture's nearest baked spherical point light
    /// color (warm golden-amber `palette = 8` or crimson furnace red `palette = 9`).
    fn build_factory_lamp_glows(&mut self, sectors: &[r3_data::level::sector::Sector]) {
        if !self.level_name.to_ascii_lowercase().starts_with("fact") {
            return;
        }
        let point_lights: Vec<(Vec3, [f32; 4])> = sectors
            .iter()
            .flat_map(|s| s.lights.iter())
            .filter(|l| {
                l.on && l.kind == r3_data::level::sector::LightKind::Spherical
                    && l.color[0].max(l.color[1]).max(l.color[2]) > 0.25
            })
            .map(|l| (Vec3::from(l.transform.position()), l.color))
            .collect();
        let pick_palette = |pos: Vec3| -> u32 {
            let red = point_lights
                .iter()
                .min_by(|a, b| a.0.distance_squared(pos).total_cmp(&b.0.distance_squared(pos)))
                .is_some_and(|&(lp, c)| lp.distance(pos) < 12.0 && c[0] > 0.45 && c[1] < c[0] * 0.35 && c[2] < c[0] * 0.35);
            if red { 9 } else { 8 }
        };

        // 1. Hanging iron cage lanterns (`fac_lantern1.gf`, ~169 tris, 2..3.5u wide, 3.5..5u tall).
        let mut lantern_clusters: Vec<(Vec3, Vec3, usize, Option<NodeId>, NodeId)> = Vec::new();
        // 2. Hanging orange shade pendant lamps (`fac_machine8.gf`, ~102 tris, 2.5..4.5u wide, tall cord > 15u).
        let mut pendant_clusters: Vec<(Vec3, Vec3, usize, Option<NodeId>, NodeId)> = Vec::new();

        for d in &self.draws {
            if d.initially_hidden || d.modern_only {
                continue;
            }
            let path = &self.textures[self.materials[d.material].layers[0].texture].path;
            let is_lantern = path.contains("fac_lantern1");
            let is_pendant = path.contains("fac_machine8");
            if !is_lantern && !is_pendant {
                continue;
            }
            for tri in self.vertices[d.vertices.start as usize..d.vertices.end as usize].chunks_exact(3) {
                let p0 = Vec3::from(tri[0].position);
                let p1 = Vec3::from(tri[1].position);
                let p2 = Vec3::from(tri[2].position);
                let tc = (p0 + p1 + p2) / 3.0;
                let tlo = p0.min(p1).min(p2);
                let thi = p0.max(p1).max(p2);
                if is_lantern {
                    if let Some(cl) = lantern_clusters.iter_mut().find(|(lo, hi, _, _, node)| {
                        *node == d.node && tc.distance((*lo + *hi) * 0.5) < 4.5
                    }) {
                        cl.0 = cl.0.min(tlo);
                        cl.1 = cl.1.max(thi);
                        cl.2 += 1;
                    } else {
                        lantern_clusters.push((tlo, thi, 1, d.sector, d.node));
                    }
                } else if let Some(cl) = pendant_clusters.iter_mut().find(|(lo, hi, _, _, node)| {
                    *node == d.node
                        && tc.x >= lo.x - 4.0
                        && tc.x <= hi.x + 4.0
                        && tc.y >= lo.y - 4.0
                        && tc.y <= hi.y + 4.0
                }) {
                    cl.0 = cl.0.min(tlo);
                    cl.1 = cl.1.max(thi);
                    cl.2 += 1;
                } else {
                    pendant_clusters.push((tlo, thi, 1, d.sector, d.node));
                }
            }
        }

        for (lo, hi, tris, sector, node) in lantern_clusters {
            let sz = hi - lo;
            if tris < 120 || sz.x > 5.5 || sz.y > 5.5 || sz.z < 3.0 || sz.z > 6.5 {
                continue;
            }
            let c = Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z + sz.z * 0.44);
            let palette = pick_palette(c);
            let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
            // `fac_lantern1` lanterns are closed ~2.5×3.0×4.2u hexagonal housings, so size
            // the volumetric aura wider than the housing to wrap the lantern in a soft
            // crimson/golden atmospheric glow visible from every angle.
            self.flames.push(super::flame::FlameInstance {
                center: c,
                radius: 2.55,
                half_height: 2.65,
                palette,
                seed,
                sector,
                node: Some(node),
            });
        }

        for (lo, hi, tris, sector, node) in pendant_clusters {
            let sz = hi - lo;
            if tris < 80
                || sz.x < 2.0
                || sz.x > 7.5
                || sz.y < 2.0
                || sz.y > 7.5
                || (sz.x - sz.y).abs() > 1.0
                || sz.z < 15.0
            {
                continue;
            }
            let shade_w = 0.5 * (sz.x + sz.y);
            // Nest right inside the glowing bulb hole at the base of the hanging orange shade.
            let c = Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z + shade_w * 0.24);
            let rad = (shade_w * 0.42).clamp(0.95, 1.55);
            let palette = pick_palette(c);
            let seed = (c.x * 1.37 + c.y * 2.13 + c.z * 0.79).sin() * 100.0;
            self.flames.push(super::flame::FlameInstance {
                center: c,
                radius: rad,
                half_height: rad * 0.95,
                palette,
                seed,
                sector,
                node: Some(node),
            });
        }
    }

    /// Some levels (such as `intro_10`'s twilight pond) author an opaque
    /// riverbed and a water shimmer layer on identical coplanar triangles.
    /// With modern water the shimmer becomes a translucent depth-reading
    /// surface, which would Z-fight with the riverbed at zero depth; recessing
    /// the coplanar riverbed below the water plane removes the Z-fighting and
    /// gives real shallow-to-deep water depth inside the basin.
    fn recess_coplanar_riverbeds(&mut self) {
        const RECESS: f32 = 1.4;
        let water_boxes: Vec<(usize, [f32; 3], [f32; 3])> = self
            .draws
            .iter()
            .filter(|d| self.materials[d.material].water().is_some())
            .map(|d| (d.vertices.len(), d.lo, d.hi))
            .collect();
        if water_boxes.is_empty() {
            return;
        }
        for d in &mut self.draws {
            let m = &self.materials[d.material];
            if m.water().is_some() || m.additive || m.weighted {
                continue;
            }
            let len = d.vertices.len();
            let coplanar = water_boxes.iter().any(|&(wlen, wlo, whi)| {
                wlen == len
                    && (0..3).all(|k| (d.lo[k] - wlo[k]).abs() < 0.05 && (d.hi[k] - whi[k]).abs() < 0.05)
            });
            if coplanar {
                for v in &mut self.vertices[d.vertices.start as usize..d.vertices.end as usize] {
                    v.position[2] -= RECESS;
                }
                d.center[2] -= RECESS;
                d.lo[2] -= RECESS;
                d.hi[2] -= RECESS;
            }
        }
    }

    /// Rebuilds the playing camera's collision world once `self.world` is
    /// attached so script-moved SPOs (e.g. moving carts, lifts, doors, and
    /// rotating switches like `flash_10`'s curved-punch gondola) are excluded
    /// instead of leaving stale ghost walls at their rest positions.
    pub fn rebuild_camera_collision(&mut self) {
        self.camera_collision = self.solid_surfaces();
    }

    /// The level's solid surfaces as they are drawn, for keeping the playing
    /// camera out of walls: the game's collision meshes are coarser than
    /// what you see. Plants, glass, glows, water, and script-moved SPOs let
    /// the camera through; cut-out rock and fences don't.
    fn solid_surfaces(&self) -> CollisionWorld {
        let mut world = CollisionWorld::default();
        for d in &self.draws {
            if d.initially_hidden || d.is_cauldron_legacy || d.modern_only || d.reflection_only {
                continue;
            }
            if self.world.as_ref().is_some_and(|w| w.spo_for_node(d.node).is_some()) {
                continue;
            }
            let m = &self.materials[d.material];
            let texture = &self.textures[m.layers[0].texture];
            let see_through = m.additive
                || m.weighted
                || m.reflective()
                || m.water().is_some()
                || m.foliage().is_some()
                || m.glass().is_some()
                || m.crystal().is_some()
                || m.bubble().is_some()
                || m.shockwave().is_some()
                || m.rune_shield().is_some()
                || m.gold().is_some()
                || m.cobweb().is_some()
                || m.liquid_glass().is_some()
                || m.modern.is_some_and(|l| matches!(l, ModernLook::Cloth(_)))
                || texture.light
                || (texture.transparent && texture.data.alpha == AlphaUse::Blend);
            if see_through {
                continue;
            }
            let corners = &self.vertices[d.vertices.start as usize..d.vertices.end as usize];
            for t in corners.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|v| Vec3::from(v.position));
                let normal = (b - a).cross(c - a).normalize_or_zero();
                if normal != Vec3::ZERO {
                    world.add(Surface { a, b, c, normal, flags: 0, ai_type: 0, spo: None });
                }
            }
        }
        world
    }

    /// Makes cloth of the parts that are cloth (`kind = "cloth"`): they are
    /// fixed where they touch the rest of the level, see `cloth.rs`.
    fn build_cloth(&mut self, mirrored: &[bool]) {
        let mut made = 0;
        let mut still = 0;
        for draw in 0..self.draws.len() {
            let Some(look) = self.materials[self.draws[draw].material].cloth() else { continue };
            if mirrored[draw] {
                continue;
            }
            let range = self.draws[draw].vertices.clone();
            let corners: Vec<Vec3> = self.vertices[range.start as usize..range.end as usize].iter().map(|v| Vec3::from(v.position)).collect();
            // what it can be fixed to: the solid triangles around it
            let (lo, hi) = (Vec3::from(self.draws[draw].lo) - Vec3::splat(look.reach + 0.1), Vec3::from(self.draws[draw].hi) + Vec3::splat(look.reach + 0.1));
            let mut obstacles: Vec<[Vec3; 3]> = Vec::new();
            for (i, d) in self.draws.iter().enumerate() {
                if i == draw || !self.materials[d.material].solid() || Vec3::from(d.lo).cmpgt(hi).any() || Vec3::from(d.hi).cmplt(lo).any() {
                    continue;
                }
                for tri in self.vertices[d.vertices.start as usize..d.vertices.end as usize].chunks_exact(3) {
                    obstacles.push([tri[0], tri[1], tri[2]].map(|v| Vec3::from(v.position)));
                }
            }
            match Cloth::new(&corners, look, &obstacles) {
                Ok(cloth) => {
                    let (lo, hi) = cloth.reach_bounds();
                    let d = &mut self.draws[draw];
                    d.lo = lo.into();
                    d.hi = hi.into();
                    let c = cloth.centre();
                    log::debug!("cloth at {:.1}, {:.1}, {:.1}: {} points, {} held", c.x, c.y, c.z, cloth.particles(), cloth.pins());
                    let node = d.node;
                    self.cloths.push(ClothPiece { cloth, vertices: range, node });
                    made += 1;
                }
                Err(_) => still += 1,
            }
        }
        if made + still > 0 {
            log::info!("cloth: {made} pieces move, {still} stay still (nothing holds them)");
        }
    }

    /// Looks up the modern surface material for `data`, tagging vertical magic
    /// mirrors (`mar_eau2.gf` paired with `mar_eau3_reflect1.gf`) as `portal`,
    /// and synthesizing conservative POM/SSS/wetness defaults for eligible
    /// static opaque world materials not explicitly overridden in `materials.toml`.
    fn resolve_modern_look(&self, data: &MaterialData, modern: &ModernMaterials) -> Option<ModernLook> {
        if let Some(mut look) = data.layers.iter().find_map(|l| modern.get(&self.textures[l.texture].path)) {
            if let ModernLook::Water(ref mut w) = look {
                if data.layers.iter().any(|l| self.textures[l.texture].path.contains("mar_eau3_reflect")) {
                    w.portal = true;
                }
            }
            return Some(look);
        }
        // Auto-classify opaque static world surfaces for Steep POM, SSS, and wet sheen.
        if !data.receives_shadow || data.additive || data.weighted || data.reflective() || data.layers[0].scroll != [0.0, 0.0] {
            return None;
        }
        let tex = &self.textures[data.layers[0].texture];
        if tex.light || (tex.transparent && tex.data.alpha != AlphaUse::None) {
            return None;
        }
        default_surface_look(&tex.path).map(ModernLook::Surface)
    }

    /// Adds a material of a character mesh, or of an effect (no mesh);
    /// returns its index.
    pub fn add_material(
        &mut self,
        level: &Level,
        material: Option<&Material>,
        mesh: Option<&r3_data::level::geometry::Mesh>,
        modern: &ModernMaterials,
        resolve: &mut dyn FnMut(&str) -> TextureLookup,
    ) -> usize {
        let mut slots = std::mem::take(&mut self.texture_slots);
        let mut data = self.material(level, material, mesh, &mut slots, resolve);
        self.texture_slots = slots;
        data.modern = self.resolve_modern_look(&data, modern);
        // characters don't shadow themselves (the map has no normals to bias by)
        data.receives_shadow = false;
        self.materials.push(data);
        self.materials.len() - 1
    }

    fn material(
        &mut self,
        level: &Level,
        material: Option<&Material>,
        mesh: Option<&r3_data::level::geometry::Mesh>,
        slots: &mut HashMap<String, usize>,
        resolve: &mut dyn FnMut(&str) -> TextureLookup,
    ) -> MaterialData {
        let Some(m) = material else {
            return MaterialData {
                layers: vec![LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
                layer0_op: 2,
                operation: 0,
                additive: false,
                weighted: false,
                cull: false,
                animation: Vec::new(),
                skin_textures: Vec::new(),
                modern: None,
                receives_shadow: true,
                source: None,
                sector_fog: SectorFogOverride::Inherit,
                glitch_wall: false,
            };
        };
        let mut layers = Vec::new();
        for layer in m.layers.iter().take(MAX_LAYERS) {
            let texture = match TextureInfo::read(&level.memory, layer.texture) {
                // unnamed textures are filled by the engine at runtime (reflections)
                Ok(info) if !info.name.is_empty() => self.texture(&info, slots, resolve),
                _ => WHITE,
            };
            let [su, sv] = layer.scroll_speed();
            // `Rayman3.exe` (`0x485e20..0x485eaa`): layer scroll speeds are in UV
            // units per millisecond (`u += dt_ms * su`), so multiply by 1000 for
            // UV units per second; V runs the other way after the texture row flip.
            layers.push(LayerData {
                texture,
                wrap: layer.wrap(),
                scroll: [su * 1000.0, -sv * 1000.0],
                sphere_map: layer.is_sphere_mapped(),
            });
        }
        if layers.is_empty() {
            layers.push(LayerData { texture: WHITE, wrap: repeat(), scroll: [0.0; 2], sphere_map: false });
        }
        let first = m.layers.first();
        let layer0_op = first.map_or(2, |l| l.operation);
        let additive = first.is_some_and(|l| l.operation == 1)
            || m.layers.iter().any(|l| l.properties & 0x20 != 0 && (l.properties as u32) & 0x8000_0000 == 0);
        // Only treat per-vertex layer-0 weights as alpha-blended when layer 0
        // actually uses a blended operation (`layer0_op != 2`) and contains
        // fractional fade values. Opaque base layers (`layer0_op == 2`, such as
        // `flash_10` Sector 328's `lum_sky1.gf` + `wood_sky.gf` sky dome) never
        // alpha-blend against the black clear color behind them.
        let weighted = layer0_op != 2
            && first.zip(mesh).is_some_and(|(l, mesh)| {
                mesh.blend_weights
                    .get(l.blend_index as usize)
                    .and_then(|w| w.as_ref())
                    .is_some_and(|ws| ws.iter().any(|&w| w > 0.01 && w < 0.99))
            });
        let mut skin_textures = Vec::with_capacity(m.animation.len());
        let mut animation = Vec::new();
        for &(texture, duration) in &m.animation {
            let slot = match texture.map(|t| TextureInfo::read(&level.memory, t)) {
                Some(Ok(info)) if !info.name.is_empty() => self.texture(&info, slots, resolve),
                _ => WHITE,
            };
            skin_textures.push(slot);
            if !m.animation_locked() {
                animation.push((slot, duration * ANIMATION_TIME_UNIT));
            }
        }
        // a frame shown for no time would never end the cycle
        if animation.iter().map(|a| a.1).sum::<f32>() <= 0.0 {
            animation.clear();
        }
        // `Rayman3.exe` (`0x47fe48` / `0x47eb24`): blended operations `{0, 1, 3, 5}`
        // unconditionally disable backface culling (`D3DCULL_NONE`). Also keep
        // single-sided portal frame meshes (`knagrott/kna_door*`) double-sided so
        // walking through archways doesn't expose missing back faces.
        let blended_op = first.is_some_and(|l| matches!(l.operation, 0 | 1 | 3 | 5));
        let first_light = layers.first().is_some_and(|l| self.textures[l.texture].light);
        let double_sided_portal = layers.iter().any(|l| self.textures[l.texture].path.contains("kna_door"));
        // Single-plane alpha-tested cutout meshes (`layer0_op == 8`, e.g. `Fact_50`'s
        // `factory/fac_railings2.gf` barred gates and grates) must be visible from both
        // sides while solid opaque `op == 8` boxes keep backface culling.
        let alpha_cutout = layer0_op == 8
            && layers.first().is_some_and(|l| {
                let tex = &self.textures[l.texture];
                tex.transparent && tex.data.alpha != AlphaUse::None
            });
        MaterialData {
            modern: None,
            receives_shadow: true,
            source: Some(m.at),
            animation,
            skin_textures,
            layer0_op,
            operation: m.layers.get(1).map_or(0, |l| l.operation as u32),
            layers,
            additive,
            weighted,
            cull: m.culls_back_faces() && !blended_op && !additive && !first_light && !double_sided_portal && !alpha_cutout,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        }
    }

    fn texture(&mut self, info: &TextureInfo, slots: &mut HashMap<String, usize>, resolve: &mut dyn FnMut(&str) -> TextureLookup) -> usize {
        let path = info.archive_path().to_ascii_lowercase();
        if let Some(&slot) = slots.get(&path) {
            return slot;
        }
        let resolved = resolve(&path);
        let data = resolved.images.and_then(TextureData::from_images);
        let slot = match data {
            Some(data) => {
                self.textures.push(TextureSlot {
                    path: path.clone(),
                    source: resolved.source,
                    data,
                    transparent: info.flags & (1 << 3) != 0,
                    // Bit 5 (`0x20`): light sprite. Bit 19 (`0x80000`): CPA `*_reflect2`
                    // black-background reflection glow cards (`lan_reflect2.gf`,
                    // `mar_moon_reflect2.gf`, etc.) that blend additively so their pure
                    // black edges disappear instead of rendering as opaque dark 2D cards.
                    light: info.flags & ((1 << 5) | (1 << 19)) != 0,
                });
                self.textures.len() - 1
            }
            None => {
                self.missing.push(info.name.clone());
                WHITE
            }
        };
        slots.insert(path, slot);
        slot
    }
}

/// Whether a placement flips the Z axis (reflections built into levels).
fn mirrors_z(m: &r3_data::level::geometry::Mat4) -> bool {
    let c = |i: usize| Vec3::new(m[i][0], m[i][1], m[i][2]);
    c(0).cross(c(1)).dot(c(2)) < 0.0
}

fn node_or_ancestor_hidden(scene: &r3_data::level::scene::Scene, mut id: NodeId) -> bool {
    for _ in 0..64 {
        if scene.nodes[id].is_hidden() {
            return true;
        }
        match scene.nodes[id].parent {
            Some(p) => id = p,
            None => break,
        }
    }
    false
}

/// Nearest `NodeKind::Sector` ancestor of `id` (used for `Sector::graphic_sectors` visibility culling).
fn owning_sector(scene: &r3_data::level::scene::Scene, mut id: NodeId) -> Option<NodeId> {
    for _ in 0..64 {
        if scene.nodes[id].kind == r3_data::level::scene::NodeKind::Sector {
            return Some(id);
        }
        match scene.nodes[id].parent {
            Some(p) => id = p,
            None => break,
        }
    }
    None
}

/// Matches `Rayman3.exe` (`0x494fe3`): `effective_flags = material.flags & raw_draw_flags`.
/// `Node::draw_flags` stores `!raw_draw_flags` (sentinel `!0` on synthetic roots), so
/// bit 10 (`0x400`) set in `node.draw_flags` means the super-object disabled backface culling.
fn node_disables_cull(scene: &r3_data::level::scene::Scene, mut id: NodeId) -> bool {
    for _ in 0..64 {
        let n = &scene.nodes[id];
        if n.draw_flags != !0 && (n.draw_flags & (1 << 10)) != 0 {
            return true;
        }
        match n.parent {
            Some(p) => id = p,
            None => break,
        }
    }
    false
}

fn repeat() -> Wrap {
    Wrap { repeat_u: true, repeat_v: true, mirror_u: false, mirror_v: false }
}

/// The plane of a triangle list (three vertices per triangle) when it is flat
/// and faces up or down, as reflective floors and water do. The normal points
/// up.
fn horizontal_plane(positions: &[Vec3]) -> Option<(Vec3, f32)> {
    let area: Vec3 = positions.chunks_exact(3).map(|t| (t[1] - t[0]).cross(t[2] - t[0])).sum();
    let mut n = area.try_normalize()?;
    if n.z < 0.0 {
        n = -n;
    }
    if n.z < 0.7 {
        return None;
    }
    let (lo, hi) = positions.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    let d = positions.iter().map(|&p| n.dot(p)).sum::<f32>() / positions.len() as f32;
    // Flat: no vertex further from the plane than min(2% of surface diagonal, 1.0u).
    // Capping at 1.0u prevents huge perimeter skirts (e.g. `Swamp_82` node 133 rising
    // from z=-1.26 to z=+4.08 across 1300u) from masquerading as an elevated water plane.
    let tol = (0.02 * (hi - lo).length()).min(1.0);
    let flat = positions.iter().all(|&p| (n.dot(p) - d).abs() <= tol);
    flat.then_some((n, d))
}

/// The plane of a flat vertical mirror/portal mesh (`Swamp_60` Bégoniax's magic
/// mirror), aligned with its authored vertex normals so `n` faces into the room.
fn vertical_plane(positions: &[Vec3], normals: &[Vec3]) -> Option<(Vec3, f32)> {
    let area: Vec3 = positions.chunks_exact(3).map(|t| (t[1] - t[0]).cross(t[2] - t[0])).sum();
    let mut n = area.try_normalize()?;
    if n.z.abs() >= 0.35 {
        return None;
    }
    let avg_vn: Vec3 = normals.iter().copied().sum();
    if avg_vn.length_squared() > 1e-6 && n.dot(avg_vn) < 0.0 {
        n = -n;
    }
    let (lo, hi) = positions.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    let d = positions.iter().map(|&p| n.dot(p)).sum::<f32>() / positions.len() as f32;
    let flat = positions.iter().all(|&p| (n.dot(p) - d).abs() <= 0.02 * (hi - lo).length());
    flat.then_some((n, d))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialUniform {
    scroll: [f32; 4],
    params: [u32; 4],
    /// Modern water: rgb colour, a clarity (units)
    water: [f32; 4],
    /// Modern water: x wave strength
    water2: [f32; 4],
    /// Plants: x how far they bend, y how much the leaves shake; zero when
    /// the material doesn't move
    wind: [f32; 4],
    /// xy: where a script put layer 0's texture (`FixeDecalageTexture`), in
    /// texture widths, V already turned the way the rows are;
    /// z: snow/ice sparkle strength; w: Modern reflection-mask scale (`1.0` default, `< 1.0` rough stone).
    offset: [f32; 4],
    /// Per-sector fog override (`a = 0.0` inherit camera fog, `1.0` sector fog, `-1.0` no fog).
    fog_color: [f32; 4],
    /// `[near, far, blend_near, blend_far]` when `fog_color[3] > 0.5`.
    fog_params: [f32; 4],
}

pub struct GpuMaterial {
    /// One per texture animation frame (just one without animation).
    bind_groups: Vec<wgpu::BindGroup>,
    /// When each animation frame ends, in seconds into the cycle.
    frame_ends: Vec<f32>,
    /// One per skin texture entry (`SkinMaterial` + `SkinIndex`).
    skin_groups: Vec<wgpu::BindGroup>,
    /// Active 0-based skin index when selected by script, overriding `animation`.
    active_skin: Option<usize>,
    pub blend: Blend,
}

impl GpuMaterial {
    /// The bind group for the active skin or animation frame shown `time` seconds in.
    pub fn bind_group(&self, time: f32) -> &wgpu::BindGroup {
        if let Some(idx) = self.active_skin {
            if let Some(g) = self.skin_groups.get(idx).or_else(|| self.skin_groups.last()) {
                return g;
            }
        }
        &self.bind_groups[animation_frame(&self.frame_ends, time)]
    }
}

/// Which animation frame shows `time` seconds in, given when each frame ends
/// in the looping cycle.
fn animation_frame(frame_ends: &[f32], time: f32) -> usize {
    let cycle = frame_ends.last().copied().unwrap_or(0.0);
    if frame_ends.len() < 2 || cycle <= 0.0 {
        return 0;
    }
    let t = time.rem_euclid(cycle);
    frame_ends.partition_point(|&end| end <= t).min(frame_ends.len() - 1)
}

pub struct GpuDraw {
    pub vertices: Range<u32>,
    pub material: usize,
    pub blend: Blend,
    pub cull: bool,
    /// In the per-frame buffer (posed characters) instead of the level's.
    pub dynamic: bool,
    /// GPU mover transform index (`0` = identity / static / dynamic; `1..MAX_GPU_MOVERS` = rigid SPO).
    pub mover_slot: u32,
    /// Owning static sector (for `Sector::graphic_sectors` visibility culling).
    pub sector: Option<NodeId>,
    pub center: Vec3,
    /// Bounding box (characters: just their centre).
    pub lo: Vec3,
    pub hi: Vec3,
    plane: Option<(Vec3, f32)>,
    /// True for `DRAW_FLAG_REFLECTION_ONLY` geometry (`Flash_30` invisible
    /// platforms and reflection-only secret corridor duplicate `node=186`).
    pub reflection_only: bool,
    /// True for `DRAW_FLAG_NO_REFLECTION` geometry (`Flash_30` Sector 121
    /// illusory jump-through wall `node=122`): hidden in mirror reflections.
    pub no_reflection: bool,
    /// Optional fallback material for the planar reflection pass (authored solid
    /// texture for `Flash_30` glass platforms so they reflect cleanly in mirrors).
    /// When `None` on a `reflection_only` draw (e.g. `node=186`), the draw is
    /// hidden in the main view even in Modern mode.
    pub reflection_material: Option<usize>,
}

impl GpuDraw {
    /// Whether this draw lies under a reflective surface, seen from `eye`:
    /// within its footprint and wholly on the far side of its plane.
    /// When `eye` is below the surface (`eye_side < 0`), only treat objects above
    /// it as behind the water if `eye` is actually inside the surface's XY
    /// footprint (underwater), never when viewing an upper terrace from a lower area.
    fn behind(&self, surface: &GpuDraw, eye: Vec3) -> bool {
        let Some((n, d)) = surface.plane else { return false };
        // the plane faces up or down, so the footprint is the XY extent
        let overlaps = self.lo.x < surface.hi.x && self.hi.x > surface.lo.x && self.lo.y < surface.hi.y && self.hi.y > surface.lo.y;
        if !overlaps {
            return false;
        }
        let eye_side = n.dot(eye) - d;
        if eye_side < 0.0 {
            let eye_under_surface = eye.x >= surface.lo.x && eye.x <= surface.hi.x && eye.y >= surface.lo.y && eye.y <= surface.hi.y;
            if !eye_under_surface {
                return false;
            }
        }
        let mut corners = (0..8).map(|k| Vec3::select(glam::BVec3::new(k & 1 != 0, k & 2 != 0, k & 4 != 0), self.hi, self.lo));
        corners.all(|c| (n.dot(c) - d) * eye_side < 0.0)
    }
}

/// A level's static geometry on the GPU.
pub struct LevelScene {
    pub vertex_buffer: wgpu::Buffer,
    pub draws: Vec<GpuDraw>,
    pub materials: Vec<GpuMaterial>,
    /// Everything needed to rebuild materials when a texture changes.
    data: LevelSceneData,
    textures: Vec<wgpu::TextureView>,
    uniforms: Vec<wgpu::Buffer>,
    /// Where scripts put each material's texture (`FixeDecalageTexture`).
    offsets: Vec<[f32; 2]>,
    /// Active 0-based skin index per material (`SkinMaterial` + `SkinIndex`).
    skins: Vec<Option<usize>>,
    /// Whether scrolling is enabled per material (`ScrollingOnOff`).
    scroll_on: Vec<bool>,
    /// Last uploaded `Tower_40` Phase 3 arcane crystal-dissolve stage (`0/1/2`).
    arcane_dissolve_stage: f32,
    /// The materials made from each visual material.
    by_source: HashMap<Ptr, Vec<usize>>,
    /// Modern looks from `materials.toml` are drawn.
    modern: bool,
    /// Cloth in the wind, with the vertices it moves.
    cloths: Vec<ClothRuntime>,
    /// Boiling cauldron liquid meshes whose 3D geometry animates each frame.
    boiling: Vec<BoilingRuntime>,
    /// GPU ripple drops emitted when 3D cauldron boil blisters burst.
    cauldron_drops: Vec<super::water::Drop>,
    /// Timestamp of the previous boiling step (for detecting blister pop crossings).
    prev_boiling_time: f32,
    /// Objects of the level that scripts move.
    movers: Vec<Mover>,
    /// Per-slot GPU mover transform matrices (`[0]` = identity; `1..` = rigid script-moved SPOs).
    mover_transforms: Vec<super::GpuMoverTransform>,
    /// Draw index -> GPU mover slot lookup preserved across `rebuild_materials`.
    mover_slot_of_draw: HashMap<usize, u32>,
    /// Compact 2D XY triangle lists for static horizontal water surfaces (preserved before
    /// `data.vertices` is freed after GPU upload so `water_surface_at` works accurately at runtime).
    water_surface_tris: HashMap<usize, Vec<[Vec2; 3]>>,
    /// Posed characters, rebuilt every frame (plain vertices first, GPU-tessellated tail after).
    pub dynamic_buffer: Option<wgpu::Buffer>,
    dynamic_buf_gen: u64,
    /// Compact base triangles uploaded for GPU PN-Triangle character tessellation.
    tess_input_buffer: Option<wgpu::Buffer>,
    tess_buf_gen: u64,
    /// Number of base triangles to expand on the GPU this frame (`0` skips compute pass).
    tess_tri_count: u32,
    /// What the characters near the eye shadow this frame.
    pub shadow: Option<ShadowView>,
    /// Characters cast shadows (a setting).
    shadows_on: bool,
    characters: Vec<CharacterRuntime>,
    /// The simulation of the characters, if the level's scripts could be read.
    world: Option<World>,
    /// The actor of each character in `characters`.
    actor_of: Vec<Option<ActorId>>,
    /// The characters the level places: after them come the copies the
    /// simulation makes during play, one for each actor it adds.
    level_characters: usize,
    /// How many actors the simulation starts with.
    level_actors: usize,
    /// Time not yet simulated, seconds.
    sim_time: f32,
    /// Visual clock for procedural mover animations (e.g. flapping ambient birds).
    elapsed: f32,
    /// Last frame delta time (seconds), forwarded to sliding GPU deform simulation.
    last_dt: f32,
    /// Dynamic Rayman water immersion wetness (`0..=1`), decaying over ~7.5s after climbing out.
    rayman_wetness: f32,
    /// True during ticks when Rayman is currently submerged/wading in water.
    rayman_in_water: bool,
    /// Continuous seconds Rayman has been out of water (hysteresis so shallow
    /// wading/pivoting direction changes never spam entry plunge splashes).
    rayman_dry_time: f32,
    /// Previous frame's player position for water-entry & waterfall-curtain crossing detection.
    prev_player_pos: Option<Vec3>,
    /// Cooldown timers preventing duplicate splash bursts across adjacent frames.
    water_splash_cooldown: f32,
    curtain_splash_cooldown: f32,
    /// Active 3D ballistic water splash bursts (pool plunges + waterfall jump-throughs).
    active_splashes: Vec<super::effects::WaterSplashBurst>,
    /// Heightfield ripple splash drops emitted on water entry, drained by `LevelView::water_input`.
    splash_drops: Vec<super::water::Drop>,
    splash_seq: u32,
    /// Per-character 2D spring-pendulum slosh integrators for Alyx liquid-in-glass props.
    slosh_states: HashMap<usize, SloshState>,
    /// Static vertex buffer & batches for 3D instanced shell grass, moss & velvet carpets.
    pub shell_buffer: Option<wgpu::Buffer>,
    pub shell_draws: Vec<ShellDraw>,
    /// Static instance buffer & sector batches for procedural 3D surface scatter props.
    pub scatter_buffer: Option<wgpu::Buffer>,
    pub scatter_batches: Vec<super::scatter::ScatterBatch>,
    /// True if any static draw in this level uses deformable snow/sand/mud (`deform > 0`).
    has_deform: bool,
    /// True if this level includes cathedral/mansion stained-glass textures (`vitrail`).
    has_stained_glass: bool,
    /// True if any material in this level uses `ModernLook::LiquidGlass`.
    has_liquid_glass: bool,
    /// Cached static water/mirror/SSR flags & draw index lists (rebuilt on `rebuild_materials`).
    has_water_draws: bool,
    has_real_water_draws: bool,
    any_solid_mirror_draws: bool,
    cached_ssr_strength: f32,
    water_planes_cache: Vec<([f32; 4], f32)>,
    water_volume_boxes: Vec<WaterVolumeBox>,
    reflection_plane_draws: Vec<usize>,
    lava_draws: Vec<usize>,
    /// Pre-filtered & sorted `(draw_idx, is_foliage)` static world shadow casters.
    world_shadow_casters: Vec<(usize, bool)>,
    /// Bumped whenever any script-controlled static mover updates its transform.
    mover_version: u64,
    /// Reusable per-frame CPU scratch buffers (eliminates hundreds of Vec/HashMap allocs/frame).
    pose_scratch: CharacterPoseScratch,
    pose_cache: super::characters::CharacterPoseCache,
    cheap_pose_cache: super::characters::CharacterPoseCache,
    scratch_gpu_verts: Vec<GpuVertex>,
    scratch_verts: Vec<Vertex>,
    scratch_posed: Vec<PosedDraw>,
    scratch_tess_tris: Vec<TessInputTri>,
    scratch_tess_draws: Vec<PosedDraw>,
    scratch_cheap_rts: Vec<CharacterRuntime>,
    scratch_slosh: HashMap<usize, ([f32; 2], f32)>,
    scratch_vis: VisibleSectors,
    scratch_subs: Vec<(u16, f32, f32)>,
    scratch_mover_verts: Vec<Vertex>,
    /// The characters follow their scripts (a setting).
    ai_on: bool,
    /// `draws` holds the level's draws first, then this frame's characters.
    static_draws: usize,
    /// The level's point lights.
    pub lights: SceneLights,
    /// Optional per-stage CPU microsecond breakdown (enabled during `--bench`).
    pub profile_update: bool,
    pub last_update_profile: UpdateProfile,
}

/// Per-stage CPU breakdown of `LevelScene::update_characters` + `update_cloth`.
#[derive(Debug, Clone, Copy, Default)]
pub struct UpdateProfile {
    pub sim_us: f64,
    pub movers_us: f64,
    pub misc_us: f64,
    pub pose_us: f64,
    pub effects_us: f64,
    pub upload_us: f64,
    pub cloth_us: f64,
    pub movers_updated: usize,
    pub mover_verts_written: usize,
    pub chars_visible: usize,
    pub plain_verts: usize,
    pub tess_tris: usize,
}

/// Per-actor 2D damped spring-pendulum integrator driving *Half-Life: Alyx*–style
/// liquid sloshing inside moving powerup vials, Hoodboomer bottles, and flasks.
#[derive(Default, Clone, Copy)]
struct SloshState {
    prev_pos: Option<Vec3>,
    prev_vel: Vec3,
    prev_yaw: f32,
    wobble: [f32; 2],
    wobble_vel: [f32; 2],
}

impl SloshState {
    fn step(&mut self, pos: Vec3, yaw: f32, dt: f32, seed: f32, elapsed: f32) -> ([f32; 2], f32) {
        let dt = dt.clamp(1.0 / 240.0, 0.05);
        let (accel, d_yaw) = if let Some(prev) = self.prev_pos {
            let vel = (pos - prev) / dt;
            let raw_acc = (vel - self.prev_vel) / dt;
            let acc = raw_acc.clamp(Vec3::splat(-36.0), Vec3::splat(36.0));
            let mut dy = yaw - self.prev_yaw;
            if dy > std::f32::consts::PI {
                dy -= std::f32::consts::TAU;
            } else if dy < -std::f32::consts::PI {
                dy += std::f32::consts::TAU;
            }
            let yaw_rate = (dy / dt).clamp(-14.0, 14.0);
            self.prev_vel = vel;
            (acc, yaw_rate)
        } else {
            self.prev_vel = Vec3::ZERO;
            (Vec3::ZERO, 0.0)
        };
        self.prev_pos = Some(pos);
        self.prev_yaw = yaw;

        // Subtle idle ambient shimmer + real acceleration & spin slosh impulses.
        let idle_x = (elapsed * 2.2 + seed).sin() * 0.25;
        let idle_y = (elapsed * 1.85 + seed * 1.7).cos() * 0.25;
        let ix = -accel.x * 0.065 + d_yaw.sin() * (d_yaw.abs() * 0.045) + idle_x;
        let iy = -accel.y * 0.065 + d_yaw.cos() * (d_yaw.abs() * 0.045) + idle_y;
        let omega2 = 88.0; // ~1.5 Hz natural slosh frequency
        let damp = 2.6;
        self.wobble_vel[0] += (ix - self.wobble[0] * omega2 - self.wobble_vel[0] * damp) * dt;
        self.wobble_vel[1] += (iy - self.wobble[1] * omega2 - self.wobble_vel[1] * damp) * dt;
        self.wobble[0] = (self.wobble[0] + self.wobble_vel[0] * dt).clamp(-0.78, 0.78);
        self.wobble[1] = (self.wobble[1] + self.wobble_vel[1] * dt).clamp(-0.78, 0.78);
        let agitation = (self.wobble[0].hypot(self.wobble[1]) * 1.35 + self.wobble_vel[0].hypot(self.wobble_vel[1]) * 0.08).clamp(0.0, 1.2);
        (self.wobble, agitation)
    }
}

/// An object of the level that scripts move. Rigid SPOs run 100% on the GPU via
/// `gpu_slot` (zero CPU vertex transforms, zero PCIe staging uploads, zero CPU
/// vertex copies); only animated sky-bird flocks keep a tiny CPU vertex slice.
struct Mover {
    spo: usize,
    /// GPU transform slot (`1..MAX_GPU_MOVERS`) for rigid SPOs, or `None` for CPU-animated birds.
    gpu_slot: Option<u32>,
    /// Which version of the object was last drawn.
    seen: u32,
    /// True when any part is an ambient V-shaped bird flock that flaps its wings.
    has_birds: bool,
    parts: Vec<MoverPart>,
}

struct MoverPart {
    /// Index in the level's draws.
    draw: usize,
    vertices: Range<u32>,
    /// Refined Modern-mode vertex range for this moving SPO, if generated.
    modern_range: Option<Range<u32>>,
    /// Rest vertex copies retained ONLY for CPU-animated movers (`gpu_slot.is_none()`).
    cpu_rest: Option<(Vec<Vertex>, Option<Vec<Vertex>>)>,
    lo: Vec3,
    hi: Vec3,
    /// True when textured with ambient birds (`mar_birds*.gf`) for procedural wing flapping.
    is_bird: bool,
    /// True when this SPO part is a legacy cauldron potion cap hidden in modern mode.
    is_cauldron_legacy: bool,
    /// True when this SPO part is a legacy flame/portal mesh replaced volumetrically in modern mode.
    is_flame: bool,
}

impl Mover {
    /// Places the object where its live SPO transform & visibility say.
    /// Returns the number of vertices uploaded via CPU (0 for all GPU-driven rigid movers).
    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        draws: &mut [GpuDraw],
        mover_transforms: &mut [super::GpuMoverTransform],
        delta: Mat4,
        visible: bool,
        bird_time: Option<f32>,
        modern: bool,
        scratch: &mut Vec<Vertex>,
    ) -> usize {
        if let Some(slot) = self.gpu_slot {
            if let Some(dst) = mover_transforms.get_mut(slot as usize) {
                *dst = super::GpuMoverTransform::from_delta(delta);
            }
            for part in &self.parts {
                let show = visible && !(modern && (part.is_cauldron_legacy || part.is_flame));
                let active_range = if show {
                    if modern {
                        part.modern_range.clone().unwrap_or_else(|| part.vertices.clone())
                    } else {
                        part.vertices.clone()
                    }
                } else {
                    0..0
                };
                let corners = (0..8).map(|k| delta.transform_point3(Vec3::select(glam::BVec3::new(k & 1 != 0, k & 2 != 0, k & 4 != 0), part.hi, part.lo)));
                let (lo, hi) = corners.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), c| (lo.min(c), hi.max(c)));
                let d = &mut draws[part.draw];
                d.vertices = active_range;
                d.lo = lo;
                d.hi = hi;
                d.center = (lo + hi) * 0.5;
            }
            return 0;
        }
        let mut cpu_verts = 0usize;
        for part in &self.parts {
            let show = visible && !(modern && (part.is_cauldron_legacy || part.is_flame));
            let Some((rest, modern_rest)) = part.cpu_rest.as_ref() else { continue };
            let (dst_range, src_rest) = match (part.modern_range.as_ref(), modern_rest.as_deref(), modern) {
                (Some(m_range), Some(m_rest), true) => (m_range, m_rest),
                _ => (&part.vertices, rest.as_slice()),
            };
            let d = &mut draws[part.draw];
            if !show {
                d.vertices = 0..0;
                continue;
            }
            d.vertices = dst_range.clone();
            moved_vertices_into(src_rest, delta, true, scratch);
            if part.is_bird {
                if let Some(time) = bird_time {
                    flap_bird_vertices(scratch, self.spo, time);
                }
            }
            cpu_verts += scratch.len();
            let packed: Vec<GpuVertex> = scratch.iter().map(GpuVertex::from_vertex).collect();
            queue.write_buffer(buffer, dst_range.start as u64 * std::mem::size_of::<GpuVertex>() as u64, bytemuck::cast_slice(&packed));
            // the box that holds the moved box
            let corners = (0..8).map(|k| delta.transform_point3(Vec3::select(glam::BVec3::new(k & 1 != 0, k & 2 != 0, k & 4 != 0), part.hi, part.lo)));
            let (lo, hi) = corners.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), c| (lo.min(c), hi.max(c)));
            d.lo = lo;
            d.hi = hi;
            d.center = (lo + hi) * 0.5;
        }
        cpu_verts
    }
}

/// Animates 2-triangle (6-vertex) V-shaped ambient sky birds (`mar_birds*.gf`)
/// by rotating each bird's two unshared wingtip vertices symmetrically around
/// its shared head-to-tail spine, with per-bird phase, varied beat tempo,
/// brief soaring glides, and subtle body counter-bob.
fn flap_bird_vertices(verts: &mut [Vertex], flock_seed: usize, time: f32) {
    for (bird_idx, bird) in verts.chunks_exact_mut(6).enumerate() {
        let p: [Vec3; 6] = std::array::from_fn(|k| Vec3::from(bird[k].position));
        // Find the two vertices shared between triangle 0 (0..3) and triangle 1 (3..6):
        // those form the head-to-tail spine, and the remaining two are left/right wingtips.
        let mut shared0 = [false; 3];
        let mut shared1 = [false; 3];
        let mut spine_pts = [Vec3::ZERO; 2];
        let mut n_shared = 0usize;
        for i in 0..3 {
            for j in 0..3 {
                if !shared1[j] && p[i].distance_squared(p[3 + j]) < 1e-4 {
                    shared0[i] = true;
                    shared1[j] = true;
                    if n_shared < 2 {
                        spine_pts[n_shared] = (p[i] + p[3 + j]) * 0.5;
                    }
                    n_shared += 1;
                    break;
                }
            }
        }
        if n_shared != 2 {
            continue;
        }
        let Some(wing_a) = shared0.iter().position(|&s| !s) else { continue };
        let Some(wing_b_rel) = shared1.iter().position(|&s| !s) else { continue };
        let wing_b = 3 + wing_b_rel;
        let spine_vec = spine_pts[0] - spine_pts[1];
        let Some(spine) = spine_vec.try_normalize() else { continue };
        let wa_proj = spine_pts[1] + spine * (p[wing_a] - spine_pts[1]).dot(spine);
        let wb_proj = spine_pts[1] + spine * (p[wing_b] - spine_pts[1]).dot(spine);
        let arm_a = p[wing_a] - wa_proj;
        let arm_b = p[wing_b] - wb_proj;
        let arm_len = (arm_a.length() + arm_b.length()) * 0.5;
        if arm_len < 1e-4 {
            continue;
        }
        let mut bird_up = spine.cross((arm_a - arm_b).normalize_or_zero()).normalize_or_zero();
        if bird_up.length_squared() < 1e-4 {
            bird_up = Vec3::Z;
        } else if bird_up.z < 0.0 {
            bird_up = -bird_up;
        }
        // Per-bird deterministic hash for organic flock desynchronization & gliding pauses.
        let h = ((bird_idx as u32).wrapping_add(1).wrapping_mul(2654435761))
            ^ ((flock_seed as u32).wrapping_mul(2246822519));
        let f0 = ((h & 0xffff) as f32) / 65535.0;
        let f1 = (((h >> 16) & 0xffff) as f32) / 65535.0;
        let phase0 = f0 * std::f32::consts::TAU;
        let freq = 3.2 + f1 * 1.4;
        let glide_phase = (time * (0.72 + f0 * 0.36) + f1 * std::f32::consts::TAU).sin();
        // Smoothly pause flapping ~22% of each ~7s cycle into a gentle soaring glide.
        let glide_amp = (glide_phase * 2.2 + 0.90).clamp(0.22, 1.0);
        let theta = time * freq * std::f32::consts::TAU + phase0;
        let beat = theta.sin() + 0.18 * (2.0 * theta).sin();
        let flap_angle = glide_amp * beat * 0.72 + (1.0 - glide_amp) * 0.16;
        let bob = bird_up * (-beat * glide_amp * arm_len * 0.12);

        let sign_a = if spine.cross(arm_a).dot(bird_up) >= 0.0 { 1.0 } else { -1.0 };
        let sign_b = if spine.cross(arm_b).dot(bird_up) >= 0.0 { 1.0 } else { -1.0 };
        let new_a = wa_proj + glam::Quat::from_axis_angle(spine, sign_a * flap_angle) * arm_a;
        let new_b = wb_proj + glam::Quat::from_axis_angle(spine, sign_b * flap_angle) * arm_b;

        for (k, v) in bird.iter_mut().enumerate() {
            let pos = if k == wing_a {
                new_a + bob
            } else if k == wing_b {
                new_b + bob
            } else {
                p[k] + bob
            };
            v.position = pos.into();
        }
        // Recompute crisp wing face normals so sunlight glints across flapping wings.
        for tri in bird.chunks_exact_mut(3) {
            let a = Vec3::from(tri[0].position);
            let b = Vec3::from(tri[1].position);
            let c = Vec3::from(tri[2].position);
            let n = (b - a).cross(c - a).normalize_or_zero();
            if n.length_squared() > 1e-6 {
                for v in tri {
                    v.normal = n.into();
                }
            }
        }
    }
}

/// The vertices of an object after it moved by `delta`; hidden, all of them are one point.
#[cfg(test)]
fn moved_vertices(rest: &[Vertex], delta: Mat4, visible: bool) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(rest.len());
    moved_vertices_into(rest, delta, visible, &mut out);
    out
}

fn moved_vertices_into(rest: &[Vertex], delta: Mat4, visible: bool, out: &mut Vec<Vertex>) {
    out.clear();
    out.reserve(rest.len());
    let centre = rest.first().map_or([0.0; 3], |v| v.position);
    let nmat = glam::Mat3::from_mat4(delta).inverse().transpose();
    for v in rest {
        let mut v = *v;
        if visible {
            v.position = delta.transform_point3(Vec3::from(v.position)).into();
            let n = Vec3::from(v.normal);
            if n.length_squared() > 1e-8 {
                let wn = nmat * n;
                v.normal = if wn.length_squared() > 1e-8 { wn.normalize().into() } else { [0.0; 3] };
            }
        } else {
            v.position = centre;
        }
        out.push(v);
    }
}

struct ClothRuntime {
    piece: ClothPiece,
    /// The vertices as built; the cloth updates their positions & normals in world space.
    vertices: Vec<Vertex>,
    /// Authored rest normals so rotating SPO cloth (e.g. `Tower_10` rotating sail lift)
    /// preserves accurate normal orientation as its parent moves.
    rest_normals: Vec<[f32; 3]>,
    /// Parent script-moved SPO (`None` for static world banners/tents).
    spo: Option<usize>,
    /// Waiting at its authored pose (modern materials off, or never moved).
    at_rest: bool,
}

struct BoilingRuntime {
    vertices: Range<u32>,
    sector: Option<NodeId>,
    rest: Vec<Vertex>,
    live: Vec<Vertex>,
    center_xy: [f32; 2],
    base_z: f32,
    radius: f32,
    /// Shared-vertex group index for each vertex in `rest`/`live` so area-weighted
    /// triangle normals average seamlessly across shared corners.
    group_of: Vec<usize>,
    group_count: usize,
    norm_accum: Vec<Vec3>,
    at_rest: bool,
}

/// One of the asynchronous 3D boiling blisters on a custom cauldron waterline,
/// shared between the 3D vertex animator, the GPU ripple drop emitter, and the
/// 3D pop-droplet / rising-bubble effect spawner so every pop is synchronized.
#[derive(Clone, Copy)]
pub(crate) struct CauldronDome {
    /// Local XY offset from cauldron center.
    pub dx: f32,
    pub dy: f32,
    /// Deterministic cycle id (for per-pop droplet directions).
    pub cycle_id: u32,
    /// Normalized lifecycle phase `[0..1)`; pops at `CAULDRON_POP_U`.
    pub u: f32,
    /// Current signed 3D dome / pop-crater height.
    pub height: f32,
    /// `1 / (2 * sigma^2)` for the blister's smooth Gaussian profile.
    pub inv_2s2: f32,
    /// Current expanding 3D circular wave ring radius (`0` before pop).
    pub ring_r: f32,
    /// Current expanding 3D circular wave ring amplitude (`0` before pop).
    pub ring_amp: f32,
}

/// Lifecycle phase at which a 3D cauldron boil blister bursts.
pub(crate) const CAULDRON_POP_U: f32 = 0.60;

/// Speed (cycles/s), phase offset, radial band, and 3D height for the 7 asynchronous blisters.
const CAULDRON_DOMES: [(f32, f32, f32, f32); 7] = [
    (0.46, 0.00, 0.22, 0.54),
    (0.38, 0.17, 0.48, 0.46),
    (0.53, 0.34, 0.32, 0.50),
    (0.34, 0.51, 0.58, 0.42),
    (0.49, 0.67, 0.16, 0.58),
    (0.41, 0.81, 0.42, 0.48),
    (0.57, 0.93, 0.28, 0.44),
];

pub(crate) fn cauldron_dome_states(radius: f32, time: f32) -> [CauldronDome; 7] {
    let mut out = [CauldronDome {
        dx: 0.0,
        dy: 0.0,
        cycle_id: 0,
        u: 0.0,
        height: 0.0,
        inv_2s2: 1.0,
        ring_r: 0.0,
        ring_amp: 0.0,
    }; 7];
    for (k, &(speed, phase, base_rad, amp)) in CAULDRON_DOMES.iter().enumerate() {
        let cyc = time * speed + phase;
        let id = cyc.floor() as i32;
        let u = cyc.fract();
        let h1 = ((id.wrapping_mul(73856093) ^ ((k as i32 + 1).wrapping_mul(19349663))) as u32)
            .wrapping_mul(2654435761);
        let h2 = h1.rotate_left(13).wrapping_mul(2246822519);
        let angle = (h1 & 0xffff) as f32 * (std::f32::consts::TAU / 65535.0);
        let frac_r = (base_rad * 0.62 + ((h2 & 0xffff) as f32 / 65535.0) * 0.34).clamp(0.08, 0.68);
        let dx = angle.cos() * frac_r * radius;
        let dy = angle.sin() * frac_r * radius;

        // Swell smoothly up to `CAULDRON_POP_U` with a slight high-tension tremor right before popping,
        // collapse into a concave dimple crater, and launch an expanding 3D circular wave ring.
        let swell = smoothstep_f32(0.0, CAULDRON_POP_U, u).powf(1.25);
        let tremor = 1.0 + 0.055 * smoothstep_f32(0.42, CAULDRON_POP_U, u) * (u * 55.0).sin();
        let alive = 1.0 - smoothstep_f32(CAULDRON_POP_U, CAULDRON_POP_U + 0.11, u);
        let crater = -0.34
            * smoothstep_f32(CAULDRON_POP_U + 0.03, CAULDRON_POP_U + 0.12, u)
            * (1.0 - smoothstep_f32(CAULDRON_POP_U + 0.14, 0.90, u));
        let height = amp * (swell * tremor * alive + crater);
        let sigma = radius * (0.092 + 0.052 * (swell * alive));

        let (ring_r, ring_amp) = if u > CAULDRON_POP_U {
            let p = ((u - CAULDRON_POP_U) / (1.0 - CAULDRON_POP_U)).clamp(0.0, 1.0);
            let r = radius * (0.10 + 0.44 * p);
            let a = amp * 0.34 * (1.0 - p).powf(1.5) * smoothstep_f32(0.0, 0.12, p);
            (r, a)
        } else {
            (0.0, 0.0)
        };

        out[k] = CauldronDome {
            dx,
            dy,
            cycle_id: h1,
            u,
            height,
            inv_2s2: 1.0 / (2.0 * sigma * sigma).max(1e-4),
            ring_r,
            ring_amp,
        };
    }
    out
}

/// Emits a sealed concave dark-jade cauldron basin liner (CCW facing upward)
/// directly underneath our custom waterline so depth-buffer thickness yields
/// a realistic rim meniscus and nothing beneath the pot can ever peek through.
fn emit_polar_basin(vertices: &mut Vec<Vertex>, center_xy: [f32; 2], profile: &[(f32, f32, [f32; 4])], segs: usize) {
    if profile.len() < 2 || segs < 3 {
        return;
    }
    let make = |r: f32, z: f32, col: [f32; 4], s: usize| -> Vertex {
        let th = (s as f32 / segs as f32) * std::f32::consts::TAU;
        let (sn, cs) = th.sin_cos();
        Vertex {
            position: [center_xy[0] + r * cs, center_xy[1] + r * sn, z],
            color: col,
            uv0: [0.5, 0.5],
            uv1: [0.5, 0.5],
            weights: [1.0, 1.0],
            wind: [0.0; 4],
            normal: [0.0, 0.0, 1.0],
        }
    };
    let c = make(profile[0].0, profile[0].1, profile[0].2, 0);
    for s in 0..segs {
        let s1 = (s + 1) % segs;
        let a = make(profile[1].0, profile[1].1, profile[1].2, s);
        let b = make(profile[1].0, profile[1].1, profile[1].2, s1);
        vertices.extend_from_slice(&[c, a, b]);
    }
    for ring in 1..profile.len() - 1 {
        let (r0, z0, c0) = profile[ring];
        let (r1, z1, c1) = profile[ring + 1];
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            let p00 = make(r0, z0, c0, s);
            let p10 = make(r1, z1, c1, s);
            let p11 = make(r1, z1, c1, s1);
            let p01 = make(r0, z0, c0, s1);
            vertices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
        }
    }
}

/// Emits a high-resolution polar disk waterline (CCW viewed from `+Z`) ready
/// for smooth per-frame 3D vertex wave & boil-blister animation.
fn emit_polar_waterline(vertices: &mut Vec<Vertex>, center_xy: [f32; 2], base_z: f32, radius: f32, rings: usize, segs: usize) {
    let inv_d = 1.0 / (2.0 * radius.max(1e-4));
    let ring_r = |i: usize| -> f32 {
        let t = i as f32 / rings as f32;
        radius * t.powf(0.88)
    };
    let make = |r: f32, s: usize| -> Vertex {
        let th = (s as f32 / segs as f32) * std::f32::consts::TAU;
        let (sn, cs) = th.sin_cos();
        let rx = r * cs;
        let ry = r * sn;
        let uv = [0.5 + rx * inv_d, 0.5 + ry * inv_d];
        Vertex {
            position: [center_xy[0] + rx, center_xy[1] + ry, base_z],
            color: [1.0, 1.0, 1.0, 1.0],
            uv0: uv,
            uv1: uv,
            weights: [1.0, 1.0],
            wind: [0.0; 4],
            normal: [0.0, 0.0, 1.0],
        }
    };
    let center = make(0.0, 0);
    let r1 = ring_r(1);
    for s in 0..segs {
        let s1 = (s + 1) % segs;
        let a = make(r1, s);
        let b = make(r1, s1);
        vertices.extend_from_slice(&[center, a, b]);
    }
    for i in 1..rings {
        let ra = ring_r(i);
        let rb = ring_r(i + 1);
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            let p00 = make(ra, s);
            let p10 = make(rb, s);
            let p11 = make(rb, s1);
            let p01 = make(ra, s1);
            vertices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
        }
    }
}

/// Procedural 64×64 industrial borosilicate factory tube glass texture:
/// clear cool sea-green glass center with dark factory soot & rubber-gasket
/// grime around the perimeter frame edges and faint horizontal annealing bands.
fn build_factory_glass_texture() -> TextureData {
    const N: u32 = 64;
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        let v = (y as f32 + 0.5) / N as f32;
        for x in 0..N {
            let u = (x as f32 + 0.5) / N as f32;
            // Subtle soot/oil accumulation near the riveted metal frame perimeter
            let edge_u = (u.min(1.0 - u) / 0.14).clamp(0.0, 1.0);
            let edge_v = (v.min(1.0 - v) / 0.09).clamp(0.0, 1.0);
            let edge_clean = (edge_u * edge_v).powf(0.55);
            // Soft blown-glass annealing ripples + faint vertical condensation streaks
            let streak = 0.5 + 0.5 * ((u * 26.0 + (v * 5.0).sin() * 1.4).sin() * (v * 9.0 + u * 7.0).cos());
            let band = 0.5 + 0.5 * (v * 22.0 + (u * 8.0).sin() * 0.6).sin();
            let grime_rim = (1.0 - edge_clean) * (0.55 + 0.35 * streak);
            let base_r = 186.0 + 18.0 * band - grime_rim * 96.0;
            let base_g = 216.0 + 16.0 * band - grime_rim * 102.0;
            let base_b = 210.0 + 14.0 * band - grime_rim * 106.0;
            rgba.extend_from_slice(&[
                base_r.clamp(42.0, 240.0) as u8,
                base_g.clamp(48.0, 248.0) as u8,
                base_b.clamp(46.0, 245.0) as u8,
                255,
            ]);
        }
    }
    TextureData::from_images(vec![Image { width: N, height: N, rgba }]).unwrap_or_else(|| TextureData::solid([195, 220, 215, 255]))
}

/// Emits a smoothly curved cylindrical glass window pane tucked snugly inside a
/// vertical factory chute frame, with CCW triangles and analytical outward normals.
#[allow(clippy::too_many_arguments)]
fn emit_curved_chute_glass(
    vertices: &mut Vec<Vertex>,
    base_l: glam::Vec2,
    base_r: glam::Vec2,
    out_dir: glam::Vec2,
    z_lo: f32,
    z_hi: f32,
    cols: usize,
    rows: usize,
) -> (Vec3, Vec3) {
    let span = base_r - base_l;
    let width = span.length().max(1e-4);
    let tangent = span / width;
    // Tuck 0.06u horizontally and 0.14u vertically into the red metal bezel to prevent edge gaps
    let p_l = base_l - tangent * 0.06;
    let p_r = base_r + tangent * 0.06;
    let z0 = z_lo - 0.14;
    let z1 = z_hi + 0.12;
    let bulge = 0.28f32;

    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);

    let sample = |iu: usize, iv: usize| -> Vertex {
        let u = iu as f32 / cols as f32;
        let v = iv as f32 / rows as f32;
        let phi = (u - 0.5) * 2.0;
        let arc = bulge * (1.0 - phi * phi);
        let xy = p_l.lerp(p_r, u) + out_dir * arc;
        let z = z0 + (z1 - z0) * v;
        // Analytical curved cylinder normal (±44° across the window width for rich rim Fresnel)
        let n2 = (out_dir + tangent * (phi * 0.92)).normalize_or_zero();
        Vertex {
            position: [xy.x, xy.y, z],
            color: [0.88, 0.94, 0.92, 1.0],
            uv0: [u, v],
            uv1: [u, v],
            weights: [1.0, 1.0],
            wind: [0.0; 4],
            normal: [n2.x, n2.y, 0.0],
        }
    };

    for iv in 0..rows {
        for iu in 0..cols {
            let p00 = sample(iu, iv);
            let p10 = sample(iu + 1, iv);
            let p11 = sample(iu + 1, iv + 1);
            let p01 = sample(iu, iv + 1);
            for p in [p00, p10, p11, p01] {
                let v3 = Vec3::from(p.position);
                lo = lo.min(v3);
                hi = hi.max(v3);
            }
            vertices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
        }
    }
    (lo, hi)
}

/// Procedural 64×64 silky wispy cloud puff texture (zero alpha at borders so
/// bilinear sampling never creates square edges around cauldron steam plumes).
fn build_soft_steam_texture() -> TextureData {
    const N: u32 = 64;
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            let u = ((x as f32 + 0.5) / N as f32) * 2.0 - 1.0;
            let v = ((y as f32 + 0.5) / N as f32) * 2.0 - 1.0;
            let r = u.hypot(v);
            let radial = (1.0 - smoothstep_f32(0.18, 0.94, r)).powf(1.55);
            let wisp = 0.72
                + 0.16 * (u * 3.8 + v * 2.4).sin() * (u * 2.2 - v * 3.5).cos()
                + 0.12 * (u * 6.5 - v * 5.2).cos();
            let a = (radial * wisp).clamp(0.0, 1.0);
            rgba.extend_from_slice(&[255, 255, 255, (a * 255.0).round() as u8]);
        }
    }
    TextureData::from_images(vec![Image { width: N, height: N, rgba }]).unwrap_or_else(|| TextureData::solid([255; 4]))
}

fn build_boiling_runtime(surface: &BoilingSurfaceData, all_vertices: &[Vertex]) -> BoilingRuntime {
    let rest = all_vertices[surface.vertices.start as usize..surface.vertices.end as usize].to_vec();
    let live = rest.clone();
    let mut by_pos: HashMap<[i32; 3], usize> = HashMap::new();
    let mut group_of = Vec::with_capacity(rest.len());
    for v in &rest {
        let key = [
            (v.position[0] * 1000.0).round() as i32,
            (v.position[1] * 1000.0).round() as i32,
            (v.position[2] * 1000.0).round() as i32,
        ];
        let next = by_pos.len();
        let g = *by_pos.entry(key).or_insert(next);
        group_of.push(g);
    }
    let group_count = by_pos.len();
    BoilingRuntime {
        vertices: surface.vertices.clone(),
        sector: surface.sector,
        rest,
        live,
        center_xy: surface.center_xy,
        base_z: surface.base_z,
        radius: surface.radius,
        group_of,
        group_count,
        norm_accum: vec![Vec3::ZERO; group_count],
        at_rest: true,
    }
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Animates our high-resolution circular cauldron waterline directly in 3D
/// vertex space: keeps the outer rim sealed inside the copper wall while the
/// brew visibly churns with rolling swells, vortex slosh, 7 swelling-and-popping
/// 3D boil blisters, expanding 3D circular pop waves, crest glow weights, and
/// smooth area-weighted shared-vertex normals.
fn animate_boiling_surface(
    rest: &[Vertex],
    live: &mut [Vertex],
    center_xy: [f32; 2],
    radius: f32,
    group_of: &[usize],
    group_count: usize,
    accum: &mut Vec<Vec3>,
    time: f32,
) {
    let inv_r = 1.0 / radius.max(1e-4);
    let dome_states = cauldron_dome_states(radius, time);
    let ring_width = (radius * 0.085).max(0.18);
    let inv_2rw2 = 1.0 / (2.0 * ring_width * ring_width);

    for (dst, src) in live.iter_mut().zip(rest.iter()) {
        *dst = *src;
        let rx = src.position[0] - center_xy[0];
        let ry = src.position[1] - center_xy[1];
        let radial = rx.hypot(ry);
        let r_norm = (radial * inv_r).clamp(0.0, 1.0);
        // Pin the outer circular rim firmly inside the copper cauldron wall so no gap ever opens.
        let rim_pin = 1.0 - smoothstep_f32(0.84, 0.985, r_norm);
        if rim_pin <= 1e-4 {
            dst.weights = [src.weights[0], 1.0];
            continue;
        }
        let theta = ry.atan2(rx);
        let swell = 0.14 * (rx * 0.66 + ry * 0.46 - time * 1.95).sin()
            + 0.11 * (rx * -0.54 + ry * 0.78 + time * 1.58).sin()
            + 0.09 * (radial * 1.65 - time * 2.85).sin()
            + 0.08 * r_norm * (theta * 2.0 - time * 1.15).sin();

        let mut domes = 0.0f32;
        let mut dome_glow = 0.0f32;
        for d in &dome_states {
            let ddx = rx - d.dx;
            let ddy = ry - d.dy;
            let d2 = ddx * ddx + ddy * ddy;
            let g = (-d2 * d.inv_2s2).exp();
            domes += d.height * g;
            if d.height > 0.0 {
                dome_glow += d.height * g;
            }
            if d.ring_amp > 1e-4 {
                let dr = d2.sqrt() - d.ring_r;
                let ring = d.ring_amp * (-dr * dr * inv_2rw2).exp();
                domes += ring;
                dome_glow += ring * 1.35;
            }
        }

        let dz = (swell + domes) * rim_pin;
        // Subtle swirling horizontal advection so the thick witch's brew visibly churns in place.
        let swirl_ang = 0.032 * rim_pin * (1.0 - r_norm * 0.5) * (time * 1.35 + radial * 0.8).sin();
        let slosh_x = 0.10 * rim_pin * (ry * 0.58 + time * 1.40).sin() - ry * swirl_ang;
        let slosh_y = 0.10 * rim_pin * (rx * 0.58 - time * 1.25).cos() + rx * swirl_ang;
        dst.position = [src.position[0] + slosh_x, src.position[1] + slosh_y, src.position[2] + dz];

        // Pass 3D crest/trough contrast into `weights.y` so `water.wgsl` illuminates rising
        // 3D boil domes from within and deepens wave troughs & pop craters.
        let crest = (1.0 + dz * 1.15 + dome_glow * rim_pin * 0.95).clamp(0.58, 2.25);
        dst.weights = [src.weights[0], crest];
    }

    // Recompute smooth area-weighted shared-vertex normals so glossy reflections & highlights
    // roll cleanly across every 3D wave, rising boil dome, and expanding ripple ring.
    accum.resize(group_count, Vec3::ZERO);
    accum.fill(Vec3::ZERO);
    for tri in (0..live.len()).step_by(3) {
        if tri + 2 >= live.len() {
            break;
        }
        let a = Vec3::from(live[tri].position);
        let b = Vec3::from(live[tri + 1].position);
        let c = Vec3::from(live[tri + 2].position);
        let n = (b - a).cross(c - a);
        if n.length_squared() > 1e-10 {
            accum[group_of[tri]] += n;
            accum[group_of[tri + 1]] += n;
            accum[group_of[tri + 2]] += n;
        }
    }
    for (v, &g) in live.iter_mut().zip(group_of.iter()) {
        let n = accum[g];
        if n.length_squared() > 1e-10 {
            v.normal = n.normalize().into();
        }
    }
}

/// The scripts run at this rate, whatever the frame rate is.
const SIM_STEP: f32 = 1.0 / 60.0;
/// Steps taken at most in one frame.
const MAX_SIM_STEPS: usize = 6;
/// Fixed simulation steps taken per frame while fast-forwarding a cutscene.
const FAST_FORWARD_STEPS: usize = 48;

/// Cloth farther from the eye than this (game units) isn't simulated.
const CLOTH_RANGE: f32 = 350.0;

impl LevelScene {
    pub fn upload(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer, mut data: LevelSceneData) -> LevelScene {
        let (movers, mover_transforms, mover_slot_of_draw) = Self::build_movers(&data);
        let gpu_static_verts: Vec<GpuVertex> = data.vertices.iter().map(GpuVertex::from_vertex).collect();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("level vertices"),
            contents: bytemuck::cast_slice(&gpu_static_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        drop(gpu_static_verts);
        // cloth rewrites its own vertices; attach moving SPO cloth (e.g. `Tower_10`'s
        // rotating wooden sail lift `node=258`) to its parent SPO so wind simulation
        // rides smoothly with the parent instead of detaching back to rest space.
        let cloths = std::mem::take(&mut data.cloths)
            .into_iter()
            .map(|piece| {
                let vertices = data.vertices[piece.vertices.start as usize..piece.vertices.end as usize].to_vec();
                let rest_normals = vertices.iter().map(|v| v.normal).collect();
                let spo = data.world.as_ref().and_then(|w| w.spo_for_node(piece.node));
                ClothRuntime { vertices, rest_normals, spo, piece, at_rest: true }
            })
            .collect();
        let boiling = data
            .boiling_surfaces
            .iter()
            .map(|s| build_boiling_runtime(s, &data.vertices))
            .collect();
        let (shell_buffer, shell_draws) = build_shell_batches(device, &data);
        let (scatter_buffer, scatter_batches) = super::scatter::build_scatter_batches(device, &data);
        // Extract compact 2D XY triangles for real horizontal water draws BEFORE freeing `data.vertices`
        // so `water_surface_at` works accurately at runtime without keeping all level vertices in CPU RAM.
        let water_surface_tris = build_water_surface_tris(&data);
        let has_deform = data.draws.iter().any(|d| {
            !d.initially_hidden
                && !d.is_flame
                && !d.is_cauldron_legacy
                && data.materials[d.material].surface().is_some_and(|s| s.deform > 0.01)
        });
        let has_stained_glass = data.textures.iter().any(|t| t.path.contains("vitrail"));
        let has_liquid_glass = data.materials.iter().any(|m| m.liquid_glass().is_some());
        let cached_ssr_strength = {
            let has = |keys: &[&str]| {
                data.materials.iter().any(|m| {
                    m.layers
                        .first()
                        .is_some_and(|l| keys.iter().any(|k| data.textures[l.texture].path.contains(k)))
                })
            };
            if has(&["mo_ice", "lep_glace", "con_sol", "con_floor", "raz_sol", "raz_floor"]) {
                0.46
            } else if has(&["kna_", "mar_", "fac_", "tow_"]) {
                0.28
            } else {
                0.14
            }
        };
        data.vertices = Vec::new();
        let textures = data
            .textures
            .iter_mut()
            .map(|t| {
                let view = t.data.upload(device, queue, if t.path.is_empty() { "white" } else { &t.path }).create_view(&Default::default());
                // Free CPU-side uncompressed RGBA mip chain right after GPU upload (metadata/alpha stays).
                t.data.mips = Vec::new();
                view
            })
            .collect();
        // filled in by rebuild_materials
        let uniforms = data
            .materials
            .iter()
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("material"),
                    size: std::mem::size_of::<MaterialUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let offsets = vec![[0.0; 2]; data.materials.len()];
        let skins = vec![None; data.materials.len()];
        let scroll_on = vec![true; data.materials.len()];
        let mut by_source: HashMap<Ptr, Vec<usize>> = HashMap::new();
        for (i, m) in data.materials.iter().enumerate() {
            if let Some(at) = m.source {
                by_source.entry(at).or_default().push(i);
            }
        }
        let characters = data.characters.start();
        let world = data.world.take();
        let actor_of = data.characters.nodes().iter().map(|n| world.as_ref().and_then(|w| w.actor_for_node(*n))).collect();
        let (level_characters, level_actors) = (characters.len(), world.as_ref().map_or(0, |w| w.actors.len()));
        let lights = SceneLights::new(device, queue, &renderer.lights, std::mem::take(&mut data.lights));
        let mut scene = LevelScene {
            vertex_buffer,
            draws: Vec::new(),
            materials: Vec::new(),
            data,
            textures,
            uniforms,
            offsets,
            skins,
            scroll_on,
            arcane_dissolve_stage: 0.0,
            by_source,
            modern: true,
            cloths,
            boiling,
            cauldron_drops: Vec::new(),
            prev_boiling_time: 0.0,
            movers,
            mover_transforms,
            mover_slot_of_draw,
            water_surface_tris,
            dynamic_buffer: None,
            dynamic_buf_gen: 0,
            tess_input_buffer: None,
            tess_buf_gen: 0,
            tess_tri_count: 0,
            shadow: None,
            shadows_on: true,
            characters,
            world,
            actor_of,
            level_characters,
            level_actors,
            sim_time: 0.0,
            elapsed: 0.0,
            last_dt: 1.0 / 60.0,
            rayman_wetness: 0.0,
            rayman_in_water: false,
            rayman_dry_time: 1.0,
            prev_player_pos: None,
            water_splash_cooldown: 0.0,
            curtain_splash_cooldown: 0.0,
            active_splashes: Vec::new(),
            splash_drops: Vec::new(),
            splash_seq: 1,
            slosh_states: HashMap::new(),
            shell_buffer,
            shell_draws,
            scatter_buffer,
            scatter_batches,
            has_deform,
            has_stained_glass,
            has_liquid_glass,
            has_water_draws: false,
            has_real_water_draws: false,
            any_solid_mirror_draws: false,
            cached_ssr_strength,
            water_planes_cache: Vec::new(),
            water_volume_boxes: Vec::new(),
            reflection_plane_draws: Vec::new(),
            lava_draws: Vec::new(),
            world_shadow_casters: Vec::new(),
            mover_version: 0,
            pose_scratch: CharacterPoseScratch::default(),
            pose_cache: super::characters::CharacterPoseCache::default(),
            cheap_pose_cache: super::characters::CharacterPoseCache::default(),
            scratch_gpu_verts: Vec::new(),
            scratch_verts: Vec::new(),
            scratch_posed: Vec::new(),
            scratch_tess_tris: Vec::new(),
            scratch_tess_draws: Vec::new(),
            scratch_cheap_rts: Vec::new(),
            scratch_slosh: HashMap::new(),
            scratch_vis: VisibleSectors::default(),
            scratch_subs: Vec::new(),
            scratch_mover_verts: Vec::new(),
            ai_on: true,
            static_draws: 0,
            lights,
            profile_update: false,
            last_update_profile: UpdateProfile::default(),
        };
        scene.rebuild_materials(device, queue, renderer);
        scene.update_movers(queue);
        scene
    }

    /// The objects scripts move. Rigid SPOs receive a GPU transform slot (`1..MAX_GPU_MOVERS`)
    /// with zero CPU vertex copies; only flapping bird flocks keep a small CPU vertex slice.
    fn build_movers(data: &LevelSceneData) -> (Vec<Mover>, Vec<super::GpuMoverTransform>, HashMap<usize, u32>) {
        let Some(world) = data.world.as_ref() else {
            return (Vec::new(), vec![super::GpuMoverTransform::IDENTITY], HashMap::new());
        };
        let mut by_spo: HashMap<usize, Vec<(usize, bool, bool, bool, Range<u32>, Option<Range<u32>>, Vec3, Vec3)>> = HashMap::new();
        for (i, d) in data.draws.iter().enumerate() {
            if d.modern_only {
                continue;
            }
            let Some(spo) = world.spo_for_node(d.node) else { continue };
            let is_bird = data.materials[d.material]
                .layers
                .iter()
                .any(|l| data.textures[l.texture].path.contains("birds"));
            by_spo.entry(spo).or_default().push((
                i,
                is_bird,
                d.is_cauldron_legacy,
                d.is_flame,
                d.vertices.clone(),
                d.modern_vertices.clone(),
                Vec3::from(d.lo),
                Vec3::from(d.hi),
            ));
        }
        let mut entries: Vec<_> = by_spo.into_iter().collect();
        entries.sort_by_key(|(spo, _)| *spo);

        let mut transforms = vec![super::GpuMoverTransform::IDENTITY];
        let mut slot_of_draw: HashMap<usize, u32> = HashMap::new();
        let mut movers = Vec::with_capacity(entries.len());
        for (spo, raw_parts) in entries {
            let has_birds = raw_parts.iter().any(|p| p.1);
            let gpu_slot = if !has_birds && transforms.len() < super::MAX_GPU_MOVERS {
                let slot = transforms.len() as u32;
                transforms.push(super::GpuMoverTransform::IDENTITY);
                Some(slot)
            } else {
                None
            };
            let mut parts = Vec::with_capacity(raw_parts.len());
            for (draw, is_bird, is_cauldron_legacy, is_flame, vertices, modern_range, lo, hi) in raw_parts {
                if let Some(slot) = gpu_slot {
                    slot_of_draw.insert(draw, slot);
                }
                let cpu_rest = if gpu_slot.is_none() {
                    let rest = data.vertices[vertices.start as usize..vertices.end as usize].to_vec();
                    let mod_rest = modern_range
                        .as_ref()
                        .map(|r| data.vertices[r.start as usize..r.end as usize].to_vec());
                    Some((rest, mod_rest))
                } else {
                    None
                };
                parts.push(MoverPart {
                    draw,
                    vertices,
                    modern_range,
                    cpu_rest,
                    lo,
                    hi,
                    is_bird,
                    is_cauldron_legacy,
                    is_flame,
                });
            }
            movers.push(Mover { spo, gpu_slot, seen: 0, has_birds, parts });
        }
        (movers, transforms, slot_of_draw)
    }

    pub fn mover_transforms(&self) -> &[super::GpuMoverTransform] {
        &self.mover_transforms
    }

    /// How many objects of the level scripts move.
    pub fn mover_count(&self) -> usize {
        self.movers.len()
    }

    /// Puts the objects scripts moved where they are now.
    fn update_movers(&mut self, queue: &wgpu::Queue) {
        let Some(world) = self.world.as_ref() else { return };
        let bird_time = self.modern.then_some(self.elapsed);
        let mut any_moved = false;
        let mut updated = 0usize;
        let mut verts_written = 0usize;
        for m in &mut self.movers {
            let spo = &world.spos[m.spo];
            if spo.version != m.seen || (self.modern && m.has_birds && spo.visible()) {
                m.seen = spo.version;
                verts_written += m.place(
                    queue,
                    &self.vertex_buffer,
                    &mut self.draws,
                    &mut self.mover_transforms,
                    spo.delta(),
                    spo.visible(),
                    bird_time,
                    self.modern,
                    &mut self.scratch_mover_verts,
                );
                updated += 1;
                any_moved = true;
            }
        }
        if self.profile_update {
            self.last_update_profile.movers_updated = updated;
            self.last_update_profile.mover_verts_written = verts_written;
        }
        if any_moved {
            self.mover_version = self.mover_version.wrapping_add(1);
        }
    }

    /// The archive entries of the level's textures, by slot.
    pub fn texture_sources(&self) -> impl Iterator<Item = (usize, &str, (usize, usize))> {
        self.data.textures.iter().enumerate().filter_map(|(i, t)| t.source.map(|s| (i, t.path.as_str(), s)))
    }

    /// Replaces a texture (its rework PNG changed) and updates what uses it.
    pub fn replace_texture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer, slot: usize, images: Vec<Image>) {
        let Some(mut data) = TextureData::from_images(images) else { return };
        self.textures[slot] = data.upload(device, queue, &self.data.textures[slot].path).create_view(&Default::default());
        data.mips = Vec::new();
        self.data.textures[slot].data = data;
        self.rebuild_materials(device, queue, renderer);
    }

    fn rebuild_materials(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer) {
        self.materials = self
            .data
            .materials
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let uniform = &self.uniforms[i];
                let offset = self.offsets[i];
                let scroll_mul = if self.scroll_on[i] { 1.0 } else { 0.0 };
                let blend = blend_of(m, &self.data.textures, self.modern);
                let scroll1 = m.layers.get(1).map_or([0.0; 2], |l| l.scroll);
                let p0 = self.data.textures[m.layers[0].texture].path.as_str();
                let (water, water2, liquid_foam) = match (m.water(), m.crystal(), m.glass(), m.bubble(), m.shockwave(), m.rune_shield(), m.gold(), m.cobweb(), m.liquid_glass(), m.surface(), m.foliage()) {
                    (Some(w), _, _, _, _, _, _, _, _, _, _) => {
                        let texture = &self.data.textures[m.layers[0].texture].data;
                        let c = w.color.or_else(|| texture.average_color()).unwrap_or([0.2, 0.3, 0.3]);
                        (
                            [c[0], c[1], c[2], w.clarity],
                            [
                                w.waves,
                                if w.acid { 1.0 } else { 0.0 },
                                if w.glacier { 2.0 } else if w.portal { 1.0 } else { 0.0 },
                                if w.lava { if m.layer0_op == 1 { 2.0 } else { 1.0 } } else { 0.0 },
                            ],
                            None,
                        )
                    }
                    (None, Some(c), _, _, _, _, _, _, _, _, _) => (
                        [c.ior, c.transparency, c.dispersion, c.specular],
                        [if c.diamond { 5.0 } else { 0.0 }, 0.0, 0.0, 0.0],
                        None,
                    ),
                    (None, None, Some(g), _, _, _, _, _, _, _, _) => ([g.ior, g.transparency, g.bump, g.specular], [1.0, g.scale, g.imperfections, 0.0], None),
                    (None, None, None, Some(b), _, _, _, _, _, _, _) => (
                        [b.ior, b.iridescence, b.dispersion, b.specular],
                        [2.0, if b.arcane { 1.0 } else { 0.0 }, if b.world_scale < 0.99 { b.world_scale } else { 0.0 }, 0.0],
                        None,
                    ),
                    (None, None, None, None, Some(sw), _, _, _, _, _, _) => ([sw.strength, sw.dispersion, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0], None),
                    (None, None, None, None, None, Some(rs), _, _, _, _, _) => (
                        [1.0, 1.0, 0.0, 0.0],
                        [7.0, if rs.curtain { 1.0 } else { 0.0 }, if p0 == "sfx/shlid.gf" { 1.0 } else { 0.0 }, 0.0],
                        None,
                    ),
                    (None, None, None, None, None, None, Some(g), _, _, _, _) => ([g.color[0], g.color[1], g.color[2], g.specular], [3.0, g.polish, 0.0, 0.0], None),
                    (None, None, None, None, None, None, None, Some(cw), _, _, _) if self.modern => ([cw.density, cw.sway, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0], None),
                    (None, None, None, None, None, None, None, Some(_), _, _, _) => ([0.0; 4], [0.0; 4], None),
                    (None, None, None, None, None, None, None, None, Some(lq), _, _) => {
                        let c = lq.color.unwrap_or([0.0, 0.0, 0.0]);
                        (
                            [c[0], c[1], c[2], lq.ior],
                            [4.0, lq.fill, lq.wobble, 0.0],
                            Some([lq.foam_color[0], lq.foam_color[1], lq.foam_color[2], 0.0]),
                        )
                    }
                    (None, None, None, None, None, None, None, None, None, Some(sf), _) => (
                        [sf.pom, sf.sss, sf.wetness, sf.deform],
                        [0.0, sf.sss_color[0], sf.sss_color[1], sf.sss_color[2]],
                        None,
                    ),
                    // Foliage automatically receives lush warm-green backlit subsurface scattering.
                    (None, None, None, None, None, None, None, None, None, None, Some(_)) => ([0.0, 0.72, 0.0, 0.0], [0.0, 0.68, 0.96, 0.26], None),
                    (None, None, None, None, None, None, None, None, None, None, None) => match m.shell() {
                        Some(sh) if !sh.velvet => {
                            let is_stone_moss = p0.contains("road") || p0.contains("stone") || p0.contains("pave") || p0.contains("dalle");
                            let pom = if is_stone_moss { 0.034 } else { 0.014 };
                            ([pom, 0.35, 0.0, 0.0], [0.0, 0.68, 0.96, 0.28], None)
                        }
                        Some(_) => ([0.016, 0.0, 0.0, 0.0], [0.0; 4], None),
                        None => ([0.0; 4], [0.0; 4], None),
                    },
                };
                let sparkle = m.surface().map_or(0.0, |sf| sf.sparkle);
                let refl_scale = reflection_scale(m, &self.data.textures);
                let is_arcane_dissolve = self.modern
                    && blend == Blend::Alpha
                    && (p0 == "sfx/gradiant.gf"
                        || p0 == "sfx/gradiant.tga"
                        || p0 == "sfx/pafgradiant.gf"
                        || p0 == "sfx/pafgradiant.tga");
                let mut water2 = water2;
                if self.modern && m.glitch_wall && blend != Blend::Water && blend != Blend::Crystal {
                    water2[0] = 2.0;
                }
                if is_arcane_dissolve {
                    // Procedural faceted refractive amethyst-glass -> HDR plasma dissolve
                    // shader for `Tower_40` Phase 3 disappearing platforms (`gradiant`)
                    // and energy bridge (`pafgradiant`).
                    water2[0] = 8.0;
                    water2[1] = if p0.contains("pafgradiant") { 1.0 } else { 0.0 };
                }
                if self.modern && blend == Blend::Additive {
                    if p0 == "lande/lan_effetour02.gf" {
                        // Procedural twinkling spectral starfield/spirit-lights (`moor_60` ghost chamber).
                        water2[0] = 5.0;
                        water2[1] = if m.layers[0].scroll[1].is_sign_negative() || m.layers[0].scroll[0].is_sign_negative() {
                            1.0
                        } else {
                            0.0
                        };
                    } else if p0 == "lande/lan_tourchrome.gf" {
                        // Procedural ectoplasmic spectral crystal stairs, pillars & walls (`moor_60`).
                        water2[0] = 6.0;
                    } else if p0 == "templeptz/game_shootingstar1.gf" {
                        // Smooth volumetric shimmering light shafts (`moor_60` ghost chamber & portals).
                        water2[0] = 7.0;
                    }
                }
                let wind = if let Some(foam) = liquid_foam {
                    foam
                } else {
                    match m.foliage() {
                        Some(f) if self.modern => [f.sway, f.flutter, 0.0, 0.0],
                        _ => [0.0; 4],
                    }
                };
                let (fog_color, fog_params) = m.sector_fog.to_uniform();
                let offset_z = if is_arcane_dissolve { self.arcane_dissolve_stage } else { sparkle };
                let sphere0 = m.layers.first().is_some_and(|l| l.sphere_map);
                let sphere1 = m.layers.get(1).is_some_and(|l| l.sphere_map);
                let mat_flags = u32::from(!m.receives_shadow) | (u32::from(sphere0) << 1) | (u32::from(sphere1) << 2);
                let u = MaterialUniform {
                    scroll: [m.layers[0].scroll[0] * scroll_mul, m.layers[0].scroll[1] * scroll_mul, scroll1[0] * scroll_mul, scroll1[1] * scroll_mul],
                    params: [m.layers.len() as u32, m.operation, blend.shader_code(), mat_flags],
                    water,
                    water2,
                    wind,
                    offset: [offset[0], -offset[1], offset_z, refl_scale],
                    fog_color,
                    fog_params,
                };
                queue.write_buffer(uniform, 0, bytemuck::bytes_of(&u));
                let layer1 = m.layers.get(1).unwrap_or(&m.layers[0]);
                let (sampler0, sampler1) = (renderer.sampler(device, m.layers[0].wrap), renderer.sampler(device, layer1.wrap));
                let group = |texture0: usize| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("material"),
                        layout: &renderer.material_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.textures[texture0]) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler0) },
                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.textures[layer1.texture]) },
                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler1) },
                        ],
                    })
                };
                let (bind_groups, frame_ends) = if m.animation.is_empty() {
                    (vec![group(m.layers[0].texture)], vec![0.0])
                } else {
                    let ends = m.animation.iter().scan(0.0, |end, a| {
                        *end += a.1;
                        Some(*end)
                    });
                    (m.animation.iter().map(|a| group(a.0)).collect(), ends.collect())
                };
                let skin_groups = m.skin_textures.iter().map(|&slot| group(slot)).collect();
                GpuMaterial { bind_groups, frame_ends, skin_groups, active_skin: self.skins[i], blend }
            })
            .collect();
        if let Some(s) = &mut self.shadow {
            s.casters.clear();
        }
        let mover_draws: std::collections::HashSet<usize> = self.movers.iter().flat_map(|m| m.parts.iter().map(|p| p.draw)).collect();
        self.draws = self
            .data
            .draws
            .iter()
            .enumerate()
            .map(|(idx, d)| {
                let hidden_static = (d.initially_hidden && !mover_draws.contains(&idx))
                    || (d.is_flame && self.modern)
                    || (d.is_cauldron_legacy && self.modern)
                    || (d.modern_only && !self.modern);
                let active_material = if self.modern {
                    d.diamond_material.unwrap_or(d.material)
                } else {
                    d.material
                };
                let active_vertices = if hidden_static {
                    0..0
                } else if self.modern {
                    d.modern_vertices.clone().unwrap_or_else(|| d.vertices.clone())
                } else {
                    d.vertices.clone()
                };
                GpuDraw {
                    vertices: active_vertices,
                    material: active_material,
                    blend: self.materials[active_material].blend,
                    cull: self.data.materials[active_material].cull
                        && !d.double_sided
                        && self.data.materials[active_material].cloth().is_none()
                        && !(self.modern && self.data.materials[active_material].cobweb().is_some())
                        && !(self.modern && self.data.materials[active_material].liquid_glass().is_some())
                        && !(self.modern && self.data.materials[active_material].rune_shield().is_some())
                        && !(self.modern && is_arcane_dissolve_tex(&self.data.textures[self.data.materials[active_material].layers[0].texture].path)),
                    dynamic: false,
                    mover_slot: self.mover_slot_of_draw.get(&idx).copied().unwrap_or(0),
                    sector: d.sector,
                    center: Vec3::from(d.center),
                    lo: Vec3::from(d.lo),
                    hi: Vec3::from(d.hi),
                    plane: if hidden_static { None } else { d.plane.map(|(n, dist)| (Vec3::from(n), dist)) },
                    reflection_only: d.reflection_only,
                    no_reflection: d.no_reflection,
                    reflection_material: d.diamond_material.map(|_| d.material),
                }
            })
            .collect();
        if self.modern {
            // Suppress redundant stacked horizontal water planes while keeping
            // draw indices intact for movers:
            // 1. A coarse sub-surface water quad 0.02–1.5 units beneath a
            //    higher water surface (`wood_water04` under `wood_water05_night`
            //    in `intro_10`, duplicate slab in `swamp_60`).
            // 2. A small legacy ripple-FX patch (e.g. `cartoonwater_waterfx`)
            //    floating 0.02–1.6 units directly above a much larger pond
            //    plane whose ripples are already simulated by the GPU field.
            let planes: Vec<(usize, f32, Vec3, Vec3)> = self
                .draws
                .iter()
                .enumerate()
                .filter(|(_, d)| d.blend == Blend::Water && d.plane.is_some_and(|(n, _)| n.z > 0.7))
                .map(|(i, d)| (i, d.center.z, d.lo, d.hi))
                .collect();
            for &(i, z_i, lo_i, hi_i) in &planes {
                let area_i = ((hi_i.x - lo_i.x).max(0.0) * (hi_i.y - lo_i.y).max(0.0)).max(1e-4);
                let mat_i = &self.data.materials[self.draws[i].material];
                let is_lava_i = mat_i.water().is_some_and(|w| w.lava);
                let is_fx_overlay = mat_i.layers.iter().any(|l| {
                    let p = &self.data.textures[l.texture].path;
                    p.contains("cartoonwater_waterfx") || p.contains("fac_waterfx") || p.contains("redblood_waterfx")
                });
                let redundant = planes.iter().any(|&(j, z_j, lo_j, hi_j)| {
                    if i == j {
                        return false;
                    }
                    let ox = (hi_i.x.min(hi_j.x) - lo_i.x.max(lo_j.x)).max(0.0);
                    let oy = (hi_i.y.min(hi_j.y) - lo_i.y.max(lo_j.y)).max(0.0);
                    if (ox * oy) / area_i < 0.75 {
                        return false;
                    }
                    let dz = z_j - z_i;
                    let sub_surface = (0.02..=1.5).contains(&dz);
                    let area_j = ((hi_j.x - lo_j.x).max(0.0) * (hi_j.y - lo_j.y).max(0.0)).max(1e-4);
                    // Only suppress legacy ripple/lava FX decals (`cartoonwater_waterfx`,
                    // `fac_waterfx`, `redblood_waterfx`) floating directly above a larger
                    // pool — never suppress genuine elevated pools (e.g. `moor_00`'s
                    // waterfall basin) or standalone factory lava pools (`fact_50`).
                    let max_ratio = if is_lava_i { 0.75 } else { 0.25 };
                    let small_floating_overlay = is_fx_overlay && (-2.0..=-0.02).contains(&dz) && area_i < area_j * max_ratio;
                    // Suppress coplanar overlapping duplicate lava layers (e.g. `fact_55`
                    // `fac_blob02` coplanar with a larger `fac_red` pool at `z = -75.9`).
                    let is_lava_j = self.data.materials[self.draws[j].material].water().is_some_and(|w| w.lava);
                    let coplanar_dup_lava = is_lava_i
                        && is_lava_j
                        && dz.abs() < 0.02
                        && (area_i < area_j * 0.98 || ((area_i - area_j).abs() <= area_j * 0.02 && i > j));
                    sub_surface || small_floating_overlay || coplanar_dup_lava
                });
                if redundant {
                    self.draws[i].vertices = 0..0;
                    self.draws[i].plane = None;
                }
            }
        }
        self.static_draws = self.draws.len();
        self.rebuild_static_caches();
        // the bounds of what moved are the level's again: place it once more
        for m in &mut self.movers {
            m.seen = u32::MAX;
        }
    }

    fn rebuild_static_caches(&mut self) {
        self.has_water_draws = false;
        self.has_real_water_draws = false;
        self.any_solid_mirror_draws = false;
        self.water_planes_cache.clear();
        self.water_volume_boxes.clear();
        self.reflection_plane_draws.clear();
        self.lava_draws.clear();
        self.world_shadow_casters.clear();

        for (i, d) in self.draws[..self.static_draws].iter().enumerate() {
            if d.vertices.is_empty() {
                continue;
            }
            if d.blend == Blend::Water {
                self.has_water_draws = true;
                if let Some(w) = self.data.materials[d.material].water() {
                    let is_solid_mirror = w.portal && w.waves < 0.01;
                    if is_solid_mirror {
                        self.any_solid_mirror_draws = true;
                    }
                    if !is_solid_mirror && !w.glacier && (!w.portal || d.plane.is_some_and(|(n, _)| n.z.abs() > 0.7)) {
                        self.has_real_water_draws = true;
                    }
                    if w.lava {
                        self.lava_draws.push(i);
                    }
                    if !w.lava && !is_solid_mirror && !w.glacier {
                        if let Some((n, plane_d)) = d.plane.filter(|(n, _)| n.z.abs() > 0.7) {
                            let z = plane_d / n.z;
                            let sub_boxes = self
                                .water_surface_tris
                                .get(&i)
                                .map(|tris| build_water_volume_boxes(tris, d.lo.truncate(), d.hi.truncate()))
                                .unwrap_or_else(|| vec![[d.lo.x, d.lo.y, d.hi.x, d.hi.y]]);
                            if n.z > 0.7 {
                                for &b in &sub_boxes {
                                    self.water_planes_cache.push((b, z));
                                }
                            }
                            if !w.acid {
                                for b in sub_boxes {
                                    self.water_volume_boxes.push(WaterVolumeBox {
                                        draw: i,
                                        sector: d.sector,
                                        bounds: b,
                                        z,
                                    });
                                }
                            }
                        }
                    }
                    if !w.acid && !w.lava && d.plane.is_some() {
                        self.reflection_plane_draws.push(i);
                    }
                }
            }
            if !d.reflection_only && matches!(d.blend, Blend::Opaque | Blend::Cutout) && self.is_world_shadow_caster(d) {
                let is_foliage = self.data.materials[d.material].foliage().is_some();
                self.world_shadow_casters.push((i, is_foliage));
            }
        }
        self.world_shadow_casters.sort_unstable_by_key(|&(i, _)| {
            let d = &self.draws[i];
            (d.blend == Blend::Cutout, d.material)
        });
    }

    /// How many of `draws` are the level's own (the rest are this frame's characters).
    pub fn static_draw_count(&self) -> usize {
        self.static_draws
    }

    /// Switches the level's point lights on or off, and sets how many cast shadows.
    pub fn set_lights(&mut self, queue: &wgpu::Queue, on: bool, shadows: usize) {
        self.lights.set(queue, on, shadows);
    }

    /// Switches the characters' shadows on or off.
    pub fn set_shadows(&mut self, on: bool) {
        self.shadows_on = on;
    }

    /// How many pieces of cloth move in this level.
    pub fn cloth_count(&self) -> usize {
        self.cloths.len()
    }

    /// Lets the cloth near the eye move in the wind and uploads where it is,
    /// keeping cloth attached to moving SPOs (`Tower_10` rotating sail lift, etc.)
    /// rigidly transformed with their parent object.
    pub fn update_cloth(&mut self, queue: &wgpu::Queue, dt: f32, time: f32, wind: &WindUniform, eye: Vec3) {
        let t0 = self.profile_update.then(std::time::Instant::now);
        let world = self.world.as_ref();
        for c in &mut self.cloths {
            let (delta, visible) = match (c.spo, world) {
                (Some(spo_idx), Some(w)) => {
                    let s = &w.spos[spo_idx];
                    (s.delta(), s.visible())
                }
                _ => (Mat4::IDENTITY, true),
            };
            if !visible {
                continue;
            }
            let world_centre = delta.transform_point3(c.piece.cloth.centre());
            let active = self.modern && wind.steady[3] != 0.0 && world_centre.distance(eye) < CLOTH_RANGE;
            if !active {
                // modern off or moving SPO out of cloth range: return to authored pose
                // (transformed by live SPO delta), once.
                if !c.at_rest && (!self.modern || c.spo.is_some()) {
                    c.piece.cloth.reset();
                    c.at_rest = true;
                    Self::write_cloth(queue, &self.vertex_buffer, c, delta);
                }
                continue;
            }
            if c.spo.is_some() {
                let inv_rot = glam::Mat3::from_mat4(delta).inverse();
                c.piece.cloth.advance(dt, time, &|p, t| {
                    let wp = delta.transform_point3(p);
                    inv_rot * cloth::air_velocity(wind, wp, t)
                });
            } else {
                c.piece.cloth.advance(dt, time, &|p, t| cloth::air_velocity(wind, p, t));
            }
            c.at_rest = false;
            Self::write_cloth(queue, &self.vertex_buffer, c, delta);
        }
        if let Some(t0) = t0 {
            self.last_update_profile.cloth_us = t0.elapsed().as_secs_f64() * 1e6;
        }
    }

    fn write_cloth(queue: &wgpu::Queue, buffer: &wgpu::Buffer, c: &mut ClothRuntime, delta: Mat4) {
        if c.spo.is_some() {
            let nmat = glam::Mat3::from_mat4(delta).inverse().transpose();
            for (i, v) in c.vertices.iter_mut().enumerate() {
                v.position = delta.transform_point3(c.piece.cloth.corner_position(i)).into();
                let n = Vec3::from(c.rest_normals[i]);
                if n.length_squared() > 1e-8 {
                    let wn = nmat * n;
                    v.normal = if wn.length_squared() > 1e-8 { wn.normalize().into() } else { [0.0; 3] };
                }
            }
        } else {
            for (i, v) in c.vertices.iter_mut().enumerate() {
                v.position = c.piece.cloth.corner_position(i).into();
            }
        }
        let packed: Vec<GpuVertex> = c.vertices.iter().map(GpuVertex::from_vertex).collect();
        queue.write_buffer(buffer, c.piece.vertices.start as u64 * std::mem::size_of::<GpuVertex>() as u64, bytemuck::cast_slice(&packed));
    }

    /// Drains GPU water ripple drops emitted when 3D cauldron boil blisters burst.
    pub fn take_cauldron_drops(&mut self) -> Vec<super::water::Drop> {
        std::mem::take(&mut self.cauldron_drops)
    }

    /// Drains GPU water ripple drops emitted when Rayman plunges into water.
    pub fn take_splash_drops(&mut self) -> Vec<super::water::Drop> {
        std::mem::take(&mut self.splash_drops)
    }

    /// Triggers a 3D water splash burst (mist crown + ballistic droplets).
    /// Set `curtain = true` for passing through a vertical waterfall stream.
    pub fn trigger_water_splash(&mut self, origin: Vec3, carry: Vec3, normal: Vec3, intensity: f32, curtain: bool) {
        let seed = self.splash_seq.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.splash_seq = self.splash_seq.wrapping_add(1);
        if self.active_splashes.len() >= 10 {
            self.active_splashes.remove(0);
        }
        self.active_splashes.push(super::effects::WaterSplashBurst {
            origin,
            carry,
            normal: normal.normalize_or(Vec3::Z),
            intensity: intensity.clamp(0.65, 2.2),
            curtain,
            age: 0.0,
            duration: if curtain { 1.05 } else { 0.92 },
            seed,
        });
    }

    /// Animates our custom boiling cauldron waterlines directly in the static vertex buffer
    /// and emits synchronized GPU ripple drops whenever a 3D boil blister pops.
    fn update_boiling(&mut self, queue: &wgpu::Queue) {
        let prev_time = self.prev_boiling_time;
        let time = self.elapsed;
        self.prev_boiling_time = time;
        for b in &mut self.boiling {
            let offset = b.vertices.start as u64 * std::mem::size_of::<GpuVertex>() as u64;
            if !self.modern {
                if !b.at_rest {
                    b.at_rest = true;
                    let packed: Vec<GpuVertex> = b.rest.iter().map(GpuVertex::from_vertex).collect();
                    queue.write_buffer(&self.vertex_buffer, offset, bytemuck::cast_slice(&packed));
                }
                continue;
            }
            animate_boiling_surface(&b.rest, &mut b.live, b.center_xy, b.radius, &b.group_of, b.group_count, &mut b.norm_accum, time);
            b.at_rest = false;
            let packed: Vec<GpuVertex> = b.live.iter().map(GpuVertex::from_vertex).collect();
            queue.write_buffer(&self.vertex_buffer, offset, bytemuck::cast_slice(&packed));

            // Fire a real GPU ripple drop whenever a 3D blister crosses `CAULDRON_POP_U`.
            if time > prev_time && self.cauldron_drops.len() < 8 {
                let prev_domes = cauldron_dome_states(b.radius, prev_time);
                let curr_domes = cauldron_dome_states(b.radius, time);
                for (p, c) in prev_domes.iter().zip(curr_domes.iter()) {
                    let popped = (p.cycle_id == c.cycle_id && p.u < CAULDRON_POP_U && c.u >= CAULDRON_POP_U)
                        || (p.cycle_id != c.cycle_id && c.u >= CAULDRON_POP_U);
                    if popped && self.cauldron_drops.len() < 8 {
                        self.cauldron_drops.push(super::water::Drop {
                            position: glam::Vec2::new(b.center_xy[0] + c.dx, b.center_xy[1] + c.dy),
                            radius: 0.72,
                            depth: 0.36,
                        });
                    }
                }
            }
        }
    }

    /// Steps the simulation (scripts and animation clocks) in fixed ticks and
    /// hands what it says to the characters.
    fn simulate(&mut self, queue: &wgpu::Queue, dt: f32, fast_forward: bool) {
        let Some(world) = self.world.as_mut().filter(|_| self.ai_on) else {
            self.data.characters.advance(&mut self.characters, dt);
            return;
        };
        if fast_forward {
            for _ in 0..FAST_FORWARD_STEPS {
                if !world.is_cutscene_skippable()
                    || world.game_flow.pending_map.is_some()
                    || world.game_flow.reload_requested
                    || world.game_flow.menu_request.is_some()
                {
                    break;
                }
                // Clear voice status before each step so voice-gated cutscenes
                // advance immediately while fast-forwarding.
                world.set_sound_playback_status(false, false);
                world.step(SIM_STEP);
            }
            self.sim_time = 0.0;
        } else {
            self.sim_time += dt;
            let mut steps = 0;
            while self.sim_time >= SIM_STEP && steps < MAX_SIM_STEPS {
                world.step(SIM_STEP);
                self.sim_time -= SIM_STEP;
                steps += 1;
            }
            if steps == MAX_SIM_STEPS {
                // too slow to catch up: drop the backlog
                self.sim_time = 0.0;
            }
        }
        // Keep runtime character list synchronized with `world.actors` (handles both
        // newly spawned `GenerateObject` always-pool copies and shrinking back after
        // an in-place quicksave restore).
        let want_chars = self.level_characters + world.actors.len().saturating_sub(self.level_actors);
        if self.characters.len() > want_chars {
            self.characters.truncate(want_chars);
            self.actor_of.truncate(want_chars);
        }
        for a in self.level_actors + (self.characters.len() - self.level_characters)..world.actors.len() {
            self.characters.push(self.data.characters.copy_of(world.actors[a].node));
            self.actor_of.push(Some(a));
        }
        for (rt, actor) in self.characters.iter_mut().zip(&self.actor_of) {
            if let Some(a) = *actor {
                let Some(actor) = world.actors.get(a) else {
                    rt.set_hidden();
                    continue;
                };
                if rt.node() != actor.node {
                    // its slot went to a copy of another template
                    *rt = self.data.characters.copy_of(actor.node);
                }
                let light = &actor.internal_light;
                // `ActivateInternalLight(4)` is Rayman's 3-second damage
                // invincibility blink (`YLT_RaymanModel` `macro@fix:0x1113bc`).
                let invuln_blink = light.mode == 4;
                let blink_visible = !invuln_blink || (world.clock.time_ms / 65) % 2 == 0;
                let hide_in_fp = world.camera.mode == 1 && world.main_actor == Some(a);
                let visible = actor.visible() && !hide_in_fp && blink_visible;
                if !visible {
                    rt.set_hidden();
                    continue;
                }
                let internal = if invuln_blink && light.ambient == Vec3::ZERO && light.color == Vec3::ZERO {
                    Some((Vec3::splat(0.45), Vec3::ZERO, Vec3::ZERO))
                } else {
                    (light.mode != 0).then_some((light.ambient, light.direction, light.color))
                };
                world.display_sub_animations_into(a, self.sim_time, &mut self.scratch_subs);
                rt.set_reusing(
                    actor.state,
                    world.display_frame(a, self.sim_time),
                    world.display_transform(a, self.sim_time, SIM_STEP),
                    true,
                    internal,
                    &self.scratch_subs,
                    world.display_blend(a, self.sim_time),
                    &actor.hidden_channels,
                    &actor.channel_overrides,
                    actor.object_table,
                    &actor.object_swaps,
                    world.display_cine_anim(a, self.sim_time),
                );
            }
        }
        let t_mov = self.profile_update.then(std::time::Instant::now);
        self.update_movers(queue);
        if let Some(tm) = t_mov {
            self.last_update_profile.movers_us = tm.elapsed().as_secs_f64() * 1e6;
        }
    }

    /// Whether the characters follow their scripts or just play their animations.
    pub fn set_character_ai(&mut self, on: bool) {
        self.ai_on = on;
        if !on {
            // the copies made during play wait for the scripts to come back
            self.characters.truncate(self.level_characters);
            self.actor_of.truncate(self.level_characters);
        }
    }

    /// The simulation, for looking at what the characters think.
    pub fn world(&self) -> Option<&World> {
        self.world.as_ref()
    }

    /// What the playing camera can't go through.
    pub fn camera_collision(&self) -> &CollisionWorld {
        &self.data.camera_collision
    }

    /// The simulation, while the characters follow their scripts.
    pub fn world_mut(&mut self) -> Option<&mut World> {
        self.world.as_mut().filter(|_| self.ai_on)
    }

    /// Where the player's character is drawn this frame (between ticks),
    /// which way it faces and how fast it goes.
    pub fn player(&self) -> Option<(Vec3, Vec3, Vec3)> {
        let world = self.world.as_ref().filter(|_| self.ai_on)?;
        let a = world.main_actor?;
        let m = world.display_transform(a, self.sim_time, SIM_STEP);
        let actor = &world.actors[a];
        Some((m.w_axis.truncate(), actor.sighting(), actor.speed))
    }

    /// World-space focus shared by both the character shadow map and the
    /// static world/foliage shadow cascade: tracks the active player when near
    /// the camera (including wide boss arenas like `Wood_50`), and falls back
    /// to `eye` in free-cam mode or distant cutscenes so both cascades always
    /// agree on the exact same sector sun direction.
    pub fn shadow_focus(&self, eye: Vec3) -> Vec3 {
        self.player()
            .map(|(p, _, _)| p)
            .filter(|p| p.distance_squared(eye) <= 75.0 * 75.0)
            .unwrap_or(eye)
    }

    pub fn character_count(&self) -> usize {
        self.data.characters.count()
    }

    /// Advances and poses the characters, and uploads them for this frame
    /// with the effects' squares, which face `camera`.
    /// Puts the textures where the scripts put them (`FixeDecalageTexture`,
    /// `SkinMaterial`/`SkinIndex`, `ScrollingOnOff`).
    fn move_textures(&mut self, queue: &wgpu::Queue) {
        let Some(world) = self.world.as_ref() else { return };
        let dissolve_stage = world.effects.arcane_dissolve_stage;
        let stage_changed = (dissolve_stage - self.arcane_dissolve_stage).abs() > 0.01;
        if stage_changed {
            self.arcane_dissolve_stage = dissolve_stage;
        }
        for (at, &[u, v]) in &world.texture_offsets {
            for &i in self.by_source.get(at).into_iter().flatten() {
                let is_dissolve = self.modern
                    && is_arcane_dissolve_tex(&self.data.textures[self.data.materials[i].layers[0].texture].path);
                if self.offsets[i] != [u, v] || (is_dissolve && stage_changed) {
                    self.offsets[i] = [u, v];
                    let offset_z = if is_dissolve {
                        dissolve_stage
                    } else {
                        self.data.materials[i].surface().map_or(0.0, |s| s.sparkle)
                    };
                    let refl_scale = reflection_scale(&self.data.materials[i], &self.data.textures);
                    // V runs the other way after the row flip
                    queue.write_buffer(&self.uniforms[i], std::mem::offset_of!(MaterialUniform, offset) as u64, bytemuck::bytes_of(&[u, -v, offset_z, refl_scale]));
                }
            }
        }
        for (at, &skin) in &world.material_skins {
            for &i in self.by_source.get(at).into_iter().flatten() {
                if self.skins[i] != Some(skin) {
                    self.skins[i] = Some(skin);
                    self.materials[i].active_skin = Some(skin);
                }
            }
        }
        for (at, &on) in &world.material_scrolling {
            for &i in self.by_source.get(at).into_iter().flatten() {
                if self.scroll_on[i] != on {
                    self.scroll_on[i] = on;
                    let m = &self.data.materials[i];
                    let scroll1 = m.layers.get(1).map_or([0.0; 2], |l| l.scroll);
                    let mul = if on { 1.0 } else { 0.0 };
                    let s = [m.layers[0].scroll[0] * mul, m.layers[0].scroll[1] * mul, scroll1[0] * mul, scroll1[1] * mul];
                    queue.write_buffer(&self.uniforms[i], std::mem::offset_of!(MaterialUniform, scroll) as u64, bytemuck::bytes_of(&s));
                }
            }
        }
    }

    /// Rebuilds the dynamic generated-actor character slots (`level_actors..world.actors.len()`)
    /// so shrinking or swapping `GenerateObject` pool slots on quickload never leaves stale
    /// `ActorId` indices or ghost meshes in `self.characters`.
    pub fn reset_generated_characters(&mut self) {
        self.characters.truncate(self.level_characters);
        self.actor_of.truncate(self.level_characters);
        self.slosh_states.clear();
        if let Some(world) = self.world.as_ref() {
            for a in self.level_actors..world.actors.len() {
                self.characters.push(self.data.characters.copy_of(world.actors[a].node));
                self.actor_of.push(Some(a));
            }
        }
    }

    /// Resynchronizes all GPU mover transforms, generated character slots,
    /// material offsets/skins/scrolls, and simulation accumulator immediately
    /// after an in-place quicksave restore.
    pub fn sync_after_quicksave(&mut self, queue: &wgpu::Queue) {
        self.sim_time = 0.0;
        self.reset_generated_characters();
        let Some(world) = self.world.as_ref() else { return };
        let dissolve_stage = world.effects.arcane_dissolve_stage;
        self.arcane_dissolve_stage = dissolve_stage;
        for i in 0..self.data.materials.len() {
            let src = self.data.materials[i].source;
            let want_offset = src
                .and_then(|at| world.texture_offsets.get(&at).copied())
                .unwrap_or([0.0, 0.0]);
            if self.offsets[i] != want_offset {
                self.offsets[i] = want_offset;
                let is_dissolve = self.modern
                    && is_arcane_dissolve_tex(&self.data.textures[self.data.materials[i].layers[0].texture].path);
                let offset_z = if is_dissolve {
                    dissolve_stage
                } else {
                    self.data.materials[i].surface().map_or(0.0, |s| s.sparkle)
                };
                let refl_scale = reflection_scale(&self.data.materials[i], &self.data.textures);
                queue.write_buffer(
                    &self.uniforms[i],
                    std::mem::offset_of!(MaterialUniform, offset) as u64,
                    bytemuck::bytes_of(&[want_offset[0], -want_offset[1], offset_z, refl_scale]),
                );
            }
            let want_skin = src.and_then(|at| world.material_skins.get(&at).copied());
            if self.skins[i] != want_skin {
                self.skins[i] = want_skin;
                self.materials[i].active_skin = want_skin;
            }
            let want_scroll = src
                .and_then(|at| world.material_scrolling.get(&at).copied())
                .unwrap_or(true);
            if self.scroll_on[i] != want_scroll {
                self.scroll_on[i] = want_scroll;
                let m = &self.data.materials[i];
                let scroll1 = m.layers.get(1).map_or([0.0; 2], |l| l.scroll);
                let mul = if want_scroll { 1.0 } else { 0.0 };
                let s = [m.layers[0].scroll[0] * mul, m.layers[0].scroll[1] * mul, scroll1[0] * mul, scroll1[1] * mul];
                queue.write_buffer(
                    &self.uniforms[i],
                    std::mem::offset_of!(MaterialUniform, scroll) as u64,
                    bytemuck::bytes_of(&s),
                );
            }
        }
        self.move_textures(queue);
        self.update_movers(queue);
    }

    pub fn update_characters(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32, camera: &FlyCamera, fast_forward: bool) {
        let prof = self.profile_update;
        if prof {
            self.last_update_profile = UpdateProfile::default();
        }
        let t_sim0 = prof.then(std::time::Instant::now);
        self.elapsed += dt;
        self.last_dt = dt;
        if let Some(world) = self.world.as_mut() {
            world.set_view_camera(camera.position, camera.forward());
        }
        self.simulate(queue, dt, fast_forward);
        if !self.ai_on {
            let tm = prof.then(std::time::Instant::now);
            self.update_movers(queue);
            if let Some(tm) = tm {
                self.last_update_profile.movers_us = tm.elapsed().as_secs_f64() * 1e6;
            }
        }
        if let Some(t0) = t_sim0 {
            self.last_update_profile.sim_us = (t0.elapsed().as_secs_f64() * 1e6 - self.last_update_profile.movers_us).max(0.0);
        }
        let t_misc0 = prof.then(std::time::Instant::now);
        self.move_textures(queue);
        self.update_boiling(queue);
        // Advance active 3D water splash bursts & cooldowns.
        self.water_splash_cooldown = (self.water_splash_cooldown - dt).max(0.0);
        self.curtain_splash_cooldown = (self.curtain_splash_cooldown - dt).max(0.0);
        for burst in &mut self.active_splashes {
            burst.age += dt;
        }
        self.active_splashes.retain(|b| b.age < b.duration);
        // Track Rayman's dynamic water immersion wetness (ramps quickly while wading/swimming,
        // decays smoothly over ~7.5s after climbing onto dry land) and emit 3D splashes on
        // horizontal water entry or vertical waterfall curtain breakthroughs.
        let player_now = self.player().map(|(p, _, _)| p);
        let was_in_water = self.rayman_in_water;
        let was_dry_time = self.rayman_dry_time;
        // Find the closest real horizontal water triangle vertically near Rayman so
        // walking on dry riverbanks inside a curved river's AABB never false-triggers.
        let nearest_surf = player_now.and_then(|pos| self.water_surface_at(pos, 3.5));
        let mut touch_hazard_water = false;
        let in_water = if let (Some(pos), Some(world)) = (player_now, self.world.as_ref()) {
            let touch_water = world.main_actor.is_some_and(|a| world.actors[a].motion.report.water.is_some());
            // Deadly swamp water (e.g. `Swamp_60` node 205 at z=0.37) uses collision flags
            // `LAVA_DEATH | DEATH` right beneath a real `Blend::Water` surface (`z=0.42`)
            // rather than `WATER`, stopping Rayman at `z=0.37` before he can sink below `z-0.12`.
            touch_hazard_water = nearest_surf.is_some_and(|(_, z)| pos.z <= z + 0.25 && pos.z >= z - 2.0)
                && world.main_actor.is_some_and(|a| {
                    world.actors[a].motion.report.ground.is_some_and(|g| {
                        g.flags & (r3_data::level::collision::flags::LAVA_DEATH | r3_data::level::collision::flags::DEATH) != 0
                    })
                });
            // Require genuine ankle/waist immersion below the water plane (not standing
            // on dry riverbank rocks 0.2..0.35u above water) when collision didn't report water.
            let under_plane = nearest_surf.is_some_and(|(_, z)| pos.z <= z - 0.12 && pos.z >= z - 3.5);
            touch_water || touch_hazard_water || under_plane
        } else {
            false
        };
        if let (Some(prev), Some(pos)) = (self.prev_player_pos, player_now) {
            if dt > 1e-4 && pos.distance_squared(prev) < 12.0 * 12.0 {
                let vel = (pos - prev) / dt;
                let horiz_speed = vel.truncate().length();
                let plunge_down = (-vel.z).max(0.0);
                // 1. Horizontal pool entry / plunge splash + GPU ripple drop.
                // Require genuine dry-to-wet transition (`was_dry_time >= 0.35s`) plus real
                // downward plunge, brisk run-in speed, or deadly swamp-water impact so
                // changing direction while wading never spams splashes, while hopping from
                // mushrooms into `Swamp_60` water always splashes cleanly.
                let crossed_surface = nearest_surf.is_some_and(|(_, z)| {
                    prev.z > z + 0.16 && pos.z <= z + 0.16 && (plunge_down > 1.6 || (touch_hazard_water && plunge_down > 0.3))
                });
                let entered_briskly = !was_in_water && in_water && (plunge_down > 1.6 || horiz_speed > 3.8 || touch_hazard_water);
                if self.water_splash_cooldown <= 0.0 && was_dry_time >= 0.35 && (entered_briskly || crossed_surface) {
                    let (origin, normal) = match nearest_surf {
                        Some((n, z)) => (Vec3::new(pos.x, pos.y, z + 0.06), n),
                        None => (pos + Vec3::Z * 0.15, Vec3::Z),
                    };
                    let impact = plunge_down + horiz_speed * 0.30;
                    let intensity = (0.65 + impact * 0.07).clamp(0.65, 1.75);
                    self.trigger_water_splash(origin, Vec3::new(vel.x * 0.35, vel.y * 0.35, 0.0), normal, intensity, false);
                    if self.splash_drops.len() < 8 {
                        self.splash_drops.push(super::water::Drop {
                            position: origin.truncate(),
                            radius: (0.72 + 0.24 * intensity).min(1.25),
                            depth: (0.48 * intensity).clamp(0.38, 1.05),
                        });
                    }
                    self.rayman_wetness = 1.0;
                    self.water_splash_cooldown = 0.85;
                }
                // 2. Vertical waterfall curtain pass-through spray (e.g. `wood_10` intro stream),
                // tested against actual curtain triangles so dry ground inside wide waterfall AABBs never splashes.
                if self.curtain_splash_cooldown <= 0.0 && !self.data.water_curtains.is_empty() {
                    let prev_mid = prev + Vec3::Z * 0.95;
                    let mid = pos + Vec3::Z * 0.95;
                    let speed = vel.length();
                    let hit = self
                        .data
                        .water_curtains
                        .iter()
                        .find_map(|c| c.hit_segment(prev_mid, mid, vel, 0.48));
                    if let Some((hit_pos, out_n)) = hit {
                        let intensity = (1.05 + speed * 0.045).clamp(1.05, 1.80);
                        self.trigger_water_splash(hit_pos, vel * 0.55, out_n, intensity, true);
                        self.rayman_wetness = 1.0;
                        self.curtain_splash_cooldown = 0.65;
                    }
                }
            }
        }
        self.prev_player_pos = player_now;
        self.rayman_in_water = in_water;
        if in_water {
            self.rayman_dry_time = 0.0;
            self.rayman_wetness = (self.rayman_wetness + dt * 4.5).min(1.0);
        } else {
            self.rayman_dry_time = (self.rayman_dry_time + dt).min(10.0);
            self.rayman_wetness = (self.rayman_wetness - dt / 7.5).max(0.0);
        }
        let eye = camera.position;
        let right = camera.right();
        let up = right.cross(camera.forward());
        let mut gpu_verts = std::mem::take(&mut self.scratch_gpu_verts);
        let mut vertices = std::mem::take(&mut self.scratch_verts);
        let mut posed = std::mem::take(&mut self.scratch_posed);
        let mut tess_tris = std::mem::take(&mut self.scratch_tess_tris);
        let mut tess_draws = std::mem::take(&mut self.scratch_tess_draws);
        let mut cheap_rts = std::mem::take(&mut self.scratch_cheap_rts);
        let mut slosh_map = std::mem::take(&mut self.scratch_slosh);
        let mut vis_buf = std::mem::take(&mut self.scratch_vis);
        gpu_verts.clear();
        vertices.clear();
        posed.clear();
        tess_tris.clear();
        tess_draws.clear();
        cheap_rts.clear();
        slosh_map.clear();
        let mut tess_out_verts = 0u32;
        // Step 2D spring-pendulum slosh physics only for visible nearby characters
        // when modern mode is active and the level actually contains liquid-glass materials.
        let has_liquid_glass = self.modern && self.has_liquid_glass;
        if has_liquid_glass {
            if let Some(world) = self.world.as_ref() {
                for (idx, _rt) in self.characters.iter().enumerate() {
                    let Some(actor_id) = self.actor_of.get(idx).copied().flatten() else { continue };
                    let Some(a) = world.actors.get(actor_id) else { continue };
                    if !a.active || !a.visible() || a.position().distance_squared(eye) > 65.0 * 65.0 {
                        continue;
                    }
                    let m = world.display_transform(actor_id, self.sim_time, SIM_STEP);
                    let pos = m.w_axis.truncate();
                    let yaw = m.y_axis.y.atan2(m.y_axis.x);
                    let st = self.slosh_states.entry(idx).or_default();
                    let val = st.step(pos, yaw, dt, idx as f32 * 1.37, self.elapsed);
                    slosh_map.insert(idx, val);
                }
            }
        }
        let has_vis = self.data.environment.visible_sectors_into(eye, player_now, &mut vis_buf);
        let visibility = has_vis.then_some((&self.data.environment, &vis_buf));
        // Wide-aspect frustum (covers up to 21:9 ultrawide) + mirrored reflection frustum
        // so distant characters strictly behind the camera skip CPU skeletal posing & skinning.
        let wide_vp = camera.view_proj(2.4);
        let pose_frustum = Frustum::from_view_proj(wide_vp);
        let pose_refl_frustum = if self.has_water_draws {
            self.reflection_plane_fast(eye, has_vis.then_some(&vis_buf)).map(|(n, d)| {
                let reflect = Mat4::from_cols_array_2d(&[
                    [1.0 - 2.0 * n.x * n.x, -2.0 * n.y * n.x, -2.0 * n.z * n.x, 0.0],
                    [-2.0 * n.x * n.y, 1.0 - 2.0 * n.y * n.y, -2.0 * n.z * n.y, 0.0],
                    [-2.0 * n.x * n.z, -2.0 * n.y * n.z, 1.0 - 2.0 * n.z * n.z, 0.0],
                    [2.0 * d * n.x, 2.0 * d * n.y, 2.0 * d * n.z, 1.0],
                ]);
                Frustum::from_view_proj(wide_vp * reflect)
            })
        } else {
            None
        };
        let cull_frustums = Some((&pose_frustum, pose_refl_frustum.as_ref()));
        if let Some(t0) = t_misc0 {
            self.last_update_profile.misc_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        let t_pose0 = prof.then(std::time::Instant::now);
        self.data.characters.pose_into_gpu(
            &self.characters,
            eye,
            up,
            self.modern,
            self.rayman_wetness,
            has_liquid_glass.then_some(&slosh_map),
            visibility,
            cull_frustums,
            Some(&mut self.pose_cache),
            &mut self.pose_scratch,
            &mut gpu_verts,
            &mut posed,
            &mut tess_tris,
            &mut tess_draws,
            &mut tess_out_verts,
        );
        if let Some(t0) = t_pose0 {
            self.last_update_profile.pose_us = t0.elapsed().as_secs_f64() * 1e6;
            self.last_update_profile.chars_visible = self.characters.iter().filter(|c| c.visible).count();
        }
        let t_fx0 = prof.then(std::time::Instant::now);
        if let Some(world) = self.world.as_ref().filter(|_| self.ai_on) {
            let mut sprites = world.effects.sprites_with_options(self.modern);
            for list in &world.cheap_lists {
                if let Some(rt_idx) = self.actor_of.iter().position(|&o| o == Some(list.owner)) {
                    let owner_rt = &self.characters[rt_idx];
                    let owner_m = world.display_transform(list.owner, self.sim_time, SIM_STEP);
                    for (idx, item) in list.items.iter().enumerate() {
                        if !item.active {
                            continue;
                        }
                        if item.position.distance_squared(eye) > 45.0 * 45.0 {
                            if let Some((env, vis)) = visibility {
                                if !env.is_point_visible_fast(vis, item.position) {
                                    continue;
                                }
                            }
                        }
                        cheap_rts.push(owner_rt.at(list.item_transform(item, owner_m)));
                        if let Some(aura) = list.aura {
                            let phase = world.clock.time_ms as f32 * 0.0045 + idx as f32 * 0.9;
                            let pulse = phase.sin();
                            let base_size = aura.size.x.max(aura.size.y) * 0.48;
                            let size = (base_size + aura.size.z * pulse).max(0.15);
                            // `SetCheapCharacterListAura` passes alpha & wobble in 0..255 byte units
                            // (e.g. `32f, 32f` on `NIK_mPickup`). Normalize to 0..1 with a visible glow floor.
                            let norm = |v: f32| if aura.alpha > 1.0 || aura.alpha_wobble > 1.0 { v / 255.0 } else { v };
                            let alpha = (norm(aura.alpha) + norm(aura.alpha_wobble) * 0.6 * pulse).clamp(0.22, 0.95);
                            sprites.push(r3_sim::effects::Sprite {
                                material: aura.material,
                                look: r3_sim::effects::TrailLook::Facing,
                                position: item.position + Vec3::Z * (aura.size.y * 0.35),
                                size,
                                axes: [Vec3::X, Vec3::Z],
                                color: [1.0, 0.98, 0.9, alpha],
                                uv: [0.0, 0.0, 1.0, 1.0],
                            });
                        }
                    }
                }
            }
            if !cheap_rts.is_empty() {
                self.data.characters.pose_into_gpu(
                    &cheap_rts,
                    eye,
                    up,
                    self.modern,
                    0.0,
                    None,
                    visibility,
                    cull_frustums,
                    Some(&mut self.cheap_pose_cache),
                    &mut self.pose_scratch,
                    &mut gpu_verts,
                    &mut posed,
                    &mut tess_tris,
                    &mut tess_draws,
                    &mut tess_out_verts,
                );
            }
            let fx_base_vert = gpu_verts.len() as u32;
            let fx_base_draw = posed.len();
            super::effects::squares_with_water(
                &sprites,
                &self.data.effect_materials,
                Some(self.data.balloon_shred_material),
                &self.water_planes_cache,
                eye,
                right,
                up,
                &mut vertices,
                &mut posed,
            );
            if self.modern && !world.effects.beams.is_empty() {
                super::effects::sorcerer_bubbles(
                    &world.effects.beams,
                    world.effects.elapsed,
                    self.data.sorcerer_shield_material,
                    &mut vertices,
                    &mut posed,
                );
            }
            if self.modern && !world.effects.boss_shields.is_empty() {
                super::effects::boss_bubble_shields(
                    &world.effects.boss_shields,
                    world.effects.elapsed,
                    self.data.boss_bubble_shield_material,
                    &mut vertices,
                    &mut posed,
                );
            }
            if self.modern && !world.effects.shockwaves.is_empty() {
                super::effects::shockwave_domes(
                    &world.effects.shockwaves,
                    self.data.shockwave_refract_material,
                    &mut vertices,
                    &mut posed,
                );
            }
            if self.modern
                && (!world.effects.beams.is_empty()
                    || !world.effects.magic_bursts.is_empty()
                    || !world.effects.lightning_rings.is_empty()
                    || !world.effects.suit_beacons.is_empty()
                    || !world.effects.shockwaves.is_empty())
            {
                super::effects::teensie_magic(
                    &world.effects.beams,
                    &world.effects.magic_bursts,
                    &world.effects.lightning_rings,
                    &world.effects.suit_beacons,
                    &world.effects.shockwaves,
                    world.effects.elapsed,
                    self.data.teensie_magic_material,
                    &mut vertices,
                    &mut posed,
                );
            }
            if !vertices.is_empty() {
                gpu_verts.reserve(vertices.len());
                gpu_verts.extend(vertices.iter().map(GpuVertex::from_vertex));
                for d in &mut posed[fx_base_draw..] {
                    d.vertices = (d.vertices.start + fx_base_vert)..(d.vertices.end + fx_base_vert);
                }
                vertices.clear();
            }
        }
        let fx2_base_vert = gpu_verts.len() as u32;
        let fx2_base_draw = posed.len();
        // Glistening water droplets dripping off Rayman after climbing out of water.
        if self.modern && !self.rayman_in_water && self.rayman_wetness > 0.12 {
            if let (Some(pos), Some(drop_mat)) = (player_now, self.data.water_droplet_material) {
                super::effects::wet_drips(pos, self.rayman_wetness, self.elapsed, drop_mat, eye, right, up, &mut vertices, &mut posed);
            }
        }
        // 3D water splashes (pool plunges & waterfall curtain breakthroughs).
        if self.modern && !self.active_splashes.is_empty() {
            if let Some(drop_mat) = self.data.water_droplet_material {
                super::effects::water_splashes(&self.active_splashes, drop_mat, eye, right, up, &mut vertices, &mut posed);
            }
        }
        // Real 3D cauldron effects above our custom waterline: rising glossy translucent
        // emerald potion bubbles, synchronized 3D blister pop droplets, and curling green steam.
        if self.modern && !self.boiling.is_empty() {
            if let (Some(water_mat), Some(steam_mat)) = (self.data.cauldron_water_material, self.data.cauldron_steam_material) {
                for b in &self.boiling {
                    let visible = match (has_vis, b.sector) {
                        (true, Some(sec)) => vis_buf.contains(sec),
                        _ => true,
                    };
                    let center = Vec3::new(b.center_xy[0], b.center_xy[1], b.base_z);
                    if visible && center.distance_squared(eye) < 120.0 * 120.0 {
                        super::effects::cauldron_effects(
                            center,
                            b.radius,
                            self.elapsed,
                            water_mat,
                            steam_mat,
                            eye,
                            right,
                            up,
                            &mut vertices,
                            &mut posed,
                        );
                    }
                }
            }
        }
        // Orient static `look_at != 0` billboard IPOs toward the camera every frame
        // (skipping torch flames in modern mode where 3D volumetric flames replace them).
        for sb in &self.data.static_billboards {
            if sb.is_flame && self.modern {
                continue;
            }
            let spo = self.world.as_ref().and_then(|w| w.spo_for_node(sb.node).map(|s| &w.spos[s]));
            if spo.is_some_and(|s| !s.visible()) {
                continue;
            }
            let moved = spo.is_some_and(|s| s.version > 0);
            if !moved && has_vis {
                if let Some(sec) = sb.sector {
                    if !vis_buf.contains(sec) {
                        continue;
                    }
                }
            }
            let base_tf = spo.map_or(sb.transform, |s| s.delta() * sb.transform);
            let m = super::characters::billboard_matrix(base_tf, sb.look_at, eye, up);
            let start = vertices.len() as u32;
            let mut center = Vec3::ZERO;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for v in &sb.local_vertices {
                let p = m.transform_point3(Vec3::from(v.position));
                center += p;
                lo = lo.min(p);
                hi = hi.max(p);
                vertices.push(Vertex { position: p.into(), ..*v });
            }
            let end = vertices.len() as u32;
            if end > start {
                posed.push(super::characters::PosedDraw {
                    material: sb.material,
                    vertices: start..end,
                    center: center / (end - start) as f32,
                    lo,
                    hi,
                    force_double_sided: false,
                });
            }
        }
        if !vertices.is_empty() {
            gpu_verts.reserve(vertices.len());
            gpu_verts.extend(vertices.iter().map(GpuVertex::from_vertex));
            for d in &mut posed[fx2_base_draw..] {
                d.vertices = (d.vertices.start + fx2_base_vert)..(d.vertices.end + fx2_base_vert);
            }
            vertices.clear();
        }
        if let Some(t0) = t_fx0 {
            self.last_update_profile.effects_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        let t_up0 = prof.then(std::time::Instant::now);
        self.draws.truncate(self.static_draws);
        self.shadow = None;
        self.tess_tri_count = 0;
        let plain_verts = gpu_verts.len() as u32;
        let total_verts = plain_verts + tess_out_verts;
        if total_verts > 0 {
            let total_bytes = (total_verts as u64) * std::mem::size_of::<GpuVertex>() as u64;
            if self.dynamic_buffer.as_ref().is_none_or(|b| b.size() < total_bytes) {
                self.dynamic_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("characters"),
                    size: (total_bytes * 3 / 2).max(256).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.dynamic_buf_gen = next_gpu_buf_gen();
            }
            if !gpu_verts.is_empty() {
                queue.write_buffer(self.dynamic_buffer.as_ref().unwrap(), 0, bytemuck::cast_slice(&gpu_verts));
            }
            if !tess_tris.is_empty() {
                for tri in &mut tess_tris {
                    tri.meta[0] += plain_verts;
                }
                for mut d in tess_draws.drain(..) {
                    d.vertices = (d.vertices.start + plain_verts)..(d.vertices.end + plain_verts);
                    posed.push(d);
                }
                let tess_bytes: &[u8] = bytemuck::cast_slice(&tess_tris);
                if self.tess_input_buffer.as_ref().is_none_or(|b| b.size() < tess_bytes.len() as u64) {
                    self.tess_input_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("character tess input"),
                        size: (tess_bytes.len() as u64 * 3 / 2).max(256).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                    self.tess_buf_gen = next_gpu_buf_gen();
                }
                queue.write_buffer(self.tess_input_buffer.as_ref().unwrap(), 0, tess_bytes);
                self.tess_tri_count = tess_tris.len() as u32;
            }
            // Characters near the camera or the active player/arena focus cast
            // shadows (opaque, cut-out, and metallic gold parts). Checking both
            // `eye` and `focus` ensures wide boss cameras (e.g. `Wood_50` at
            // `(48, 32, 18)`) keep full shadows on every enemy across the arena.
            let focus = self.shadow_focus(eye);
            let shadow_range_sq = SHADOW_RANGE * SHADOW_RANGE;
            let focus_range_sq = SHADOW_FOCUS_RANGE * SHADOW_FOCUS_RANGE;
            let mut casters = Vec::new();
            let mut points = Vec::new();
            for d in posed.drain(..) {
                let blend = self.materials[d.material].blend;
                if (matches!(blend, Blend::Opaque | Blend::Cutout) || self.data.materials[d.material].gold().is_some())
                    && (d.center.distance_squared(eye) < shadow_range_sq || d.center.distance_squared(focus) < focus_range_sq)
                {
                    casters.push(self.draws.len());
                    // Fit the shadow frustum from the draw's world AABB corners (8 points vs
                    // thousands of vertices — faster and works seamlessly for GPU-tessellated draws).
                    for &x in &[d.lo.x, d.hi.x] {
                        for &y in &[d.lo.y, d.hi.y] {
                            for &z in &[d.lo.z, d.hi.z] {
                                points.push(Vec3::new(x, y, z));
                            }
                        }
                    }
                }
                self.draws.push(GpuDraw {
                    vertices: d.vertices,
                    material: d.material,
                    blend,
                    cull: !d.force_double_sided
                        && !(self.modern && self.data.materials[d.material].liquid_glass().is_some())
                        && (self.data.materials[d.material].cull || (self.modern && self.data.materials[d.material].bubble().is_some())),
                    dynamic: true,
                    mover_slot: 0,
                    sector: None,
                    center: d.center,
                    lo: d.lo,
                    hi: d.hi,
                    plane: None,
                    reflection_only: false,
                    no_reflection: false,
                    reflection_material: None,
                });
            }
            if self.shadows_on && !points.is_empty() {
                let sun = self.data.characters.sun_at(focus);
                self.shadow = shadow::fit(&points, sun).map(|fit| ShadowView { fit, casters });
            }
        }
        if let Some(t0) = t_up0 {
            self.last_update_profile.upload_us = t0.elapsed().as_secs_f64() * 1e6;
            self.last_update_profile.plain_verts = plain_verts as usize;
            self.last_update_profile.tess_tris = self.tess_tri_count as usize;
        }
        self.scratch_gpu_verts = gpu_verts;
        self.scratch_verts = vertices;
        self.scratch_posed = posed;
        self.scratch_tess_tris = tess_tris;
        self.scratch_tess_draws = tess_draws;
        self.scratch_cheap_rts = cheap_rts;
        self.scratch_slosh = slosh_map;
        self.scratch_vis = vis_buf;
    }

    /// Draw order: opaque and cut-out geometry by material, then blended
    /// geometry from far to near, filtered by `Sector::graphic_sectors`
    /// visibility from `vis_eye` (so overlapping outdoor/indoor sectors such as
    /// `Swamp_60` Sector 164 never slice through interior cellars like Sector 117).
    /// Zero-allocation frustum- & sector-culled draw ordering into caller-owned
    /// scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_order_into(
        &self,
        eye: Vec3,
        vis: Option<&VisibleSectors>,
        frustum: Option<&Frustum>,
        clip: Option<[f32; 4]>,
        reflection_pass: bool,
        skip_water: bool,
        out: &mut Vec<usize>,
        surfaces: &mut Vec<usize>,
        others: &mut Vec<usize>,
        under: &mut Vec<usize>,
        rest: &mut Vec<usize>,
    ) {
        out.clear();
        surfaces.clear();
        others.clear();
        let pad = Vec3::splat(1.5);
        for (i, d) in self.draws.iter().enumerate() {
            if d.vertices.is_empty() {
                continue;
            }
            if skip_water && d.blend == Blend::Water {
                continue;
            }
            if d.reflection_only && !reflection_pass && (!self.modern || d.reflection_material.is_none()) {
                continue;
            }
            if d.no_reflection && reflection_pass {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, d.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            if let Some(c) = clip {
                if c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0 {
                    let px = if c[0] >= 0.0 { d.hi.x } else { d.lo.x };
                    let py = if c[1] >= 0.0 { d.hi.y } else { d.lo.y };
                    let pz = if c[2] >= 0.0 { d.hi.z } else { d.lo.z };
                    if c[0] * px + c[1] * py + c[2] * pz < c[3] - 0.5 {
                        continue;
                    }
                }
            }
            if let Some(f) = frustum {
                if !f.intersects_aabb(d.lo - pad, d.hi + pad) {
                    continue;
                }
            }
            if !d.blend.is_blended() {
                out.push(i);
            } else if d.plane.is_some() {
                surfaces.push(i);
            } else {
                others.push(i);
            }
        }
        out.sort_unstable_by_key(|&i| {
            let d = &self.draws[i];
            // Coarse 16-unit front-to-back depth buckets maximize hardware Early-Z rejection
            // while keeping material bind-group batching intact.
            let dist_bucket = ((d.center.distance_squared(eye).sqrt() * 0.0625) as u32).min(15);
            (d.blend, d.cull, dist_bucket, d.material)
        });
        let distance = |i: usize| self.draws[i].center.distance_squared(eye);
        if surfaces.is_empty() {
            others.sort_unstable_by(|&a, &b| distance(b).total_cmp(&distance(a)));
            out.extend_from_slice(others);
            return;
        }
        under.clear();
        rest.clear();
        for &i in others.iter() {
            let d = &self.draws[i];
            let is_sky_backdrop = !d.dynamic
                && d.blend != Blend::Water
                && (d.hi.x - d.lo.x) > 200.0
                && (d.hi.y - d.lo.y) > 200.0
                && (d.hi.z - d.lo.z) > 20.0;
            let is_under = is_sky_backdrop
                || surfaces
                    .iter()
                    .any(|&s| self.draws[s].plane.is_some_and(|(n, _)| n.z > 0.7) && d.behind(&self.draws[s], eye));
            if is_under {
                under.push(i);
            } else {
                rest.push(i);
            }
        }
        for group in [under, surfaces, rest] {
            group.sort_unstable_by(|&a, &b| distance(b).total_cmp(&distance(a)));
            out.extend_from_slice(group);
        }
    }

    pub fn plant_triangles(&self) -> usize {
        self.data.plant_triangles
    }

    pub fn triangles(&self) -> usize {
        if self.modern { self.data.modern_triangles } else { self.data.triangles }
    }

    /// Approximate GPU VRAM footprint of this level's static & dynamic buffers and textures `(geo_bytes, tex_bytes, dyn_bytes)`.
    pub fn vram_bytes(&self) -> (u64, u64, u64) {
        let geo = self.vertex_buffer.size()
            + self.shell_buffer.as_ref().map_or(0, |b| b.size())
            + self.scatter_buffer.as_ref().map_or(0, |b| b.size())
            + (self.uniforms.len() as u64) * std::mem::size_of::<MaterialUniform>() as u64;
        let tex: u64 = self.data.textures.iter().map(|t| t.data.gpu_bytes()).sum();
        let dyn_bufs = self.dynamic_buffer.as_ref().map_or(0, |b| b.size())
            + self.tess_input_buffer.as_ref().map_or(0, |b| b.size());
        (geo, tex, dyn_bufs)
    }

    pub fn reflective_surfaces(&self) -> usize {
        self.draws.iter().filter(|d| d.plane.is_some()).count()
    }

    pub fn fog_at(&self, eye: Vec3) -> Option<Fog> {
        self.data.environment.fog_at(eye)
    }

    pub fn modern(&self) -> bool {
        self.modern
    }

    /// Switches modern materials on or off.
    pub fn set_modern(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer, on: bool) {
        if self.modern != on {
            self.modern = on;
            self.rebuild_materials(device, queue, renderer);
            for m in &mut self.movers {
                m.seen = u32::MAX;
            }
            self.update_movers(queue);
        }
    }

    /// Flat horizontal modern water surfaces (excluding molten lava and dry
    /// solid mirrors `portal && waves < 0.01`; horizontal wavy swamp water that
    /// shares `mar_eau2.gf` + `mar_eau3_reflect` with vertical magic mirrors
    /// still counts as real water): plane (normal up, distance) and XY extent.
    pub fn water_surfaces(&self) -> impl Iterator<Item = ((Vec3, f32), Vec3, Vec3)> + '_ {
        self.draws
            .iter()
            .filter(|d| {
                d.blend == Blend::Water
                    && !self.data.materials[d.material]
                        .water()
                        .is_some_and(|w| w.lava || w.glacier || (w.portal && w.waves < 0.01))
            })
            .filter_map(|d| d.plane.filter(|(n, _)| n.z > 0.7).map(|p| (p, d.lo, d.hi)))
    }

    /// Exact triangle-tested horizontal water surface lookup at `pos`: returns
    /// `(normal, surface_z)` for the closest non-lava, non-mirror water triangle
    /// covering `(pos.x, pos.y)` within `max_dz` vertically. Prevents dry ground
    /// inside a curved river's bounding box from falsely reporting water.
    pub fn water_surface_at(&self, pos: Vec3, max_dz: f32) -> Option<(Vec3, f32)> {
        let p2 = pos.truncate();
        let mut best: Option<(f32, Vec3, f32)> = None;
        for (idx, d) in self.draws.iter().enumerate() {
            if idx >= self.static_draws || d.dynamic || d.vertices.is_empty() || d.blend != Blend::Water {
                continue;
            }
            if self.data.materials[d.material]
                .water()
                .is_some_and(|w| w.lava || w.glacier || (w.portal && w.waves < 0.01))
            {
                continue;
            }
            let Some((n, dist)) = d.plane.filter(|(n, _)| n.z > 0.7) else { continue };
            if p2.x < d.lo.x || p2.x > d.hi.x || p2.y < d.lo.y || p2.y > d.hi.y {
                continue;
            }
            let z = (dist - n.x * p2.x - n.y * p2.y) / n.z;
            let dz = (pos.z - z).abs();
            if dz > max_dz || best.is_some_and(|(bd, _, _)| dz >= bd) {
                continue;
            }
            let inside_tri = if let Some(tris) = self.water_surface_tris.get(&idx) {
                tris.iter().any(|&[a, b, c]| point_in_tri_xy(p2, a, b, c))
            } else {
                let range = self.data.draws.get(idx).map(|sd| sd.vertices.clone()).unwrap_or_else(|| d.vertices.clone());
                let end = (range.end as usize).min(self.data.vertices.len());
                let start = (range.start as usize).min(end);
                self.data.vertices[start..end].chunks_exact(3).any(|tri| {
                    let a = Vec2::new(tri[0].position[0], tri[0].position[1]);
                    let b = Vec2::new(tri[1].position[0], tri[1].position[1]);
                    let c = Vec2::new(tri[2].position[0], tri[2].position[1]);
                    point_in_tri_xy(p2, a, b, c)
                })
            };
            if inside_tri {
                best = Some((dz, n, z));
            }
        }
        best.map(|(_, n, z)| (n, z))
    }

    /// Exact triangle-tested water surface height at XY point `p` closest to `ref_z`.
    pub fn water_height_at(&self, p: Vec2, ref_z: f32) -> Option<f32> {
        self.water_surface_at(p.extend(ref_z), f32::INFINITY).map(|(_, z)| z)
    }

    /// Whether draw `index` runs in Stage 2 (`level glass`) of the crystal pass so
    /// glass panes, diamond platforms, expanding blast shockwaves, and Reflux's rune
    /// magic-wall shields refract Reflux, his 25u bubble, and volumetric fireballs right behind them.
    pub fn is_glass_draw(&self, index: usize) -> bool {
        self.draws.get(index).is_some_and(|d| {
            let m = &self.data.materials[d.material];
            m.glass().is_some()
                || m.crystal().is_some_and(|c| c.diamond)
                || m.shockwave().is_some()
                || m.rune_shield().is_some()
        })
    }

    /// Whether crystal draw `index` writes to the depth buffer. Solid gems, gold, and
    /// small sorcerer bubbles write depth; giant enclosing boss soap bubbles, expanding
    /// blast shockwaves, and multi-layered rune magic walls keep `depth_write = false`
    /// so overlapping shells, volumetric fireballs, and additive HDR sparks behind them
    /// never get depth-occluded.
    pub fn crystal_depth_write(&self, index: usize) -> bool {
        self.draws.get(index).is_none_or(|d| {
            let m = &self.data.materials[d.material];
            !(m.shockwave().is_some()
                || m.rune_shield().is_some()
                || m.bubble().is_some_and(|b| b.world_scale < 0.5))
        })
    }

    /// True for `Blend::Crystal` materials that are transparent shells (soap bubbles,
    /// refractive diamond platforms, shockwaves, rune magic walls) so planar reflections
    /// blend them translucently with `Blend::Alpha` instead of solid opaque fallback shading.
    pub fn is_translucent_crystal_material(&self, mat_idx: usize) -> bool {
        self.data.materials.get(mat_idx).is_some_and(|m| {
            m.bubble().is_some()
                || m.crystal().is_some_and(|c| c.diamond)
                || m.shockwave().is_some()
                || m.rune_shield().is_some()
        })
    }

    /// Populates up to `MAX_DYNAMIC_LIGHTS` transient real-time dynamic point lights
    /// (blazing `lept_15` ground missile explosions and Reflux's 25u soap-bubble aura
    /// + repel impact flashes) evaluated directly in `level.wgsl` independently of the
    /// static `light_grid`.
    pub fn fill_dynamic_lights(
        &self,
        pos_radius: &mut [[f32; 4]; super::lights::MAX_DYNAMIC_LIGHTS],
        color_intensity: &mut [[f32; 4]; super::lights::MAX_DYNAMIC_LIGHTS],
    ) {
        *pos_radius = [[0.0; 4]; super::lights::MAX_DYNAMIC_LIGHTS];
        *color_intensity = [[0.0; 4]; super::lights::MAX_DYNAMIC_LIGHTS];
        if !self.modern {
            return;
        }
        let Some(world) = self.world.as_ref().filter(|_| self.ai_on) else {
            return;
        };
        let mut candidates: Vec<(f32, [f32; 4], [f32; 4])> = Vec::with_capacity(8);

        for sw in &world.effects.shockwaves {
            let prog = (sw.age / sw.duration.max(0.05)).clamp(0.0, 1.0);
            if prog >= 1.0 || sw.light_intensity <= 0.01 || sw.light_radius <= 0.5 {
                continue;
            }
            // Instant searing flash decaying smoothly into warm embers / arcane afterglow
            let env = (1.0 - prog).powf(if sw.is_bomb { 1.45 } else { 1.75 });
            let intensity = sw.light_intensity * env;
            if intensity <= 0.04 {
                continue;
            }
            let (col, lift_z) = if sw.is_bomb {
                // Blinding white-gold flash -> rich blazing amber-orange -> deep ember
                let cool = prog.clamp(0.0, 1.0);
                let blast_scale = (sw.end_radius / 22.0).clamp(0.25, 1.4);
                let r = 1.0;
                let g = (0.94 - cool * 0.58).clamp(0.28, 1.0);
                let b = (0.76 - cool * 0.72).clamp(0.04, 1.0);
                ([r, g, b], (2.8 + prog * 3.5) * blast_scale)
            } else {
                (sw.color, 0.5)
            };
            let radius = sw.light_radius * (0.68 + 0.52 * prog);
            candidates.push((
                intensity,
                [sw.position.x, sw.position.y, sw.position.z + lift_z, radius],
                [col[0], col[1], col[2], intensity],
            ));
        }

        for sh in &world.effects.boss_shields {
            // Subtle mystic rainbow-cyan rim glow illuminating the arena floor under the 25u shield
            let pulse = 0.88 + 0.12 * (self.elapsed * 2.4).sin();
            let aura_int = (0.62 + sh.impact_flash * 0.55) * pulse;
            candidates.push((
                aura_int,
                [sh.center.x, sh.center.y, sh.center.z + 2.0, sh.radius * 1.65],
                [0.42, 0.72, 1.0, aura_int],
            ));
            // Intense localized cyan-violet bounce light right where the ship bumped the bubble
            if sh.impact_flash > 0.04 {
                let imp_int = 2.8 * sh.impact_flash;
                candidates.push((
                    imp_int,
                    [sh.impact_point.x, sh.impact_point.y, sh.impact_point.z, 28.0],
                    [0.65, 0.90, 1.0, imp_int],
                ));
            }
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (i, (_, pr, ci)) in candidates.into_iter().take(super::lights::MAX_DYNAMIC_LIGHTS).enumerate() {
            pos_radius[i] = pr;
            color_intensity[i] = ci;
        }
    }

    /// Whether draw `index` is a solid polished planar mirror (`portal && waves == 0.0`,
    /// e.g. `Flash_30`'s mirror floors/walls) that renders into the backdrop before
    /// `Blend::Crystal` glass so diamond platforms refract the mirror floor cleanly.
    pub fn is_solid_mirror_draw(&self, index: usize) -> bool {
        self.draws.get(index).is_some_and(|d| {
            d.blend == Blend::Water
                && self.data.materials[d.material]
                    .water()
                    .is_some_and(|w| w.portal && w.waves < 0.01)
        })
    }

    pub fn has_water_draws(&self) -> bool {
        self.has_water_draws
            || self.draws[self.static_draws..].iter().any(|d| !d.vertices.is_empty() && d.blend == Blend::Water)
    }

    pub fn any_solid_mirror_draws(&self) -> bool {
        self.any_solid_mirror_draws
    }

    /// True when the level has at least one real liquid water/lava/acid surface
    /// that needs the GPU ripple simulation compute pass (excludes dry solid
    /// mirrors and vertical-only magic mirror portals).
    pub fn has_real_water(&self) -> bool {
        self.has_real_water_draws
    }

    /// Pre-filtered & sorted `(draw_idx, is_foliage)` static world shadow casters.
    pub fn world_shadow_casters(&self) -> &[(usize, bool)] {
        &self.world_shadow_casters
    }

    /// Monotonic counter bumped whenever any script-controlled static mover updates.
    pub fn mover_version(&self) -> u64 {
        self.mover_version
    }

    /// Up to 4 nearest visible horizontal non-lava/non-acid water volumes within
    /// 95 units of `eye`: `([lo.x, lo.y, hi.x, hi.y], plane_z)` sorted nearest-first.
    /// Queries tight triangle-decomposed `water_volume_boxes` so dry rooms inside
    /// concave exterior water AABBs never receive underwater caustics.
    pub fn nearby_water_volumes_fast(&self, eye: Vec3, vis: Option<&VisibleSectors>) -> ([([f32; 4], f32); 4], usize) {
        let mut best: [(f32, [f32; 4], f32); 4] = [(f32::INFINITY, [0.0; 4], 0.0); 4];
        let mut count = 0usize;
        const MAX_DIST_SQ: f32 = 95.0 * 95.0;
        for wb in &self.water_volume_boxes {
            if self.draws[wb.draw].vertices.is_empty() {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, wb.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            let lo = Vec3::new(wb.bounds[0], wb.bounds[1], wb.z);
            let hi = Vec3::new(wb.bounds[2], wb.bounds[3], wb.z);
            let dist_sq = eye.clamp(lo, hi).distance_squared(eye);
            if dist_sq >= MAX_DIST_SQ {
                continue;
            }
            let entry = (dist_sq, wb.bounds, wb.z);
            let mut pos = count.min(4);
            while pos > 0 && best[pos - 1].0 > dist_sq {
                if pos < 4 {
                    best[pos] = best[pos - 1];
                }
                pos -= 1;
            }
            if pos < 4 {
                best[pos] = entry;
                if count < 4 {
                    count += 1;
                }
            }
        }
        let mut out = [([0.0; 4], 0.0); 4];
        for i in 0..count {
            out[i] = (best[i].1, best[i].2);
        }

        // Fallback for sealed underwater arenas (e.g. `moor_19` Céloche): probe directly
        // upward for a collision WATER ceiling so submerged seabed/walls still get caustics
        // (even beneath an underwater swim-limit ceiling mesh).
        let eye_covered = out[..count].iter().any(|&(b, wz)| {
            eye.x >= b[0] && eye.x <= b[2] && eye.y >= b[1] && eye.y <= b[3] && eye.z < wz
        });
        if !eye_covered {
            if let Some(world) = self.world.as_ref() {
                if let Some(hit) = world.collision.ray_where(
                    eye,
                    eye + Vec3::Z * 45.0,
                    false,
                    |f| f & r3_data::level::collision::flags::WATER != 0,
                ) {
                    let b = [eye.x - 65.0, eye.y - 65.0, eye.x + 65.0, eye.y + 65.0];
                    if count == 4 {
                        out[3] = (b, hit.point.z);
                    } else {
                        out[count] = (b, hit.point.z);
                        count += 1;
                    }
                }
            }
        }
        (out, count)
    }

    /// True when `eye` lies submerged beneath a nearby visible water surface.
    pub fn is_point_underwater(&self, eye: Vec3) -> bool {
        let mut vis = VisibleSectors::default();
        let has_vis = self.visible_sectors_into(eye, &mut vis);
        let (arr, n) = self.nearby_water_volumes_fast(eye, has_vis.then_some(&vis));
        arr[..n]
            .iter()
            .any(|&(b, wz)| eye.x >= b[0] && eye.x <= b[2] && eye.y >= b[1] && eye.y <= b[3] && eye.z < wz - 0.15)
    }

    /// The reflective surface whose plane to render reflections for: zero-allocation fast path.
    pub fn reflection_plane_fast(&self, eye: Vec3, vis: Option<&VisibleSectors>) -> Option<(Vec3, f32)> {
        let mut best_front: Option<((Vec3, f32), f32)> = None;
        let mut best_any: Option<((Vec3, f32), f32)> = None;
        for &idx in &self.reflection_plane_draws {
            let d = &self.draws[idx];
            if d.vertices.is_empty() {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, d.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            let Some(plane) = d.plane else { continue };
            let (n, dist_p) = plane;
            let dist_sq = eye.clamp(d.lo, d.hi).distance_squared(eye);
            if n.dot(eye) >= dist_p - 0.5 {
                if best_front.is_none_or(|(_, bd)| dist_sq < bd) {
                    best_front = Some((plane, dist_sq));
                }
            }
            if best_any.is_none_or(|(_, bd)| dist_sq < bd) {
                best_any = Some((plane, dist_sq));
            }
        }
        best_front.or(best_any).map(|(p, _)| p)
    }

    pub fn missing(&self) -> &[String] {
        &self.data.missing
    }

    /// Buffers and generation keys for the GPU PN-Triangle character tessellation pass.
    pub fn tess_buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, u32, (u64, u64))> {
        if self.tess_tri_count == 0 {
            return None;
        }
        Some((
            self.tess_input_buffer.as_ref()?,
            self.dynamic_buffer.as_ref()?,
            self.tess_tri_count,
            (self.tess_buf_gen, self.dynamic_buf_gen),
        ))
    }

    /// Direction TOWARD the key sun at `eye` (for contact shadows & volumetric god rays).
    pub fn sun_to_light(&self, eye: Vec3) -> Vec3 {
        let sun = self.data.characters.sun_at(eye);
        let dir = -sun.travel;
        if dir.length_squared() > 1e-4 && dir.z > 0.08 {
            dir.normalize()
        } else {
            Vec3::new(0.26, 0.22, 0.94).normalize()
        }
    }

    pub fn sun_at(&self, pos: Vec3) -> super::shadow::Sun {
        self.data.characters.sun_at(pos)
    }

    /// True when the outdoor directional world/foliage sun shadow cascade should
    /// run: disabled on Teensie Highway (`sk8_*`) closed psychedelic tunnels so
    /// tunnel ceilings never project dark sun shadow bands onto inner walls or
    /// giant floating letters (`LOVE`), while characters still cast rail shadows.
    pub fn world_shadows_enabled(&self) -> bool {
        self.shadows_on && !self.data.level_name.starts_with("sk8_")
    }

    /// True when static draw `d` should cast into the Modern world + foliage sun shadow cascade
    /// (excludes virtual skyboxes, sky/backdrop domes, and glitch walls).
    pub fn is_world_shadow_caster(&self, d: &GpuDraw) -> bool {
        let Some(mat) = self.data.materials.get(d.material) else { return false };
        if mat.sector_fog == SectorFogOverride::None || mat.glitch_wall {
            return false;
        }
        // Skip oversized backdrop/skybox meshes (> 160u across)
        if (d.hi - d.lo).max_element() > 160.0 {
            return false;
        }
        let path = mat
            .layers
            .first()
            .and_then(|l| self.data.textures.get(l.texture))
            .map(|t| t.path.as_str())
            .unwrap_or("");
        let p = path.to_ascii_lowercase();
        !(p.contains("sky") || p.contains("ciel") || p.contains("fond") || p.contains("nuage") || p.contains("cloud"))
    }

    /// Glossy floor SSR strength tuned to the current level's materials (cached at load).
    pub fn ssr_strength(&self) -> f32 {
        if self.modern { self.cached_ssr_strength } else { 0.0 }
    }

    pub fn has_deform(&self) -> bool {
        self.modern && self.has_deform
    }

    pub fn last_dt(&self) -> f32 {
        self.last_dt
    }

    /// Biome-tuned Volumetric God Ray preset (off when modern materials are disabled).
    pub fn godray_preset(&self, underwater: bool) -> GodRayPreset {
        if !self.modern {
            return GodRayPreset { tint: [0.0; 3], strength: 0.0, stained_glass: 0.0, world_weight: 0.0, sun_weight: 0.0 };
        }
        if underwater {
            return GodRayPreset {
                tint: [0.32, 0.88, 1.0],
                strength: 0.65,
                stained_glass: 0.0,
                world_weight: 0.90,
                sun_weight: 0.72,
            };
        }
        let n = self.data.level_name.as_str();
        let glass = if self.has_stained_glass { 0.72 } else { 0.0 };
        if n.starts_with("intro_") {
            GodRayPreset { tint: [0.96, 0.86, 0.66], strength: 0.62, stained_glass: glass, world_weight: 0.78, sun_weight: 0.86 }
        } else if n.starts_with("wood_") {
            GodRayPreset { tint: [1.0, 0.92, 0.64], strength: 0.68, stained_glass: glass * 0.6, world_weight: 0.72, sun_weight: 1.0 }
        } else if n.starts_with("swamp_") {
            GodRayPreset { tint: [0.84, 0.92, 0.70], strength: 0.56, stained_glass: glass * 0.85, world_weight: 0.78, sun_weight: 0.70 }
        } else if n.starts_with("moor_") {
            GodRayPreset { tint: [0.94, 0.96, 0.82], strength: 0.65, stained_glass: 0.0, world_weight: 0.66, sun_weight: 0.95 }
        } else if n.starts_with("knaar_") {
            GodRayPreset { tint: [1.0, 0.78, 0.42], strength: 0.64, stained_glass: 0.0, world_weight: 0.94, sun_weight: 0.68 }
        } else if n.starts_with("fact_") || n.starts_with("snipe_") {
            GodRayPreset { tint: [1.0, 0.56, 0.22], strength: 0.62, stained_glass: 0.0, world_weight: 0.92, sun_weight: 0.62 }
        } else if n.starts_with("mount_") || n.starts_with("lept_") {
            GodRayPreset { tint: [0.88, 0.94, 1.0], strength: 0.65, stained_glass: 0.0, world_weight: 0.66, sun_weight: 0.95 }
        } else if n.starts_with("flash_") {
            GodRayPreset { tint: [0.86, 0.82, 1.0], strength: 0.36, stained_glass: 0.85, world_weight: 0.65, sun_weight: 0.40 }
        } else {
            GodRayPreset { tint: [0.96, 0.90, 0.76], strength: 0.50, stained_glass: glass, world_weight: 0.65, sun_weight: 0.75 }
        }
    }

    /// Biome-tuned sky-occluded atmospheric rain & puddle preset (dry when modern is off).
    pub fn rain_preset(&self) -> super::rain::RainPreset {
        if !self.modern {
            return super::rain::RainPreset::DRY;
        }
        super::rain::rain_preset_for_level(&self.data.level_name)
    }

    /// World-space sky-exposure ceiling heightmap for rain & puddle occlusion.
    pub fn sky_height_map(&self) -> Option<&super::rain::SkyHeightMap> {
        self.data.sky_height_map.as_ref()
    }

    pub fn scene_id(&self) -> u64 {
        self.lights.id
    }

    /// Biome-tuned GPU Compute Atmospheric Particle preset (off when modern materials are disabled).
    /// Each Rayman 3 world gets its own distinct silhouette, motion physics, density, and palette
    /// instead of repeating green fireflies across every outdoor biome.
    pub fn particle_preset(&self, underwater: bool) -> ParticlePreset {
        if !self.modern {
            return ParticlePreset { kind: 0, color_a: [0.0; 3], color_b: [0.0; 3], intensity: 0.0, density: 0.0 };
        }
        if underwater {
            return ParticlePreset {
                kind: 4,
                color_a: [0.55, 1.25, 1.48],
                color_b: [0.88, 1.55, 1.78],
                intensity: 0.78,
                density: 0.75,
            };
        }
        let n = self.data.level_name.as_str();
        if n == "wood_50" {
            // Master Kaag's dusty timber battle pit: warm floating sawdust & arena dust
            ParticlePreset { kind: 7, color_a: [1.05, 0.90, 0.66], color_b: [0.82, 0.72, 0.54], intensity: 0.56, density: 0.48 }
        } else if n.starts_with("wood_") {
            // Clearleaf Forest: fluttering autumn/woodland leaves + warm sunlit dandelion fluff
            ParticlePreset { kind: 6, color_a: [1.35, 1.18, 0.78], color_b: [1.10, 1.05, 0.85], intensity: 0.82, density: 0.65 }
        } else if n.starts_with("intro_") {
            // Fairy Council: enchanted golden-lavender 4-point fairy glints + soft sunbeam pollen
            ParticlePreset { kind: 5, color_a: [1.85, 1.55, 0.85], color_b: [1.15, 1.45, 2.05], intensity: 0.72, density: 0.52 }
        } else if n.starts_with("swamp_8") {
            // Razoff's haunted gothic mansion interior: subtle silvery chandelier dust motes
            ParticlePreset { kind: 1, color_a: [1.05, 1.02, 0.96], color_b: [0.85, 0.90, 1.02], intensity: 0.52, density: 0.44 }
        } else if n.starts_with("swamp_") {
            // Bog of Murk outdoors: sparse eerie bog will-o'-wisps + drifting misty swamp spores
            ParticlePreset { kind: 0, color_a: [1.65, 1.95, 0.52], color_b: [0.58, 1.65, 1.35], intensity: 0.76, density: 0.58 }
        } else if n.starts_with("moor_") {
            // Land of the Livid Dead: ethereal cyan-violet spectral wisps & drifting moor mist
            ParticlePreset { kind: 8, color_a: [0.95, 1.65, 1.95], color_b: [1.25, 0.95, 1.85], intensity: 0.74, density: 0.62 }
        } else if n == "knaar_10" || n == "knaar_60" || n == "knaar_70" {
            // Desert of the Knaaren outdoors & Reflux arena: wind-swept sand streaks & ochre dust
            ParticlePreset { kind: 7, color_a: [1.28, 0.96, 0.56], color_b: [1.02, 0.76, 0.44], intensity: 0.78, density: 0.72 }
        } else if n.starts_with("knaar_") {
            // Deep Knaaren subterranean tunnels: sparse weightless ancient sandstone crypt dust
            ParticlePreset { kind: 1, color_a: [1.25, 0.98, 0.62], color_b: [0.95, 0.80, 0.58], intensity: 0.50, density: 0.42 }
        } else if n.starts_with("fact_") || n.starts_with("snipe_") {
            // Hoodlum HQ foundry: streaking molten embers + tumbling charred dark soot ash
            ParticlePreset { kind: 2, color_a: [3.10, 1.05, 0.18], color_b: [2.55, 1.80, 0.36], intensity: 0.92, density: 0.86 }
        } else if n.starts_with("mount_") || n.starts_with("lept_") {
            // Summit Beyond the Clouds: crisp 6-point snowflakes & sparkling alpine ice glints
            ParticlePreset { kind: 3, color_a: [0.94, 0.98, 1.06], color_b: [0.78, 0.90, 1.05], intensity: 0.90, density: 0.92 }
        } else if n.starts_with("flash_") {
            // Heart of the World / Crystal caverns: amethyst & aqua 4-point crystalline star glints
            ParticlePreset { kind: 5, color_a: [1.75, 0.88, 2.05], color_b: [0.68, 1.68, 1.95], intensity: 0.64, density: 0.46 }
        } else if n.starts_with("tower_") {
            // Tower of the Leptys: storm-charged golden-violet arcane sparks & rising tower mist
            ParticlePreset { kind: 8, color_a: [1.75, 1.25, 2.10], color_b: [1.95, 1.55, 0.72], intensity: 0.70, density: 0.58 }
        } else if n.starts_with("sea_") || n.starts_with("ship_") {
            // Coastal / ship levels: breezy translucent white-aqua ocean spray
            ParticlePreset { kind: 9, color_a: [0.92, 1.05, 1.12], color_b: [0.76, 0.96, 1.05], intensity: 0.68, density: 0.62 }
        } else {
            ParticlePreset { kind: 1, color_a: [1.20, 1.10, 0.90], color_b: [0.92, 0.90, 0.84], intensity: 0.44, density: 0.40 }
        }
    }

    pub fn visible_sectors_into(&self, eye: Vec3, out: &mut VisibleSectors) -> bool {
        let player_pos = self.player().map(|(p, _, _)| p);
        self.data.environment.visible_sectors_into(eye, player_pos, out)
    }

    /// Player world position, helicopter-hair downdraft strength (`0..1`), and active flag
    /// for interactive 3D shell grass trample & swirling downdraft bending.
    pub fn player_grass_interaction(&self) -> (Vec3, f32, bool) {
        let Some((pos, _, _)) = self.player() else {
            return (Vec3::ZERO, 0.0, false);
        };
        let heli = if self.world.as_ref().is_some_and(|w| w.is_player_helicoptering()) {
            1.0
        } else {
            0.0
        };
        (pos, heli, true)
    }

    /// Live player + nearby moving character / flying fist interaction data for
    /// 3D instanced grass tufts (`render/scatter.wgsl`).
    pub fn scatter_interaction(&self, eye: Vec3) -> super::scatter::ScatterUniform {
        let mut out = super::scatter::ScatterUniform::default();
        let Some(world) = self.world.as_ref().filter(|_| self.ai_on) else {
            return out;
        };
        let mut focus = eye;
        if let Some((pos, _, vel)) = self.player() {
            let heli = if world.is_player_helicoptering() { 1.0 } else { 0.0 };
            out.player = [pos.x, pos.y, pos.z, heli];
            out.player_vel = [vel.x, vel.y, vel.z, 1.0];
            focus = pos;
        }
        // Gather up to 4 nearest active secondary pushers on the stack (zero heap allocs).
        let main = world.main_actor;
        let mut top: [(bool, f32, [f32; 4]); 4] = [(false, f32::INFINITY, [0.0; 4]); 4];
        let mut count = 0usize;
        for (id, a) in world.actors.iter().enumerate() {
            if Some(id) == main || !a.active || !a.visible() {
                continue;
            }
            let is_fist = a.model.as_deref() == Some("YAM_Poing");
            let moving = a.speed.length_squared() > 0.25;
            if !is_fist && !moving {
                continue;
            }
            let p = world.display_transform(id, self.sim_time, SIM_STEP).w_axis.truncate();
            let d2 = p.distance_squared(focus).min(p.distance_squared(eye));
            if d2 > 38.0 * 38.0 {
                continue;
            }
            let radius = if is_fist { 2.25 } else { 1.55 };
            let entry = (is_fist, d2, [p.x, p.y, p.z, radius]);
            let mut pos = count.min(4);
            while pos > 0 {
                let prev = top[pos - 1];
                let better = (is_fist && !prev.0) || (is_fist == prev.0 && d2 < prev.1);
                if !better {
                    break;
                }
                if pos < 4 {
                    top[pos] = prev;
                }
                pos -= 1;
            }
            if pos < 4 {
                top[pos] = entry;
                if count < 4 {
                    count += 1;
                }
            }
        }
        for slot in 0..count {
            out.movers[slot] = top[slot].2;
        }
        out
    }

    /// Active footprint/contact stamps in world XY for the sliding snow/sand/mud heightfield.
    pub fn deform_stamps(&self, eye: Vec3) -> (glam::Vec2, Vec<DeformStamp>) {
        let player_info = self.player();
        let center = player_info.map_or(eye.truncate(), |(p, _, _)| p.truncate());
        let mut stamps = Vec::with_capacity(MAX_STAMPS);

        if let Some(world) = self.world.as_ref() {
            if let Some(main) = world.main_actor {
                if let Some(a) = world.actors.get(main) {
                    if a.active && a.visible() {
                        let p = a.position();
                        let vel = a.speed;
                        let grounded = a.motion.on_ground || a.motion.report.ground.is_some() || vel.z.abs() < 1.8;
                        if grounded && !world.is_player_helicoptering() {
                            let vel_xy = glam::Vec2::new(vel.x, vel.y);
                            let speed = vel_xy.length();
                            let fwd = if speed > 0.3 {
                                vel_xy / speed
                            } else {
                                let (_, f, _) = player_info.unwrap();
                                glam::Vec2::new(f.x, f.y).normalize_or_zero()
                            };
                            let side = glam::Vec2::new(-fwd.y, fwd.x);
                            if speed > 7.5 {
                                // Fast Funkyboard / slide trench
                                stamps.push(DeformStamp { xy: p.truncate(), radius: 0.62, strength: 1.0 });
                            } else if speed > 0.35 {
                                // Alternating boot prints while walking / running
                                let stride = (self.elapsed * 9.5).sin();
                                let foot_side = if stride >= 0.0 { 0.24 } else { -0.24 };
                                let foot_xy = p.truncate() + side * foot_side + fwd * (stride * 0.14);
                                stamps.push(DeformStamp { xy: foot_xy, radius: 0.42, strength: 0.94 });
                            } else {
                                // Both boots resting in snow/sand
                                stamps.push(DeformStamp { xy: p.truncate() + side * 0.22, radius: 0.36, strength: 0.88 });
                                stamps.push(DeformStamp { xy: p.truncate() - side * 0.22, radius: 0.36, strength: 0.88 });
                            }
                        }
                    }
                }
            }
            // Rolling snowballs (`SET_mSmallSnowBall` / `SnowBall` family, excluding
            // stationary spawners `SET_mGenSnowBall`) carve deep continuous snow trenches
            // scaled to their live world size across the full 96×96u deformation window,
            // prioritized ahead of generic actors.
            let snowball_max_r = super::deform::FIELD_SPAN * 0.48;
            let snowball_max_r2 = snowball_max_r * snowball_max_r;
            for (idx, a) in world.actors.iter().enumerate() {
                if stamps.len() >= MAX_STAMPS {
                    break;
                }
                if Some(idx) == world.main_actor || !a.active || !a.visible() {
                    continue;
                }
                let is_snowball = a.model.as_deref() == Some("SET_mSmallSnowBall")
                    || (a.family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("SnowBall"))
                        && !a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("SET_mGenSnowBall")));
                if !is_snowball {
                    continue;
                }
                let p = a.position();
                if p.truncate().distance_squared(center) > snowball_max_r2 {
                    continue;
                }
                let grounded = a.motion.on_ground || a.motion.report.ground.is_some() || a.speed.z.abs() < 6.0;
                if !grounded {
                    continue;
                }
                let s = a.scale.x.max(a.scale.y).max(a.scale.z).max(0.6);
                let radius = (0.78 * s).clamp(0.68, 2.35);
                let cur_xy = p.truncate();
                let prev_xy = a.prev_transform.w_axis.truncate().truncate();
                let step_d2 = cur_xy.distance_squared(prev_xy);
                if step_d2 > 0.35 * 0.35 && step_d2 < 36.0 {
                    let sub = ((step_d2.sqrt() / (radius * 0.65)).floor() as usize).clamp(1, 2);
                    for k in 1..=sub {
                        if stamps.len() + 1 >= MAX_STAMPS {
                            break;
                        }
                        let t = k as f32 / (sub + 1) as f32;
                        stamps.push(DeformStamp { xy: prev_xy.lerp(cur_xy, t), radius, strength: 1.0 });
                    }
                }
                stamps.push(DeformStamp { xy: cur_xy, radius, strength: 1.0 });
            }
            // Nearby active grounded characters and barrels also leave trails
            for (idx, a) in world.actors.iter().enumerate() {
                if stamps.len() >= MAX_STAMPS {
                    break;
                }
                if Some(idx) == world.main_actor || !a.active || !a.visible() {
                    continue;
                }
                if a.model.as_deref() == Some("SET_mSmallSnowBall") {
                    continue;
                }
                let p = a.position();
                if p.truncate().distance_squared(center) > 36.0 * 36.0 {
                    continue;
                }
                if a.motion.on_ground || a.motion.report.ground.is_some() {
                    stamps.push(DeformStamp { xy: p.truncate(), radius: 0.50, strength: 0.78 });
                }
            }
        }

        (center, stamps)
    }

    /// Visible 3D volumetric torch flames, Teensie entry portals, and dynamic
    /// freed-Teensie conjuration orbs/vortexes (empty when modern mode is disabled).
    pub fn visible_flames_into(
        &self,
        eye: Vec3,
        vis: Option<&VisibleSectors>,
        frustum: Option<&Frustum>,
        out: &mut Vec<super::flame::FlameInstance>,
    ) {
        out.clear();
        if !self.modern {
            return;
        }
        for &raw in &self.data.flames {
            let mut f = raw;
            let spo = f.node.and_then(|n| self.world.as_ref().and_then(|w| w.spo_for_node(n).map(|s| &w.spos[s])));
            if spo.is_some_and(|s| !s.visible()) {
                continue;
            }
            let moved = spo.is_some_and(|s| s.version > 0);
            if !moved {
                if let (Some(set), Some(sec)) = (vis, f.sector) {
                    if !set.contains(sec) {
                        continue;
                    }
                }
            }
            if let Some(s) = spo {
                f.center = s.delta().transform_point3(f.center);
            }
            let max_dist = if f.palette >= 3 { 260.0 } else { 180.0 };
            if f.center.distance_squared(eye) >= max_dist * max_dist {
                continue;
            }
            if let Some(fr) = frustum {
                let bound_r = f.radius.max(f.half_height) * 1.45;
                if !fr.intersects_sphere(f.center, bound_r) {
                    continue;
                }
            }
            out.push(f);
        }
        // Dynamic volumetric glowing Teensie cage magic orbs & storm strike flashes (Palette 5).
        if let Some(world) = self.world.as_ref().filter(|_| self.ai_on) {
            for b in &world.effects.beams {
                if !matches!(b.kind, 2025 | 2026 | 10031 | 10032 | 10998) {
                    continue;
                }
                let ramp = if b.kind == 10998 {
                    1.0
                } else if matches!(b.kind, 10031 | 10032) {
                    (b.ttl / 0.16).clamp(0.25, 1.0)
                } else {
                    (b.age / 0.16).clamp(0.35, 1.0)
                };
                let seed = b.handle as f32 * 1.37;
                if matches!(b.kind, 2026 | 10032 | 10998) && b.start.distance_squared(eye) < 160.0 * 160.0 {
                    let r = if b.kind == 10998 {
                        0.42
                    } else if b.kind == 10032 {
                        2.2 * ramp
                    } else {
                        0.72 * ramp
                    };
                    if frustum.is_none_or(|fr| fr.intersects_sphere(b.start, r * 1.45)) {
                        out.push(super::flame::FlameInstance {
                            center: b.start,
                            radius: r,
                            half_height: r,
                            palette: 5,
                            seed,
                            sector: None,
                            node: None,
                        });
                    }
                }
                if b.end.distance_squared(eye) < 160.0 * 160.0 {
                    let r = if b.kind == 10998 {
                        0.92
                    } else if b.kind == 10031 {
                        2.35
                    } else if b.kind == 10032 {
                        2.10
                    } else if b.kind == 2025 {
                        1.15
                    } else {
                        1.65
                    } * ramp;
                    if frustum.is_none_or(|fr| fr.intersects_sphere(b.end, r * 1.45)) {
                        out.push(super::flame::FlameInstance {
                            center: b.end,
                            radius: r,
                            half_height: r,
                            palette: 5,
                            seed: seed + 5.1,
                            sector: None,
                            node: None,
                        });
                    }
                }
            }
            for burst in &world.effects.magic_bursts {
                let t = (burst.age / burst.duration.max(0.1)).clamp(0.0, 1.0);
                let env = (1.0 - t).powf(0.85) * (t / 0.08).clamp(0.0, 1.0);
                if env > 0.04 && burst.position.distance_squared(eye) < 160.0 * 160.0 {
                    let r = (0.85 + 1.55 * (1.0 - (1.0 - t).powi(2))) * env.max(0.25);
                    if frustum.is_none_or(|fr| fr.intersects_sphere(burst.position, r * 1.45)) {
                        out.push(super::flame::FlameInstance {
                            center: burst.position,
                            radius: r,
                            half_height: r,
                            palette: 5,
                            seed: burst.seed,
                            sector: None,
                            node: None,
                        });
                    }
                }
            }
            // Phase 1 diegetic suit beacon volumetric cores (`Tower_40`: electric blue / fiery red).
            for beacon in &world.effects.suit_beacons {
                let center = beacon.position + Vec3::Z * 1.15;
                if center.distance_squared(eye) < 180.0 * 180.0 {
                    let palette = if beacon.color[0] > beacon.color[2] { 9 } else { 1 };
                    let r = 1.15;
                    if frustum.is_none_or(|fr| fr.intersects_sphere(center, r * 1.6)) {
                        out.push(super::flame::FlameInstance {
                            center,
                            radius: r,
                            half_height: 1.55,
                            palette,
                            seed: beacon.seed,
                            sector: None,
                            node: None,
                        });
                    }
                }
            }
            // Dynamic 3D raymarched volumetric boss attacks, fireballs, explosions & smoke (`Tower_40` & `lept_15`).
            for vfx in &world.effects.volumetric_fx {
                let t = (vfx.age / vfx.duration.max(0.05)).clamp(0.0, 1.0);
                let (palette, scale_mul) = match vfx.kind {
                    r3_sim::VolumetricFxKind::SolarFire => (0u32, (1.0 - t * 0.45).max(0.45)),
                    r3_sim::VolumetricFxKind::CyanPlasma => (7u32, (1.0 - t * 0.40).max(0.50)),
                    r3_sim::VolumetricFxKind::LeptysArcane => (5u32, (1.0 - t * 0.35).max(0.55)),
                    r3_sim::VolumetricFxKind::BlastFireball => {
                        let grow = 0.45 + 0.95 * (1.0 - (1.0 - t).powi(2));
                        let fade = (1.0 - t).powf(0.7);
                        (0u32, grow * fade.max(0.15))
                    }
                    r3_sim::VolumetricFxKind::BlastSmoke => {
                        let grow = 0.65 + 0.85 * t;
                        let fade = (1.0 - t).powf(0.55);
                        (6u32, grow * fade.max(0.18))
                    }
                };
                let r = (vfx.radius * scale_mul).max(0.25);
                let hh = (vfx.half_height * scale_mul).max(0.25);
                if vfx.position.distance_squared(eye) < 280.0 * 280.0
                    && frustum.is_none_or(|fr| fr.intersects_sphere(vfx.position, r.max(hh) * 1.45))
                {
                    out.push(super::flame::FlameInstance {
                        center: vfx.position,
                        radius: r,
                        half_height: hh,
                        palette,
                        seed: vfx.seed,
                        sector: None,
                        node: None,
                    });
                }
            }
        }
    }

    /// Screen-space heat-haze emitters `[uv_x, uv_y, screen_radius, strength]` for
    /// molten lava pools, Bégoniax's boiling cauldron, nearby torch flames, and
    /// active Shock Rocket thrusters. Zero allocations in cool/steady scenes.
    pub fn heat_emitters_into(&self, eye: Vec3, view_proj: Mat4, vis: Option<&VisibleSectors>, out: &mut Vec<[f32; 4]>) {
        out.clear();
        if !self.modern {
            return;
        }
        let mut top: [(f32, [f32; 4]); super::post::MAX_HEAT_EMITTERS] = [(0.0, [0.0; 4]); super::post::MAX_HEAT_EMITTERS];
        let mut count = 0usize;

        let mut push_world = |pos: Vec3, world_r: f32, strength: f32, max_dist: f32| {
            let dist_sq = pos.distance_squared(eye);
            if dist_sq > max_dist * max_dist || dist_sq < 0.35 * 0.35 {
                return;
            }
            let clip = view_proj * pos.extend(1.0);
            if clip.w <= 0.35 {
                return;
            }
            let uv_x = clip.x / clip.w * 0.5 + 0.5;
            let uv_y = 0.5 - clip.y / clip.w * 0.5;
            if !(-0.35..=1.35).contains(&uv_x) || !(-0.25..=1.45).contains(&uv_y) {
                return;
            }
            let dist = dist_sq.sqrt();
            let fade = 1.0 - smoothstep_f32(max_dist * 0.55, max_dist, dist);
            let s = strength * fade;
            if s <= 0.02 {
                return;
            }
            let screen_r = (world_r / dist * 0.85).clamp(0.035, 0.44);
            let score = s * screen_r;
            let entry = (score, [uv_x, uv_y, screen_r, s]);
            let cap = super::post::MAX_HEAT_EMITTERS;
            let mut pos_i = count.min(cap);
            while pos_i > 0 && top[pos_i - 1].0 < score {
                if pos_i < cap {
                    top[pos_i] = top[pos_i - 1];
                }
                pos_i -= 1;
            }
            if pos_i < cap {
                top[pos_i] = entry;
                if count < cap {
                    count += 1;
                }
            }
        };

        // 1. Active Shock Rocket exhaust plume & expanding bomb shockwaves
        if let Some(world) = self.world.as_ref() {
            if let Some(rocket) = world.shock_rocket_actor() {
                let p = world.actors[rocket].position();
                push_world(p, 1.8, 1.0, 42.0);
            }
            for sw in &world.effects.shockwaves {
                let prog = (sw.age / sw.duration.max(0.05)).clamp(0.0, 1.0);
                if prog < 1.0 {
                    let ease = 1.0 - (1.0 - prog).powi(2);
                    let r = sw.start_radius + (sw.end_radius - sw.start_radius) * ease;
                    let fade = (1.0 - prog).powf(1.2);
                    let blast_scale = (sw.end_radius / 22.0).clamp(0.25, 1.4);
                    push_world(sw.position + Vec3::Z * (1.5 * blast_scale), r * 0.9, fade * 1.35, 190.0);
                }
            }
        }
        // 2. Boiling cauldron potion surface (Swamp_60)
        for b in &self.boiling {
            let p = Vec3::new(b.center_xy[0], b.center_xy[1], b.base_z + 0.4);
            push_world(p, b.radius * 1.15, 0.90, 28.0);
        }
        // 3. Visible Factory molten lava surfaces
        for &idx in &self.lava_draws {
            let d = &self.draws[idx];
            if d.vertices.is_empty() {
                continue;
            }
            if let (Some(set), Some(sec)) = (vis, d.sector) {
                if !set.contains(sec) {
                    continue;
                }
            }
            let nearest = eye.clamp(d.lo, d.hi);
            push_world(nearest + Vec3::Z * 0.5, 4.4, 0.92, 38.0);
            let mid = (d.lo + d.hi) * 0.5;
            if mid.distance_squared(nearest) > 16.0 {
                push_world(mid + Vec3::Z * 0.5, 5.2, 0.78, 46.0);
            }
        }
        // 4. Nearby visible volumetric torch/brazier flames (skip cosmic portals/stardust)
        for f in &self.data.flames {
            if f.palette >= 3 {
                continue;
            }
            let spo = f.node.and_then(|n| self.world.as_ref().and_then(|w| w.spo_for_node(n).map(|s| &w.spos[s])));
            if spo.is_some_and(|s| !s.visible()) {
                continue;
            }
            let moved = spo.is_some_and(|s| s.version > 0);
            if !moved {
                if let (Some(set), Some(sec)) = (vis, f.sector) {
                    if !set.contains(sec) {
                        continue;
                    }
                }
            }
            let center = spo.map_or(f.center, |s| s.delta().transform_point3(f.center));
            push_world(center + Vec3::Z * (f.half_height * 0.4), f.radius * 2.5, 0.65, 22.0);
        }

        for i in 0..count {
            out.push(top[i].1);
        }
    }
}

/// Automatic one-time load classifier giving Rayman 3's static opaque textures
/// conservative Steep POM, Subsurface Scattering, and wet-surface gloss without
/// requiring hand-listing all 1,500+ level textures. Explicit `kind = 'surface'`
/// entries in `materials.toml` always take precedence.
fn default_surface_look(tex_path: &str) -> Option<SurfaceLook> {
    let p = tex_path;
    if p.is_empty()
        || p.starts_with('<')
        || [
            "sky", "ciel", "cloud", "nuag", "back", "fond", "sfx/", "halo", "glow", "fog", "shadow", "alpha", "feu", "fire", "flam", "light", "lum",
            "charact/", "birds", "spider",
        ]
        .iter()
        .any(|k| p.contains(k))
    {
        return None;
    }
    if ["champi", "mush", "fungi", "slime", "bave", "crapaud", "toad", "feuil", "leaf", "petal", "fleur", "flower", "mousse", "moss"]
        .iter()
        .any(|k| p.contains(k))
    {
        let sss_color = if p.contains("champi") || p.contains("mush") || p.contains("fungi") {
            [1.0, 0.78, 0.34]
        } else {
            [0.70, 0.96, 0.30]
        };
        let is_mossy_stone = ["rock", "roc", "stone", "pier", "brick", "bric", "wall", "mur", "pave", "dalle", "cliff", "falaise", "grot", "ruin"]
            .iter()
            .any(|k| p.contains(k));
        let pom = if is_mossy_stone { 0.028 } else { 0.014 };
        let wetness = if is_mossy_stone { 0.0 } else { 0.14 };
        return Some(SurfaceLook { pom, sss: 0.78, sss_color, wetness, deform: 0.0, sparkle: 0.0 });
    }
    let high_relief = [
        "brick", "bric", "stone", "pier", "pave", "dalle", "tile", "carrel", "plank", "wood", "bois", "bark", "ecorce", "kna_", "raz_", "con_", "ptz_",
        "fac_", "tow_", "grille", "metal", "fer",
    ]
    .iter()
    .any(|k| p.contains(k));
    let medium_relief = ["rock", "roc", "wall", "mur", "sol", "floor", "mar_", "lan_", "mo_", "terre", "ground", "cliff", "sand", "sable", "snow", "neige"]
        .iter()
        .any(|k| p.contains(k));
    if !high_relief && !medium_relief {
        return None;
    }
    let pom = if high_relief { 0.030 } else { 0.020 };
    let wetness = if ["ice", "glace", "wet", "humid", "marb", "con_sol", "con_floor", "con_marb"].iter().any(|k| p.contains(k)) {
        0.46
    } else if ["mar_", "swamp", "egout", "grot", "kna_"].iter().any(|k| p.contains(k)) {
        0.16
    } else {
        0.0
    };
    let deform = if p.contains("snow") || p.contains("neige") {
        0.95
    } else {
        0.0
    };
    let sparkle = if p.contains("snow") || p.contains("neige") {
        0.88
    } else if p.contains("ice") || p.contains("glace") {
        0.60
    } else {
        0.0
    };
    Some(SurfaceLook { pom, sss: 0.0, sss_color: [0.0; 3], wetness, deform, sparkle })
}

/// Extracts upward-facing static triangles of `ModernLook::Shell` materials into a
/// dedicated crack-free smooth-normal vertex buffer for 3D instanced shell grass,
/// moss, and plush velvet carpets. Returns `(None, empty)` when a level has none.
fn build_shell_batches(device: &wgpu::Device, data: &LevelSceneData) -> (Option<wgpu::Buffer>, Vec<ShellDraw>) {
    let mut shell_verts: Vec<Vertex> = Vec::new();
    let mut shell_draws: Vec<ShellDraw> = Vec::new();

    for d in &data.draws {
        if d.initially_hidden || d.is_flame || d.is_cauldron_legacy || d.modern_only || d.reflection_only {
            continue;
        }
        if data.world.as_ref().is_some_and(|w| w.spo_for_node(d.node).is_some()) {
            continue;
        }
        let Some(spec) = data.materials[d.material].shell() else { continue };
        // Keep a generous slope margin (`0.48`) here so `shells.wgsl` handles the
        // organic noise-faded slope roll-off (`0.54..0.86`) without polygon-edge cuts.
        let min_nz = if spec.velvet { 0.40 } else { 0.48 };
        let range = d.modern_vertices.as_ref().unwrap_or(&d.vertices);
        let src = &data.vertices[range.start as usize..range.end as usize];
        let start = shell_verts.len() as u32;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut smooth_sum: HashMap<[i32; 3], Vec3> = HashMap::new();

        for tri in src.chunks_exact(3) {
            let p0 = Vec3::from(tri[0].position);
            let p1 = Vec3::from(tri[1].position);
            let p2 = Vec3::from(tri[2].position);
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            if n.z < min_nz {
                continue;
            }
            for &v in tri {
                let p = Vec3::from(v.position);
                lo = lo.min(p);
                hi = hi.max(p);
                let key = [(p.x * 100.0).round() as i32, (p.y * 100.0).round() as i32, (p.z * 100.0).round() as i32];
                *smooth_sum.entry(key).or_insert(Vec3::ZERO) += n;
                shell_verts.push(v);
            }
        }
        let end = shell_verts.len() as u32;
        if end > start {
            // Assign welded smooth vertex normals so adjacent sloped turf faces extrude crack-free
            for v in &mut shell_verts[start as usize..end as usize] {
                let p = Vec3::from(v.position);
                let key = [(p.x * 100.0).round() as i32, (p.y * 100.0).round() as i32, (p.z * 100.0).round() as i32];
                let sn = smooth_sum.get(&key).copied().unwrap_or(Vec3::Z).normalize_or_zero();
                v.normal = if sn.length_squared() > 1e-4 { sn.to_array() } else { [0.0, 0.0, 1.0] };
            }
            hi.z += spec.height;
            shell_draws.push(ShellDraw {
                vertices: start..end,
                material: d.material,
                sector: d.sector,
                lo,
                hi,
                spec,
            });
        }
    }

    if shell_verts.is_empty() {
        return (None, Vec::new());
    }
    let packed_shells: Vec<GpuVertex> = shell_verts.iter().map(GpuVertex::from_vertex).collect();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shell grass vertices"),
        contents: bytemuck::cast_slice(&packed_shells),
        usage: wgpu::BufferUsages::VERTEX,
    });
    (Some(buffer), shell_draws)
}

/// Scales layer-1 reflection-mask (`REFLECTION_MASK`) intensity in Modern mode:
/// polished indoor marble/tile (`raz_floor1.gf`) keeps `1.0`, while rough outdoor
/// mossy cobblestones (`lande/lan_road30.gf`) step down to subtle damp roughness
/// instead of reading as a 60%-transparent mirror over the skybox.
pub(crate) fn reflection_scale(m: &MaterialData, textures: &[TextureSlot]) -> f32 {
    if !m.reflective() {
        return 1.0;
    }
    let p = m.layers.first().map(|l| textures[l.texture].path.as_str()).unwrap_or("");
    if m.shell().is_some() || p.contains("lan_road") || p.contains("lan_sol") || p.contains("cobble") || p.contains("pave") {
        0.20
    } else {
        1.0
    }
}

pub(crate) fn is_arcane_dissolve_tex(path: &str) -> bool {
    path == "sfx/gradiant.gf"
        || path == "sfx/gradiant.tga"
        || path == "sfx/pafgradiant.gf"
        || path == "sfx/pafgradiant.tga"
}

pub(crate) fn blend_of(m: &MaterialData, textures: &[TextureSlot], modern: bool) -> Blend {
    if modern && m.cobweb().is_some() {
        return Blend::Alpha;
    }
    if modern && is_arcane_dissolve_tex(&textures[m.layers[0].texture].path) {
        return Blend::Alpha;
    }
    if m.water().is_some_and(|w| w.portal && w.waves == 0.0) || (modern && m.water().is_some()) {
        return Blend::Water;
    }
    // 3D soap bubbles, blast shockwaves, and Reflux's multi-color rune magic-wall
    // shields author additive flags in CPA (`op=1`), so keep them ahead of the additive guard.
    if modern && (m.bubble().is_some() || m.shockwave().is_some() || m.rune_shield().is_some()) {
        return Blend::Crystal;
    }
    let first = &textures[m.layers[0].texture];
    if m.additive || first.light {
        return Blend::Additive;
    }
    if modern && (m.crystal().is_some() || m.glass().is_some() || m.gold().is_some() || m.liquid_glass().is_some()) {
        return Blend::Crystal;
    }
    if m.weighted || m.reflective() {
        return Blend::Alpha;
    }
    // In `Rayman3.exe` (`0x47eb24`), layer 0 `operation == 2` is an opaque
    // base pass — textures with an alpha channel (such as `Tower_10`'s
    // `tower/tow_machine_chrome.gf`) use alpha as a chrome/envmap mask rather
    // than screen transparency.
    if m.layer0_op == 2 {
        return if first.transparent && first.data.alpha == AlphaUse::Cutout {
            Blend::Cutout
        } else {
            Blend::Opaque
        };
    }
    // In `Rayman3.exe` (`0x47edf3`), layer 0 `operation == 8` enables alpha test
    // (`D3DRS_ALPHATESTENABLE = 1`) and disables alpha blending (`ALPHABLEND = 0`).
    if m.layer0_op == 8 {
        return if first.transparent && first.data.alpha != AlphaUse::None {
            Blend::Cutout
        } else {
            Blend::Opaque
        };
    }
    match (first.transparent, first.data.alpha) {
        (false, _) | (true, AlphaUse::None) => Blend::Opaque,
        (true, AlphaUse::Cutout) => Blend::Cutout,
        (true, AlphaUse::Blend) => Blend::Alpha,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(z: [f32; 4]) -> Vec<Vec3> {
        let p = [Vec3::new(0.0, 0.0, z[0]), Vec3::new(10.0, 0.0, z[1]), Vec3::new(10.0, 10.0, z[2]), Vec3::new(0.0, 10.0, z[3])];
        vec![p[0], p[1], p[2], p[0], p[2], p[3]]
    }

    #[test]
    fn flat_surfaces_have_an_upward_plane() {
        let (n, d) = horizontal_plane(&quad([2.0; 4])).unwrap();
        assert!((n - Vec3::Z).length() < 1e-5 && (d - 2.0).abs() < 1e-5);
        // wound the other way (seen from below): the normal still points up
        let mut down = quad([2.0; 4]);
        down.reverse();
        assert!(horizontal_plane(&down).unwrap().0.z > 0.99);
    }

    fn vertex(p: [f32; 3]) -> Vertex {
        Vertex { position: p, color: [1.0; 4], uv0: [0.0; 2], uv1: [0.0; 2], weights: [1.0; 2], wind: [0.0; 4], normal: [0.0, 0.0, 1.0] }
    }

    #[test]
    fn a_moved_object_is_its_rest_vertices_moved_and_a_hidden_one_is_a_point() {
        let rest = [vertex([1.0, 0.0, 0.0]), vertex([0.0, 1.0, 0.0]), vertex([0.0, 0.0, 1.0])];
        let delta = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)) * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let moved = moved_vertices(&rest, delta, true);
        // (1,0,0) turns to (0,1,0), then 10 along X
        assert!((Vec3::from(moved[0].position) - Vec3::new(10.0, 1.0, 0.0)).length() < 1e-5);
        assert!((Vec3::from(moved[2].position) - Vec3::new(10.0, 0.0, 1.0)).length() < 1e-5);
        // everything but the position stays as it was
        assert_eq!(moved[1].color, rest[1].color);
        let hidden = moved_vertices(&rest, delta, false);
        assert!(hidden.iter().all(|v| v.position == rest[0].position));
    }

    #[test]
    fn animation_frames_loop() {
        // eyes: open 2 s, closed 0.2 s
        let ends = [2.0, 2.2];
        assert_eq!(animation_frame(&ends, 0.0), 0);
        assert_eq!(animation_frame(&ends, 1.99), 0);
        assert_eq!(animation_frame(&ends, 2.1), 1);
        assert_eq!(animation_frame(&ends, 2.3), 0);
        assert_eq!(animation_frame(&[0.0], 5.0), 0);
    }

    #[test]
    fn walls_and_bumpy_surfaces_have_none() {
        let wall = vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 10.0)];
        assert!(horizontal_plane(&wall).is_none());
        assert!(horizontal_plane(&quad([0.0, 0.0, 3.0, 0.0])).is_none());
    }

    #[test]
    fn layer0_op2_with_alpha_mask_stays_opaque() {
        let mut data = TextureData::solid([200, 100, 50, 140]);
        data.alpha = AlphaUse::Blend;
        let tex = TextureSlot {
            path: "tower/tow_machine_chrome.gf".to_owned(),
            source: None,
            data,
            transparent: true,
            light: false,
        };
        let mat = MaterialData {
            layers: vec![LayerData { texture: 0, wrap: repeat(), scroll: [0.0; 2], sphere_map: false }],
            layer0_op: 2,
            operation: 1,
            additive: false,
            weighted: false,
            cull: true,
            animation: Vec::new(),
            skin_textures: Vec::new(),
            modern: None,
            receives_shadow: true,
            source: None,
            sector_fog: SectorFogOverride::Inherit,
            glitch_wall: false,
        };
        assert_eq!(blend_of(&mat, &[tex], true), Blend::Opaque);
    }

    #[test]
    fn intro_and_wood_have_water_and_shadows() {
        let Some(dir) = r3_data::install::guess() else { return };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        for name in ["intro_10", "intro_15", "wood_10"] {
            let level = Level::load(&dir, name).unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
            let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
            let lighting = super::super::lighting::Lighting::new(&sectors);
            let mut n_water = 0;
            for inst in &geo.instances {
                let mesh = &geo.meshes[&inst.mesh];
                for part in &mesh.parts {
                    if let Some(m) = part.material.and_then(|p| geo.materials.get(&p)) {
                        let names: Vec<String> = m.layers.iter().filter_map(|l| r3_data::level::TextureInfo::read(&level.memory, l.texture).ok().map(|t| t.archive_path().to_ascii_lowercase())).collect();
                        if names.iter().any(|n| matches!(modern.get(n), Some(crate::modern::ModernLook::Water(_)))) {
                            n_water += 1;
                        }
                    }
                }
            }
            let spawn = level.header.fix_character_placements.first().map(|(_, m)| Vec3::from(m.position())).unwrap_or(Vec3::ZERO);
            let sun = super::super::lighting::sun_of(&lighting.at(spawn));
            assert!(n_water > 0, "{name} should have modern water draws");
            assert!(sun.strength >= 0.4, "{name} should cast readable character shadows (got {})", sun.strength);
        }
    }

    #[test]
    fn intro_10_coplanar_riverbed_is_recessed_below_water() {
        let Some(dir) = r3_data::install::guess() else { return };
        let level = Level::load(&dir, "intro_10").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let water_pond2 = data
            .draws
            .iter()
            .find(|d| {
                data.materials[d.material].water().is_some()
                    && d.vertices.len() == 45 * 3
                    && d.lo[0] > 350.0
            })
            .expect("intro_10 pond 2 water surface");
        let riverbed_pond2 = data
            .draws
            .iter()
            .find(|d| {
                data.materials[d.material].water().is_none()
                    && !data.materials[d.material].additive
                    && d.vertices.len() == 45 * 3
                    && d.lo[0] > 350.0
            })
            .expect("intro_10 pond 2 riverbed");
        assert!(
            water_pond2.lo[2] - riverbed_pond2.lo[2] > 1.0,
            "coplanar riverbed should be recessed below water surface (water z={}, bed z={})",
            water_pond2.lo[2],
            riverbed_pond2.lo[2],
        );
    }

    #[test]
    fn intro_15_excludes_reflection_proxy_and_hides_mirror_plane() {
        let Some(dir) = r3_data::install::guess() else { return };
        let level = Level::load(&dir, "intro_15").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("assets/materials.toml"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());

        // Reflection-only virtual Sector 269 (draw_flags bit 23) must not leak
        // low-poly duplicate geometry into the main static scene.
        assert!(
            data.draws.iter().all(|d| level.scene.nodes[d.node].parent != Some(269)),
            "reflection-only Sector 269 should be excluded from static draws"
        );
        // Mirror plane node 192 (flags = 0x16 -> INVISIBLE) must be flagged hidden.
        let mirror_draw = data.draws.iter().find(|d| d.node == 192);
        assert!(
            mirror_draw.is_some_and(|d| d.initially_hidden),
            "invisible mirror-plane IPO node 192 must start hidden"
        );
        // Lake surface node 191 (`wood/wood_floor02_night.gf`) must stay visible and use modern water.
        let lake = data.draws.iter().find(|d| d.node == 191).expect("island lake draw");
        assert!(!lake.initially_hidden, "island lake surface should be visible");
        assert!(data.materials[lake.material].water().is_some(), "island lake should use modern water");
    }

    #[test]
    fn moor_00_waterfall_pool_uses_modern_water() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = Level::load(&dir, "moor_00").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let has_pool = data.draws.iter().any(|d| {
            data.materials[d.material].water().is_some()
                && d.lo[0] <= -70.0
                && d.hi[0] >= -50.0
                && d.lo[1] <= -160.0
                && d.hi[1] >= -140.0
                && (d.hi[2] - d.lo[2]).abs() < 0.05
        });
        assert!(has_pool, "moor_00 waterfall base pool (`lande/lan_waterfx.gf`) must render as modern water");
    }

    #[test]
    fn moor_00_globox_bubble_renders_with_bubble_shader_and_nonzero_color() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = Level::load(&dir, "moor_00").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let char_data = super::super::characters::CharacterSceneData::build(&level, chars.clone(), &mut data, &modern, &mut |_| dummy());
        let mut world = r3_sim::World::new(&level, ai, &chars);
        for _ in 0..10 {
            world.step(1.0 / 60.0);
        }
        let bulles = world.find("XAP_GlobAccessoire_Bulles").expect("XAP_GlobAccessoire_Bulles");
        let mut rt = char_data.copy_of(world.actors[bulles].node);
        let state57 = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x290dc4);
        rt.set(Some(state57), 10.0, Mat4::from_translation(Vec3::new(35.0, -54.0, -6.3)), true, None, &[], None, None, None, None, None, None);
        let mut verts = Vec::new();
        let mut draws = Vec::new();
        char_data.pose_into(&[rt], Vec3::new(46.0, -50.6, -3.7), Vec3::Z, true, 0.0, &mut verts, &mut draws);
        assert!(verts.len() >= 1280 * 3 && !draws.is_empty(), "Globox bouncy bubble must be subdivided into a smooth round sphere (got {} tris)", verts.len() / 3);
        let c0 = verts[0].color;
        assert!(c0[0] > 0.1 && c0[3] > 0.5, "bubble vertex color must not multiply to zero (got {c0:?})");
        let mat = &data.materials[draws[0].material];
        assert!(mat.bubble().is_some(), "sfx/pink_txy_reflect.gf must use ModernLook::Bubble");
        assert_eq!(blend_of(mat, &data.textures, true), Blend::Crystal);
    }

    #[test]
    fn flap_bird_vertices_moves_both_wings_symmetrically_around_spine() {
        let rest = vec![
            vertex([0.0, 1.0, 0.0]),  // head
            vertex([-1.0, 0.0, 0.0]), // left wingtip
            vertex([0.0, -1.0, 0.0]), // tail
            vertex([0.0, -1.0, 0.0]), // tail
            vertex([1.0, 0.0, 0.0]),  // right wingtip
            vertex([0.0, 1.0, 0.0]),  // head
        ];
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for step in 0..80 {
            let mut v = rest.clone();
            flap_bird_vertices(&mut v, 0, step as f32 * 0.05);
            let lw = Vec3::from(v[1].position);
            let rw = Vec3::from(v[4].position);
            let head = Vec3::from(v[0].position);
            let tail = Vec3::from(v[2].position);
            // Both wings flap symmetrically at identical height and preserve wing span length.
            assert!((lw.z - rw.z).abs() < 1e-4, "left/right wings must flap symmetrically ({lw:?} vs {rw:?})");
            let mid = (head + tail) * 0.5;
            assert!(((lw - mid).length() - 1.0).abs() < 1e-4, "left wing length must stay constant");
            assert!(((rw - mid).length() - 1.0).abs() < 1e-4, "right wing length must stay constant");
            min_z = min_z.min(lw.z - mid.z);
            max_z = max_z.max(lw.z - mid.z);
        }
        assert!(max_z - min_z > 0.5, "wings must visibly flap above and below spine (range {min_z}..{max_z})");
    }

    #[test]
    fn swamp_60_mirror_portal_acid_potion_and_flapping_birds() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = Level::load(&dir, "Swamp_60").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        // Mirror portal (`node 158`) must be tagged as a vertical magic mirror portal
        // with a vertical plane whose normal points into the room toward Rayman.
        let mirror = data.draws.iter().find(|d| d.node == 158).expect("Swamp_60 mirror node 158");
        let mirror_water = data.materials[mirror.material].water().expect("mirror must use water pipeline");
        assert!(mirror_water.portal, "Swamp_60 mirror portal must set portal=true");
        let (n, d) = mirror.plane.expect("Swamp_60 mirror must have a vertical reflection plane");
        assert!(n[2].abs() < 0.15, "mirror plane must be vertical (got n={n:?})");
        let room_pt = Vec3::new(-92.7, -19.6, -21.8);
        assert!(Vec3::from(n).dot(room_pt) > d, "mirror plane normal must face into room toward Rayman");

        // Ambient sky birds (`mar_birds2.gf`) must register as flapping bird movers.
        data.world = Some(r3_sim::World::new(&level, ai, &chars));
        let (movers, _, _) = LevelScene::build_movers(&data);
        assert!(movers.iter().any(|m| m.has_birds), "Swamp_60 ambient birds must be flagged for wing flapping");

        // Cauldron potion & thrown globs (`sfx/bouillasse.gf`) must resolve to acid water.
        let _char_data = super::super::characters::CharacterSceneData::build(&level, chars, &mut data, &modern, &mut |_| dummy());
        let has_bouillasse_acid = data.materials.iter().any(|m| {
            m.water().is_some_and(|w| w.acid)
                && m.layers.iter().any(|l| data.textures[l.texture].path == "sfx/bouillasse.gf")
        });
        assert!(has_bouillasse_acid, "Swamp_60 cauldron/potion `sfx/bouillasse.gf` must use modern acid shader");
    }

    #[test]
    fn swamp_81_water_reflection_plane_stays_locked_when_rising() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = Level::load(&dir, "Swamp_81").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        data.environment = Environment::new(&sectors);
        for eye in [Vec3::new(-178.7, 140.9, -31.6), Vec3::new(-177.8, 140.2, -31.2)] {
            let vis = data.environment.visible_sectors(eye, Some(eye));
            let best = data
                .draws
                .iter()
                .filter(|d| {
                    !d.initially_hidden
                        && data.materials[d.material].water().is_some_and(|w| !w.acid)
                        && match (&vis, d.sector) {
                            (Some(set), Some(sec)) => set.contains(&sec),
                            _ => true,
                        }
                })
                .filter_map(|d| d.plane.map(|(n, dist)| ((Vec3::from(n), dist), Vec3::from(d.lo), Vec3::from(d.hi))))
                .filter(|((n, dist), _, _)| n.dot(eye) >= *dist - 0.5)
                .min_by(|(_, lo1, hi1), (_, lo2, hi2)| {
                    eye.clamp(*lo1, *hi1).distance(eye).total_cmp(&eye.clamp(*lo2, *hi2).distance(eye))
                })
                .map(|((_n, dist), _, _)| dist)
                .expect("visible front-facing water plane in Swamp_81");
            assert!(
                (best - -35.4).abs() < 1.0,
                "reflection plane at {eye:?} must stay on lower pond z≈-35.4, not overhead terrace (got z={best:.2})"
            );
        }
    }

    #[test]
    fn animate_boiling_surface_displaces_interior_pins_rim_and_updates_normals() {
        let mut rest = Vec::new();
        emit_polar_waterline(&mut rest, [0.0, 0.0], 3.0, 5.0, 8, 16);
        let surface = BoilingSurfaceData {
            vertices: 0..rest.len() as u32,
            sector: None,
            center_xy: [0.0, 0.0],
            base_z: 3.0,
            radius: 5.0,
        };
        let mut rt = build_boiling_runtime(&surface, &rest);
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut max_crest = 0.0f32;
        for step in 0..80 {
            animate_boiling_surface(&rt.rest, &mut rt.live, rt.center_xy, rt.radius, &rt.group_of, rt.group_count, &mut rt.norm_accum, step as f32 * 0.06);
            // Outer rim vertices (`r >= 4.99`) must stay strictly pinned to rest positions.
            for (live_v, rest_v) in rt.live.iter().zip(rt.rest.iter()) {
                let r = rest_v.position[0].hypot(rest_v.position[1]);
                if r >= 4.99 {
                    assert_eq!(live_v.position, rest_v.position, "rim vertex must stay sealed to cauldron wall");
                } else {
                    min_z = min_z.min(live_v.position[2]);
                    max_z = max_z.max(live_v.position[2]);
                    max_crest = max_crest.max(live_v.weights[1]);
                }
            }
            // Shared center corners (first vertex of each of the 16 center fan triangles) must never tear.
            for s in 1..16 {
                let c_idx = s * 3;
                assert_eq!(rt.live[c_idx].position, rt.live[0].position, "shared center corners must never tear");
                assert_eq!(rt.live[c_idx].normal, rt.live[0].normal, "shared center corners must share smooth normal");
            }
        }
        assert!(max_z - min_z > 0.55, "cauldron interior must visibly heave in 3D (z range {min_z:.2}..{max_z:.2})");
        assert!(max_crest > 1.35, "raised 3D boil domes must encode crest glow in weights.y (got {max_crest:.2})");
    }

    #[test]
    fn swamp_60_cauldron_replaces_legacy_liquid_with_custom_waterline_and_basin() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = Level::load(&dir, "Swamp_60").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        // Legacy coarse potion mesh (`node=213`) must be tagged for replacement in modern mode.
        let legacy = data.draws.iter().find(|d| d.node == 213).expect("legacy cauldron draw node 213");
        assert!(legacy.is_cauldron_legacy, "node 213 must be marked as legacy cauldron liquid");

        // Custom high-res waterline & sealed basin liner must be synthesized and fit `node=98` snugly.
        assert_eq!(data.boiling_surfaces.len(), 1, "Swamp_60 should synthesize one custom cauldron waterline");
        let cauldron = &data.boiling_surfaces[0];
        assert_eq!(cauldron.vertices.len(), (64 + 23 * 64 * 2) * 3, "custom waterline has 3,008 smooth triangles");
        assert!((cauldron.center_xy[0] - -0.468).abs() < 0.05 && (cauldron.center_xy[1] - 1.047).abs() < 0.05, "waterline center must match node 98 pot center (got {:?})", cauldron.center_xy);
        assert!((cauldron.base_z - 3.82).abs() < 0.1, "waterline base_z should sit at ~3.82 (got {})", cauldron.base_z);
        assert!((cauldron.radius - 5.08).abs() < 0.1, "waterline radius should tuck inside copper wall at ~5.08 (got {})", cauldron.radius);
        assert!(data.cauldron_water_material.is_some() && data.cauldron_steam_material.is_some());

        // Every triangle of the custom waterline must wind CCW facing +Z so backface culling works.
        for tri in data.vertices[cauldron.vertices.start as usize..cauldron.vertices.end as usize].chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| Vec3::from(v.position));
            assert!((b - a).cross(c - a).z > 0.0, "custom waterline triangles must wind CCW upward");
        }

        // Even with `world` attached (where both `node=98` and `node=213` are SPOs!), custom modern_only
        // draws must NOT be claimed by `Mover`, while legacy `node=213` mover part is flagged legacy.
        data.world = Some(r3_sim::World::new(&level, ai, &chars));
        let (movers, _, _) = LevelScene::build_movers(&data);
        for m in &movers {
            for p in &m.parts {
                assert!(!data.draws[p.draw].modern_only, "custom modern cauldron draws must never be overwritten by Mover");
            }
        }
        assert!(
            movers.iter().flat_map(|m| m.parts.iter()).any(|p| p.is_cauldron_legacy),
            "legacy SPO cauldron node 213 must be flagged so Mover keeps it hidden in modern mode"
        );
    }

    #[test]
    fn factory_lava_flash_10_gold_crowns_and_cart_collision() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        // 1. All 5 factory levels must resolve their molten surfaces to modern lava
        //    (static visible pools OR script-controlled rising lava SPOs like `fact_22`).
        for name in ["fact_22", "fact_34", "fact_40", "fact_50", "fact_55"] {
            let level = Level::load(&dir, name).unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
            let chars = r3_data::level::character::Characters::read(&level).unwrap();
            let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
            let world = r3_sim::World::new(&level, ai, &chars);
            let data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
            let lava_draws = data
                .draws
                .iter()
                .filter(|d| {
                    (!d.initially_hidden || world.spo_for_node(d.node).is_some())
                        && data.materials[d.material].water().is_some_and(|w| w.lava)
                })
                .count();
            assert!(lava_draws > 0, "{name} should have glowing modern lava draws (visible or SPO-driven)");
        }

        // 2. flash_10 crown material (`sfx/gold02_txy_reflect.gf`) must resolve to Gold + Blend::Crystal,
        //    and rebuilding camera collision with `world` attached must exclude moving SPOs (cart & switch).
        let level = Level::load(&dir, "flash_10").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let _char_data = super::super::characters::CharacterSceneData::build(&level, chars.clone(), &mut data, &modern, &mut |_| dummy());
        let crown_mat = data
            .materials
            .iter()
            .find(|m| m.layers.iter().any(|l| data.textures[l.texture].path == "sfx/gold02_txy_reflect.gf"))
            .expect("flash_10 crown material");
        assert!(crown_mat.gold().is_some(), "flash_10 crown must use ModernLook::Gold");
        assert_eq!(blend_of(crown_mat, &data.textures, true), Blend::Crystal, "modern gold crowns must route to crystal/metallic pass");

        data.world = Some(r3_sim::World::new(&level, ai, &chars));
        data.rebuild_camera_collision();
        let focus = Vec3::new(282.0, -250.0, -96.5);
        let cam = Vec3::new(282.0, -255.4, -95.0);
        assert!(
            data.camera_collision.ray(focus, cam, false).is_none(),
            "script-moved gondola cart and rotating switch must not block the camera ray in flash_10"
        );
    }

    #[test]
    fn knaar_30_cobwebs_and_knaar_10_smooth_rayman_and_volumetric_lums() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        // 1. Knaar_30 cobweb sheets (`knagrott/kna_spider_mul_effect.gf`) must resolve
        //    to ModernLook::Cobweb + Blend::Alpha and never block camera collision.
        let k30 = Level::load(&dir, "Knaar_30").unwrap();
        let geo30 = r3_data::level::geometry::StaticGeometry::read(&k30).unwrap();
        let data30 = LevelSceneData::build(&k30, &geo30, &modern, &mut |_| dummy());
        let cobweb_mats: Vec<_> = data30
            .materials
            .iter()
            .filter(|m| m.layers.iter().any(|l| data30.textures[l.texture].path == "knagrott/kna_spider_mul_effect.gf"))
            .collect();
        assert!(!cobweb_mats.is_empty(), "Knaar_30 must contain cobweb materials");
        for m in cobweb_mats {
            assert!(m.cobweb().is_some(), "cobweb sheet must use ModernLook::Cobweb");
            assert_eq!(blend_of(m, &data30.textures, true), Blend::Alpha, "cobweb must render via Blend::Alpha");
            assert!(!m.solid(), "cobweb must not count as solid geometry");
        }

        // 2. Knaar_10 Rayman mesh receives 9× PN-Triangle subdivision in modern mode,
        //    and Red Lums emit genuine 3D volumetric spheres visible from straight above.
        let k10 = Level::load(&dir, "Knaar_10").unwrap();
        let geo10 = r3_data::level::geometry::StaticGeometry::read(&k10).unwrap();
        let chars10 = r3_data::level::character::Characters::read(&k10).unwrap();
        let mut data10 = LevelSceneData::build(&k10, &geo10, &modern, &mut |_| dummy());
        let char_data = super::super::characters::CharacterSceneData::build(&k10, chars10, &mut data10, &modern, &mut |_| dummy());
        let rts = char_data.start();
        let ray_idx = char_data
            .nodes()
            .iter()
            .position(|&n| k10.scene.nodes[n].title().eq_ignore_ascii_case("rayman"))
            .expect("Rayman in Knaar_10");
        let ray_rt = rts[ray_idx].clone().at(glam::Mat4::IDENTITY);
        let (v_classic, _) = char_data.pose(&[ray_rt.clone()], Vec3::new(0.0, -5.0, 2.0), Vec3::Z, false, 0.0);
        let (v_modern, _) = char_data.pose(&[ray_rt.clone()], Vec3::new(0.0, -5.0, 2.0), Vec3::Z, true, 0.75);
        let (v_far, _) = char_data.pose(&[ray_rt], Vec3::new(0.0, -80.0, 2.0), Vec3::Z, true, 0.75);
        assert!(
            v_modern.len() >= v_classic.len() * 5,
            "Rayman modern mesh must be smoothly subdivided up close (classic={}, modern={})",
            v_classic.len(),
            v_modern.len()
        );
        assert_eq!(
            v_far.len(),
            v_classic.len(),
            "distant characters (> 42u) must bypass tessellation to save GPU/CPU work"
        );
        assert!(
            v_modern.iter().any(|v| (v.wind[0] - 0.75).abs() < 1e-4 && v.wind[1] > 0.2),
            "Rayman vertices must carry dynamic wetness & skin SSS hints"
        );

        let lum_idx = char_data
            .nodes()
            .iter()
            .position(|&n| k10.scene.nodes[n].character.as_ref().and_then(|c| c.model.as_deref()) == Some("LAU_mLums"))
            .expect("Red Lum in Knaar_10");
        let mut lum_rt = rts[lum_idx].clone();
        let lum_origin = Vec3::ZERO;
        lum_rt = lum_rt.at(glam::Mat4::from_translation(lum_origin));
        let (lum_v, lum_draws) = char_data.pose(&[lum_rt], lum_origin + Vec3::new(0.0, 0.0, 5.0), Vec3::Y, true, 0.0);
        assert!(!lum_v.is_empty());
        let lum_core = lum_draws
            .iter()
            .find(|d| {
                data10.materials[d.material]
                    .layers
                    .iter()
                    .any(|l| data10.textures[l.texture].path == "charact/newredlum.gf")
                    && (d.hi - d.lo).min_element() > 0.4
            });
        assert!(lum_core.is_some(), "Red Lum must emit a 3D volumetric orb with real thickness along X, Y, and Z from overhead");
    }

    #[test]
    fn intro_15_water_bounds_fact_50_fiol_additive_and_fact_22_chute_glass() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        // 1. intro_15: elevated pond (`z ≈ +2.58`) must stay tightly bounded in XY so
        //    neither the hollow log `(-21.7, 18.9, 0.3)` nor dry bridge `(52.7, 27.9, 6.6)`
        //    is falsely considered underwater for caustics or shoreline wetness.
        let i15 = Level::load(&dir, "intro_15").unwrap();
        let geo15 = r3_data::level::geometry::StaticGeometry::read(&i15).unwrap();
        let data15 = LevelSceneData::build(&i15, &geo15, &modern, &mut |_| dummy());
        let water_boxes: Vec<([f32; 4], f32)> = data15
            .draws
            .iter()
            .filter_map(|d| {
                let w = data15.materials[d.material].water()?;
                if w.lava || w.portal || w.acid {
                    return None;
                }
                let (n, pd) = d.plane.filter(|(n, _)| n[2].abs() > 0.7)?;
                Some(([d.lo[0], d.lo[1], d.hi[0], d.hi[1]], pd / n[2]))
            })
            .collect();
        assert!(!water_boxes.is_empty(), "intro_15 must contain horizontal water draws");
        let is_submerged = |p: Vec3| {
            water_boxes
                .iter()
                .any(|&(b, wz)| p.x >= b[0] && p.x <= b[2] && p.y >= b[1] && p.y <= b[3] && p.z < wz)
        };
        assert!(!is_submerged(Vec3::new(-21.7, 18.9, 0.3)), "dry hollow log must not receive caustics");
        assert!(!is_submerged(Vec3::new(52.7, 27.9, 1.5)), "dry forest bridge/root must not receive caustics");
        assert!(is_submerged(Vec3::new(42.0, 16.0, 1.0)), "actual upper pond bed must still receive caustics");

        // 2. Fact_50: additive Hoodboomer trail sprite `sfx/fiol.gf` must stay Blend::Additive
        //    (never routed into Blend::Crystal / LiquidGlass), while `charact/cagbomb_bottle.gf`
        //    stays sloshing LiquidGlass.
        let f50 = Level::load(&dir, "fact_50").unwrap();
        let geo50 = r3_data::level::geometry::StaticGeometry::read(&f50).unwrap();
        let mut data50 = LevelSceneData::build(&f50, &geo50, &modern, &mut |_| dummy());
        let chars50 = r3_data::level::character::Characters::read(&f50).unwrap();
        let _cd50 = super::super::characters::CharacterSceneData::build(&f50, chars50, &mut data50, &modern, &mut |_| dummy());
        let ai50 = r3_data::level::ai::Ai::read(&f50).unwrap();
        let mut saw_fiol = false;
        for &ptr in &ai50.references().visual_materials {
            if let Ok(mat) = r3_data::level::geometry::Material::read(&f50.memory, ptr) {
                let idx = data50.add_material(&f50, Some(&mat), None, &modern, &mut |_| dummy());
                let m = &data50.materials[idx];
                if m.layers.iter().any(|l| data50.textures[l.texture].path == "sfx/fiol.gf") {
                    saw_fiol = true;
                    assert_eq!(blend_of(m, &data50.textures, true), Blend::Additive, "sfx/fiol.gf trail sprite must stay additive");
                    assert!(m.liquid_glass().is_none(), "sfx/fiol.gf must not be classified as LiquidGlass");
                }
            }
        }
        assert!(saw_fiol, "Fact_50 AI references should include sfx/fiol.gf");
        assert!(
            data50.materials.iter().any(|m| {
                m.layers.iter().any(|l| data50.textures[l.texture].path == "charact/cagbomb_bottle.gf")
                    && m.liquid_glass().is_some()
                    && blend_of(m, &data50.textures, true) == Blend::Crystal
            }),
            "Fact_50 Hoodboomer bottle must remain LiquidGlass"
        );

        // 3. Fact_22: vertical factory wall-jump chutes (node=153 & node=181) must each
        //    receive a curved modern-only imperfect refractive glass pane fitted cleanly
        //    inside the front viewing window slot.
        let f22 = Level::load(&dir, "fact_22").unwrap();
        let geo22 = r3_data::level::geometry::StaticGeometry::read(&f22).unwrap();
        let data22 = LevelSceneData::build(&f22, &geo22, &modern, &mut |_| dummy());
        let chute_glass: Vec<&DrawData> = data22
            .draws
            .iter()
            .filter(|d| {
                d.modern_only
                    && data22.materials[d.material]
                        .layers
                        .iter()
                        .any(|l| data22.textures[l.texture].path == "__factory_chute_glass__")
            })
            .collect();
        assert_eq!(chute_glass.len(), 2, "Fact_22 must synthesize curved refractive glass panes for both wall-jump chutes");
        for d in chute_glass {
            let m = &data22.materials[d.material];
            assert!(matches!(m.glass(), Some(g) if g.imperfections >= 0.9), "chute pane must use imperfect glass");
            assert_eq!(blend_of(m, &data22.textures, true), Blend::Crystal);
            assert!((d.hi[2] - d.lo[2]) > 5.0, "chute glass must span full viewing window height");
        }
    }

    #[test]
    fn tower_and_knaar_60_lava_surfaces_use_molten_lava_shader() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        for (lvl_name, expected_tex) in [
            ("Tower_10", "tower/tow_waterfx.gf"),
            ("Tower_20", "tower/tow_lava01.gf"),
            ("Tower_20", "tower/tow_waterflow.gf"),
            ("Knaar_60", "knagrott/kna_magma.gf"),
        ] {
            let lvl = Level::load(&dir, lvl_name).unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&lvl).unwrap();
            let data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            let lava_draws: Vec<_> = data
                .draws
                .iter()
                .filter(|d| {
                    let m = &data.materials[d.material];
                    m.layers.iter().any(|l| data.textures[l.texture].path == expected_tex)
                })
                .collect();
            assert!(!lava_draws.is_empty(), "{lvl_name} must contain {expected_tex}");
            for d in lava_draws {
                let m = &data.materials[d.material];
                assert!(
                    matches!(m.water(), Some(w) if w.lava),
                    "{lvl_name} {expected_tex} must resolve to molten lava"
                );
                assert_eq!(blend_of(m, &data.textures, true), Blend::Water);
            }
        }
    }

    #[test]
    fn flash_10_skybox_and_wood_10_campfire_and_flash_30_diamond_platforms() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        // #2 + Follow-up #A: flash_10 uses per-sector fog overrides so exterior
        // Sector 288 geometry (sea rocks, bridge, pirate ship, ocean) carries its
        // bright cyan-white mist (`[0.8, 1.0, 1.0]`, near=55..311) instead of
        // indoor Sector 304's black fog, while virtual sky sectors stay un-fogged.
        {
            let lvl = Level::load(&dir, "flash_10").unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&lvl).unwrap();
            let data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            let sec288_draws: Vec<_> = data.draws.iter().filter(|d| d.sector == Some(288)).collect();
            assert!(!sec288_draws.is_empty(), "flash_10 must contain exterior Sector 288 draws");
            for d in &sec288_draws {
                let (fc, fp) = data.materials[d.material].sector_fog.to_uniform();
                assert!(fc[3] > 0.5, "flash_10 Sector 288 draw must carry explicit sector fog");
                assert!(fc[0] > 0.7 && fc[1] > 0.9 && fc[2] > 0.9, "Sector 288 must use bright daylight sea mist, got {fc:?}");
                assert!(fp[0] >= 50.0 && fp[1] >= 300.0, "Sector 288 fog near/far mismatch: {fp:?}");
            }
            let sec330_draws: Vec<_> = data.draws.iter().filter(|d| d.sector == Some(330)).collect();
            assert!(!sec330_draws.is_empty());
            for d in &sec330_draws {
                assert_eq!(data.materials[d.material].sector_fog, SectorFogOverride::None);
            }
            let sec328_draws: Vec<_> = data.draws.iter().filter(|d| d.sector == Some(328)).collect();
            assert!(!sec328_draws.is_empty());
            for d in &sec328_draws {
                let m = &data.materials[d.material];
                let (_, fp) = m.sector_fog.to_uniform();
                assert!(fp[0] >= 1500.0, "flash_10 sky dome Sector 328 must keep far sky fog, got {fp:?}");
                assert_eq!(blend_of(m, &data.textures, true), Blend::Opaque, "flash_10 layer0_op=2 sky dome must render opaque (no black horizon fade)");
                assert!(
                    data.vertices[d.vertices.start as usize..d.vertices.end as usize]
                        .iter()
                        .all(|v| (v.weights[0] - 1.0).abs() < 1e-4),
                    "flash_10 layer0_op=2 sky dome must keep full layer-0 weight 1.0"
                );
            }
        }

        // #8: Wood_10 tall campfire fire billboards (nodes 259 & 296, h ~9.4u) are
        // promoted to anchored 3D volumetric flames instead of huge 2D quads.
        {
            let lvl = Level::load(&dir, "wood_10").unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&lvl).unwrap();
            let data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            let campfire_flames: Vec<_> = data
                .flames
                .iter()
                .filter(|f| (f.center - Vec3::new(235.0, -63.0, -18.0)).truncate().length() < 16.0)
                .collect();
            assert!(
                !campfire_flames.is_empty(),
                "Wood_10 campfire must emit an anchored 3D volumetric flame (flames: {:?})",
                data.flames.iter().map(|f| f.center).collect::<Vec<_>>()
            );
            for f in &campfire_flames {
                assert!(f.half_height <= 2.65, "Wood_10 campfire flame too tall: {}", f.half_height);
            }
            let raw_campfire_quads = data
                .draws
                .iter()
                .filter(|d| matches!(d.node, 259 | 296) && !d.is_flame)
                .count();
            assert_eq!(raw_campfire_quads, 0, "Wood_10 campfire raw 2D fire billboards must be replaced by 3D flame");
        }

        // #4 + Follow-ups #B & #C: Flash_30 compact invisible platforms become
        // clear optical crystal glass in Modern (hidden in Classic main view,
        // solid in mirror reflections); secret corridor duplicate node 186 stays
        // pure reflection-only; illusory jump-through wall node 122 (Sector 121)
        // is omitted from mirror reflections and gets the glitch chromatic
        // aberration shader in Modern mode.
        {
            let lvl = Level::load(&dir, "flash_30").unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&lvl).unwrap();
            let data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            let glass_platforms: Vec<_> = data
                .draws
                .iter()
                .filter(|d| d.reflection_only && d.diamond_material.is_some())
                .collect();
            assert!(
                glass_platforms.len() >= 24,
                "Flash_30 must assign clear optical glass to all 8 compact mirror platforms (found {} draws)",
                glass_platforms.len()
            );
            for d in &glass_platforms {
                let dm = d.diamond_material.unwrap();
                assert!(
                    matches!(data.materials[dm].crystal(), Some(c) if c.diamond),
                    "Flash_30 platform optical glass material must set CrystalLook.diamond = true"
                );
                assert_eq!(blend_of(&data.materials[dm], &data.textures, true), Blend::Crystal);
            }
            // Secret corridor duplicate `node=186` must stay pure reflection-only (no glass overlap).
            let corridor_proxy: Vec<_> = data.draws.iter().filter(|d| d.node == 186).collect();
            assert!(!corridor_proxy.is_empty(), "Flash_30 reflection-only secret corridor node 186 must exist");
            for d in &corridor_proxy {
                assert!(d.reflection_only && d.diamond_material.is_none());
            }
            // Illusory jump-through wall `node=122` (Sector 121): no_reflection + glitch_wall!
            let fake_wall: Vec<_> = data.draws.iter().filter(|d| d.node == 122).collect();
            assert!(!fake_wall.is_empty(), "Flash_30 illusory jump-through wall node 122 must exist");
            for d in &fake_wall {
                assert!(d.no_reflection, "Flash_30 fake wall node 122 must be tagged no_reflection");
                assert!(
                    data.materials[d.material].glitch_wall,
                    "Flash_30 fake wall node 122 must enable glitch chromatic aberration shader"
                );
            }
            let mirror_draws: Vec<_> = data
                .draws
                .iter()
                .filter(|d| matches!(d.node, 93 | 103 | 120 | 142))
                .collect();
            assert!(!mirror_draws.is_empty(), "Flash_30 Ipo2 mirror floors/walls must be present");
            for d in &mirror_draws {
                let m = &data.materials[d.material];
                assert!(
                    matches!(m.water(), Some(w) if w.portal && w.waves == 0.0),
                    "Flash_30 Ipo2 mirror node {} must use crisp portal mirror water material",
                    d.node
                );
                assert_eq!(blend_of(m, &data.textures, true), Blend::Water);
                assert_eq!(blend_of(m, &data.textures, false), Blend::Water, "Classic mode must also render Flash_30 planar mirrors");
            }
            assert!(data.draws.iter().any(|d| d.plane.is_some()), "Flash_30 must register horizontal planar mirrors");
            // Solid planar mirrors (`portal && waves == 0.0`) must use the opaque depth-writing
            // `fs_solid_mirror` entry point and bypass `edge_mask` / `abs(n_smooth.z) < 0.45`
            // so horizontal floors (`nodes 93, 120, 142`) and walls (`node 103`) never bleed
            // Sector 123's `#000080` clear color through CPA's `blend_weights = 0.3`.
            let water_wgsl = include_str!("water.wgsl");
            assert!(water_wgsl.contains("fn fs_solid_mirror("), "water.wgsl must define opaque fs_solid_mirror entry point");
            let solid_gate = water_wgsl
                .find("material.water2.z > 0.5 && material.water2.x < 0.01")
                .expect("fs_main must gate solid mirrors before edge_mask");
            let edge_mask_pos = water_wgsl.find("let edge_mask = smoothstep").expect("edge_mask in fs_main");
            assert!(solid_gate < edge_mask_pos, "solid mirror dispatch must precede edge_mask discard/fade");
        }
    }

    #[test]
    fn wood50_arena_shadow_frustum_covers_boss_and_enemies() {
        let Ok(dir) = std::env::var("R3_DATA") else { return };
        let level = Level::load(std::path::Path::new(&dir), "wood_50").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
        data.characters = super::super::characters::CharacterSceneData::build(&level, chars, &mut data, &modern, &mut |_| dummy());
        data.environment = super::super::environment::Environment::new(&sectors);
        data.characters.set_lighting(super::super::lighting::Lighting::new(&sectors));

        let rt = data.characters.start();
        let boss_eye = Vec3::new(48.0, 32.0, 18.0);
        let arena_focus = Vec3::new(9.5, -0.8, -3.0);
        let mut vis = super::super::environment::VisibleSectors::default();
        let has_vis = data.environment.visible_sectors_into(boss_eye, Some(arena_focus), &mut vis);
        let mut scratch = super::super::characters::CharacterPoseScratch::default();
        let mut verts = Vec::new();
        let mut draws = Vec::new();
        let mut tess_tris = Vec::new();
        let mut tess_draws = Vec::new();
        let mut tess_out = 0u32;
        data.characters.pose_into_gpu(
            &rt,
            boss_eye,
            Vec3::Z,
            true,
            0.0,
            None,
            has_vis.then_some((&data.environment, &vis)),
            None,
            None,
            &mut scratch,
            &mut verts,
            &mut draws,
            &mut tess_tris,
            &mut tess_draws,
            &mut tess_out,
        );
        draws.extend(tess_draws);

        let mut pts = Vec::new();
        let mut mastercag_casts = false;
        let mut sniper_casters = 0usize;
        for d in &draws {
            let m = &data.materials[d.material];
            let b = blend_of(m, &data.textures, true);
            let tex = m.layers.first().and_then(|l| data.textures.get(l.texture)).map(|t| t.path.as_str()).unwrap_or("");
            let is_caster = (matches!(b, Blend::Opaque | Blend::Cutout) || m.gold().is_some())
                && (d.center.distance(boss_eye) < SHADOW_RANGE || d.center.distance(arena_focus) < SHADOW_FOCUS_RANGE);
            if is_caster {
                if tex.contains("masterportic") {
                    mastercag_casts = true;
                }
                if tex.contains("cagsniper") {
                    sniper_casters += 1;
                }
                for &x in &[d.lo.x, d.hi.x] {
                    for &y in &[d.lo.y, d.hi.y] {
                        for &z in &[d.lo.z, d.hi.z] {
                            pts.push(Vec3::new(x, y, z));
                        }
                    }
                }
            }
        }
        assert!(mastercag_casts, "Master Kaag must cast shadows from Wood_50 boss camera");
        assert!(sniper_casters >= 4, "Arena Hoodlum snipers across Wood_50 must stay inside shadow range from boss camera (got {sniper_casters})");
        let sun = data.characters.sun_at(arena_focus);
        assert!(sun.strength > 0.65, "Wood_50 arena should have strong sun shadow (got {:.2})", sun.strength);
        let fit = shadow::fit(&pts, sun).expect("Wood_50 shadow frustum must fit");
        assert!(fit.uniform.sun[3] < 260.0, "Character shadow depth span should stay tight for precision (got {:.1})", fit.uniform.sun[3]);
    }

    #[test]
    fn intro15_has_no_false_glitch_wall_while_flash30_keeps_illusory_wall() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from) else { return };
        let modern = ModernMaterials::default();
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        let intro = r3_data::level::Level::load(&dir, "intro_15").unwrap();
        let intro_geo = StaticGeometry::read(&intro).unwrap();
        let intro_data = LevelSceneData::build(&intro, &intro_geo, &modern, &mut |_| dummy());
        assert!(
            intro_data.materials.iter().all(|m| !m.glitch_wall),
            "intro_15 must not tag rock/bridge/tower IPOs as chromatic-aberration glitch walls"
        );

        let flash = r3_data::level::Level::load(&dir, "flash_30").unwrap();
        let flash_geo = StaticGeometry::read(&flash).unwrap();
        let flash_data = LevelSceneData::build(&flash, &flash_geo, &modern, &mut |_| dummy());
        assert!(
            flash_data.materials.iter().any(|m| m.glitch_wall),
            "flash_30 must retain its illusory glitch-wall shader material"
        );
    }

    #[test]
    fn wood_10_intro_water_stream_registers_curtain_and_modern_water() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from) else { return };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let level = r3_data::level::Level::load(&dir, "wood_10").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        assert!(data.water_droplet_material.is_some(), "wood_10 must allocate the water droplet / splash material");
        let rayman_leap_pt = Vec3::new(-45.3, 90.0, 26.8);
        let hits_intro_stream = data.water_curtains.iter().any(|c| {
            c.hit_segment(
                rayman_leap_pt - Vec3::new(0.8, 0.8, 0.0),
                rayman_leap_pt + Vec3::new(0.8, 0.8, 0.0),
                Vec3::new(6.0, 6.0, 0.0),
                0.55,
            )
            .is_some()
        });
        assert!(
            hits_intro_stream,
            "wood_10 must hit the intro waterfall curtain triangles around {:?} (curtains: {})",
            rayman_leap_pt,
            data.water_curtains.len()
        );
        // Solid dry canyon floor inside `node=393`'s wide 47×31×57 AABB must NEVER false-trigger a curtain splash!
        let dry_canyon_pt = Vec3::new(-37.1, -99.3, -13.3);
        let false_hit_on_dry_land = data.water_curtains.iter().any(|c| {
            c.hit_segment(
                dry_canyon_pt - Vec3::new(0.8, 0.0, 0.0),
                dry_canyon_pt + Vec3::new(0.8, 0.0, 0.0),
                Vec3::new(8.0, 0.0, 0.0),
                0.48,
            )
            .is_some()
        });
        assert!(
            !false_hit_on_dry_land,
            "wood_10 dry ground at {:?} inside a wide waterfall AABB must not trigger a waterfall splash",
            dry_canyon_pt
        );
        // Globally unique GPU buffer generation IDs must never collide across levels.
        let g1 = next_gpu_buf_gen();
        let g2 = next_gpu_buf_gen();
        assert_ne!(g1, g2, "GPU buffer generation IDs must be globally unique across level loads");
    }

    #[test]
    fn sk8_teensie_highway_rendering_culls_scroll_carriers_lights_rails_and_retains_disco_lights() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from) else { return };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let archives: Vec<_> = ["tex32_1.cnt", "tex32_2.cnt"]
            .into_iter()
            .filter_map(|f| r3_data::cnt::CntArchive::open(dir.join(f)).ok())
            .collect();
        let mut lookup = |path: &str| -> TextureLookup {
            for a in &archives {
                if let Some(entry) = a.entries().iter().find(|e| e.path.eq_ignore_ascii_case(path)) {
                    if let Ok(bytes) = a.read(entry) {
                        if let Ok(tex) = r3_data::gf::decode(&bytes) {
                            return TextureLookup { source: None, images: Some(tex.mips) };
                        }
                    }
                }
            }
            let alpha = if path.to_ascii_lowercase().contains("ptz_sk8_special") { 101 } else { 255 };
            TextureLookup {
                source: None,
                images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, alpha] }]),
            }
        };

        for (name, rail_tex, min_lights) in [
            ("sk8_00", "sk8_wayd2", 12usize),
            ("sk8_10", "sk8_way", 6usize),  // 6 unique far<=80 disco lights (deduplicated across sectors)
            ("sk8_20", "sk8_way", 13usize), // 13 unique far<=80 disco lights (deduplicated across sectors)
        ] {
            let level = r3_data::level::Level::load(&dir, name).unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let data = LevelSceneData::build(&level, &geo, &modern, &mut lookup);

            // 1. `ptz_sk8_special.gf` (`op=8`, max_alpha < 192) must be culled (never rendered as dark navy slabs).
            let special_draws = data.draws.iter().filter(|d| {
                let m = &data.materials[d.material];
                m.layers.first().is_some_and(|l| data.textures[l.texture].path.contains("ptz_sk8_special"))
            }).count();
            assert_eq!(special_draws, 0, "{name}: ptz_sk8_special.gf scroll-carrier slabs must be alpha-test culled");

            // 2. Additive neon rails must emit full-bright [1,1,1] RGB (never 0.01 invisible rails).
            let mut rail_verts = 0usize;
            for d in &data.draws {
                let m = &data.materials[d.material];
                if m.layers.first().is_some_and(|l| data.textures[l.texture].path.contains(rail_tex)) {
                    for v in &data.vertices[d.vertices.start as usize..d.vertices.end as usize] {
                        rail_verts += 1;
                        assert!(
                            v.color[0] >= 0.99 && v.color[1] >= 0.99 && v.color[2] >= 0.99 && v.color[3] >= 0.99,
                            "{name}: additive neon rail {rail_tex} must stay full bright, got {:?}",
                            v.color
                        );
                    }
                }
            }
            assert!(rail_verts > 0, "{name}: expected additive neon rail vertices for {rail_tex}");

            // 3. Wide disco tunnel spherical lights (`far = 44..77`) must be retained.
            let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
            let lights = LevelLights::new(&sectors);
            assert!(
                lights.lights.len() >= min_lights,
                "{name}: expected at least {min_lights} disco lights, got {}",
                lights.lights.len()
            );

            // 4. `sk8_00` 3-layer warp nebula (`node 241`) must emit its 3rd layer (`ptz_galaxy.gf`).
            if name == "sk8_00" {
                let has_galaxy = data.draws.iter().any(|d| {
                    data.materials[d.material]
                        .layers
                        .iter()
                        .any(|l| data.textures[l.texture].path.ends_with("ptz_galaxy.gf"))
                });
                assert!(has_galaxy, "sk8_00 must emit 3rd additive nebula layer ptz_galaxy.gf");
                let has_flower = data.draws.iter().any(|d| {
                    let m = &data.materials[d.material];
                    m.layers.first().is_some_and(|l| data.textures[l.texture].path.contains("sk8_flower1"))
                        && data.vertices[d.vertices.start as usize..d.vertices.end as usize]
                            .iter()
                            .any(|v| v.color[3] >= 0.99)
                });
                assert!(has_flower, "sk8_00 sk8_flower1 additive flowers must render with visible alpha");
            }
        }
    }

    #[test]
    fn wood_11_entry_portal_replaces_flat_sprites_with_volumetric_vortex() {
        let Some(dir) = r3_data::install::guess().and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let level = r3_data::level::Level::load(&dir, "wood_11").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let mut lookup = |_path: &str| TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
        };
        let data = LevelSceneData::build(&level, &geo, &modern, &mut lookup);

        let portal_vortexes: Vec<_> = data.flames.iter().filter(|f| f.palette == 3).collect();
        assert_eq!(portal_vortexes.len(), 1, "wood_11 entry portal must merge into 1 volumetric vortex (got {portal_vortexes:?})");
        let v = portal_vortexes[0];
        assert!(
            (v.center.x - 871.6).abs() < 4.0 && (v.center.y - -423.4).abs() < 4.0,
            "wood_11 volumetric portal must center on the entry dais, got {:?}",
            v.center
        );
        let unreplaced_portal_draws = data
            .draws
            .iter()
            .filter(|d| {
                !d.is_flame
                    && data.materials[d.material].layers.first().is_some_and(|l| {
                        let p = data.textures[l.texture].path.as_str();
                        p.contains("ptz_sparkle") || p.contains("game_shootingstar")
                    })
            })
            .count();
        assert_eq!(unreplaced_portal_draws, 0, "all flat 2D entry portal draws in wood_11 must be flagged is_flame for Modern replacement");
    }

    #[test]
    fn swamp_60_and_82_water_fog_sky_and_submerged_auras() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let mut lookup = |_path: &str| TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        // 1. Swamp_60: `mar_eau.gf` sky cloud ceiling is NOT water, and dead zero-alpha
        // quarter-UV `mar_cocon_light2.gf` node 173 is culled (no floating white rectangles).
        {
            let level = r3_data::level::Level::load(&dir, "swamp_60").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let data = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let node173_draws = data.draws.iter().filter(|d| d.node == 173).count();
            assert_eq!(node173_draws, 0, "swamp_60 node 173 quarter-UV zero-alpha remnant must be skipped");
            for d in &data.draws {
                let m = &data.materials[d.material];
                if m.layers.first().is_some_and(|l| data.textures[l.texture].path == "maraisbego/mar_eau.gf") {
                    assert!(m.water().is_none(), "mar_eau.gf sky cloud ceiling must NOT be classified as water");
                }
            }
        }

        // 2. Swamp_82: `mar_eau.gf` overhead cloud dome is NOT water, outer skirt node 133
        // (`z = -1.26..4.08`) has `plane == None` (never puts dry islands underwater),
        // flat swamp ocean node 134 has `plane_z ≈ -1.44`, and Sector 132 water inherits
        // camera fog (`SectorFogOverride::Inherit`) instead of disabling fog.
        {
            let level = r3_data::level::Level::load(&dir, "swamp_82").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let data = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let mut saw_ocean_plane = false;
            for d in &data.draws {
                let m = &data.materials[d.material];
                if m.layers.first().is_some_and(|l| data.textures[l.texture].path == "maraisbego/mar_eau.gf") {
                    assert!(m.water().is_none(), "swamp_82 mar_eau.gf overhead cloud ceiling must NOT be water");
                }
                if d.sector == Some(132) && m.water().is_some() {
                    assert_eq!(
                        m.sector_fog,
                        SectorFogOverride::Inherit,
                        "swamp_82 Sector 132 water must inherit camera sector fog (never SectorFogOverride::None)"
                    );
                }
                if d.node == 133 {
                    assert!(d.plane.is_none(), "swamp_82 node 133 sloped perimeter skirt must not produce a horizontal water plane");
                }
                if d.node == 134 {
                    let (n, dist) = d.plane.expect("swamp_82 node 134 ocean must produce a flat horizontal water plane");
                    let wz = dist / n[2];
                    assert!((-2.0..=-1.0).contains(&wz), "swamp_82 ocean plane must be near z=-1.44, got {wz}");
                    saw_ocean_plane = true;
                }
            }
            assert!(saw_ocean_plane, "swamp_82 must contain flat water plane node 134");
        }

        // 3. `squares_with_water` splits submerged sprites strictly below the water plane
        // from above-water sprites so submerged gem auras sort behind `Blend::Water`.
        {
            let mat_ptr = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x100);
            let mut mats = HashMap::new();
            mats.insert(mat_ptr, 0usize);
            let water_planes = [([-420.0, -405.0, 445.0, 449.0], -1.44f32)];
            let sprites = vec![
                r3_sim::effects::Sprite {
                    material: Some(mat_ptr),
                    look: r3_sim::effects::TrailLook::Facing,
                    position: Vec3::new(-8.0, -118.0, 5.0),
                    size: 1.0,
                    axes: [Vec3::X, Vec3::Z],
                    color: [1.0; 4],
                    uv: [0.0, 0.0, 1.0, 1.0],
                },
                r3_sim::effects::Sprite {
                    material: Some(mat_ptr),
                    look: r3_sim::effects::TrailLook::Facing,
                    position: Vec3::new(-8.0, -118.0, -8.5),
                    size: 1.0,
                    axes: [Vec3::X, Vec3::Z],
                    color: [1.0; 4],
                    uv: [0.0, 0.0, 1.0, 1.0],
                },
            ];
            let mut verts = Vec::new();
            let mut draws = Vec::new();
            crate::render::effects::squares_with_water(&sprites, &mats, None, &water_planes, Vec3::new(-16.9, -81.0, 4.3), Vec3::X, Vec3::Z, &mut verts, &mut draws);
            assert_eq!(draws.len(), 2, "above-water and submerged gem auras must split into separate draws");
            assert!(draws[0].lo.z > -1.44, "above-water aura draw must stay above water plane");
            assert!(draws[1].hi.z < -1.44, "submerged aura draw must lie strictly below water plane");
        }
    }

    #[test]
    fn moor_60_reflect2_cards_are_additive_and_cobble_is_rough_moss() {
        let Some(dir) = r3_data::install::guess() else { return };
        let modern = ModernMaterials::load(&dir);
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
            source: None,
        };
        let load_scene = |lvl: &str| {
            let level = Level::load(&dir, lvl).unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy())
        };

        // 1. `moor_60`: all `lande/lan_reflect2.gf` lantern reflection cards (`ti_flags & (1<<19)`)
        //    must render additively (never opaque black 2D rectangles) and double-sided.
        let moor60 = load_scene("moor_60");
        let r2_draws: Vec<_> = moor60
            .draws
            .iter()
            .filter(|d| {
                let m = &moor60.materials[d.material];
                m.layers.first().is_some_and(|l| moor60.textures[l.texture].path == "lande/lan_reflect2.gf")
            })
            .collect();
        assert!(!r2_draws.is_empty(), "moor_60 must contain lan_reflect2.gf draws");
        for d in &r2_draws {
            let m = &moor60.materials[d.material];
            assert!(moor60.textures[m.layers[0].texture].light, "lan_reflect2.gf must be flagged as light");
            assert_eq!(blend_of(m, &moor60.textures, true), Blend::Additive, "lan_reflect2.gf must blend additively in Modern mode");
            assert_eq!(blend_of(m, &moor60.textures, false), Blend::Additive, "lan_reflect2.gf must blend additively in Classic mode");
            assert!(!m.cull, "lan_reflect2.gf cards must be double-sided");
        }

        // 2. `moor_60`: mossy cobblestone (`lande/lan_road30.gf` + `lan_reflect1.gf`) must get
        //    3D moss shell material and attenuated rough-stone reflection scale (< 0.30).
        let road_mat = moor60
            .materials
            .iter()
            .find(|m| m.reflective() && m.layers.first().is_some_and(|l| moor60.textures[l.texture].path == "lande/lan_road30.gf"))
            .expect("moor_60 reflective lan_road30.gf material");
        assert!(road_mat.shell().is_some(), "lande/lan_road30.gf should sprout 3D moss shells in green seams");
        assert!(reflection_scale(road_mat, &moor60.textures) <= 0.25, "rough mossy cobblestone must not be mirror-reflective");

        // 3. `swamp_82`: `maraisbego/mar_moon_reflect2.gf` (`ti_flags & (1<<19)`) must also be additive.
        let swamp82 = load_scene("swamp_82");
        let moon_mat = swamp82
            .materials
            .iter()
            .find(|m| m.layers.first().is_some_and(|l| swamp82.textures[l.texture].path == "maraisbego/mar_moon_reflect2.gf"))
            .expect("swamp_82 mar_moon_reflect2.gf material");
        assert_eq!(blend_of(moon_mat, &swamp82.textures, true), Blend::Additive);

        // 4. `swamp_50`: Razoff's polished marble hall (`raz_floor1.gf`) retains full `1.0` reflection scale.
        let swamp50 = load_scene("swamp_50");
        let raz_mat = swamp50
            .materials
            .iter()
            .find(|m| m.reflective() && m.layers.first().is_some_and(|l| swamp50.textures[l.texture].path == "maraisbego/raz_floor1.gf"))
            .expect("swamp_50 reflective raz_floor1.gf material");
        assert_eq!(reflection_scale(raz_mat, &swamp50.textures), 1.0);
    }

    #[test]
    fn swamp_83_boat_lantern_tracks_parent_spo() {
        let Some(dir) = r3_data::install::guess() else { return };
        let modern = ModernMaterials::load(&dir);
        let level = Level::load(&dir, "swamp_83").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let world = r3_sim::World::new(&level, ai, &chars);
        // `FRG_Barque_C` (`node=279`) owns the lantern glow child `node=280`.
        assert!(world.spo_for_node(280).is_some(), "swamp_83 lantern node 280 must map to its parent boat SPO");
        let has_node_280 = scene.static_billboards.iter().any(|b| b.node == 280)
            || scene.flames.iter().any(|f| f.node == Some(280))
            || scene.draws.iter().any(|d| d.node == 280);
        assert!(has_node_280, "swamp_83 lantern node 280 must preserve its NodeId for SPO transform tracking");
    }

    #[test]
    fn mount_50_glacier_ice_and_pinned_snow_deform_boundaries() {
        let Some(dir) = r3_data::install::guess() else { return };
        let modern = ModernMaterials::load(&dir);
        let level = Level::load(&dir, "mount_50").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![200, 220, 240, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());

        // 1. Frozen river & cascade textures (`mo_waterbis.gf`, `mo_icewater3.gf`) use the
        //    custom alpine glacier shader (`glacier == true`), render in the water pass, and
        //    are excluded from liquid `water_surfaces()` so walking on ice never splashes.
        let mut saw_waterbis = false;
        let mut saw_icewater = false;
        for m in &scene.materials {
            let has_waterbis = m.layers.iter().any(|l| scene.textures[l.texture].path == "mountain/mo_waterbis.gf");
            let has_icewater = m.layers.iter().any(|l| scene.textures[l.texture].path == "mountain/mo_icewater3.gf");
            if has_waterbis {
                saw_waterbis = true;
                assert!(m.water().is_some_and(|w| w.glacier), "mo_waterbis.gf must use glacier shader");
                assert_eq!(blend_of(m, &scene.textures, true), Blend::Water);
            }
            if has_icewater {
                saw_icewater = true;
                assert!(m.water().is_some_and(|w| w.glacier), "mo_icewater3.gf must use glacier shader");
                assert_eq!(blend_of(m, &scene.textures, true), Blend::Water);
            }
        }
        assert!(
            saw_waterbis && saw_icewater,
            "mount_50 must contain both mo_waterbis.gf and mo_icewater3.gf (waterbis={saw_waterbis}, icewater={saw_icewater}; water/ice texs={:?})",
            scene
                .textures
                .iter()
                .filter(|t| t.path.contains("water") || t.path.contains("ice"))
                .map(|t| t.path.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            scene.draws.iter().all(|d| !scene.materials[d.material].water().is_some_and(|w| !w.glacier)),
            "mount_50 frozen glacier draws must not be classified as liquid water"
        );

        // 2. Deformable snow (`mo_snoway1.gf`) must pin boundary vertices (`v.wind[3] == 0.0`)
        //    so footsteps/snowballs never tear open orange skybox seams along snow-to-ice edges,
        //    while keeping interior snow deformable (`v.wind[3] == 1.0`).
        let mut pinned_verts = 0usize;
        let mut interior_verts = 0usize;
        for d in &scene.draws {
            let m = &scene.materials[d.material];
            if m.surface().is_some_and(|sf| sf.deform > 0.01)
                && blend_of(m, &scene.textures, true) == Blend::Opaque
                && !m.weighted
            {
                let range = d.modern_vertices.as_ref().unwrap_or(&d.vertices);
                for v in &scene.vertices[range.start as usize..range.end as usize] {
                    if v.wind[3] < 0.01 {
                        pinned_verts += 1;
                    } else if v.wind[3] > 0.99 {
                        interior_verts += 1;
                    }
                }
            }
        }
        assert!(pinned_verts > 100, "mount_50 snow borders must have pinned vertices (got {pinned_verts})");
        assert!(interior_verts > 100, "mount_50 snow interior must remain deformable (got {interior_verts})");
    }

    #[test]
    fn mount_4x_glacier_ice_and_wide_snowball_deform_window() {
        assert!(super::super::deform::FIELD_SPAN >= 96.0, "snow deformation span must cover distant rolling snowballs");
        assert!(super::super::deform::FIELD_TEXELS >= 512, "snow deformation field must be at least 512x512");
        assert!(super::super::deform::MAX_STAMPS >= 32, "snow deformation must support >= 32 concurrent stamps");

        let Some(dir) = r3_data::install::guess() else { return };
        let modern = ModernMaterials::load(&dir);
        let level = Level::load(&dir, "mount_4x").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![200, 220, 240, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());

        let mut saw_icewatertest1 = false;
        for m in &scene.materials {
            if m.layers.iter().any(|l| scene.textures[l.texture].path == "mountain/mo_icewatertest1.gf") {
                saw_icewatertest1 = true;
                assert!(m.water().is_some_and(|w| w.glacier), "mo_icewatertest1.gf must use glacier shader");
                assert_eq!(blend_of(m, &scene.textures, true), Blend::Water);
            }
        }
        assert!(saw_icewatertest1, "mount_4x must contain mountain/mo_icewatertest1.gf");
    }

    #[test]
    fn fact_40_strips_dead_zero_alpha_quarter_uv_lens_halo() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let level = Level::load(&dir, "Fact_40").unwrap();
        let geo = StaticGeometry::read(&level).unwrap();
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        assert!(
            !scene.draws.iter().any(|d| d.node == 332 || d.node == 334),
            "Fact_40 nodes 332/334 dead zero-alpha quarter-UV sfx/lens_ad.gf halos must be stripped"
        );
        // Mixed-part nodes (`272`, `336`) keep only their full-UV triangles.
        let n272_tris: usize = scene.draws.iter().filter(|d| d.node == 272).map(|d| d.vertices.len() / 3).sum();
        let n336_tris: usize = scene.draws.iter().filter(|d| d.node == 336).map(|d| d.vertices.len() / 3).sum();
        assert_eq!(n272_tris, 2, "Fact_40 node 272 must drop its 4 quarter-UV tris and keep its 2 full-UV tris");
        assert_eq!(n336_tris, 2, "Fact_40 node 336 must drop its 2 quarter-UV tris and keep its 2 full-UV tris");
        // Real hanging factory lanterns (`node 200`, `factory/fac_lantern1.gf`) remain intact and get 3D volumetric light cores.
        assert!(
            scene.draws.iter().any(|d| d.node == 200),
            "Fact_40 node 200 factory lanterns must remain visible"
        );
        let warm_bulbs = scene.flames.iter().filter(|f| f.palette == 8).count();
        let red_bulbs = scene.flames.iter().filter(|f| f.palette == 9).count();
        assert!(warm_bulbs >= 9, "Fact_40 must emit warm volumetric bulb glows inside hanging lamps (got {warm_bulbs})");
        assert!(red_bulbs >= 2, "Fact_40 must emit crimson volumetric glows inside red cage lanterns (got {red_bulbs})");
    }

    #[test]
    fn world8_factory_and_tower_10_modern_visual_fixes() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        // Supply a 2×2 alpha-cutout image so `AlphaUse::Cutout` is exercised on `op == 8` barred gates.
        let mut lookup = |path: &str| {
            let rgba = if path.contains("fac_railings2") {
                vec![255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0]
            } else {
                vec![255; 16]
            };
            TextureLookup {
                images: Some(vec![r3_data::gf::Image { width: 2, height: 2, rgba }]),
                source: None,
            }
        };

        // 1. Fact_50 barred gates (`fac_railings2.gf`, `op == 8`) must be double-sided (`cull == false`).
        {
            let level = Level::load(&dir, "Fact_50").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let scene = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let mut saw_gate = false;
            for m in &scene.materials {
                if m.layers.first().is_some_and(|l| scene.textures[l.texture].path.contains("fac_railings2")) {
                    saw_gate = true;
                    assert!(!m.cull, "Fact_50 alpha-cutout barred gates must disable backface culling");
                }
            }
            assert!(saw_gate, "Fact_50 must contain factory/fac_railings2.gf");
        }

        // 2. Fact_55: pouring lava streams (`modern_only`, `double_sided == false`),
        // volumetric 3D smoke plumes (`palette == 6`), and conveyor scroll scaled by 1000 (`dt_ms`).
        {
            let level = Level::load(&dir, "Fact_55").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let scene = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let lava_pours: Vec<_> = scene
                .draws
                .iter()
                .filter(|d| d.modern_only && scene.materials[d.material].water().is_some_and(|w| w.lava))
                .collect();
            assert_eq!(lava_pours.len(), 5, "Fact_55 must emit 5 pouring lava streams");
            let mut max_xs = Vec::new();
            for d in &lava_pours {
                assert!(
                    !d.double_sided && (d.hi[0] - d.lo[0]) > 7.0,
                    "Fact_55 pouring lava stream must be single-sided and start deep inside its pipe (x={:.2}..{:.2})",
                    d.lo[0],
                    d.hi[0]
                );
                assert!(
                    scene.vertices[d.vertices.start as usize..d.vertices.end as usize]
                        .iter()
                        .all(|v| v.position.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite())),
                    "Fact_55 pouring lava stream must contain only finite vertices and normals"
                );
                max_xs.push(d.hi[0]);
            }
            let min_reach = max_xs.iter().copied().fold(f32::INFINITY, f32::min);
            let max_reach = max_xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                max_reach - min_reach > 8.0,
                "Fact_55 pouring streams must vary in exit speed to clear crates underneath (reaches={max_xs:.2?})"
            );
            assert!(
                scene.draws.iter().filter(|d| d.node == 161).all(|d| d.is_flame),
                "Fact_55 legacy flared trumpet cones (node 161) must be hidden in Modern mode"
            );
            let smoke_plumes = scene.flames.iter().filter(|f| f.palette == 6).count();
            assert!(smoke_plumes >= 5, "Fact_55 must replace fac_smoke2 cards with >=5 volumetric smoke plumes (got {smoke_plumes})");
            let max_scroll = scene
                .materials
                .iter()
                .flat_map(|m| m.layers.iter())
                .map(|l| l.scroll[0].abs().max(l.scroll[1].abs()))
                .fold(0.0f32, f32::max);
            assert!(max_scroll > 0.3, "Fact_55 conveyor UV scroll must use dt_ms (*1000) scale (max={max_scroll})");
        }

        // 3. Tower_10: `tow_fire_spritegen.gf` replaced with volumetric turquoise-cyan fire (`palette == 7`),
        // and moving SPO cloth (`node=258`) preserves `ClothPiece::node` for parent attachment.
        {
            let level = Level::load(&dir, "Tower_10").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let scene = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let unreplaced_fire = scene
                .draws
                .iter()
                .filter(|d| {
                    !d.is_flame
                        && !d.initially_hidden
                        && scene.materials[d.material]
                            .layers
                            .first()
                            .is_some_and(|l| scene.textures[l.texture].path.contains("fire_spritegen"))
                })
                .count();
            assert_eq!(unreplaced_fire, 0, "all Tower_10 tow_fire_spritegen draws must be flagged is_flame in Modern");
            let cyan_flames = scene.flames.iter().filter(|f| f.palette == 7).count();
            assert!(cyan_flames >= 40, "Tower_10 must emit volumetric turquoise-cyan hearth & brazier flames (got {cyan_flames})");
            assert!(
                scene.cloths.iter().any(|c| c.node == 258),
                "Tower_10 rotating sail lift cloth must record node=258 so ClothRuntime tracks its moving SPO"
            );
            // Weighted lava channels (`nodes 236, 367, 369`, `tow_waterfx.gf`, `layer0_op == 1`)
            // must strip all-zero `blend_weights[0]` cutout triangles so floating lava triangles
            // never hang over crates or floor pits.
            for &lava_node in &[236usize, 367, 369] {
                let draws: Vec<_> = scene.draws.iter().filter(|d| d.node == lava_node).collect();
                assert!(!draws.is_empty(), "Tower_10 must contain lava node {lava_node}");
                for d in draws {
                    assert_eq!(
                        scene.materials[d.material].layer0_op, 1,
                        "Tower_10 lava node {lava_node} must preserve layer0_op == 1 for weighted border feathering"
                    );
                    let verts = &scene.vertices[d.vertices.start as usize..d.vertices.end as usize];
                    for tri in verts.chunks_exact(3) {
                        assert!(
                            tri.iter().any(|v| v.weights[0] > 0.01),
                            "Tower_10 lava node {lava_node} must not emit all-zero blend-weight floating triangles"
                        );
                    }
                }
            }
        }

        // 4. Tower_40: disappearing Phase 3 spiral platform shells (`sfx/gradiant.*`) and
        //    energy bridge (`sfx/pafgradiant.*`) must route to `Blend::Alpha` + the custom
        //    arcane crystal-dissolve WGSL shader (`shade_arcane_dissolve`).
        {
            let level = Level::load(&dir, "Tower_40").unwrap();
            let geo = StaticGeometry::read(&level).unwrap();
            let scene = LevelSceneData::build(&level, &geo, &modern, &mut lookup);
            let dissolve_mats: Vec<_> = scene
                .materials
                .iter()
                .filter(|m| {
                    m.layers
                        .first()
                        .is_some_and(|l| is_arcane_dissolve_tex(&scene.textures[l.texture].path))
                })
                .collect();
            assert!(!dissolve_mats.is_empty(), "Tower_40 must contain sfx/gradiant & sfx/pafgradiant dissolve materials");
            for m in dissolve_mats {
                assert_eq!(
                    blend_of(m, &scene.textures, true),
                    Blend::Alpha,
                    "Tower_40 arcane dissolve material must blend via Blend::Alpha in Modern mode"
                );
            }
            let level_wgsl = include_str!("level.wgsl");
            assert!(level_wgsl.contains("fn shade_arcane_dissolve("), "level.wgsl must define shade_arcane_dissolve");
            assert!(level_wgsl.contains("fn transient_dynamic_light("), "level.wgsl must define transient_dynamic_light");
        }
    }

    #[test]
    fn reflux_rune_shields_and_lept15_bomb_shockwave_vfx_wiring() {
        let crystal_wgsl = include_str!("crystal.wgsl");
        assert!(crystal_wgsl.contains("fn shade_shockwave("), "crystal.wgsl must define shade_shockwave");
        assert!(crystal_wgsl.contains("fn shade_rune_shield("), "crystal.wgsl must define shade_rune_shield");

        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let modern = ModernMaterials::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../modern").as_path());
        let dummy = || TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 2, height: 2, rgba: vec![255; 16] }]),
            source: None,
        };

        // 1. `Tower_40` (`charact/shield.gf`) and `lept_15` (`charact/shield_l15.gf`):
        //    resolve to `ModernLook::RuneShield`, route to `Blend::Crystal` in Modern
        //    (staying `Blend::Additive` in Classic), and pose with all 4 bone-tagged rings `{0, 1, 2, 3}`.
        for (lvl_name, shield_tex) in [("Tower_40", "charact/shield.gf"), ("lept_15", "charact/shield_l15.gf")] {
            let lvl = Level::load(&dir, lvl_name).unwrap();
            let geo = StaticGeometry::read(&lvl).unwrap();
            let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
            let mut data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            // Find the character & state holding the shield mesh (Reflux's shield may start in
            // an inactive state or alternate object_table until his shield phase activates).
            let is_shield_mesh = |mesh_ptr: Ptr| {
                chars.meshes.get(&mesh_ptr).is_some_and(|m| {
                    m.parts.iter().any(|p| {
                        p.material
                            .and_then(|mp| chars.materials.get(&mp))
                            .is_some_and(|mat| {
                                mat.layers.iter().any(|l| {
                                    r3_data::level::TextureInfo::read(&lvl.memory, l.texture)
                                        .ok()
                                        .is_some_and(|ti| ti.archive_path().eq_ignore_ascii_case(shield_tex))
                                })
                            })
                    })
                })
            };
            let shield_char_info: Vec<_> = chars
                .characters
                .iter()
                .filter_map(|c| {
                    let ot = if c.objects.iter().flatten().any(|o| is_shield_mesh(o.mesh)) {
                        Some(None)
                    } else {
                        c.object_tables
                            .iter()
                            .find(|(_, t)| t.objects.iter().flatten().any(|o| is_shield_mesh(o.mesh)))
                            .map(|(&ptr, _)| Some(ptr))
                    }?;
                    let states: Vec<_> = c.states.keys().copied().collect();
                    Some((c.node, ot, states))
                })
                .collect();
            assert!(!shield_char_info.is_empty(), "{lvl_name} must have a character owning {shield_tex}");

            let char_data = super::super::characters::CharacterSceneData::build(&lvl, chars, &mut data, &modern, &mut |_| dummy());

            // Synthetic boss bubble & shockwave materials are ready on every level.
            let boss_mat = &data.materials[data.boss_bubble_shield_material];
            assert!(boss_mat.bubble().is_some_and(|b| b.world_scale < 0.5 && b.arcane));
            assert_eq!(blend_of(boss_mat, &data.textures, true), Blend::Crystal);
            let sw_mat = &data.materials[data.shockwave_refract_material];
            assert!(sw_mat.shockwave().is_some());
            assert_eq!(blend_of(sw_mat, &data.textures, true), Blend::Crystal);

            let shield_mat = data
                .materials
                .iter()
                .find(|m| m.layers.iter().any(|l| data.textures[l.texture].path == shield_tex))
                .unwrap_or_else(|| panic!("{lvl_name} must contain {shield_tex}"));
            assert!(
                matches!(shield_mat.rune_shield(), Some(rs) if !rs.curtain),
                "{lvl_name} {shield_tex} must resolve to concentric RuneShield"
            );
            assert_eq!(blend_of(shield_mat, &data.textures, true), Blend::Crystal, "{lvl_name} shield must route to Crystal pass in Modern");
            assert_eq!(blend_of(shield_mat, &data.textures, false), Blend::Additive, "{lvl_name} shield must stay Additive in Classic");

            // Pose the shield character across its states and verify all 4 concentric rings (0..=3)
            // are tagged in `uv1.x`, render double-sided, and carry visible non-zero alpha!
            let mut ring_ids = HashSet::new();
            let mut saw_double_sided = false;
            let mut min_alpha = f32::INFINITY;
            for (node, ot, states) in shield_char_info {
                for st in states {
                    let mut rt = char_data.copy_of(node);
                    rt.set(Some(st), 0.0, Mat4::IDENTITY, true, None, &[], None, None, None, ot, None, None);
                    let (verts, draws) = char_data.pose(&[rt], Vec3::new(0.0, -10.0, 2.0), Vec3::Z, true, 0.0);
                    for d in &draws {
                        if data.materials[d.material].rune_shield().is_some() {
                            saw_double_sided |= d.force_double_sided;
                            for v in &verts[d.vertices.start as usize..d.vertices.end as usize] {
                                min_alpha = min_alpha.min(v.color[3]);
                                if v.uv1[1] >= 0.0 {
                                    ring_ids.insert(v.uv1[0].round() as i32);
                                }
                            }
                        }
                    }
                }
            }
            assert!(saw_double_sided, "{lvl_name} rune shield must render double-sided");
            assert!(min_alpha > 0.5, "{lvl_name} rune shield vertices must have visible alpha (got {min_alpha})");
            assert_eq!(
                ring_ids,
                HashSet::from([0, 1, 2, 3]),
                "{lvl_name} {shield_tex} must tag all 4 concentric bone rings in uv1.x (got {ring_ids:?})"
            );

            // In `lept_15`, the legacy flat green bomb SPO (`node=35`: `lep_schok.gf` + `lep_h_shock.gf`)
            // must be flagged `is_cauldron_legacy` so Modern hides it while Classic keeps it intact.
            if lvl_name == "lept_15" {
                let bomb_spo_draws: Vec<_> = data
                    .draws
                    .iter()
                    .filter(|d| {
                        data.materials[d.material].layers.first().is_some_and(|l| {
                            let p = data.textures[l.texture].path.as_str();
                            p == "leptys/lep_schok.gf" || p == "leptys/lep_h_shock.gf"
                        })
                    })
                    .collect();
                assert!(!bomb_spo_draws.is_empty(), "lept_15 must contain legacy bomb SPO draws");
                for d in bomb_spo_draws {
                    assert!(d.is_cauldron_legacy, "lept_15 legacy bomb SPO must hide in Modern mode");
                }
            }
        }

        // 2. `knaar_60`: `sfx/shlid.gf` (concentric mandala) and `knagrott/kna_bouclier.gf` (curtain)
        //    must also resolve to `ModernLook::RuneShield` + `Blend::Crystal`!
        {
            let lvl = Level::load(&dir, "knaar_60").unwrap();
            let geo = StaticGeometry::read(&lvl).unwrap();
            let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
            let mut data = LevelSceneData::build(&lvl, &geo, &modern, &mut |_| dummy());
            let _cd = super::super::characters::CharacterSceneData::build(&lvl, chars, &mut data, &modern, &mut |_| dummy());
            let ai = r3_data::level::ai::Ai::read(&lvl).unwrap();
            for &ptr in &ai.references().visual_materials {
                if let Ok(mat) = r3_data::level::geometry::Material::read(&lvl.memory, ptr) {
                    data.add_material(&lvl, Some(&mat), None, &modern, &mut |_| dummy());
                }
            }
            let has_shlid = data.materials.iter().any(|m| {
                m.layers.iter().any(|l| data.textures[l.texture].path == "sfx/shlid.gf")
                    && matches!(m.rune_shield(), Some(rs) if !rs.curtain)
                    && blend_of(m, &data.textures, true) == Blend::Crystal
            });
            let has_bouclier = data.materials.iter().any(|m| {
                m.layers.iter().any(|l| data.textures[l.texture].path == "knagrott/kna_bouclier.gf")
                    && matches!(m.rune_shield(), Some(rs) if rs.curtain)
                    && blend_of(m, &data.textures, true) == Blend::Crystal
            });
            assert!(has_shlid, "knaar_60 sfx/shlid.gf must resolve to concentric RuneShield");
            assert!(has_bouclier, "knaar_60 knagrott/kna_bouclier.gf must resolve to curtain RuneShield");
        }
    }

    #[test]
    fn gpu_vertex_is_compact_56_bytes_and_round_trips_accurately() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 56);
        assert_eq!(std::mem::offset_of!(GpuVertex, position), 0);
        assert_eq!(std::mem::offset_of!(GpuVertex, color), 12);
        assert_eq!(std::mem::offset_of!(GpuVertex, uv0), 20);
        assert_eq!(std::mem::offset_of!(GpuVertex, uv1), 28);
        assert_eq!(std::mem::offset_of!(GpuVertex, weights), 36);
        assert_eq!(std::mem::offset_of!(GpuVertex, wind), 40);
        assert_eq!(std::mem::offset_of!(GpuVertex, normal), 48);

        let src = Vertex {
            position: [123.45, -678.9, 42.125],
            color: [1.45, 0.5, 0.0, 1.0],
            uv0: [12.34, -56.78],
            uv1: [0.25, 0.75],
            weights: [1.0, 2.25],
            wind: [0.85, -11.5, 0.42, 2.5],
            normal: [0.26726, -0.53452, 0.80178],
        };
        let packed = GpuVertex::from_vertex(&src);
        let rt = packed.to_vertex();
        assert_eq!(rt.position, src.position);
        assert_eq!(rt.uv0, src.uv0);
        assert_eq!(rt.uv1, src.uv1);
        for i in 0..4 {
            assert!((rt.color[i] - src.color[i]).abs() < 2e-3, "color[{i}] mismatch: {} vs {}", rt.color[i], src.color[i]);
            assert!((rt.wind[i] - src.wind[i]).abs() < 2e-2, "wind[{i}] mismatch: {} vs {}", rt.wind[i], src.wind[i]);
        }
        for i in 0..2 {
            assert!((rt.weights[i] - src.weights[i]).abs() < 2e-3);
        }
        for i in 0..3 {
            assert!((rt.normal[i] - src.normal[i]).abs() < 1e-4);
        }
        // NaN and overflow must clamp safely to finite values
        assert_eq!(f32_to_f16(f32::NAN), 0);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7bff);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfbff);
        assert_eq!(f32_to_snorm16(f32::NAN), 0);
    }

    #[test]
    fn water_surface_tris_extracts_liquid_water_triangles_before_vertex_free() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = Level::load(&dir, "intro_10").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let tris = build_water_surface_tris(&data);
        // Simulate LevelScene::upload freeing CPU static vertex RAM right after GPU upload.
        data.vertices = Vec::new();
        assert!(!tris.is_empty(), "intro_10 must retain liquid water surface triangles after freeing static vertices");
        for (&draw_idx, poly) in &tris {
            assert!(!poly.is_empty());
            let mat = &data.materials[data.draws[draw_idx].material];
            let w = mat.water().expect("extracted water_surface_tris must reference water material");
            assert!(!w.lava && !w.glacier, "lava and glacier surfaces must not be included in liquid water_surface_tris");
        }
    }

    #[test]
    fn classic_gem_materials_enable_sphere_mapping() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = Level::load(&dir, "wood_11").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };
        let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        let mut seen = std::collections::HashSet::new();
        for mat in chars.materials.values() {
            let slot = data.add_material(&level, Some(mat), None, &modern, &mut |_| dummy());
            let md = &data.materials[slot];
            let path = data.textures[md.layers[0].texture].path.clone();
            if matches!(
                path.as_str(),
                "sfx/gold_txy_reflect.gf" | "sfx/gold_txy_reflect02.gf" | "sfx/gold_txy_reflect03.gf"
            ) {
                assert!(
                    md.layers[0].sphere_map,
                    "Classic gem material {path} must enable D3D8 camera-space normal sphere mapping"
                );
                assert_eq!(blend_of(md, &data.textures, false), Blend::Opaque, "Classic gem {path} must use Opaque level shader");
                assert_eq!(blend_of(md, &data.textures, true), Blend::Crystal, "Modern gem {path} must use Crystal shader");
                seen.insert(path);
            }
        }
        assert_eq!(seen.len(), 3, "expected yellow, red, and green gem materials in wood_11 (saw {seen:?})");
    }

    #[test]
    fn water_volume_boxes_carve_out_concave_dry_pocket() {
        // L-shaped water covering [0..100, 0..300] U [0..300, 200..300], leaving
        // [100..300, 0..200] completely dry.
        let tris = vec![
            [Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), Vec2::new(100.0, 300.0)],
            [Vec2::new(0.0, 0.0), Vec2::new(100.0, 300.0), Vec2::new(0.0, 300.0)],
            [Vec2::new(100.0, 200.0), Vec2::new(300.0, 200.0), Vec2::new(300.0, 300.0)],
            [Vec2::new(100.0, 200.0), Vec2::new(300.0, 300.0), Vec2::new(100.0, 300.0)],
        ];
        let boxes = build_water_volume_boxes(&tris, Vec2::ZERO, Vec2::splat(300.0));
        assert!(boxes.len() >= 2, "concave L-shaped water must split into multiple tight boxes (got {boxes:?})");
        let covers = |p: Vec2| boxes.iter().any(|&b| p.x >= b[0] && p.x <= b[2] && p.y >= b[1] && p.y <= b[3]);
        assert!(!covers(Vec2::new(200.0, 80.0)), "dry pocket inside L-shaped water AABB must not be covered");
        assert!(covers(Vec2::new(50.0, 50.0)), "west arm of water must be covered");
        assert!(covers(Vec2::new(250.0, 250.0)), "north arm of water must be covered");
        assert!(covers(Vec2::new(100.0, 250.0)), "shared interior seam between water arms must remain covered");
    }

    #[test]
    fn swamp_60_indoor_hallway_has_no_water_volume_or_caustics() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let instance = crate::gpu::create_instance();
        let Ok(adapter) = crate::gpu::request_adapter(&instance, None) else { return };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("swamp60_water_test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: Default::default(),
        })) else {
            return;
        };
        let mut renderer = Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        let load_scene = |name: &str, renderer: &mut Renderer| {
            let level = Level::load(&dir, name).unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
            let chars = r3_data::level::character::Characters::read(&level).unwrap();
            let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
            let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
            let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
            data.environment = crate::render::environment::Environment::new(&sectors);
            data.world = Some(r3_sim::World::new(&level, ai, &chars));
            LevelScene::upload(&device, &queue, renderer, data)
        };

        // 1. Swamp_60: Begoniax's dry wooden hallway must NEVER lie inside any water volume,
        //    while the exterior swamp outside still retains its water volume at z ≈ 0.42.
        let swamp = load_scene("Swamp_60", &mut renderer);
        let eye_hall = Vec3::new(-0.3, -45.5, 3.8);
        let floor_hall = Vec3::new(-0.3, -45.5, 0.0);
        let mut vis = VisibleSectors::default();
        let has_vis = swamp.visible_sectors_into(eye_hall, &mut vis);
        let (vols, n) = swamp.nearby_water_volumes_fast(eye_hall, has_vis.then_some(&vis));
        for &(b, wz) in &vols[..n] {
            let covers_hall = floor_hall.x >= b[0] - 0.5
                && floor_hall.x <= b[2] + 0.5
                && floor_hall.y >= b[1] - 0.5
                && floor_hall.y <= b[3] + 0.5;
            assert!(
                !covers_hall,
                "Begoniax's dry indoor hallway (-0.3, -45.5) must not be covered by exterior water volume {b:?} @ z={wz:.2}"
            );
        }
        assert!(!swamp.is_point_underwater(floor_hall), "Begoniax's hallway floor must not test underwater");

        let ext_eye = Vec3::new(-405.5, 72.5, 4.4);
        let mut ext_vis = VisibleSectors::default();
        let ext_has_vis = swamp.visible_sectors_into(ext_eye, &mut ext_vis);
        let (ext_vols, ext_n) = swamp.nearby_water_volumes_fast(ext_eye, ext_has_vis.then_some(&ext_vis));
        assert!(ext_n > 0, "exterior Swamp_60 swamp water must still supply nearby water volumes");
        assert!(
            ext_vols[..ext_n].iter().any(|&(b, wz)| {
                ext_eye.x >= b[0] && ext_eye.x <= b[2] && ext_eye.y >= b[1] && ext_eye.y <= b[3] && (wz - 0.42).abs() < 1.0
            }),
            "exterior swamp eye (-405.5, 72.5) must still sit over water volume at z≈0.42 (got {:?})",
            &ext_vols[..ext_n]
        );
        assert!(
            swamp.is_point_underwater(Vec3::new(-405.5, 72.5, -1.0)),
            "submerged point beneath exterior Swamp_60 swamp water must still test underwater"
        );
        drop(swamp);

        // 2. moor_19 lake water is decomposed into tight sub-boxes around dry islands
        //    while submerged points beneath the lake still receive underwater caustics.
        let moor = load_scene("moor_19", &mut renderer);
        let moor_submerged = Vec3::new(-150.0, 200.0, -20.0);
        let mut mvis = VisibleSectors::default();
        let m_has_vis = moor.visible_sectors_into(moor_submerged, &mut mvis);
        let (mvols, mn) = moor.nearby_water_volumes_fast(moor_submerged, m_has_vis.then_some(&mvis));
        assert!(
            mn > 0
                && mvols[..mn].iter().any(|&(b, wz)| {
                    moor_submerged.x >= b[0]
                        && moor_submerged.x <= b[2]
                        && moor_submerged.y >= b[1]
                        && moor_submerged.y <= b[3]
                        && moor_submerged.z < wz
                }),
            "moor_19 submerged lakebed must keep an overhead water volume for caustics (got {:?})",
            &mvols[..mn]
        );
        assert!(moor.is_point_underwater(moor_submerged), "moor_19 submerged lakebed must test underwater");
    }

    #[test]
    fn multi_scene_rainy_to_dry_preserves_modern_mode_ao_half_depth_and_dlss() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let instance = crate::gpu::create_instance();
        let Ok(adapter) = crate::gpu::request_adapter(&instance, None) else { return };
        let optional_hdr = crate::gpu::select_hdr_feature(&adapter);
        let Ok((device, queue)) = crate::render::dlss::request_device_with_ngx(
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("multi_scene_test"),
                required_features: optional_hdr,
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                experimental_features: Default::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: Default::default(),
            },
        ) else {
            return;
        };
        let size = (320, 180);
        let fmt = wgpu::TextureFormat::Rgba8Unorm;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("multi_scene target"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut renderer = Renderer::new(&device, fmt);
        renderer.set_dlss_mode(crate::settings::DlssMode::Dlaa);
        let modern = crate::modern::ModernMaterials::load(std::path::Path::new("/nonexistent"));
        let dummy = || TextureLookup {
            source: None,
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![128, 128, 128, 255] }]),
        };

        let load_scene = |name: &str, renderer: &mut Renderer| {
            let level = Level::load(&dir, name).unwrap();
            let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
            let sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap();
            let mut data = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
            data.environment = crate::render::environment::Environment::new(&sectors);
            let mut scene = LevelScene::upload(&device, &queue, renderer, data);
            scene.set_modern(&device, &queue, renderer, true);
            scene
        };
        let render_frames = |renderer: &mut Renderer, scene: &mut LevelScene, cam: &FlyCamera, n: usize| {
            for k in 0..n {
                let mut u = crate::render::CameraUniform {
                    view_proj: cam.view_proj(size.0 as f32 / size.1 as f32).to_cols_array_2d(),
                    eye: [cam.position.x, cam.position.y, cam.position.z, 1.0],
                    time: [k as f32 * 0.05, 0.0, 0.0, 0.0],
                    fog_color: [0.0; 4],
                    fog: [0.0; 4],
                    background: [0.05, 0.07, 0.12, 1.0],
                    clip: [0.0; 4],
                    wind: WindUniform::CALM,
                    water_boxes: [[0.0; 4]; 4],
                    water_zs: [-1.0e9; 4],
                };
                u.set_fog(scene.fog_at(cam.position));
                let wi = crate::render::water::WaterInput { focus: cam.position.truncate(), dt: 1.0 / 60.0, drops: Vec::new() };
                let mut enc = device.create_command_encoder(&Default::default());
                let pre = renderer.draw(
                    &device,
                    &queue,
                    &mut enc,
                    &view,
                    size,
                    scene,
                    &u,
                    &wi,
                    crate::render::post::PostOverrides::default(),
                );
                queue.submit(pre.into_iter().chain([enc.finish()]));
            }
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };

        // Scene 1: Rainy Swamp_60 -> F1 Classic -> F1 Remastered
        let cam_swamp = FlyCamera::new(Vec3::new(-405.5, 72.5, 4.4), 175.0f32.to_radians(), 5.0f32.to_radians());
        let mut s1 = load_scene("Swamp_60", &mut renderer);
        render_frames(&mut renderer, &mut s1, &cam_swamp, 2);
        assert!(s1.modern());
        let hd_gen_rainy_1 = renderer.ao.half_depth_view().expect("AO target must exist after modern draw").1;
        s1.set_modern(&device, &queue, &mut renderer, false);
        render_frames(&mut renderer, &mut s1, &cam_swamp, 1);
        s1.set_modern(&device, &queue, &mut renderer, true);
        render_frames(&mut renderer, &mut s1, &cam_swamp, 2);
        renderer.cancel_era_transition();
        renderer.reset_dlss();
        drop(s1);

        // Scene 2: Dry wood_11 — AO target reallocates for dry rain_gen and must bump half_depth_gen
        // so GodRayPass and FlamePass rebuild their half-depth bind groups instead of reading stale targets.
        let cam_wood = FlyCamera::new(Vec3::new(0.0, 0.0, 5.0), 0.0, 0.0);
        let mut s2 = load_scene("wood_11", &mut renderer);
        render_frames(&mut renderer, &mut s2, &cam_wood, 2);
        assert!(s2.modern(), "wood_11 must stay in Remastered mode after switching from Swamp_60");
        let hd_gen_dry = renderer.ao.half_depth_view().expect("AO target must exist after wood_11 draw").1;
        assert!(
            hd_gen_dry > hd_gen_rainy_1,
            "switching from rainy Swamp_60 to dry wood_11 must bump AoPass half_depth_gen ({hd_gen_rainy_1} -> {hd_gen_dry})"
        );
        renderer.cancel_era_transition();
        renderer.reset_dlss();
        drop(s2);

        // Scene 3: Rainy Swamp_60 again — must bump half_depth_gen again and stay Modern.
        let mut s3 = load_scene("Swamp_60", &mut renderer);
        render_frames(&mut renderer, &mut s3, &cam_swamp, 2);
        assert!(s3.modern(), "reloaded Swamp_60 must remain in Remastered mode");
        let hd_gen_rainy_2 = renderer.ao.half_depth_view().expect("AO target must exist after second Swamp_60 draw").1;
        assert!(
            hd_gen_rainy_2 > hd_gen_dry,
            "switching from dry wood_11 back to rainy Swamp_60 must bump AoPass half_depth_gen ({hd_gen_dry} -> {hd_gen_rainy_2})"
        );
    }
}

/// Extracts compact 2D XY triangles for real horizontal liquid water draws so
/// `LevelScene::water_surface_at` and tight `water_volume_boxes` work accurately
/// after `data.vertices` is freed.
fn build_water_surface_tris(data: &LevelSceneData) -> HashMap<usize, Vec<[Vec2; 3]>> {
    let mut water_surface_tris: HashMap<usize, Vec<[Vec2; 3]>> = HashMap::new();
    for (idx, d) in data.draws.iter().enumerate() {
        if d.is_cauldron_legacy || d.is_flame || d.vertices.is_empty() {
            continue;
        }
        let Some((n, _)) = d.plane else { continue };
        if n[2].abs() <= 0.7 {
            continue;
        }
        let mat = &data.materials[d.material];
        if mat
            .water()
            .is_some_and(|w| !w.lava && !w.glacier && !(w.portal && w.waves < 0.01))
        {
            let end = (d.vertices.end as usize).min(data.vertices.len());
            let start = (d.vertices.start as usize).min(end);
            let tris: Vec<[Vec2; 3]> = data.vertices[start..end]
                .chunks_exact(3)
                .map(|tri| [
                    Vec2::new(tri[0].position[0], tri[0].position[1]),
                    Vec2::new(tri[1].position[0], tri[1].position[1]),
                    Vec2::new(tri[2].position[0], tri[2].position[1]),
                ])
                .collect();
            if !tris.is_empty() {
                water_surface_tris.insert(idx, tris);
            }
        }
    }
    water_surface_tris
}
