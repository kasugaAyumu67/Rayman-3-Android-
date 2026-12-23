//! Load-time procedural geometry refinement for Modern mode.
//!
//! Runs once on the worker thread at the end of [`super::level::LevelSceneData::build`]
//! while keeping Classic 2003 vertices (`DrawData::vertices`) and collision meshes
//! (`r3-sim` / `camera_collision`) 100% untouched, so pressing F1 swaps seamlessly
//! between authentic 2003 polygons and refined modern geometry.
//!
//! Pipeline stages (all crack-free via canonical welded edges):
//! 1. **Crease-aware Curved PN-Triangle smoothing**: Welds vertices across UV,
//!    material, and IPO seams, curving organic/curved silhouettes while keeping
//!    sharp architectural creases and open boundaries sealed.
//! 2. **Adaptive subdivision + heightmap micro-displacement**: Splits large
//!    rock/stone/brick/bark/terrain triangles adaptively and displaces vertices
//!    along welded smooth normals using mean-centered pre-filtered texture
//!    heightmaps + subtle 3D world-space rock noise, tapering cleanly to `0` at
//!    creases, UV/material seams, and open boundaries, then updates normals to
//!    reflect the sculpted 3D relief.
//! 3. **Automatic architectural edge beveling**: Detects hard manifold creases
//!    (`~61°–110°`, e.g. stone masonry, temple blocks, pillars, ledges, wooden
//!    beams) and wraps crease-adjacent triangles with crack-free micro-bevel
//!    strips (`~0.055u` wide) combining subtle convex edge retraction with
//!    continuous 45° chamfer normals so hard corners catch crisp specular rims
//!    while flat interior wall cores keep planar shading.

use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};
use r3_data::level::geometry::Wrap;

use super::level::{blend_of, DrawData, LevelSceneData, MaterialData, SectorFogOverride, TextureSlot, Vertex};
use super::texture::TextureData;
use super::Blend;

/// Spatial quantization scale for global vertex welding (`0.01` game units).
const WELD_SCALE: f32 = 100.0;

/// Dihedral cosine threshold separating smooth curved edges (`>`) from sharp
/// architectural creases (`<=`): `cos(61°) ≈ 0.485`.
pub(crate) const CREASE_COS: f32 = 0.485;

/// Shading-normal crease threshold (`cos(57°) ≈ 0.545`) so curved rocks and
/// cylinders interpolate silky smooth normals while 90° corners never bleed.
const SHADING_CREASE_COS: f32 = 0.545;

/// World-space half-width of automatic architectural micro-bevel strips (~5.5cm).
const BEVEL_STRIP_WIDTH: f32 = 0.055;

/// Maximum physical inward retraction along `-weld_wn` on pure convex architectural
/// corners (~2.4cm) — subtly rounds masonry/beam silhouettes without shifting collision.
const BEVEL_RETRACT_DEPTH: f32 = 0.024;

#[derive(Clone, Copy)]
struct WeldAccum {
    normal_sum: Vec3,
    area_sum: f32,
    first_mat: usize,
    multi_mat: bool,
    touches_boundary: bool,
    decal_pinned: bool,
    convex_creases: u16,
    concave_creases: u16,
    min_edge_len: f32,
}

#[derive(Clone, Copy)]
struct EdgeTopo {
    count: u16,
    first_n: Vec3,
    second_n: Vec3,
    first_opp: Vec3,
    min_dot: f32,
    p_lo: Vec3,
    p_hi: Vec3,
    first_mat: usize,
    uv_lo: Vec2,
    uv_hi: Vec2,
    uv_or_mat_seam: bool,
    max_disp_subdiv: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct EdgePlan {
    pub k: f32,
    pub subdiv: u8,
    pub b_lo_hi: Vec3,
    pub b_hi_lo: Vec3,
    pub p_lo: Vec3,
    pub p_hi: Vec3,
    pub is_crease: bool,
    pub is_convex_crease: bool,
    pub bevel_normal: Vec3,
    pub disp_locked: bool,
}

/// Displacement profile derived automatically from texture path & surface look.
#[derive(Clone, Copy, Debug)]
struct DispSpec {
    /// Peak displacement amplitude in game units on steep/organic faces.
    amplitude: f32,
    /// Target sub-edge length in game units when adaptively subdividing.
    target_edge: f32,
    /// Maximum edge split factor for displacement (`1..=4`).
    max_subdiv: u8,
    /// Blend weight of continuous 3D world-space rock noise (`0.0..=0.4`).
    world_noise: f32,
}

impl DispSpec {
    const NONE: Self = Self { amplitude: 0.0, target_edge: 100.0, max_subdiv: 1, world_noise: 0.0 };
}

/// Pre-filtered, mean-centered grayscale heightfield extracted from a texture mip.
struct HeightMap {
    width: usize,
    height: usize,
    /// Centered values in `[-1.0, 1.0]` (`+1` = protruding stone/bark ridge, `-1` = crevice).
    samples: Vec<f32>,
}

impl HeightMap {
    fn from_texture(tex: &TextureData) -> Option<Self> {
        if tex.width < 4 || tex.height < 4 || tex.mips.is_empty() {
            return None;
        }
        let mut mip_idx = 0usize;
        while mip_idx + 1 < tex.mips.len() {
            let w = (tex.width >> mip_idx).max(1);
            let h = (tex.height >> mip_idx).max(1);
            if w.max(h) <= 128 {
                break;
            }
            mip_idx += 1;
        }
        let w = (tex.width >> mip_idx).max(1) as usize;
        let h = (tex.height >> mip_idx).max(1) as usize;
        let bytes = &tex.mips[mip_idx];
        if bytes.len() < w * h * 4 {
            return None;
        }

        let mut raw = Vec::with_capacity(w * h);
        for px in bytes[..w * h * 4].chunks_exact(4) {
            let luma = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
            raw.push(luma);
        }
        // Separable 3×3 binomial pre-filter `[0.25, 0.5, 0.25]` smooths 1-texel painted noise
        // while preserving mortar seams, stone silhouettes, and symmetry across periodic tiles.
        let mut horiz = vec![0.0f32; w * h];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let xm = if x == 0 { w - 1 } else { x - 1 };
                let xp = if x + 1 == w { 0 } else { x + 1 };
                horiz[row + x] = 0.25 * raw[row + xm] + 0.5 * raw[row + x] + 0.25 * raw[row + xp];
            }
        }
        let mut smooth = vec![0.0f32; w * h];
        let mut sum = 0.0f64;
        for y in 0..h {
            let ym = if y == 0 { h - 1 } else { y - 1 };
            let yp = if y + 1 == h { 0 } else { y + 1 };
            for x in 0..w {
                let v = 0.25 * horiz[ym * w + x] + 0.5 * horiz[y * w + x] + 0.25 * horiz[yp * w + x];
                smooth[y * w + x] = v;
                sum += v as f64;
            }
        }
        let mean = (sum / smooth.len() as f64) as f32;
        let mut var = 0.0f64;
        for &v in &smooth {
            let d = (v - mean) as f64;
            var += d * d;
        }
        let std_dev = ((var / smooth.len() as f64).sqrt() as f32).max(0.08);
        let inv_scale = 1.0 / (std_dev * 2.15);
        let samples: Vec<f32> = smooth.into_iter().map(|v| ((v - mean) * inv_scale).clamp(-1.0, 1.0)).collect();
        Some(Self { width: w, height: h, samples })
    }

    #[inline]
    fn sample(&self, uv: Vec2, wrap: Wrap) -> f32 {
        let wrap_coord = |c: f32, repeat: bool, mirror: bool| -> f32 {
            if mirror {
                let t = c.rem_euclid(2.0);
                if t <= 1.0 { t } else { 2.0 - t }
            } else if repeat {
                c.rem_euclid(1.0)
            } else {
                c.clamp(0.0, 1.0)
            }
        };
        let u = wrap_coord(uv.x, wrap.repeat_u, wrap.mirror_u);
        let v = wrap_coord(uv.y, wrap.repeat_v, wrap.mirror_v);

        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let idx = |x: isize, y: isize| -> usize {
            let cx = if wrap.repeat_u || wrap.mirror_u {
                x.rem_euclid(self.width as isize) as usize
            } else {
                x.clamp(0, self.width as isize - 1) as usize
            };
            let cy = if wrap.repeat_v || wrap.mirror_v {
                y.rem_euclid(self.height as isize) as usize
            } else {
                y.clamp(0, self.height as isize - 1) as usize
            };
            cy * self.width + cx
        };

        let s00 = self.samples[idx(x0, y0)];
        let s10 = self.samples[idx(x0 + 1, y0)];
        let s01 = self.samples[idx(x0, y0 + 1)];
        let s11 = self.samples[idx(x0 + 1, y0 + 1)];
        let top = s00 + (s10 - s00) * tx;
        let bot = s01 + (s11 - s01) * tx;
        top + (bot - top) * ty
    }
}

/// Fast deterministic 3D value noise in `[-1.0, 1.0]` for organic rock/cliff variation.
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393))
        .wrapping_add(iy.wrapping_mul(668_265_263))
        .wrapping_add(iz.wrapping_mul(2_147_483_647_u32 as i32));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    ((n as u32) & 0x00ff_ffff) as f32 * (2.0 / 16_777_215.0) - 1.0
}

fn value_noise3(p: Vec3) -> f32 {
    let f = p.floor();
    let ix = f.x as i32;
    let iy = f.y as i32;
    let iz = f.z as i32;
    let t = p - f;
    let s = t * t * (Vec3::splat(3.0) - t * 2.0);
    let lerp = |a: f32, b: f32, k: f32| a + (b - a) * k;

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = lerp(c000, c100, s.x);
    let x10 = lerp(c010, c110, s.x);
    let x01 = lerp(c001, c101, s.x);
    let x11 = lerp(c011, c111, s.x);
    let y0 = lerp(x00, x10, s.y);
    let y1 = lerp(x01, x11, s.y);
    lerp(y0, y1, s.z)
}

#[inline]
fn fbm_rock3(p: Vec3) -> f32 {
    0.68 * value_noise3(p * 0.55) + 0.32 * value_noise3(p * 1.35 + Vec3::new(13.7, -7.3, 5.1))
}

#[inline]
fn weld_key(p: Vec3) -> [i32; 3] {
    [(p.x * WELD_SCALE).round() as i32, (p.y * WELD_SCALE).round() as i32, (p.z * WELD_SCALE).round() as i32]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn proj_cp(pa: Vec3, na: Vec3, pb: Vec3, k: f32) -> Vec3 {
    (pa * 2.0 + pb - na * (k * (pb - pa).dot(na))) * (1.0 / 3.0)
}

#[inline]
fn is_sky_or_backdrop(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    p.contains("sky")
        || p.contains("ciel")
        || p.contains("nuage")
        || p.contains("cloud")
        || p.contains("fond")
        || p.contains("/sun")
        || p.contains("_sun")
        || p.contains("moon")
        || p.contains("lune")
        || p.contains("etoile")
        || p.contains("star")
}

/// Classifies an opaque material's physical micro-displacement profile purely from
/// its archive texture name and modern surface properties.
fn disp_spec_for(mat: &MaterialData, tex_path: &str) -> DispSpec {
    let p = tex_path.to_ascii_lowercase();
    let file = p.rsplit('/').next().unwrap_or(&p);
    if p.is_empty()
        || file.contains("metal")
        || file.contains("steel")
        || file.contains("chrome")
        || file.contains("sign")
        || file.contains("poster")
        || file.contains("wanted")
        || file.contains("tableau")
        || file.contains("paint")
        || file.contains("carpet")
        || file.contains("tapis")
        || file.contains("cloth")
        || file.contains("mirror")
        || file.contains("vitrail")
        || file.contains("glass")
        || file.contains("door")
        || file.contains("porte")
        || file.contains("fenetre")
        || file.contains("window")
        || file.contains("target")
        || file.contains("cible")
    {
        return DispSpec::NONE;
    }

    if file.contains("glace") || file.contains("ice") {
        // Keep alpine ice cave floors glass-smooth so ice-to-ice and snow-to-ice seams stay flush.
        return DispSpec::NONE;
    }

    if file.contains("rock")
        || file.contains("roc")
        || file.contains("falaise")
        || file.contains("cliff")
        || file.contains("cave")
        || file.contains("grot")
        || file.contains("stone")
        || file.contains("pier")
        || file.contains("brik")
        || file.contains("bric")
        || file.contains("mur")
        || file.contains("wall")
        || file.contains("bark")
        || file.contains("ecorce")
        || file.contains("tronc")
        || file.contains("trunk")
        || file.contains("root")
        || file.contains("racine")
        || file.contains("snow")
        || file.contains("neige")
    {
        return DispSpec { amplitude: 0.14, target_edge: 1.35, max_subdiv: 4, world_noise: 0.24 };
    }

    if file.contains("pave")
        || file.contains("cobble")
        || file.contains("dalle")
        || file.contains("temple")
        || file.contains("ruin")
        || file.contains("terre")
        || file.contains("dirt")
        || file.contains("mud")
        || file.contains("boue")
        || file.contains("sand")
        || file.contains("sable")
        || file.contains("bois")
        || file.contains("plank")
        || file.contains("planche")
        || file.contains("tree")
        || file.contains("arbre")
    {
        return DispSpec { amplitude: 0.095, target_edge: 1.50, max_subdiv: 3, world_noise: 0.16 };
    }

    if mat.shell().is_some()
        || file.contains("grass")
        || file.contains("herbe")
        || file.contains("moss")
        || file.contains("mousse")
        || file.contains("sol")
        || file.contains("ground")
        || file.contains("floor")
        || file.contains("path")
        || file.contains("chemin")
    {
        return DispSpec { amplitude: 0.055, target_edge: 1.80, max_subdiv: 2, world_noise: 0.20 };
    }

    if let Some(sf) = mat.surface() {
        if sf.pom >= 0.022 {
            return DispSpec { amplitude: 0.08, target_edge: 1.50, max_subdiv: 3, world_noise: 0.15 };
        }
    }

    DispSpec::NONE
}

/// Returns whether a static draw is eligible for opaque modern geometry refinement.
fn is_eligible_draw(d: &DrawData, draw_idx: usize, cloth_draws: &HashSet<usize>, materials: &[MaterialData], textures: &[TextureSlot]) -> bool {
    if d.is_flame || d.is_cauldron_legacy || d.modern_only || d.reflection_only || d.modern_vertices.is_some() || d.vertices.len() < 3 {
        return false;
    }
    if cloth_draws.contains(&draw_idx) {
        return false;
    }
    let Some(mat) = materials.get(d.material) else { return false };
    if mat.sector_fog == SectorFogOverride::None || mat.glitch_wall || mat.foliage().is_some() {
        return false;
    }
    if mat.cloth().is_some()
        || mat.water().is_some()
        || mat.crystal().is_some()
        || mat.glass().is_some()
        || mat.bubble().is_some()
        || mat.gold().is_some()
        || mat.cobweb().is_some()
        || mat.liquid_glass().is_some()
        || mat.reflective()
        || mat.additive
        || mat.weighted
    {
        return false;
    }
    if blend_of(mat, textures, true) != Blend::Opaque {
        return false;
    }
    let path = mat
        .layers
        .first()
        .and_then(|l| textures.get(l.texture))
        .map(|t| t.path.as_str())
        .unwrap_or("");
    if is_sky_or_backdrop(path) {
        return false;
    }
    true
}

/// Evaluates the 1D cubic Bezier edge strictly in canonical `(g_lo, g_hi)` order
/// using integer step quantization so two adjacent triangles sharing an edge in
/// opposite directions compute bit-for-bit identical boundary positions.
#[inline]
fn eval_canonical_edge(plan: &EdgePlan, ga: u32, gb: u32, t_ab: f32) -> Vec3 {
    let steps = plan.subdiv.max(1) as u32;
    let idx = (t_ab * steps as f32).round().clamp(0.0, steps as f32) as u32;
    let canon_idx = if ga < gb { idx } else { steps - idx };
    if canon_idx == 0 {
        return plan.p_lo;
    }
    if canon_idx == steps {
        return plan.p_hi;
    }
    let t = canon_idx as f32 / steps as f32;
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    plan.p_lo * (u2 * u) + plan.b_lo_hi * (3.0 * u2 * t) + plan.b_hi_lo * (3.0 * u * t2) + plan.p_hi * (t2 * t)
}

#[inline]
fn eval_canonical_vec2(ga: u32, gb: u32, uva: Vec2, uvb: Vec2, steps: u8, t_ab: f32) -> Vec2 {
    let steps = steps.max(1) as u32;
    let idx = (t_ab * steps as f32).round().clamp(0.0, steps as f32) as u32;
    let (lo, hi, cidx) = if ga < gb { (uva, uvb, idx) } else { (uvb, uva, steps - idx) };
    let t = cidx as f32 / steps as f32;
    lo * (1.0 - t) + hi * t
}

#[inline]
fn eval_canonical_vec3(ga: u32, gb: u32, a: Vec3, b: Vec3, steps: u8, t_ab: f32) -> Vec3 {
    let steps = steps.max(1) as u32;
    let idx = (t_ab * steps as f32).round().clamp(0.0, steps as f32) as u32;
    let (lo, hi, cidx) = if ga < gb { (a, b, idx) } else { (b, a, steps - idx) };
    let t = cidx as f32 / steps as f32;
    lo * (1.0 - t) + hi * t
}

/// Computes canonical edge displacement mask in `(min_g, max_g)` order so adjacent
/// triangles sharing an unlocked edge compute bit-for-bit identical taper masks.
#[inline]
fn eval_canonical_edge_mask(ga: u32, gb: u32, lock_a: bool, lock_b: bool, steps: u8, t_ab: f32) -> f32 {
    let steps = steps.max(1) as u32;
    let idx = (t_ab * steps as f32).round().clamp(0.0, steps as f32) as u32;
    let (l_lo, l_hi, cidx) = if ga < gb { (lock_a, lock_b, idx) } else { (lock_b, lock_a, steps - idx) };
    let t = cidx as f32 / steps as f32;
    let mut m = 1.0f32;
    if l_lo {
        m = m.min(smoothstep(0.0, 0.34, t));
    }
    if l_hi {
        m = m.min(smoothstep(0.0, 0.34, 1.0 - t));
    }
    m
}

struct TriPatch<'a> {
    v: [Vertex; 3],
    /// Outer beveled corner positions (`v[k].position + bevel_shift[g[k]]`).
    p_outer: [Vec3; 3],
    /// Unshifted corner positions (interior flat core sits on the true wall plane).
    p_orig: [Vec3; 3],
    g: [u32; 3],
    sn: [Vec3; 3],
    wn: [Vec3; 3],
    /// Outer corner normals incorporating architectural bevel tilt on crease vertices.
    bevel_corner_n: [Vec3; 3],
    v_locked: [bool; 3],
    e01: EdgePlan,
    e12: EdgePlan,
    e20: EdgePlan,
    b210: Vec3,
    b120: Vec3,
    b021: Vec3,
    b012: Vec3,
    b102: Vec3,
    b201: Vec3,
    b111: Vec3,
    disp: DispSpec,
    heightmap: Option<&'a HeightMap>,
    wrap0: Wrap,
}

impl<'a> TriPatch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        v: [Vertex; 3],
        p_outer: [Vec3; 3],
        g: [u32; 3],
        sn: [Vec3; 3],
        wn: [Vec3; 3],
        bevel_corner_n: [Vec3; 3],
        v_locked: [bool; 3],
        e01: EdgePlan,
        e12: EdgePlan,
        e20: EdgePlan,
        disp: DispSpec,
        heightmap: Option<&'a HeightMap>,
        wrap0: Wrap,
    ) -> Self {
        let p_orig = [Vec3::from(v[0].position), Vec3::from(v[1].position), Vec3::from(v[2].position)];
        let (b210, b120) = if g[0] < g[1] { (e01.b_lo_hi, e01.b_hi_lo) } else { (e01.b_hi_lo, e01.b_lo_hi) };
        let (b021, b012) = if g[1] < g[2] { (e12.b_lo_hi, e12.b_hi_lo) } else { (e12.b_hi_lo, e12.b_lo_hi) };
        let (b102, b201) = if g[2] < g[0] { (e20.b_lo_hi, e20.b_hi_lo) } else { (e20.b_hi_lo, e20.b_lo_hi) };
        let v_mid = (p_outer[0] + p_outer[1] + p_outer[2]) * (1.0 / 3.0);
        let b111 = if e01.k == 0.0 && e12.k == 0.0 && e20.k == 0.0 {
            v_mid
        } else {
            let e_avg = (b210 + b120 + b021 + b012 + b102 + b201) * (1.0 / 6.0);
            e_avg + (e_avg - v_mid) * 0.5
        };
        Self {
            v,
            p_outer,
            p_orig,
            g,
            sn,
            wn,
            bevel_corner_n,
            v_locked,
            e01,
            e12,
            e20,
            b210,
            b120,
            b021,
            b012,
            b102,
            b201,
            b111,
            disp,
            heightmap,
            wrap0,
        }
    }

    /// Idempotent (`min`) displacement mask that tapers cleanly to `0.0` at open
    /// boundaries, hard creases, UV seams, and material transitions while remaining
    /// bit-identical across any unlocked shared edge.
    #[inline]
    fn disp_mask(&self, u: f32, v: f32, w: f32) -> f32 {
        if w == 0.0 {
            return if self.e01.disp_locked {
                0.0
            } else {
                eval_canonical_edge_mask(self.g[0], self.g[1], self.v_locked[0], self.v_locked[1], self.e01.subdiv, v)
            };
        }
        if u == 0.0 {
            return if self.e12.disp_locked {
                0.0
            } else {
                eval_canonical_edge_mask(self.g[1], self.g[2], self.v_locked[1], self.v_locked[2], self.e12.subdiv, w)
            };
        }
        if v == 0.0 {
            return if self.e20.disp_locked {
                0.0
            } else {
                eval_canonical_edge_mask(self.g[2], self.g[0], self.v_locked[2], self.v_locked[0], self.e20.subdiv, u)
            };
        }
        let mut m = 1.0f32;
        if self.e01.disp_locked {
            m = m.min(smoothstep(0.0, 0.34, w));
        }
        if self.e12.disp_locked {
            m = m.min(smoothstep(0.0, 0.34, u));
        }
        if self.e20.disp_locked {
            m = m.min(smoothstep(0.0, 0.34, v));
        }
        if self.v_locked[0] {
            m = m.min(smoothstep(0.0, 0.34, 1.0 - u));
        }
        if self.v_locked[1] {
            m = m.min(smoothstep(0.0, 0.34, 1.0 - v));
        }
        if self.v_locked[2] {
            m = m.min(smoothstep(0.0, 0.34, 1.0 - w));
        }
        m
    }

    /// Computes shading normal at `(u, v, w)`, smoothly transitioning from flat/smooth
    /// interior normals to continuous chamfer normals right along architectural creases.
    #[inline]
    fn sample_normal(&self, u: f32, v: f32, w: f32) -> Vec3 {
        // Exact corners keep canonical corner bevel normal (matches across shared diagonals).
        if w == 0.0 && v == 0.0 {
            return self.bevel_corner_n[0];
        }
        if u == 0.0 && w == 0.0 {
            return self.bevel_corner_n[1];
        }
        if u == 0.0 && v == 0.0 {
            return self.bevel_corner_n[2];
        }
        // On a crease edge itself: use the crease's exact chamfer normal so both
        // adjacent faces share continuous light-catching edge shading.
        if w == 0.0 && self.e01.is_crease {
            let weight = if self.e01.is_convex_crease { 0.88 } else { 0.35 };
            let flat = (self.sn[0] * u + self.sn[1] * v).normalize_or(self.sn[0]);
            return (flat * (1.0 - weight) + self.e01.bevel_normal * weight).normalize_or(flat);
        }
        if u == 0.0 && self.e12.is_crease {
            let weight = if self.e12.is_convex_crease { 0.88 } else { 0.35 };
            let flat = (self.sn[1] * v + self.sn[2] * w).normalize_or(self.sn[1]);
            return (flat * (1.0 - weight) + self.e12.bevel_normal * weight).normalize_or(flat);
        }
        if v == 0.0 && self.e20.is_crease {
            let weight = if self.e20.is_convex_crease { 0.88 } else { 0.35 };
            let flat = (self.sn[2] * w + self.sn[0] * u).normalize_or(self.sn[2]);
            return (flat * (1.0 - weight) + self.e20.bevel_normal * weight).normalize_or(flat);
        }
        // On a non-crease outer edge, interpolate the endpoint bevel corner normals so
        // adjacent triangles across a flat quad diagonal stay 100% shading-continuous.
        if w == 0.0 {
            return (self.bevel_corner_n[0] * u + self.bevel_corner_n[1] * v).normalize_or(self.sn[0]);
        }
        if u == 0.0 {
            return (self.bevel_corner_n[1] * v + self.bevel_corner_n[2] * w).normalize_or(self.sn[1]);
        }
        if v == 0.0 {
            return (self.bevel_corner_n[2] * w + self.bevel_corner_n[0] * u).normalize_or(self.sn[2]);
        }

        // Interior point: flat/smooth shading normal (zero Gouraud bleed on walls!).
        (self.sn[0] * u + self.sn[1] * v + self.sn[2] * w).normalize_or(self.sn[0])
    }

    /// Evaluates vertex attributes, PN-triangle position, architectural beveling,
    /// and optional micro-displacement at barycentric `(u, v, w)` (`u + v + w = 1`).
    fn sample(&self, u: f32, v: f32, w: f32) -> Vertex {
        let uv0_v = [Vec2::from(self.v[0].uv0), Vec2::from(self.v[1].uv0), Vec2::from(self.v[2].uv0)];
        let is_interior = u > 0.0 && v > 0.0 && w > 0.0;
        let (mut pos, uv0_vec, disp_dir) = if w == 0.0 && v == 0.0 {
            (self.p_outer[0], uv0_v[0], self.wn[0])
        } else if u == 0.0 && w == 0.0 {
            (self.p_outer[1], uv0_v[1], self.wn[1])
        } else if u == 0.0 && v == 0.0 {
            (self.p_outer[2], uv0_v[2], self.wn[2])
        } else if w == 0.0 {
            let p = eval_canonical_edge(&self.e01, self.g[0], self.g[1], v);
            let uv = eval_canonical_vec2(self.g[0], self.g[1], uv0_v[0], uv0_v[1], self.e01.subdiv, v);
            let dn = eval_canonical_vec3(self.g[0], self.g[1], self.wn[0], self.wn[1], self.e01.subdiv, v).normalize_or(self.wn[0]);
            (p, uv, dn)
        } else if u == 0.0 {
            let p = eval_canonical_edge(&self.e12, self.g[1], self.g[2], w);
            let uv = eval_canonical_vec2(self.g[1], self.g[2], uv0_v[1], uv0_v[2], self.e12.subdiv, w);
            let dn = eval_canonical_vec3(self.g[1], self.g[2], self.wn[1], self.wn[2], self.e12.subdiv, w).normalize_or(self.wn[1]);
            (p, uv, dn)
        } else if v == 0.0 {
            let p = eval_canonical_edge(&self.e20, self.g[2], self.g[0], u);
            let uv = eval_canonical_vec2(self.g[2], self.g[0], uv0_v[2], uv0_v[0], self.e20.subdiv, u);
            let dn = eval_canonical_vec3(self.g[2], self.g[0], self.wn[2], self.wn[0], self.e20.subdiv, u).normalize_or(self.wn[2]);
            (p, uv, dn)
        } else {
            let u2 = u * u;
            let v2 = v * v;
            let w2 = w * w;
            let p = if self.e01.k == 0.0 && self.e12.k == 0.0 && self.e20.k == 0.0 {
                // Flat architectural face: interior sits cleanly on the original wall plane
                // so the outer beveled perimeter slopes smoothly into a crisp flat face!
                self.p_orig[0] * u + self.p_orig[1] * v + self.p_orig[2] * w
            } else {
                self.p_outer[0] * (u2 * u)
                    + self.p_outer[1] * (v2 * v)
                    + self.p_outer[2] * (w2 * w)
                    + self.b210 * (3.0 * u2 * v)
                    + self.b120 * (3.0 * u * v2)
                    + self.b021 * (3.0 * v2 * w)
                    + self.b012 * (3.0 * v * w2)
                    + self.b102 * (3.0 * w2 * u)
                    + self.b201 * (3.0 * w * u2)
                    + self.b111 * (6.0 * u * v * w)
            };
            let uv = uv0_v[0] * u + uv0_v[1] * v + uv0_v[2] * w;
            let dn = (self.wn[0] * u + self.wn[1] * v + self.wn[2] * w).normalize_or(self.wn[0]);
            (p, uv, dn)
        };

        // Stage 2: Heightmap + 3D world-space micro-displacement along welded normal.
        if self.disp.amplitude > 1e-4 {
            let mask = self.disp_mask(u, v, w);
            if mask > 1e-4 {
                let tex_h = self.heightmap.map_or(0.0, |hm| hm.sample(uv0_vec, self.wrap0));
                let wn_h = if self.disp.world_noise > 0.0 { fbm_rock3(pos) } else { 0.0 };
                let h = tex_h * (1.0 - self.disp.world_noise) + wn_h * self.disp.world_noise;
                let floor_damp = 1.0 - 0.68 * smoothstep(0.65, 0.88, disp_dir.z);
                pos += disp_dir * (h * self.disp.amplitude * mask * floor_damp);
            }
        }

        let n = if is_interior {
            (self.sn[0] * u + self.sn[1] * v + self.sn[2] * w).normalize_or(self.sn[0])
        } else {
            self.sample_normal(u, v, w)
        };
        let color = std::array::from_fn(|k| self.v[0].color[k] * u + self.v[1].color[k] * v + self.v[2].color[k] * w);
        let uv1 = (Vec2::from(self.v[0].uv1) * u + Vec2::from(self.v[1].uv1) * v + Vec2::from(self.v[2].uv1) * w).into();
        let weights = [
            self.v[0].weights[0] * u + self.v[1].weights[0] * v + self.v[2].weights[0] * w,
            self.v[0].weights[1] * u + self.v[1].weights[1] * v + self.v[2].weights[1] * w,
        ];
        Vertex { position: pos.into(), color, uv0: uv0_vec.into(), uv1, weights, wind: [0.0; 4], normal: n.into() }
    }
}

/// Emits a 7-triangle crack-free architectural bevel ring (inner flat core + 3
/// perimeter trapezoids) for an unsubdivided triangle touching at least one hard
/// crease edge. Outer boundary edges remain single segments (zero T-junctions).
fn emit_bevel_ring(patch: &TriPatch<'_>, r_inset: f32, out: &mut Vec<Vertex>) {
    let r = r_inset.clamp(0.025, 0.22);
    let hi = 1.0 - 2.0 * r;
    let outer = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let inner = [[hi, r, r], [r, hi, r], [r, r, hi]];

    let ov = [
        patch.sample(outer[0][0], outer[0][1], outer[0][2]),
        patch.sample(outer[1][0], outer[1][1], outer[1][2]),
        patch.sample(outer[2][0], outer[2][1], outer[2][2]),
    ];
    let iv = [
        patch.sample(inner[0][0], inner[0][1], inner[0][2]),
        patch.sample(inner[1][0], inner[1][1], inner[1][2]),
        patch.sample(inner[2][0], inner[2][1], inner[2][2]),
    ];

    // Inner flat core
    out.push(iv[0]);
    out.push(iv[1]);
    out.push(iv[2]);

    // 3 perimeter bevel trapezoids (2 CCW triangles each, matching outer edges 1-to-1)
    for e in 0..3 {
        let next = (e + 1) % 3;
        out.push(ov[e]);
        out.push(ov[next]);
        out.push(iv[e]);

        out.push(ov[next]);
        out.push(iv[next]);
        out.push(iv[e]);
    }
}

/// Crack-free triangulation of a triangle with arbitrary per-edge segment counts
/// `(s01, s12, s20)` (`>= 1`). Calls `emit(a, b, c)` with barycentric `[u, v, w]`
/// triples in matching counter-clockwise winding order.
pub(crate) fn tessellate_barycentric(s01: u8, s12: u8, s20: u8, mut emit: impl FnMut([f32; 3], [f32; 3], [f32; 3])) {
    let (s0, s1, s2) = (s01.max(1) as usize, s12.max(1) as usize, s20.max(1) as usize);
    let m = s0.max(s1).max(s2);

    if m == 1 {
        emit([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        return;
    }

    if s0 == m && s1 == m && s2 == m {
        let inv = 1.0 / m as f32;
        let pt = |i: usize, j: usize| -> [f32; 3] {
            let k = m - i - j;
            [k as f32 * inv, i as f32 * inv, j as f32 * inv]
        };
        for j in 0..m {
            let row = m - j;
            for i in 0..row {
                let a = pt(i, j);
                let b = pt(i + 1, j);
                let c = pt(i, j + 1);
                emit(a, b, c);
                if i + 1 < row {
                    let d = pt(i + 1, j + 1);
                    emit(b, d, c);
                }
            }
        }
        return;
    }

    if m == 2 {
        let c0 = [1.0, 0.0, 0.0];
        let c1 = [0.0, 1.0, 0.0];
        let c2 = [0.0, 0.0, 1.0];
        let m01 = [0.5, 0.5, 0.0];
        let m12 = [0.0, 0.5, 0.5];
        let m20 = [0.5, 0.0, 0.5];
        match (s0 == 2, s1 == 2, s2 == 2) {
            (true, false, false) => {
                emit(c0, m01, c2);
                emit(m01, c1, c2);
            }
            (false, true, false) => {
                emit(c1, m12, c0);
                emit(m12, c2, c0);
            }
            (false, false, true) => {
                emit(c2, m20, c1);
                emit(m20, c0, c1);
            }
            (true, true, false) => {
                emit(m01, c1, m12);
                emit(c0, m01, m12);
                emit(c0, m12, c2);
            }
            (false, true, true) => {
                emit(m12, c2, m20);
                emit(c1, m12, m20);
                emit(c1, m20, c0);
            }
            (true, false, true) => {
                emit(m20, c0, m01);
                emit(c2, m20, m01);
                emit(c2, m01, c1);
            }
            _ => unreachable!(),
        }
        return;
    }

    let edge_pt = |a: [f32; 3], b: [f32; 3], idx: usize, steps: usize| -> [f32; 3] {
        if idx == 0 {
            a
        } else if idx == steps {
            b
        } else {
            let t = idx as f32 / steps as f32;
            let u = 1.0 - t;
            [a[0] * u + b[0] * t, a[1] * u + b[1] * t, a[2] * u + b[2] * t]
        }
    };
    let c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let counts = [s0, s1, s2];

    if m == 3 {
        let center = [1.0 / 3.0; 3];
        for e in 0..3 {
            let a = c[e];
            let b = c[(e + 1) % 3];
            let steps = counts[e];
            for i in 0..steps {
                emit(edge_pt(a, b, i, steps), edge_pt(a, b, i + 1, steps), center);
            }
        }
        return;
    }

    let r = 1.0 / m as f32;
    let hi = 1.0 - 2.0 * r;
    let inner_c = [[hi, r, r], [r, hi, r], [r, r, hi]];
    let k = m - 2;

    for e in 0..3 {
        let oa = c[e];
        let ob = c[(e + 1) % 3];
        let ia = inner_c[e];
        let ib = inner_c[(e + 1) % 3];
        let steps = counts[e];
        let mut i = 0usize;
        let mut j = 0usize;
        while i < steps || j < k {
            let advance_outer = if i == steps {
                false
            } else if j == k {
                true
            } else {
                (i as f32 + 0.5) / steps as f32 <= (j as f32 + 0.5) / k as f32
            };
            if advance_outer {
                let p0 = edge_pt(oa, ob, i, steps);
                let p1 = edge_pt(oa, ob, i + 1, steps);
                let q0 = edge_pt(ia, ib, j, k);
                emit(p0, p1, q0);
                i += 1;
            } else {
                let p0 = edge_pt(oa, ob, i, steps);
                let q0 = edge_pt(ia, ib, j, k);
                let q1 = edge_pt(ia, ib, j + 1, k);
                emit(p0, q1, q0);
                j += 1;
            }
        }
    }

    let inv_k = 1.0 / k as f32;
    let lerp3 = |u: f32, v: f32, w: f32| -> [f32; 3] {
        [
            inner_c[0][0] * u + inner_c[1][0] * v + inner_c[2][0] * w,
            inner_c[0][1] * u + inner_c[1][1] * v + inner_c[2][1] * w,
            inner_c[0][2] * u + inner_c[1][2] * v + inner_c[2][2] * w,
        ]
    };
    let ipt = |i: usize, j: usize| -> [f32; 3] {
        let rem = k - i - j;
        lerp3(rem as f32 * inv_k, i as f32 * inv_k, j as f32 * inv_k)
    };
    for j in 0..k {
        let row = k - j;
        for i in 0..row {
            let a = ipt(i, j);
            let b = ipt(i + 1, j);
            let d_up = ipt(i, j + 1);
            emit(a, b, d_up);
            if i + 1 < row {
                let d_diag = ipt(i + 1, j + 1);
                emit(b, d_diag, d_up);
            }
        }
    }
}

/// Blends newly displaced sub-triangle geometric normals into `verts` so sculpted
/// ridges and crevices catch direct and point lighting cleanly while keeping hard
/// crease corners and architectural bevel rims intact.
fn refresh_displaced_normals(verts: &mut [Vertex], blend: f32) {
    if verts.len() < 3 || blend <= 0.0 {
        return;
    }
    let mut sum: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(verts.len() / 2);
    for tri in verts.chunks_exact(3) {
        let p0 = Vec3::from(tri[0].position);
        let p1 = Vec3::from(tri[1].position);
        let p2 = Vec3::from(tri[2].position);
        let fn_area = (p1 - p0).cross(p2 - p0);
        if fn_area.length_squared() <= 1e-12 {
            continue;
        }
        for &v in tri {
            let key = weld_key(Vec3::from(v.position));
            *sum.entry(key).or_insert(Vec3::ZERO) += fn_area;
        }
    }
    for tri in verts.chunks_exact_mut(3) {
        let p0 = Vec3::from(tri[0].position);
        let p1 = Vec3::from(tri[1].position);
        let p2 = Vec3::from(tri[2].position);
        let fn_unit = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        if fn_unit.length_squared() < 0.5 {
            continue;
        }
        for v in tri {
            let base_n = Vec3::from(v.normal).normalize_or(fn_unit);
            let key = weld_key(Vec3::from(v.position));
            let geo_n = sum.get(&key).copied().unwrap_or(fn_unit).normalize_or(fn_unit);
            // Preserve intentional chamfer normals on crease rims (where `base_n` already
            // tilts away from `fn_unit` along a 45° architectural bevel).
            if base_n.dot(fn_unit) < 0.88 {
                continue;
            }
            let target_n = if geo_n.dot(base_n) > SHADING_CREASE_COS { geo_n } else { fn_unit };
            let blended = (base_n * (1.0 - blend) + target_n * blend).normalize_or(base_n);
            v.normal = blended.into();
        }
    }
}

/// Builds Modern-mode refined static geometry for `data`, storing per-draw ranges
/// in `DrawData::modern_vertices` while leaving Classic `DrawData::vertices` untouched.
pub fn refine_static_geometry(data: &mut LevelSceneData) {
    let cloth_draws: HashSet<usize> = data
        .draws
        .iter()
        .enumerate()
        .filter(|(_, d)| {
            data.cloths
                .iter()
                .any(|c| c.vertices.start < d.vertices.end && d.vertices.start < c.vertices.end)
        })
        .map(|(i, _)| i)
        .collect();

    let eligible: Vec<usize> = data
        .draws
        .iter()
        .enumerate()
        .filter(|&(i, d)| is_eligible_draw(d, i, &cloth_draws, &data.materials, &data.textures))
        .map(|(i, _)| i)
        .collect();

    if eligible.is_empty() {
        data.modern_triangles = data.triangles;
        return;
    }

    // Pre-classify material displacement specs & build pre-filtered heightmaps once per texture slot.
    let mat_disp: Vec<DispSpec> = data
        .materials
        .iter()
        .map(|m| {
            let path = m
                .layers
                .first()
                .and_then(|l| data.textures.get(l.texture))
                .map(|t| t.path.as_str())
                .unwrap_or("");
            disp_spec_for(m, path)
        })
        .collect();

    let mut heightmaps: HashMap<usize, HeightMap> = HashMap::new();
    for &di in &eligible {
        let mi = data.draws[di].material;
        if mat_disp[mi].amplitude > 0.0 {
            if let Some(layer0) = data.materials[mi].layers.first() {
                let slot = layer0.texture;
                heightmaps.entry(slot).or_insert_with(|| {
                    HeightMap::from_texture(&data.textures[slot].data).unwrap_or(HeightMap {
                        width: 1,
                        height: 1,
                        samples: vec![0.0],
                    })
                });
            }
        }
    }

    // Pass 1: Global spatial welding, incident face list (CSR), and undirected edge topology.
    let est_verts: usize = eligible.iter().map(|&i| data.draws[i].vertices.len()).sum();
    struct DecalTri {
        lo: Vec3,
        hi: Vec3,
        normal: Vec3,
        plane_d: f32,
    }
    const DECAL_CELL: f32 = 4.0;
    let mut decal_tris: Vec<DecalTri> = Vec::new();
    let mut decal_grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for d in &data.draws {
        if d.initially_hidden || d.is_flame || d.is_cauldron_legacy || d.modern_only || d.reflection_only {
            continue;
        }
        let Some(mat) = data.materials.get(d.material) else { continue };
        if mat.sector_fog == SectorFogOverride::None || mat.water().is_some() || mat.reflective() || mat.foliage().is_some() {
            continue;
        }
        let blend = blend_of(mat, &data.textures, true);
        if !matches!(blend, Blend::Additive | Blend::Alpha) {
            continue;
        }
        let ext = Vec3::from(d.hi) - Vec3::from(d.lo);
        if ext.max_element() > 65.0 {
            continue;
        }
        let slice = &data.vertices[d.vertices.start as usize..d.vertices.end as usize];
        for tri in slice.chunks_exact(3) {
            let p0 = Vec3::from(tri[0].position);
            let p1 = Vec3::from(tri[1].position);
            let p2 = Vec3::from(tri[2].position);
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            if n.length_squared() < 0.5 {
                continue;
            }
            let lo = p0.min(p1).min(p2) - Vec3::splat(0.16);
            let hi = p0.max(p1).max(p2) + Vec3::splat(0.16);
            let idx = decal_tris.len();
            decal_tris.push(DecalTri { lo, hi, normal: n, plane_d: n.dot(p0) });
            let c0 = (lo / DECAL_CELL).floor().as_ivec3();
            let c1 = (hi / DECAL_CELL).floor().as_ivec3();
            if (c1.x - c0.x) <= 6 && (c1.y - c0.y) <= 6 && (c1.z - c0.z) <= 6 {
                for gz in c0.z..=c1.z {
                    for gy in c0.y..=c1.y {
                        for gx in c0.x..=c1.x {
                            decal_grid.entry([gx, gy, gz]).or_default().push(idx);
                        }
                    }
                }
            }
        }
    }

    let mut weld_map: HashMap<[i32; 3], u32> = HashMap::with_capacity(est_verts / 2);
    let mut weld_acc: Vec<WeldAccum> = Vec::with_capacity(est_verts / 2);
    let mut weld_face_counts: Vec<u32> = Vec::with_capacity(est_verts / 2);
    let mut edges: HashMap<(u32, u32), EdgeTopo> = HashMap::with_capacity(est_verts / 2);

    struct CachedTri {
        g: [u32; 3],
        fn_area: Vec3,
        fn_unit: Vec3,
        decal_pinned: bool,
    }
    let mut draw_tris: Vec<Vec<CachedTri>> = Vec::with_capacity(eligible.len());

    for &di in &eligible {
        let mi = data.draws[di].material;
        let dspec = mat_disp[mi];
        let range = data.draws[di].vertices.clone();
        let slice = &data.vertices[range.start as usize..range.end as usize];
        let mut tris = Vec::with_capacity(slice.len() / 3);
        for tri in slice.chunks_exact(3) {
            let p0 = Vec3::from(tri[0].position);
            let p1 = Vec3::from(tri[1].position);
            let p2 = Vec3::from(tri[2].position);
            let uv0s = [Vec2::from(tri[0].uv0), Vec2::from(tri[1].uv0), Vec2::from(tri[2].uv0)];
            let fn_area = (p1 - p0).cross(p2 - p0);
            let area2 = fn_area.length();
            let fn_unit = if area2 > 1e-7 { fn_area / area2 } else { Vec3::Z };

            // Pin opaque triangles that sit directly behind a coplanar additive/alpha
            // overlay decal (e.g. `moor_60` `lan_balconad.gf` glowing runes over
            // `lan_balcon01.gf` stone) so displacement/bevels never poke through them.
            let mut tri_decal_pinned = false;
            if area2 > 1e-7 && !decal_grid.is_empty() {
                let tlo = p0.min(p1).min(p2);
                let thi = p0.max(p1).max(p2);
                let c0 = (tlo / DECAL_CELL).floor().as_ivec3();
                let c1 = (thi / DECAL_CELL).floor().as_ivec3();
                'decal_search: for gz in c0.z..=c1.z {
                    for gy in c0.y..=c1.y {
                        for gx in c0.x..=c1.x {
                            if let Some(list) = decal_grid.get(&[gx, gy, gz]) {
                                for &didx in list {
                                    let dt = &decal_tris[didx];
                                    if thi.x < dt.lo.x || tlo.x > dt.hi.x || thi.y < dt.lo.y || tlo.y > dt.hi.y || thi.z < dt.lo.z || tlo.z > dt.hi.z {
                                        continue;
                                    }
                                    if fn_unit.dot(dt.normal).abs() > 0.88 {
                                        let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
                                        if (dt.normal.dot(centroid) - dt.plane_d).abs() < 0.18 {
                                            tri_decal_pinned = true;
                                            break 'decal_search;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut g = [0u32; 3];
            let ps = [p0, p1, p2];
            for k in 0..3 {
                let key = weld_key(ps[k]);
                let id = *weld_map.entry(key).or_insert_with(|| {
                    let next = weld_acc.len() as u32;
                    weld_acc.push(WeldAccum {
                        normal_sum: Vec3::ZERO,
                        area_sum: 0.0,
                        first_mat: mi,
                        multi_mat: false,
                        touches_boundary: false,
                        decal_pinned: false,
                        convex_creases: 0,
                        concave_creases: 0,
                        min_edge_len: f32::INFINITY,
                    });
                    weld_face_counts.push(0);
                    next
                });
                g[k] = id;
                let w = &mut weld_acc[id as usize];
                if w.first_mat != mi {
                    w.multi_mat = true;
                }
                if tri_decal_pinned {
                    w.touches_boundary = true;
                    w.decal_pinned = true;
                }
                if area2 > 1e-7 {
                    w.normal_sum += fn_area;
                    w.area_sum += area2;
                    weld_face_counts[id as usize] += 1;
                }
            }

            if area2 > 1e-7 {
                for &(a, b, opp) in &[(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                    let (ga, gb) = (g[a], g[b]);
                    if ga == gb {
                        continue;
                    }
                    let (ekey, pa, pb, uva, uvb) = if ga < gb {
                        ((ga, gb), ps[a], ps[b], uv0s[a], uv0s[b])
                    } else {
                        ((gb, ga), ps[b], ps[a], uv0s[b], uv0s[a])
                    };
                    let len = (pb - pa).length();
                    weld_acc[ga as usize].min_edge_len = weld_acc[ga as usize].min_edge_len.min(len);
                    weld_acc[gb as usize].min_edge_len = weld_acc[gb as usize].min_edge_len.min(len);
                    let req_disp_subdiv = if !tri_decal_pinned && dspec.amplitude > 0.0 && (0.4..=32.0).contains(&len) {
                        ((len / dspec.target_edge).ceil() as u8).clamp(1, dspec.max_subdiv)
                    } else {
                        1
                    };
                    edges
                        .entry(ekey)
                        .and_modify(|e| {
                            e.count = e.count.saturating_add(1);
                            if e.count == 2 {
                                e.second_n = fn_unit;
                            }
                            e.min_dot = e.min_dot.min(e.first_n.dot(fn_unit).clamp(-1.0, 1.0));
                            if e.first_mat != mi
                                || (e.uv_lo - uva).length_squared() > 1e-4
                                || (e.uv_hi - uvb).length_squared() > 1e-4
                            {
                                e.uv_or_mat_seam = true;
                            }
                            e.max_disp_subdiv = e.max_disp_subdiv.max(req_disp_subdiv);
                        })
                        .or_insert(EdgeTopo {
                            count: 1,
                            first_n: fn_unit,
                            second_n: fn_unit,
                            first_opp: ps[opp],
                            min_dot: 1.0,
                            p_lo: pa,
                            p_hi: pb,
                            first_mat: mi,
                            uv_lo: uva,
                            uv_hi: uvb,
                            uv_or_mat_seam: false,
                            max_disp_subdiv: req_disp_subdiv,
                        });
                }
            }

            tris.push(CachedTri { g, fn_area, fn_unit, decal_pinned: tri_decal_pinned });
        }
        draw_tris.push(tris);
    }

    // Build compact CSR incident face-normal table for crease-aware shading normals.
    let num_welds = weld_acc.len();
    let mut csr_offsets = vec![0u32; num_welds + 1];
    for i in 0..num_welds {
        csr_offsets[i + 1] = csr_offsets[i] + weld_face_counts[i];
    }
    let total_inc = csr_offsets[num_welds] as usize;
    let mut csr_faces = vec![Vec3::ZERO; total_inc];
    let mut csr_cursor = csr_offsets[..num_welds].to_vec();
    for tris in &draw_tris {
        for t in tris {
            if t.fn_area.length_squared() <= 1e-14 {
                continue;
            }
            for &id in &t.g {
                let idx = csr_cursor[id as usize] as usize;
                csr_faces[idx] = t.fn_area;
                csr_cursor[id as usize] += 1;
            }
        }
    }

    let weld_wn: Vec<Vec3> = weld_acc.iter().map(|w| w.normal_sum.normalize_or(Vec3::Z)).collect();
    let weld_coh: Vec<f32> = weld_acc
        .iter()
        .map(|w| if w.area_sum > 1e-7 { (w.normal_sum.length() / w.area_sum).clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let mut weld_disp_locked: Vec<bool> = weld_acc.iter().map(|w| w.multi_mat).collect();

    // Pass 1.5: Classify creases (convex vs concave) and mark boundary vertices so
    // pure convex architectural corners receive canonical crack-free bevel shifts.
    for (&(ga, gb), topo) in &edges {
        let is_boundary = topo.count != 2;
        if is_boundary {
            weld_acc[ga as usize].touches_boundary = true;
            weld_acc[gb as usize].touches_boundary = true;
            continue;
        }
        if topo.min_dot <= CREASE_COS && topo.min_dot >= -0.35 {
            let edge_mid = (topo.p_lo + topo.p_hi) * 0.5;
            let convex = (topo.first_opp - edge_mid).dot(topo.second_n) < -1e-4;
            if convex {
                weld_acc[ga as usize].convex_creases = weld_acc[ga as usize].convex_creases.saturating_add(1);
                weld_acc[gb as usize].convex_creases = weld_acc[gb as usize].convex_creases.saturating_add(1);
            } else {
                weld_acc[ga as usize].concave_creases = weld_acc[ga as usize].concave_creases.saturating_add(1);
                weld_acc[gb as usize].concave_creases = weld_acc[gb as usize].concave_creases.saturating_add(1);
            }
        }
    }

    // Canonical per-weld-group bevel shift: non-zero ONLY on closed manifold pure-convex
    // architectural corners with safe edge lengths (zero cracks, zero folded slivers).
    let weld_bevel_shift: Vec<Vec3> = weld_acc
        .iter()
        .enumerate()
        .map(|(i, w)| {
            if !w.touches_boundary
                && w.convex_creases > 0
                && w.concave_creases == 0
                && w.min_edge_len >= 0.24
                && weld_coh[i] > 0.35
            {
                let d = BEVEL_RETRACT_DEPTH.min(w.min_edge_len * 0.07);
                -weld_wn[i] * d
            } else {
                Vec3::ZERO
            }
        })
        .collect();

    // Pass 2: Deterministic per-edge PN-Triangle curve factor, displacement split, & bevel plan.
    let mut edge_plans: HashMap<(u32, u32), EdgePlan> = HashMap::with_capacity(edges.len());
    for (&(ga, gb), topo) in &edges {
        let len = (topo.p_hi - topo.p_lo).length();
        let is_boundary = topo.count != 2;
        let is_crease = topo.count == 2 && topo.min_dot <= CREASE_COS && topo.min_dot >= -0.35;
        let edge_mid = (topo.p_lo + topo.p_hi) * 0.5;
        let is_convex_crease = is_crease && (topo.first_opp - edge_mid).dot(topo.second_n) < -1e-4;
        let bevel_normal = if is_crease {
            (topo.first_n + topo.second_n).normalize_or(topo.first_n)
        } else {
            topo.first_n
        };
        let edge_decal_pinned = weld_acc[ga as usize].decal_pinned || weld_acc[gb as usize].decal_pinned;
        let both_decal_pinned = weld_acc[ga as usize].decal_pinned && weld_acc[gb as usize].decal_pinned;
        let disp_locked = is_boundary || is_crease || topo.uv_or_mat_seam || edge_decal_pinned;
        if disp_locked {
            weld_disp_locked[ga as usize] = true;
            weld_disp_locked[gb as usize] = true;
        }

        let p_lo = topo.p_lo + weld_bevel_shift[ga as usize];
        let p_hi = topo.p_hi + weld_bevel_shift[gb as usize];
        let can_curve = !is_boundary && !edge_decal_pinned && topo.min_dot > CREASE_COS && topo.min_dot < 0.9985 && (0.08..=45.0).contains(&len);

        let (k, b_lo_hi, b_hi_lo, curve_subdiv) = if can_curve {
            let na = weld_wn[ga as usize];
            let nb = weld_wn[gb as usize];
            let ca = weld_coh[ga as usize];
            let cb = weld_coh[gb as usize];
            let k = smoothstep(0.62, 0.86, ca.min(cb))
                * smoothstep(0.40, 0.72, na.dot(nb))
                * smoothstep(CREASE_COS, 0.66, topo.min_dot)
                * 0.85;
            if k > 0.05 {
                let b_lo_hi = proj_cp(p_lo, na, p_hi, k);
                let b_hi_lo = proj_cp(p_hi, nb, p_lo, k);
                let bez_mid = p_lo * 0.125 + b_lo_hi * 0.375 + b_hi_lo * 0.375 + p_hi * 0.125;
                let chord_mid = (p_lo + p_hi) * 0.5;
                let sagitta = (bez_mid - chord_mid).length();
                if sagitta > 0.015 {
                    let s = if sagitta > 0.075 || (sagitta > 0.032 && len > 2.2) { 3 } else { 2 };
                    (k, b_lo_hi, b_hi_lo, s)
                } else {
                    (0.0, proj_cp(p_lo, na, p_hi, 0.0), proj_cp(p_hi, nb, p_lo, 0.0), 1)
                }
            } else {
                (0.0, (p_lo * 2.0 + p_hi) * (1.0 / 3.0), (p_hi * 2.0 + p_lo) * (1.0 / 3.0), 1)
            }
        } else {
            (0.0, (p_lo * 2.0 + p_hi) * (1.0 / 3.0), (p_hi * 2.0 + p_lo) * (1.0 / 3.0), 1)
        };

        let disp_subdiv = if is_boundary || both_decal_pinned { 1 } else { topo.max_disp_subdiv };
        let subdiv = curve_subdiv.max(disp_subdiv);

        edge_plans.insert(
            (ga, gb),
            EdgePlan {
                k,
                subdiv,
                b_lo_hi,
                b_hi_lo,
                p_lo,
                p_hi,
                is_crease,
                is_convex_crease,
                bevel_normal,
                disp_locked,
            },
        );
    }
    // Free large Pass 1 spatial/edge hash maps before Pass 3 allocates refined geometry.
    drop(weld_map);
    drop(edges);

    let lookup_edge = |ga: u32, gb: u32, pa: Vec3, pb: Vec3| -> EdgePlan {
        let key = if ga < gb { (ga, gb) } else { (gb, ga) };
        edge_plans.get(&key).copied().unwrap_or_else(|| {
            let (p_lo, p_hi) = if ga < gb { (pa, pb) } else { (pb, pa) };
            EdgePlan {
                k: 0.0,
                subdiv: 1,
                b_lo_hi: (p_lo * 2.0 + p_hi) * (1.0 / 3.0),
                b_hi_lo: (p_hi * 2.0 + p_lo) * (1.0 / 3.0),
                p_lo,
                p_hi,
                is_crease: false,
                is_convex_crease: false,
                bevel_normal: Vec3::Z,
                disp_locked: true,
            }
        })
    };

    // Pass 3: Emit refined modern vertices per eligible draw (appended to `data.vertices`).
    let mut refined_out: Vec<Vertex> = Vec::new();
    let mut refined_ranges: Vec<(usize, std::ops::Range<u32>)> = Vec::new();
    let base_vertex_count = data.vertices.len() as u32;

    for (&di, tris) in eligible.iter().zip(&draw_tris) {
        let mi = data.draws[di].material;
        let dspec = mat_disp[mi];
        let layer0 = data.materials[mi].layers.first();
        let wrap0 = layer0.map_or(Wrap { repeat_u: true, repeat_v: true, mirror_u: false, mirror_v: false }, |l| l.wrap);
        let hm = layer0.and_then(|l| heightmaps.get(&l.texture));

        let range = data.draws[di].vertices.clone();
        let src = &data.vertices[range.start as usize..range.end as usize];
        let mut draw_out: Vec<Vertex> = Vec::with_capacity(src.len());
        let mut any_changed = false;
        let mut any_displaced = false;

        for (tri_verts, cached) in src.chunks_exact(3).zip(tris) {
            let v = [tri_verts[0], tri_verts[1], tri_verts[2]];
            let g = cached.g;
            let p_orig = [Vec3::from(v[0].position), Vec3::from(v[1].position), Vec3::from(v[2].position)];
            let p_outer = std::array::from_fn(|k| p_orig[k] + weld_bevel_shift[g[k] as usize]);

            let e01 = lookup_edge(g[0], g[1], p_outer[0], p_outer[1]);
            let e12 = lookup_edge(g[1], g[2], p_outer[1], p_outer[2]);
            let e20 = lookup_edge(g[2], g[0], p_outer[2], p_outer[0]);

            let sn = std::array::from_fn(|k| {
                let id = g[k] as usize;
                let a = csr_offsets[id] as usize;
                let b = csr_offsets[id + 1] as usize;
                let mut acc = Vec3::ZERO;
                for &inc in &csr_faces[a..b] {
                    if inc.normalize_or_zero().dot(cached.fn_unit) > SHADING_CREASE_COS {
                        acc += inc;
                    }
                }
                if acc.length_squared() > 1e-12 {
                    acc.normalize()
                } else {
                    let existing = Vec3::from(v[k].normal);
                    if existing.length_squared() > 0.25 { existing.normalize() } else { cached.fn_unit }
                }
            });
            let wn = [weld_wn[g[0] as usize], weld_wn[g[1] as usize], weld_wn[g[2] as usize]];
            let v_locked = [weld_disp_locked[g[0] as usize], weld_disp_locked[g[1] as usize], weld_disp_locked[g[2] as usize]];

            // Corner bevel normal: tilts toward the welded corner normal ONLY on closed
            // crease corners, staying consistent across shared interior diagonals.
            let bevel_corner_n = std::array::from_fn(|k| {
                let acc = &weld_acc[g[k] as usize];
                if !acc.touches_boundary && acc.convex_creases > 0 {
                    let w = if acc.concave_creases == 0 { 0.72 } else { 0.35 };
                    (sn[k] * (1.0 - w) + wn[k] * w).normalize_or(sn[k])
                } else if !acc.touches_boundary && acc.concave_creases > 0 {
                    (sn[k] * 0.72 + wn[k] * 0.28).normalize_or(sn[k])
                } else {
                    sn[k]
                }
            });

            let has_crease = e01.is_crease || e12.is_crease || e20.is_crease;
            let has_corner_shift =
                weld_bevel_shift[g[0] as usize].length_squared() > 0.0
                    || weld_bevel_shift[g[1] as usize].length_squared() > 0.0
                    || weld_bevel_shift[g[2] as usize].length_squared() > 0.0;

            if e01.subdiv == 1 && e12.subdiv == 1 && e20.subdiv == 1 {
                // Stage 3: Emit a 7-triangle micro-bevel ring on architectural faces
                // bordering a hard crease (when large enough to keep clean aspect ratios).
                let area2 = cached.fn_area.length();
                let max_edge = (p_orig[1] - p_orig[0])
                    .length()
                    .max((p_orig[2] - p_orig[1]).length())
                    .max((p_orig[0] - p_orig[2]).length());
                let min_alt = if max_edge > 1e-4 { area2 / max_edge } else { 0.0 };
                let can_bevel_ring = !cached.decal_pinned && (has_crease || has_corner_shift) && min_alt >= 0.22;

                if can_bevel_ring {
                    any_changed = true;
                    let patch = TriPatch::new(v, p_outer, g, sn, wn, bevel_corner_n, v_locked, e01, e12, e20, DispSpec::NONE, None, wrap0);
                    let r_inset = (BEVEL_STRIP_WIDTH / min_alt).clamp(0.03, 0.20);
                    emit_bevel_ring(&patch, r_inset, &mut draw_out);
                } else {
                    for k in 0..3 {
                        let mut vk = v[k];
                        vk.position = p_outer[k].into();
                        let old_n = Vec3::from(vk.normal);
                        if old_n.length_squared() < 0.25 || old_n.dot(bevel_corner_n[k]) < 0.995 || has_corner_shift {
                            any_changed = true;
                        }
                        vk.normal = bevel_corner_n[k].into();
                        draw_out.push(vk);
                    }
                }
                continue;
            }

            let tri_dspec = if cached.decal_pinned { DispSpec::NONE } else { dspec };
            any_changed = true;
            if tri_dspec.amplitude > 1e-4 {
                any_displaced = true;
            }
            let patch = TriPatch::new(v, p_outer, g, sn, wn, bevel_corner_n, v_locked, e01, e12, e20, tri_dspec, hm, wrap0);
            tessellate_barycentric(e01.subdiv, e12.subdiv, e20.subdiv, |ba, bb, bc| {
                draw_out.push(patch.sample(ba[0], ba[1], ba[2]));
                draw_out.push(patch.sample(bb[0], bb[1], bb[2]));
                draw_out.push(patch.sample(bc[0], bc[1], bc[2]));
            });
        }

        if any_displaced {
            refresh_displaced_normals(&mut draw_out, 0.78);
        }

        if any_changed && !draw_out.is_empty() {
            let start = base_vertex_count + refined_out.len() as u32;
            refined_out.extend_from_slice(&draw_out);
            let end = base_vertex_count + refined_out.len() as u32;
            refined_ranges.push((di, start..end));
        }
    }

    // Drop temporary topology/heightmap tables before extending `data.vertices` to lower peak RSS.
    drop(edge_plans);
    drop(draw_tris);
    drop(csr_faces);
    drop(csr_offsets);
    drop(heightmaps);
    drop(weld_acc);

    data.vertices.extend_from_slice(&refined_out);
    for (di, range) in refined_ranges {
        data.draws[di].modern_vertices = Some(range);
    }

    let mut modern_tris = 0usize;
    for d in &data.draws {
        if d.is_flame || d.is_cauldron_legacy {
            continue;
        }
        let range = d.modern_vertices.as_ref().unwrap_or(&d.vertices);
        modern_tris += range.len() / 3;
    }
    data.modern_triangles = modern_tris.max(data.triangles);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barycentric_tessellation_preserves_area_winding_and_edge_counts() {
        let p0 = Vec2::new(0.0, 0.0);
        let p1 = Vec2::new(1.0, 0.0);
        let p2 = Vec2::new(0.3, 0.9);
        let orig_area2 = (p1 - p0).perp_dot(p2 - p0);
        assert!(orig_area2 > 0.0);

        for s0 in 1..=6u8 {
            for s1 in 1..=6u8 {
                for s2 in 1..=6u8 {
                    let mut sum_area2 = 0.0f32;
                    let mut e0_segs = 0usize;
                    let mut e1_segs = 0usize;
                    let mut e2_segs = 0usize;
                    let mut tri_count = 0usize;
                    tessellate_barycentric(s0, s1, s2, |a, b, c| {
                        tri_count += 1;
                        let to_xy = |w: [f32; 3]| p0 * w[0] + p1 * w[1] + p2 * w[2];
                        let (pa, pb, pc) = (to_xy(a), to_xy(b), to_xy(c));
                        let area2 = (pb - pa).perp_dot(pc - pa);
                        assert!(area2 > 1e-6, "degenerate or flipped sub-tri for ({s0},{s1},{s2}): area2={area2}");
                        sum_area2 += area2;
                        for (u, v) in [(a, b), (b, c), (c, a)] {
                            if u[2] == 0.0 && v[2] == 0.0 {
                                e0_segs += 1;
                            }
                            if u[0] == 0.0 && v[0] == 0.0 {
                                e1_segs += 1;
                            }
                            if u[1] == 0.0 && v[1] == 0.0 {
                                e2_segs += 1;
                            }
                        }
                    });
                    assert!(tri_count >= 1);
                    assert!(
                        (sum_area2 - orig_area2).abs() < 1e-4,
                        "area mismatch for ({s0},{s1},{s2}): got {sum_area2}, expected {orig_area2}"
                    );
                    assert_eq!(e0_segs, s0 as usize, "edge 01 split mismatch for ({s0},{s1},{s2})");
                    assert_eq!(e1_segs, s1 as usize, "edge 12 split mismatch for ({s0},{s1},{s2})");
                    assert_eq!(e2_segs, s2 as usize, "edge 20 split mismatch for ({s0},{s1},{s2})");
                }
            }
        }
    }

    #[test]
    fn canonical_edge_evaluation_is_bit_exact_for_reversed_neighbors() {
        let plan = EdgePlan {
            k: 0.75,
            subdiv: 3,
            p_lo: Vec3::new(1.25, -3.4, 2.1),
            p_hi: Vec3::new(4.75, 0.8, 3.6),
            b_lo_hi: Vec3::new(2.3, -2.1, 2.9),
            b_hi_lo: Vec3::new(3.6, -0.4, 3.5),
            is_crease: false,
            is_convex_crease: false,
            bevel_normal: Vec3::Z,
            disp_locked: false,
        };
        for i in 0..=3 {
            let t = i as f32 / 3.0;
            let fwd = eval_canonical_edge(&plan, 10, 42, t);
            let rev = eval_canonical_edge(&plan, 42, 10, 1.0 - t);
            assert_eq!(fwd.to_array().map(f32::to_bits), rev.to_array().map(f32::to_bits));
            let mf = eval_canonical_edge_mask(10, 42, true, false, 3, t);
            let mr = eval_canonical_edge_mask(42, 10, false, true, 3, 1.0 - t);
            assert_eq!(mf.to_bits(), mr.to_bits());
        }
    }

    #[test]
    fn heightmap_is_mean_centered_and_bilinear_continuous() {
        let mut rgba = Vec::with_capacity(8 * 8 * 4);
        for _y in 0..8 {
            for x in 0..8 {
                let v = if x < 4 { 40u8 } else { 220u8 };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let tex = TextureData {
            format: egui_wgpu::wgpu::TextureFormat::Rgba8Unorm,
            width: 8,
            height: 8,
            mips: vec![rgba],
            alpha: super::super::texture::AlphaUse::None,
            max_alpha: 255,
        };
        let hm = HeightMap::from_texture(&tex).expect("heightmap must build");
        let wrap = Wrap { repeat_u: true, repeat_v: true, mirror_u: false, mirror_v: false };
        let dark = hm.sample(Vec2::new(0.25, 0.5), wrap);
        let bright = hm.sample(Vec2::new(0.75, 0.5), wrap);
        assert!(dark < -0.2, "dark mortar should indent inward, got {dark}");
        assert!(bright > 0.2, "bright stone should protrude outward, got {bright}");
        assert!((dark + bright).abs() < 1e-4, "symmetric heightmap must be mean-centered");
    }

    #[test]
    fn bevel_ring_preserves_outer_edges_and_flat_core_normals() {
        let mk_v = |p: [f32; 3]| Vertex {
            position: p,
            color: [1.0; 4],
            uv0: [0.0; 2],
            uv1: [0.0; 2],
            weights: [1.0; 2],
            wind: [0.0; 4],
            normal: [0.0, 0.0, 1.0],
        };
        let v = [mk_v([0.0, 0.0, 0.0]), mk_v([2.0, 0.0, 0.0]), mk_v([0.0, 2.0, 0.0])];
        let p_outer = [Vec3::new(0.02, 0.02, -0.02), Vec3::new(1.98, 0.02, -0.02), Vec3::new(0.02, 1.98, -0.02)];
        let crease_n = Vec3::new(0.0, -1.0, 1.0).normalize();
        let e_crease = EdgePlan {
            k: 0.0,
            subdiv: 1,
            p_lo: p_outer[0],
            p_hi: p_outer[1],
            b_lo_hi: (p_outer[0] * 2.0 + p_outer[1]) / 3.0,
            b_hi_lo: (p_outer[1] * 2.0 + p_outer[0]) / 3.0,
            is_crease: true,
            is_convex_crease: true,
            bevel_normal: crease_n,
            disp_locked: true,
        };
        let e_flat = EdgePlan { is_crease: false, is_convex_crease: false, ..e_crease };
        let corner_n = Vec3::new(-0.3, -0.3, 0.9).normalize();
        let patch = TriPatch::new(
            v,
            p_outer,
            [0, 1, 2],
            [Vec3::Z; 3],
            [corner_n; 3],
            [corner_n; 3],
            [true; 3],
            e_crease,
            e_flat,
            e_flat,
            DispSpec::NONE,
            None,
            Wrap { repeat_u: true, repeat_v: true, mirror_u: false, mirror_v: false },
        );
        let mut out = Vec::new();
        emit_bevel_ring(&patch, 0.08, &mut out);
        assert_eq!(out.len(), 7 * 3, "bevel ring must emit exactly 7 triangles (1 core + 6 bevel strip tris)");
        // Inner core (first 3 vertices) must lie on z == 0 plane with pure Z normal.
        for iv in &out[..3] {
            assert!(iv.position[2].abs() < 1e-5, "inner core must remain on unshifted wall plane, got z={}", iv.position[2]);
            assert!((iv.normal[2] - 1.0).abs() < 1e-5, "inner core must keep crisp flat wall normal");
        }
        // Every emitted sub-triangle must have positive +Z winding.
        for tri in out.chunks_exact(3) {
            let n = (Vec3::from(tri[1].position) - Vec3::from(tri[0].position))
                .cross(Vec3::from(tri[2].position) - Vec3::from(tri[0].position));
            assert!(n.z > 1e-4, "bevel ring sub-triangle must preserve CCW winding, got n={n:?}");
        }
    }

    #[test]
    fn moor_60_coplanar_glow_decals_pin_host_stone_without_zfighting() {
        let Some(dir) = r3_data::install::guess() else { return };
        let level = r3_data::level::Level::load(&dir, "moor_60").unwrap();
        let geo = r3_data::level::geometry::StaticGeometry::read(&level).unwrap();
        let modern = crate::modern::ModernMaterials::load(&dir);
        let dummy = || crate::render::level::TextureLookup {
            images: Some(vec![r3_data::gf::Image { width: 1, height: 1, rgba: vec![255, 255, 255, 255] }]),
            source: None,
        };
        let scene = LevelSceneData::build(&level, &geo, &modern, &mut |_| dummy());
        // Node 458/459's glowing cyan rune overlay (`lande/lan_balconad.gf`, Blend::Additive)
        // sits coplanar on `lande/lan_balcon01.gf`: verify that refined modern vertices on
        // the host stone behind the decal stay strictly flat on the decal's plane (< 1e-3u)
        // instead of displacing outward through the glow.
        let decal_draw = scene
            .draws
            .iter()
            .find(|d| d.node == 458 && scene.materials[d.material].layers.first().is_some_and(|l| scene.textures[l.texture].path == "lande/lan_balconad.gf"))
            .expect("node 458 lan_balconad.gf glow decal");
        let host_draw = scene
            .draws
            .iter()
            .find(|d| d.node == 458 && scene.materials[d.material].layers.first().is_some_and(|l| scene.textures[l.texture].path == "lande/lan_balcon01.gf"))
            .expect("node 458 lan_balcon01.gf stone host");
        let d_verts = &scene.vertices[decal_draw.vertices.start as usize..decal_draw.vertices.end as usize];
        let o_verts = &scene.vertices[host_draw.vertices.start as usize..host_draw.vertices.end as usize];
        let h_range = host_draw.modern_vertices.as_ref().unwrap_or(&host_draw.vertices);
        let h_verts = &scene.vertices[h_range.start as usize..h_range.end as usize];
        let mut checked = 0usize;
        for dtri in d_verts.chunks_exact(3) {
            let dp0 = Vec3::from(dtri[0].position);
            let dn = (Vec3::from(dtri[1].position) - dp0).cross(Vec3::from(dtri[2].position) - dp0).normalize_or_zero();
            if dn.length_squared() < 0.5 {
                continue;
            }
            let dlo = dp0.min(Vec3::from(dtri[1].position)).min(Vec3::from(dtri[2].position)) - Vec3::splat(0.05);
            let dhi = dp0.max(Vec3::from(dtri[1].position)).max(Vec3::from(dtri[2].position)) + Vec3::splat(0.05);
            // Measure max original protrusion of host triangles matching the same face (same normal sign)
            let mut orig_max = f32::NEG_INFINITY;
            for otri in o_verts.chunks_exact(3) {
                let op = [Vec3::from(otri[0].position), Vec3::from(otri[1].position), Vec3::from(otri[2].position)];
                let oc = (op[0] + op[1] + op[2]) * (1.0 / 3.0);
                if oc.cmplt(dlo).any() || oc.cmpgt(dhi).any() {
                    continue;
                }
                let on = (op[1] - op[0]).cross(op[2] - op[0]).normalize_or_zero();
                if on.dot(dn) > 0.95 && (dn.dot(oc) - dn.dot(dp0)).abs() < 0.10 {
                    for p in op {
                        orig_max = orig_max.max(dn.dot(p - dp0));
                    }
                }
            }
            if orig_max == f32::NEG_INFINITY {
                continue;
            }
            for htri in h_verts.chunks_exact(3) {
                let hp = [Vec3::from(htri[0].position), Vec3::from(htri[1].position), Vec3::from(htri[2].position)];
                let hc = (hp[0] + hp[1] + hp[2]) * (1.0 / 3.0);
                if hc.cmplt(dlo).any() || hc.cmpgt(dhi).any() {
                    continue;
                }
                let hn = (hp[1] - hp[0]).cross(hp[2] - hp[0]).normalize_or_zero();
                if hn.dot(dn) > 0.95 && (dn.dot(hc) - dn.dot(dp0)).abs() < 0.10 {
                    // Refined host stone behind the decal must not displace outward past original plane.
                    for p in hp {
                        let signed = dn.dot(p - dp0);
                        assert!(
                            signed <= orig_max + 0.002,
                            "host stone vertex behind lan_balconad.gf protruded +{signed:.4}u (orig_max={orig_max:.4}u)"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "expected to verify coplanar host stone triangles behind node 458 lan_balconad.gf");
    }
}
