//! Bespoke high-poly procedural gemstone cuts for collectible gems in Modern mode.
//!
//! Each collectible gem tier receives a distinct, watertight, outward-wound
//! lapidary cut fitted to its original CPA mesh bounding box while Classic 2003
//! mode continues rendering the exact original 2003 meshes:
//!
//! - [`GemCut::EmeraldStep`] (`sfx/gold_txy_reflect03.gf`, Green): rectangular
//!   chamfered sapphire/emerald step-cut with multi-tiered crown & pavilion
//!   bevels, scissor-chevron side facets, corner kite cuts, and a crisp
//!   vertical pavilion keel.
//! - [`GemCut::RubyBrilliant`] (`sfx/gold_txy_reflect02.gf`, Red): royal
//!   antique-cushion mixed-brilliant ruby cut with octagonal table, micro
//!   table chamfer, star facets, crown bezel kites, 16-facet girdle, staggered
//!   double-tier pavilion kites, and faceted culet.
//! - [`GemCut::SolarRadiant`] (`sfx/gold_txy_reflect.gf`, Yellow): elongated
//!   celestial sunburst marquise cut with sculpted double-pointed silhouette,
//!   interlocking radial star-crown chevron facets, beveled perimeter girdle,
//!   and clear marquise window tables.

use std::f32::consts::TAU;

use glam::Vec3;

/// Distinct jewelry cut assigned per gem reflection texture in Modern mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemCut {
    /// Green gem (`sfx/gold_txy_reflect03.gf`): rectangular sapphire/emerald
    /// step-cut with beveled corners and scissor/kite cuts.
    EmeraldStep,
    /// Red gem (`sfx/gold_txy_reflect02.gf`): royal cushion mixed-brilliant ruby.
    RubyBrilliant,
    /// Yellow gem (`sfx/gold_txy_reflect.gf`): celestial sunburst marquise citrine.
    SolarRadiant,
}

impl GemCut {
    /// Selects the bespoke procedural cut for a gem reflection texture path, if any.
    pub fn for_texture(path: &str) -> Option<Self> {
        match path {
            "sfx/gold_txy_reflect.gf" => Some(Self::SolarRadiant),
            "sfx/gold_txy_reflect02.gf" => Some(Self::RubyBrilliant),
            "sfx/gold_txy_reflect03.gf" => Some(Self::EmeraldStep),
            _ => None,
        }
    }
}

/// Output buffers matching `CharacterMesh`'s procedural mesh replacement format.
pub type GemMeshData = (Vec<Vec3>, Vec<Vec3>, Vec<(u16, [f32; 2], [f32; 2])>);

/// Builds a high-poly, watertight, outward-wound faceted gemstone mesh fitted
/// cleanly to the original mesh bounding box `(lo, hi)`.
pub fn build_gem_mesh(cut: GemCut, lo: Vec3, hi: Vec3) -> GemMeshData {
    let center = (lo + hi) * 0.5;
    let raw_radii = ((hi - lo) * 0.5).max(Vec3::splat(0.05));
    let mut b = GemBuilder::default();
    let radii = match cut {
        GemCut::EmeraldStep => {
            build_emerald_step(&mut b);
            // Keep authentic rectangular emerald/sapphire depth (~58% of width)
            // so stepped crown & pavilion bevels refract cleanly from all angles.
            Vec3::new(raw_radii.x, raw_radii.y.max(raw_radii.x * 0.58), raw_radii.z)
        }
        GemCut::RubyBrilliant => {
            build_ruby_brilliant(&mut b);
            // Authentic Burmese ruby depth (~64% of diameter) for a deep sparkling pavilion.
            let horiz = raw_radii.x.max(raw_radii.y);
            Vec3::new(raw_radii.x, raw_radii.y, raw_radii.z.max(horiz * 0.64))
        }
        GemCut::SolarRadiant => {
            build_solar_radiant(&mut b);
            // Give the tall marquise sunstone sculptural thickness so side facets
            // catch prismatic dispersion instead of flattening into a thin card.
            Vec3::new(raw_radii.x, raw_radii.y.max(raw_radii.x * 0.56), raw_radii.z)
        }
    };
    b.finish(center, radii)
}

#[derive(Default)]
struct GemBuilder {
    /// Vertex positions in normalized `[-1, 1]^3` space around the origin.
    norm_verts: Vec<Vec3>,
    /// Outward CCW triangle index triplets.
    tris: Vec<[u16; 3]>,
}

impl GemBuilder {
    fn push(&mut self, p: Vec3) -> u16 {
        let idx = self.norm_verts.len() as u16;
        self.norm_verts.push(p);
        idx
    }

    /// Adds a triangle oriented strictly outward relative to the origin (valid
    /// for all star-convex polyhedra whose interior contains `(0, 0, 0)`).
    fn tri(&mut self, a: u16, b: u16, c: u16) {
        let pa = self.norm_verts[a as usize];
        let pb = self.norm_verts[b as usize];
        let pc = self.norm_verts[c as usize];
        let n = (pb - pa).cross(pc - pa);
        if n.length_squared() < 1e-12 {
            return;
        }
        let centroid = (pa + pb + pc) * (1.0 / 3.0);
        if n.dot(centroid) >= 0.0 {
            self.tris.push([a, b, c]);
        } else {
            self.tris.push([a, c, b]);
        }
    }

    /// Adds an outward-facing quad `(a, b, c, d)` split along the shorter diagonal.
    fn quad(&mut self, a: u16, b: u16, c: u16, d: u16) {
        let ac = self.norm_verts[a as usize].distance_squared(self.norm_verts[c as usize]);
        let bd = self.norm_verts[b as usize].distance_squared(self.norm_verts[d as usize]);
        if ac <= bd {
            self.tri(a, b, c);
            self.tri(a, c, d);
        } else {
            self.tri(a, b, d);
            self.tri(b, c, d);
        }
    }

    /// Bridges two closed loops of equal length with quads.
    fn stitch_rings(&mut self, r0: &[u16], r1: &[u16]) {
        debug_assert_eq!(r0.len(), r1.len());
        let n = r0.len();
        for i in 0..n {
            let j = (i + 1) % n;
            self.quad(r0[i], r0[j], r1[j], r1[i]);
        }
    }

    /// Caps a closed loop by fanning all edges to a central hub vertex.
    fn fan_cap(&mut self, ring: &[u16], hub: u16) {
        let n = ring.len();
        for i in 0..n {
            let j = (i + 1) % n;
            self.tri(hub, ring[i], ring[j]);
        }
    }

    fn finish(self, center: Vec3, radii: Vec3) -> GemMeshData {
        let verts: Vec<Vec3> = self.norm_verts.iter().map(|&p| center + p * radii).collect();
        // Smooth area-weighted vertex normals in final scaled space. In `crystal.wgsl`,
        // `dpdx`/`dpdy` gives the exact flat geometric facet normal `n_geo`, while this
        // interpolated smooth normal `n_smooth` cleanly illuminates every physical facet
        // ridge and bevel edge via `1.0 - dot(n_geo, n_smooth)` with zero interior seams.
        let mut smooth_acc = vec![Vec3::ZERO; verts.len()];
        for &[a, b, c] in &self.tris {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let fn_area = (verts[ib] - verts[ia]).cross(verts[ic] - verts[ia]);
            smooth_acc[ia] += fn_area;
            smooth_acc[ib] += fn_area;
            smooth_acc[ic] += fn_area;
        }
        let normals: Vec<Vec3> = smooth_acc
            .into_iter()
            .enumerate()
            .map(|(i, acc)| acc.normalize_or(self.norm_verts[i].normalize_or(Vec3::Z)))
            .collect();
        // Smooth seam-free UVs kept inside `[0.12..0.88]` of the gem reflection texture.
        let uvs: Vec<[f32; 2]> = self
            .norm_verts
            .iter()
            .map(|&p| {
                let d = p.normalize_or(Vec3::Z);
                let u = (d.x * 0.36 + 0.5).clamp(0.12, 0.88);
                let v = (-d.z * 0.36 + 0.5).clamp(0.12, 0.88);
                [u, v]
            })
            .collect();
        let mut corners = Vec::with_capacity(self.tris.len() * 3);
        for [a, b, c] in self.tris {
            corners.push((a, uvs[a as usize], uvs[a as usize]));
            corners.push((b, uvs[b as usize], uvs[b as usize]));
            corners.push((c, uvs[c as usize], uvs[c as usize]));
        }
        (verts, normals, corners)
    }
}

/// Returns the 8 vertices of a chamfered emerald/sapphire octagon in the `(X, Z)`
/// plane at depth `y`. Indices order around the perimeter:
/// `0:(+wx, +hz-cz), 1:(+wx-cx, +hz), 2:(-wx+cx, +hz), 3:(-wx, +hz-cz),
///  4:(-wx, -hz+cz), 5:(-wx+cx, -hz), 6:(+wx-cx, -hz), 7:(+wx, -hz+cz)`.
/// Edges `0-1, 2-3, 4-5, 6-7` are the 4 chamfered corners; edges `1-2, 3-4, 5-6, 7-0`
/// are the 4 cardinal straight sides (top, left, bottom, right).
fn emerald_oct(b: &mut GemBuilder, wx: f32, hz: f32, cx: f32, cz: f32, y: f32) -> [u16; 8] {
    let pts = [
        Vec3::new(wx, y, hz - cz),
        Vec3::new(wx - cx, y, hz),
        Vec3::new(-(wx - cx), y, hz),
        Vec3::new(-wx, y, hz - cz),
        Vec3::new(-wx, y, -(hz - cz)),
        Vec3::new(-(wx - cx), y, -hz),
        Vec3::new(wx - cx, y, -hz),
        Vec3::new(wx, y, -(hz - cz)),
    ];
    pts.map(|p| b.push(p))
}

/// Returns a 12-vertex emerald perimeter: the 8 octagon corners plus a midpoint
/// on each of the 4 cardinal straight sides (`top`, `left`, `bottom`, `right`)
/// so scissor-chevron bevels can radiate cleanly from the girdle.
fn emerald_girdle_12(b: &mut GemBuilder, wx: f32, hz: f32, cx: f32, cz: f32, y: f32) -> [u16; 12] {
    let pts = [
        Vec3::new(wx, y, hz - cz),       // 0: right-top corner
        Vec3::new(wx - cx, y, hz),       // 1: top-right corner
        Vec3::new(0.0, y, hz),           // 2: top mid
        Vec3::new(-(wx - cx), y, hz),    // 3: top-left corner
        Vec3::new(-wx, y, hz - cz),      // 4: left-top corner
        Vec3::new(-wx, y, 0.0),          // 5: left mid
        Vec3::new(-wx, y, -(hz - cz)),   // 6: left-bottom corner
        Vec3::new(-(wx - cx), y, -hz),   // 7: bottom-left corner
        Vec3::new(0.0, y, -hz),          // 8: bottom mid
        Vec3::new(wx - cx, y, -hz),      // 9: bottom-right corner
        Vec3::new(wx, y, -(hz - cz)),    // 10: right-bottom corner
        Vec3::new(wx, y, 0.0),           // 11: right mid
    ];
    pts.map(|p| b.push(p))
}

/// Bridges a 12-vertex emerald girdle (`g12`) to an 8-vertex emerald step ring
/// (`r8`) using **scissor-chevron facets** along all 4 cardinal sides and
/// **4-way corner-kite star hubs** on all 4 chamfered corners.
fn stitch_emerald_scissor_tier(b: &mut GemBuilder, g12: &[u16; 12], r8: &[u16; 8], corner_hub_y: f32) {
    // 4 chamfered corners: (girdle_a, girdle_b, ring_a, ring_b)
    let corners = [(0, 1, 0, 1), (3, 4, 2, 3), (6, 7, 4, 5), (9, 10, 6, 7)];
    for (ga, gb, ra, rb) in corners {
        let mid_g = (b.norm_verts[g12[ga] as usize] + b.norm_verts[g12[gb] as usize]) * 0.5;
        let mid_r = (b.norm_verts[r8[ra] as usize] + b.norm_verts[r8[rb] as usize]) * 0.5;
        let mut hub_p = (mid_g + mid_r) * 0.5;
        // Pull the corner-kite center slightly outward along the diagonal & bevel height
        // so the 4 corner triangles break light into crisp distinct diamond-corner planes.
        hub_p.x *= 1.035;
        hub_p.z *= 1.035;
        hub_p.y = corner_hub_y;
        let hub = b.push(hub_p);
        b.tri(hub, g12[ga], g12[gb]);
        b.tri(hub, g12[gb], r8[rb]);
        b.tri(hub, r8[rb], r8[ra]);
        b.tri(hub, r8[ra], g12[ga]);
    }
    // 4 cardinal straight sides: (g_start, g_mid, g_end, r_start, r_end)
    // Each side forms a central inverted chevron + two angled scissor wing facets.
    let sides = [(1, 2, 3, 1, 2), (4, 5, 6, 3, 4), (7, 8, 9, 5, 6), (10, 11, 0, 7, 0)];
    for (gs, gm, ge, rs, re) in sides {
        b.tri(g12[gs], g12[gm], r8[rs]);
        b.tri(g12[gm], r8[re], r8[rs]);
        b.tri(g12[gm], g12[ge], r8[re]);
    }
}

/// Green gem: rectangular chamfered sapphire/emerald step-cut with scissor-chevron
/// crown & pavilion bevels, corner-kite cuts, stepped terraces, wide flat emerald
/// table on `+Y`, and deep stepped pavilion closing to a crisp vertical keel on `-Y`.
fn build_emerald_step(b: &mut GemBuilder) {
    // Crisp 12-vertex beveled rectangular girdle (`+0.15` to `+0.05` in Y so the
    // girdle gleams like a fine cut-sapphire rim while the crown occupies ~45%
    // and the stepped pavilion occupies ~55% of total depth).
    let g_top = emerald_girdle_12(b, 1.00, 1.00, 0.25, 0.21, 0.15);
    let g_bot = emerald_girdle_12(b, 1.00, 1.00, 0.25, 0.21, 0.05);
    b.stitch_rings(&g_top, &g_bot);

    // Crown (`+Y`): scissor-kite lower step -> classic emerald mid step -> crisp
    // table bevel rim -> crystal-clear octagonal emerald window table.
    let c1 = emerald_oct(b, 0.84, 0.86, 0.22, 0.19, 0.54);
    let c2 = emerald_oct(b, 0.68, 0.72, 0.18, 0.16, 0.80);
    let c3 = emerald_oct(b, 0.56, 0.60, 0.15, 0.13, 0.95);
    let c_tbl = emerald_oct(b, 0.51, 0.55, 0.14, 0.12, 1.00);
    let c_hub = b.push(Vec3::new(0.0, 1.00, 0.0));

    stitch_emerald_scissor_tier(b, &g_top, &c1, 0.40);
    // Split the long left/right sides of c1->c2 into subtle diagonal emerald steps,
    // keeping all 8 concentric facets razor-sharp.
    b.stitch_rings(&c1, &c2);
    b.stitch_rings(&c2, &c3);
    b.stitch_rings(&c3, &c_tbl);
    b.fan_cap(&c_tbl, c_hub);

    // Pavilion (`-Y`): matching scissor-kite upper pavilion -> two bold emerald
    // step terraces -> converging keel bevels -> vertical emerald keel ridge.
    let p1 = emerald_oct(b, 0.80, 0.84, 0.21, 0.18, -0.30);
    let p2 = emerald_oct(b, 0.54, 0.64, 0.14, 0.14, -0.64);
    let p3 = emerald_oct(b, 0.24, 0.44, 0.07, 0.09, -0.89);

    stitch_emerald_scissor_tier(b, &g_bot, &p1, -0.16);
    b.stitch_rings(&p1, &p2);
    b.stitch_rings(&p2, &p3);

    // Classic vertical emerald-cut keel ridge along Z at `y = -1.00`
    let keel_top = b.push(Vec3::new(0.0, -1.00, 0.24));
    let keel_bot = b.push(Vec3::new(0.0, -1.00, -0.24));
    // Upper end fans cleanly into `keel_top` (`0->1->2->3`)
    b.tri(p3[0], p3[1], keel_top);
    b.tri(p3[1], p3[2], keel_top);
    b.tri(p3[2], p3[3], keel_top);
    // Lower end fans cleanly into `keel_bot` (`4->5->6->7`)
    b.tri(p3[4], p3[5], keel_bot);
    b.tri(p3[5], p3[6], keel_bot);
    b.tri(p3[6], p3[7], keel_bot);
    // Long left & right pavilion keel planes (`3->4` and `7->0`) bridge along the keel line
    b.quad(p3[3], p3[4], keel_bot, keel_top);
    b.quad(p3[7], p3[0], keel_top, keel_bot);
}

/// Evaluates an antique-cushion contour (`p = 2.38` superellipse, normalized so
/// peak radius stays at `1.0`) at azimuth `theta` in the `(X, Y)` plane.
fn cushion_xy(theta: f32, r: f32) -> (f32, f32) {
    let p = 2.38_f32;
    let c = theta.cos();
    let s = theta.sin();
    let norm = (c.abs().powf(p) + s.abs().powf(p)).powf(-1.0 / p);
    // Diagonal peak of superellipse for `p = 2.38`: normalize to `<= 1.0`.
    let peak = (2.0_f32).powf(0.5 - 1.0 / p);
    let scale = r * (norm / peak);
    (c * scale, s * scale)
}

/// Red gem: royal antique-cushion mixed-brilliant ruby cut with octagonal table,
/// crisp table chamfer, 8 star facets, 8 crown bezel kites, 16 upper-girdle
/// facets, 16-sided faceted girdle, 16 lower-girdle facets, staggered double-row
/// Burmese ruby pavilion kites, and miniature octagonal culet.
fn build_ruby_brilliant(b: &mut GemBuilder) {
    let n = 8usize;
    let n16 = 16usize;
    let half_step = TAU / (n16 as f32);

    let ring_8 = |b: &mut GemBuilder, r: f32, z: f32, phase: f32| -> [u16; 8] {
        std::array::from_fn(|k| {
            let theta = k as f32 * (TAU / n as f32) + phase;
            let (x, y) = cushion_xy(theta, r);
            b.push(Vec3::new(x, y, z))
        })
    };
    let ring_16 = |b: &mut GemBuilder, r: f32, z: f32| -> [u16; 16] {
        std::array::from_fn(|m| {
            let theta = m as f32 * half_step;
            let (x, y) = cushion_xy(theta, r);
            b.push(Vec3::new(x, y, z))
        })
    };

    // Crown (`+Z`): flat octagonal table -> micro chamfer -> 8 star/bezel vertices -> 16 girdle
    let tbl_hub = b.push(Vec3::new(0.0, 0.0, 1.00));
    let tbl = ring_8(b, 0.50, 1.00, half_step);
    let tbl_rim = ring_8(b, 0.55, 0.96, half_step);
    let crown_mid = ring_8(b, 0.78, 0.65, 0.0);
    let g_top = ring_16(b, 1.00, 0.28);
    let g_bot = ring_16(b, 1.00, 0.20);

    b.fan_cap(&tbl, tbl_hub);
    b.stitch_rings(&tbl, &tbl_rim);

    // Classic brilliant-cut crown topology:
    // - 8 Star facets: each table-rim edge `(tbl_rim[k-1], tbl_rim[k])` -> `crown_mid[k]`
    // - 8 Crown Bezel Kites: `tbl_rim[k]`, `crown_mid[k]`, `g_top[2k+1]`, `crown_mid[k+1]`
    // - 16 Upper Girdle facets: `crown_mid[k]` -> `(g_top[2k-1], g_top[2k])` and `(g_top[2k], g_top[2k+1])`
    for k in 0..n {
        let prev_k = (k + n - 1) % n;
        let next_k = (k + 1) % n;
        // Star facet
        b.tri(tbl_rim[prev_k], tbl_rim[k], crown_mid[k]);
        // Bezel kite (split symmetrically from table corner to odd girdle vertex)
        let g_odd = (2 * k + 1) % n16;
        b.tri(tbl_rim[k], crown_mid[k], g_top[g_odd]);
        b.tri(tbl_rim[k], g_top[g_odd], crown_mid[next_k]);
        // Two flanking upper-girdle half-facets meeting at even girdle vertex `2*k`
        let g_even = 2 * k;
        let g_prev_odd = (2 * k + n16 - 1) % n16;
        b.tri(crown_mid[k], g_top[g_prev_odd], g_top[g_even]);
        b.tri(crown_mid[k], g_top[g_even], g_top[g_odd]);
    }

    // 16-facet girdle belt
    b.stitch_rings(&g_top, &g_bot);

    // Pavilion (`-Z`): 16 lower-girdle half-facets + 8 upper pavilion kites +
    // 8 staggered lower pavilion brilliant mains + miniature octagonal culet.
    let pav_mid = ring_8(b, 0.76, -0.22, 0.0);
    let pav_low = ring_8(b, 0.42, -0.68, half_step);
    let culet = ring_8(b, 0.08, -1.00, half_step);
    let culet_hub = b.push(Vec3::new(0.0, 0.0, -1.00));

    for k in 0..n {
        let next_k = (k + 1) % n;
        let g_even = 2 * k;
        let g_odd = (2 * k + 1) % n16;
        let g_prev_odd = (2 * k + n16 - 1) % n16;
        // Lower girdle half-facets
        b.tri(g_bot[g_prev_odd], g_bot[g_even], pav_mid[k]);
        b.tri(g_bot[g_even], g_bot[g_odd], pav_mid[k]);
        // Upper pavilion diamond kites bridging odd girdle vertex down to staggered `pav_low[k]`
        b.tri(g_bot[g_odd], pav_mid[k], pav_low[k]);
        b.tri(g_bot[g_odd], pav_low[k], pav_mid[next_k]);
        // Lower pavilion interlocking mains between `pav_mid[k]` and `pav_low[prev_k..k]`
        let prev_k = (k + n - 1) % n;
        b.tri(pav_mid[k], pav_low[prev_k], pav_low[k]);
    }
    b.stitch_rings(&pav_low, &culet);
    b.fan_cap(&culet, culet_hub);
}

/// 12-point graceful celestial marquise / royal shield silhouette in `(X, Z)`:
/// double-pointed spire tips at `(0, ±1)` with gently fuller upper shoulders.
const MARQUISE_CONTOUR: [(f32, f32); 12] = [
    (0.00, 1.00),   // 0: top spire apex
    (-0.44, 0.68),  // 1: upper-left shoulder
    (-0.84, 0.28),  // 2: mid-upper-left flare
    (-1.00, -0.05), // 3: widest left hip
    (-0.78, -0.44), // 4: lower-left taper
    (-0.40, -0.76), // 5: bottom-left spire shoulder
    (0.00, -1.00),  // 6: bottom spire apex
    (0.40, -0.76),  // 7: bottom-right spire shoulder
    (0.78, -0.44),  // 8: lower-right taper
    (1.00, -0.05),  // 9: widest right hip
    (0.84, 0.28),   // 10: mid-upper-right flare
    (0.44, 0.68),   // 11: upper-right shoulder
];

/// Yellow gem: creative celestial sunburst marquise citrine cut with sculpted
/// double-pointed profile, 12-facet tapered girdle, staggered sunburst star-ridge
/// interlocking chevrons on both `+Y` and `-Y`, beveled crown rim, and clear
/// central marquise window tables.
fn build_solar_radiant(b: &mut GemBuilder) {
    let n = MARQUISE_CONTOUR.len();
    let girdle_ring = |b: &mut GemBuilder, sign: f32| -> [u16; 12] {
        std::array::from_fn(|i| {
            let (x, z) = MARQUISE_CONTOUR[i];
            // Taper the fine cut girdle smoothly toward the sharp spire tips.
            let tip_taper = if i == 0 || i == 6 { 0.05 } else { 0.10 };
            b.push(Vec3::new(x, sign * tip_taper, z))
        })
    };

    let g_pos = girdle_ring(b, 1.0);
    let g_neg = girdle_ring(b, -1.0);
    b.stitch_rings(&g_pos, &g_neg);

    // Build symmetric sunburst-marquise crown faceting on both `+Y` and `-Y`.
    for (sign, g_ring) in [(1.0_f32, &g_pos), (-1.0_f32, &g_neg)] {
        // Staggered sunburst star-ridge ring (12 vertices centered between adjacent
        // girdle corners) creates interlocking radial chevron & kite facets!
        let star_ring: [u16; 12] = std::array::from_fn(|i| {
            let j = (i + 1) % n;
            let (x0, z0) = MARQUISE_CONTOUR[i];
            let (x1, z1) = MARQUISE_CONTOUR[j];
            let mx = (x0 + x1) * 0.5 * 0.74;
            let mz = (z0 + z1) * 0.5 * 0.74;
            // Gently arch height slightly fuller near the waist, crisper toward the spires.
            let y_h = 0.66 - 0.14 * mz.abs();
            b.push(Vec3::new(mx, sign * y_h, mz))
        });

        // Inner starburst crown ring (aligned with the 12 marquise vertices)
        let inner_ring: [u16; 12] = std::array::from_fn(|i| {
            let (x, z) = MARQUISE_CONTOUR[i];
            let y_h = if i == 0 || i == 6 { 0.88 } else { 0.93 };
            b.push(Vec3::new(x * 0.44, sign * y_h, z * 0.46))
        });

        // Flat crystal-clear marquise window table (`y = ±1.00`)
        let table_ring: [u16; 12] = std::array::from_fn(|i| {
            let (x, z) = MARQUISE_CONTOUR[i];
            b.push(Vec3::new(x * 0.36, sign * 1.00, z * 0.38))
        });
        let table_hub = b.push(Vec3::new(0.0, sign * 1.00, 0.0));

        for i in 0..n {
            let next = (i + 1) % n;
            let prev = (i + n - 1) % n;
            // Outer radiant perimeter triangle
            b.tri(g_ring[i], g_ring[next], star_ring[i]);
            // Interlocking radial chevron/kite facets bridging girdle -> star -> inner
            b.tri(g_ring[i], star_ring[i], star_ring[prev]);
            b.tri(star_ring[prev], star_ring[i], inner_ring[i]);
            b.tri(inner_ring[i], star_ring[i], inner_ring[next]);
        }
        b.stitch_rings(&inner_ring, &table_ring);
        b.fan_cap(&table_ring, table_hub);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn all_three_gem_cuts_are_watertight_outward_high_poly_manifolds() {
        let specs = [
            (
                GemCut::EmeraldStep,
                "sfx/gold_txy_reflect03.gf",
                Vec3::new(-0.88, -0.45, -0.65),
                Vec3::new(0.88, 0.45, 1.82),
                150usize,
            ),
            (
                GemCut::RubyBrilliant,
                "sfx/gold_txy_reflect02.gf",
                Vec3::new(-0.51, -0.52, -0.28),
                Vec3::new(0.51, 0.52, 0.28),
                140usize,
            ),
            (
                GemCut::SolarRadiant,
                "sfx/gold_txy_reflect.gf",
                Vec3::new(-0.40, -0.15, -0.55),
                Vec3::new(0.40, 0.15, 1.02),
                160usize,
            ),
        ];

        for (cut, tex, lo, hi, min_tris) in specs {
            assert_eq!(GemCut::for_texture(tex), Some(cut));
            let (verts, normals, corners) = build_gem_mesh(cut, lo, hi);
            assert_eq!(verts.len(), normals.len());
            assert_eq!(corners.len() % 3, 0);
            let tri_count = corners.len() / 3;
            assert!(tri_count >= min_tris, "{cut:?} should have >= {min_tris} tris, got {tri_count}");

            // Every vertex & normal must be finite and unit-length; UVs stay inside reflection map.
            let mut b_lo = Vec3::splat(f32::INFINITY);
            let mut b_hi = Vec3::splat(f32::NEG_INFINITY);
            for (&v, &n) in verts.iter().zip(&normals) {
                assert!(v.is_finite(), "{cut:?} non-finite vertex");
                assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3, "{cut:?} non-unit normal {n:?}");
                b_lo = b_lo.min(v);
                b_hi = b_hi.max(v);
            }
            for &(vi, uv0, uv1) in &corners {
                assert!((vi as usize) < verts.len());
                assert_eq!(uv0, uv1);
                assert!((0.05..=0.95).contains(&uv0[0]) && (0.05..=0.95).contains(&uv0[1]));
            }

            // Bounding box center must match the original gem center accurately.
            let orig_center = (lo + hi) * 0.5;
            let gen_center = (b_lo + b_hi) * 0.5;
            assert!(
                (orig_center - gen_center).length() < 0.02,
                "{cut:?} center drifted: orig={orig_center:?} gen={gen_center:?}"
            );

            // Watertight closed oriented 2-manifold check: every directed half-edge (u, v)
            // occurs once and its opposite (v, u) also occurs once; signed volume > 0.
            let mut half_edges: HashMap<(u16, u16), usize> = HashMap::new();
            let mut signed_vol6 = 0.0_f64;
            for tri in corners.chunks_exact(3) {
                let a = tri[0].0;
                let b = tri[1].0;
                let c = tri[2].0;
                assert!(a != b && b != c && c != a, "{cut:?} degenerate index tri");
                let va = verts[a as usize] - gen_center;
                let vb = verts[b as usize] - gen_center;
                let vc = verts[c as usize] - gen_center;
                let face_n = (vb - va).cross(vc - va);
                assert!(face_n.length_squared() > 1e-10, "{cut:?} zero-area triangle");
                assert!(face_n.dot((va + vb + vc) * (1.0 / 3.0)) > 0.0, "{cut:?} inward-facing tri");
                signed_vol6 += va.dot(vb.cross(vc)) as f64;
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    *half_edges.entry((u, v)).or_default() += 1;
                }
            }
            assert!(signed_vol6 > 0.0, "{cut:?} must have positive outward volume");
            for (&(u, v), &count) in &half_edges {
                assert_eq!(count, 1, "{cut:?} duplicate half-edge ({u},{v})");
                assert_eq!(
                    half_edges.get(&(v, u)).copied().unwrap_or(0),
                    1,
                    "{cut:?} open boundary / non-manifold edge ({u},{v})"
                );
            }
        }
        assert_eq!(GemCut::for_texture("wood/wood_bark.gf"), None);
    }
}
