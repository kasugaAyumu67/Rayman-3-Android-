//! The squares of the effects the scripts launch (`r3_sim::effects`: the
//! trails of Rayman's fist), drawn with the characters: each a square of its
//! material, coloured and faded by the effect, facing the camera or lying
//! across the way it was launched.

use std::collections::HashMap;

use glam::Vec3;
use r3_data::level::memory::Ptr;
use r3_sim::effects::{BeamEffect, MagicBurst, Sprite, TrailLook};

use super::characters::{PosedDraw, smooth_ellipsoid};
use super::level::Vertex;

/// Adds the squares to `vertices` and `draws`, one draw for each run of the
/// same material. `right` and `up` are the camera's; `eye` is where it is.
/// Squares whose material wasn't loaded are left out.
#[cfg(test)]
pub fn squares(sprites: &[Sprite], materials: &HashMap<Ptr, usize>, eye: Vec3, right: Vec3, up: Vec3, vertices: &mut Vec<Vertex>, draws: &mut Vec<PosedDraw>) {
    squares_with_water(sprites, materials, None, &[], eye, right, up, vertices, draws);
}

/// Like [`squares`], additionally splitting sprites submerged beneath a
/// horizontal water surface (`water_planes`: `([lo.x, lo.y, hi.x, hi.y], z)`)
/// into their own `PosedDraw` runs so `draw_order` places submerged gem auras
/// and underwater effects strictly behind `Blend::Water` instead of glowing on
/// top of opaque swamp water. When `fallback_alpha_material` is provided,
/// procedural particles with `material: None` (such as popped balloon shreds)
/// draw with that alpha-blended material instead of being skipped.
pub fn squares_with_water(
    sprites: &[Sprite],
    materials: &HashMap<Ptr, usize>,
    fallback_alpha_material: Option<usize>,
    water_planes: &[([f32; 4], f32)],
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    let mut run: Option<(usize, Option<usize>, u32)> = None;
    let close = |run: Option<(usize, Option<usize>, u32)>, vertices: &[Vertex], draws: &mut Vec<PosedDraw>| {
        if let Some((material, _, start)) = run {
            let end = vertices.len() as u32;
            if end > start {
                let mut sum = Vec3::ZERO;
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for v in &vertices[start as usize..end as usize] {
                    let p = Vec3::from(v.position);
                    sum += p;
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let center = sum / (end - start) as f32;
                draws.push(PosedDraw { material, vertices: start..end, center, lo, hi, force_double_sided: true });
            }
        }
    };
    let water_bucket = |pos: Vec3, radius: f32| -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (wi, &(b, wz)) in water_planes.iter().enumerate() {
            if pos.x >= b[0] && pos.x <= b[2] && pos.y >= b[1] && pos.y <= b[3] && pos.z + radius < wz {
                if best.is_none_or(|(_, bz)| wz < bz) {
                    best = Some((wi, wz));
                }
            }
        }
        best.map(|(wi, _)| wi)
    };
    for s in sprites {
        let Some(material) = s
            .material
            .and_then(|m| materials.get(&m).copied())
            .or_else(|| s.material.is_none().then_some(fallback_alpha_material).flatten())
        else {
            continue;
        };
        if s.size <= 0.0 || s.color[3] <= 0.0 {
            continue;
        }
        let bucket = water_bucket(s.position, s.size);
        if run.is_none_or(|(m, b, _)| m != material || b != bucket) {
            close(run, vertices, draws);
            run = Some((material, bucket, vertices.len() as u32));
        }
        let (mut a, mut b) = match s.look {
            TrailLook::Facing => (right * s.size, up * s.size),
            TrailLook::Across => (s.axes[0] * s.size, s.axes[1] * s.size),
            TrailLook::Beam => {
                let along = s.axes[0];
                let view = (eye - s.position).normalize_or(up);
                let side = along.cross(view).normalize_or(right);
                (side * s.size, along)
            }
        };
        // turned to the eye, so it is a front face
        if a.cross(b).dot(eye - s.position) < 0.0 {
            if s.look == TrailLook::Beam {
                a = -a;
            } else {
                b = -b;
            }
        }
        let [u0, v0, u1, v1] = s.uv;
        let corner = |p: Vec3, uv: [f32; 2]| Vertex { position: p.into(), color: s.color, uv0: uv, uv1: uv, weights: [1.0; 2], wind: [0.0; 4], normal: [0.0; 3] };
        let top_left = corner(s.position - a + b, [u0, v0]);
        let top_right = corner(s.position + a + b, [u1, v0]);
        let bottom_left = corner(s.position - a - b, [u0, v1]);
        let bottom_right = corner(s.position + a - b, [u1, v1]);
        vertices.extend([top_left, bottom_left, bottom_right, top_left, bottom_right, top_right]);
    }
    close(run, vertices, draws);
}

/// Emits smooth 3D refractive rainbow bubble geometry for every active
/// Hoodsorcerer protection spell (`LaunchAGO(2021)`):
/// 1. A breathing geodesic protective dome wrapping the guarded enemy.
/// 2. A pulsing refractive cast orb between the Hoodsorcerer's hands.
/// 3. A smooth undulating 3D refractive energy conduit tube with flowing
///    peristaltic swells linking the cast orb into the protective dome.
///
/// All geometry uses `shield_material` (which carries `ModernLook::Bubble` with
/// `arcane = true`), routing through `crystal.wgsl`'s screen-space chromatic
/// RGB refraction and thin-film rainbow iridescence pass.
pub fn sorcerer_bubbles(
    beams: &[BeamEffect],
    elapsed: f32,
    shield_material: usize,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    let emit_sphere = |center: Vec3, radius: f32, subdivisions: u32, vertices: &mut Vec<Vertex>, draws: &mut Vec<PosedDraw>| {
        let (sv, sn, sc) = smooth_ellipsoid(center, Vec3::splat(radius), subdivisions);
        let start = vertices.len() as u32;
        for (vi, uv0, uv1) in sc {
            let p = sv[vi as usize];
            let n = sn[vi as usize];
            vertices.push(Vertex {
                position: p.into(),
                color: [1.0; 4],
                uv0,
                uv1,
                weights: [1.0; 2],
                wind: [0.0; 4],
                normal: n.into(),
            });
        }
        let end = vertices.len() as u32;
        if end > start {
            draws.push(PosedDraw {
                material: shield_material,
                vertices: start..end,
                center,
                lo: center - Vec3::splat(radius),
                hi: center + Vec3::splat(radius),
                force_double_sided: false,
            });
        }
    };

    for b in beams {
        if b.kind != 2021 {
            continue;
        }
        let delta = b.end - b.start;
        let dist = delta.length();
        if dist < 0.05 {
            continue;
        }
        let dir = delta / dist;
        // `MAT_mCagouSorcier` stops `b.end` 4u short of the guarded enemy's center.
        let shield_center = b.end + dir * 3.0;
        let phase = b.handle as f32 * 0.7;
        let dome_r = 1.92 + 0.08 * (elapsed * 4.5 + phase).sin();
        let orb_r = 0.44 + 0.05 * (elapsed * 8.5 + phase * 1.3).sin();

        // 1. Protective rainbow refractive dome around the guarded enemy.
        emit_sphere(shield_center, dome_r, 2, vertices, draws);
        // 2. Refractive cast orb between the Hoodsorcerer's hands.
        emit_sphere(b.start, orb_r, 2, vertices, draws);

        // 3. Smooth undulating 3D refractive conduit tube from hand orb to dome.
        let tube_start = b.start;
        let tube_end = shield_center - dir * (dome_r - 0.14);
        let tube_delta = tube_end - tube_start;
        if tube_delta.dot(dir) > 0.25 {
            let tube_len = tube_delta.length();
            let segs = (tube_len / 0.75).ceil().clamp(8.0, 28.0) as usize;
            const SIDES: usize = 12;
            let up_ref = if dir.z.abs() > 0.92 { Vec3::X } else { Vec3::Z };
            let base_u = up_ref.cross(dir).normalize_or(Vec3::X);
            let base_v = dir.cross(base_u).normalize_or(Vec3::Y);

            let mut pts = Vec::with_capacity(segs + 1);
            let mut radii = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let frac = i as f32 / segs as f32;
                let env = (frac * std::f32::consts::PI).sin();
                let mut p = tube_start.lerp(tube_end, frac);
                if i > 0 && i < segs {
                    let wave1 = (elapsed * 6.5 + frac * 6.5 + phase).sin() * 0.20 * env;
                    let wave2 = (elapsed * 5.0 - frac * 5.0 + phase * 1.5).cos() * 0.15 * env;
                    p += base_u * wave1 + base_v * wave2;
                }
                let swell = ((frac * 15.0 - elapsed * 8.5 + phase).sin().max(0.0)).powi(2);
                let r = (0.16 + 0.08 * frac) + 0.085 * swell * (0.25 + 0.75 * env);
                pts.push(p);
                radii.push(r);
            }

            let mut rings: Vec<[(Vec3, Vec3, [f32; 2]); SIDES]> = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let t = if i == 0 {
                    (pts[1] - pts[0]).normalize_or(dir)
                } else if i == segs {
                    (pts[segs] - pts[segs - 1]).normalize_or(dir)
                } else {
                    (pts[i + 1] - pts[i - 1]).normalize_or(dir)
                };
                let u = (base_u - t * base_u.dot(t)).normalize_or(base_u);
                let v = t.cross(u).normalize_or(base_v);
                let frac = i as f32 / segs as f32;
                let r = radii[i];
                let mut ring = [(Vec3::ZERO, Vec3::Z, [0.0; 2]); SIDES];
                for s in 0..SIDES {
                    let theta = (s as f32 / SIDES as f32) * std::f32::consts::TAU;
                    let (sn, cs) = theta.sin_cos();
                    let radial = (u * cs + v * sn).normalize_or(u);
                    ring[s] = (pts[i] + radial * r, radial, [s as f32 / SIDES as f32, frac]);
                }
                rings.push(ring);
            }

            let start = vertices.len() as u32;
            let push_v = |vertices: &mut Vec<Vertex>, (p, n, uv): (Vec3, Vec3, [f32; 2])| {
                vertices.push(Vertex {
                    position: p.into(),
                    color: [1.0; 4],
                    uv0: uv,
                    uv1: uv,
                    weights: [1.0; 2],
                    wind: [0.0; 4],
                    normal: n.into(),
                });
            };
            for i in 0..segs {
                for s in 0..SIDES {
                    let s_next = (s + 1) % SIDES;
                    let a = rings[i][s];
                    let b = rings[i][s_next];
                    let c = rings[i + 1][s_next];
                    let d = rings[i + 1][s];
                    push_v(vertices, a);
                    push_v(vertices, b);
                    push_v(vertices, c);
                    push_v(vertices, a);
                    push_v(vertices, c);
                    push_v(vertices, d);
                }
            }
            let end = vertices.len() as u32;
            if end > start {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for v in &vertices[start as usize..end as usize] {
                    let p = Vec3::from(v.position);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                draws.push(PosedDraw {
                    material: shield_material,
                    vertices: start..end,
                    center: (tube_start + tube_end) * 0.5,
                    lo,
                    hi,
                    force_double_sided: false,
                });
            }
        }
    }
}

/// Emits silky-smooth 3D refractive soap-bubble repel shields around boss
/// enemies (e.g. `lept_15` `NIN_m_RefluxLept15.rule[3]`, `25.0u` perimeter
/// shield) using the same thin-film iridescent rainbow bubble shader as the
/// Hoodsorcerer domes, scaled cleanly for giant boss proportions with live
/// impact flash feedback and a luminous floor-contact perimeter ring.
pub fn boss_bubble_shields(
    shields: &[r3_sim::BossBubbleShield],
    elapsed: f32,
    shield_material: usize,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    for sh in shields {
        if sh.radius <= 0.1 {
            continue;
        }
        let breathe = 1.0 + 0.0055 * (elapsed * 2.4).sin() + sh.impact_flash * 0.016;
        let r = sh.radius * breathe;
        let (sv, sn, sc) = smooth_ellipsoid(sh.center, Vec3::splat(r), 3);
        let start = vertices.len() as u32;
        let alpha_pack = 1.0 + sh.impact_flash.clamp(0.0, 1.0);
        for (vi, uv0, _) in sc {
            let p = sv[vi as usize];
            let n = sn[vi as usize];
            vertices.push(Vertex {
                position: p.into(),
                color: [1.0, 1.0, 1.0, alpha_pack],
                uv0,
                uv1: [sh.base_z, 0.0],
                weights: [1.0; 2],
                wind: [0.0; 4],
                normal: n.into(),
            });
        }
        let end = vertices.len() as u32;
        if end > start {
            draws.push(PosedDraw {
                material: shield_material,
                vertices: start..end,
                center: sh.center,
                lo: sh.center - Vec3::splat(r),
                hi: sh.center + Vec3::splat(r),
                force_double_sided: false,
            });
        }
    }
}

/// Emits expanding 3D refractive shockwave blast domes (`crystal.wgsl` mode 6)
/// for `lept_15` floor missile/bomb detonations and boss soap-bubble shield
/// bounce ripples, refracting the arena, characters, and volumetric explosion
/// fireballs behind the advancing Mach front with incandescent HDR rim glow.
pub fn shockwave_domes(
    shockwaves: &[r3_sim::ShockwaveBlast],
    shockwave_material: usize,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    for sw in shockwaves {
        let prog = (sw.age / sw.duration.max(0.05)).clamp(0.0, 1.0);
        let ease = 1.0 - (1.0 - prog).powf(2.6);
        let r = sw.start_radius + (sw.end_radius - sw.start_radius) * ease;
        let fade = (prog / 0.05).min(1.0) * (1.0 - prog).powf(1.25);
        if r <= 0.1 || fade <= 0.005 {
            continue;
        }
        // Slightly oblate dome for giant arena floor bombs; nearly spherical 3D
        // pressure dome for Shock Rocket detonations (which hit walls, ceilings,
        // switches, and aerial enemies as well as floors).
        let z_aspect = if sw.is_bomb && sw.end_radius >= 14.0 {
            0.82
        } else if sw.is_bomb {
            0.94
        } else {
            0.92
        };
        let radii = Vec3::new(r, r, r * z_aspect);
        let (sv, sn, sc) = smooth_ellipsoid(sw.position, radii, 3);
        let start = vertices.len() as u32;
        for (vi, _, _) in sc {
            let p = sv[vi as usize];
            let n = sn[vi as usize];
            vertices.push(Vertex {
                position: p.into(),
                color: [sw.color[0], sw.color[1], sw.color[2], fade],
                uv0: [prog, 0.0],
                uv1: [sw.position.z, 0.0],
                weights: [1.0; 2],
                wind: [0.0; 4],
                normal: n.into(),
            });
        }
        let end = vertices.len() as u32;
        if end > start {
            draws.push(PosedDraw {
                material: shockwave_material,
                vertices: start..end,
                center: sw.position,
                lo: sw.position - radii,
                hi: sw.position + radii,
                force_double_sided: false,
            });
        }
    }
}

/// Emits true 3D HDR additive volumetric arcane lightning, forked plasma arcs,
/// counter-spiralling luminous energy streams, and conjuration halo rings for
/// freed cage Teensies (`LaunchAGO(2026)` / `2022`) and their gift-spawn
/// conjuration bursts (`LaunchAGO(3500)`).
///
/// Works together with Palette 5 volumetric glowing spell orbs in `flame.wgsl`
/// (emitted at the Teensie's hands and conjuring item via `visible_flames`) so
/// the magic reads as crisp, crackling, genuinely 3D glowing energy from every
/// viewing angle instead of wonky flat 2D sprite ribbons.
pub fn teensie_magic(
    beams: &[BeamEffect],
    bursts: &[MagicBurst],
    lightning_rings: &[r3_sim::LightningRing],
    suit_beacons: &[r3_sim::SuitBeacon],
    shockwaves: &[r3_sim::ShockwaveBlast],
    elapsed: f32,
    magic_material: usize,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    let start_v = vertices.len() as u32;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);

    #[inline]
    fn hash_f(mut x: u32) -> f32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        (x & 0x00ff_ffff) as f32 / 16_777_215.0
    }

    // Emits a smooth 6-sided 3D glowing tube along `pts` with per-point radii and HDR color.
    fn push_tube(
        pts: &[Vec3],
        radii: &[f32],
        color: [f32; 4],
        vertices: &mut Vec<Vertex>,
        lo: &mut Vec3,
        hi: &mut Vec3,
    ) {
        if pts.len() < 2 || pts.len() != radii.len() {
            return;
        }
        const SIDES: usize = 6;
        let segs = pts.len() - 1;
        let first_dir = (pts[1] - pts[0]).normalize_or(Vec3::X);
        let ref_up = if first_dir.z.abs() > 0.90 { Vec3::X } else { Vec3::Z };
        let mut prev_u = ref_up.cross(first_dir).normalize_or(Vec3::Y);
        let mut rings: Vec<[Vec3; SIDES]> = Vec::with_capacity(pts.len());
        for i in 0..pts.len() {
            let tan = if i == 0 {
                (pts[1] - pts[0]).normalize_or(first_dir)
            } else if i == segs {
                (pts[segs] - pts[segs - 1]).normalize_or(first_dir)
            } else {
                (pts[i + 1] - pts[i - 1]).normalize_or(first_dir)
            };
            let u = (prev_u - tan * prev_u.dot(tan)).normalize_or_zero();
            let u = if u.length_squared() > 1e-4 {
                u
            } else {
                let alt = if tan.z.abs() > 0.90 { Vec3::X } else { Vec3::Z };
                alt.cross(tan).normalize_or(Vec3::Y)
            };
            let v = tan.cross(u).normalize_or(Vec3::Z);
            prev_u = u;
            let r = radii[i];
            let mut ring = [Vec3::ZERO; SIDES];
            for s in 0..SIDES {
                let ang = (s as f32 / SIDES as f32) * std::f32::consts::TAU;
                let (sn, cs) = ang.sin_cos();
                let p = pts[i] + (u * cs + v * sn) * r;
                *lo = lo.min(p);
                *hi = hi.max(p);
                ring[s] = p;
            }
            rings.push(ring);
        }
        let mk = |p: Vec3| Vertex {
            position: p.into(),
            color,
            uv0: [0.5, 0.5],
            uv1: [0.5, 0.5],
            weights: [1.0; 2],
            wind: [0.0; 4],
            normal: [0.0; 3],
        };
        for i in 0..segs {
            for s in 0..SIDES {
                let sn = (s + 1) % SIDES;
                let (a, b, c, d) = (rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]);
                vertices.extend([mk(a), mk(b), mk(c), mk(a), mk(c), mk(d)]);
            }
        }
    }

    // Emits a closed 3D glowing conjuration halo ring at `center` in plane `(u, v)`.
    fn push_ring(
        center: Vec3,
        u: Vec3,
        v: Vec3,
        ring_r: f32,
        tube_r: f32,
        color: [f32; 4],
        vertices: &mut Vec<Vertex>,
        lo: &mut Vec3,
        hi: &mut Vec3,
    ) {
        const SEG: usize = 20;
        let mut pts = Vec::with_capacity(SEG + 1);
        let mut rads = Vec::with_capacity(SEG + 1);
        for i in 0..=SEG {
            let a = (i as f32 / SEG as f32) * std::f32::consts::TAU;
            let (sn, cs) = a.sin_cos();
            pts.push(center + (u * cs + v * sn) * ring_r);
            rads.push(tube_r);
        }
        push_tube(&pts, &rads, color, vertices, lo, hi);
    }

    // 1. Active freed-Teensie casting beams (`2026`), Ghost-summoned storm
    //    lightning bolts (`2025`), Reflux's Awakening sky lightning strikes
    //    (`10031`), Phase 3 Leptys mega-beam (`10032`), crackling scepter/shield/
    //    crawler electric arcs (`10035`), and LockJaw electric shock bolts (`10998`):
    //    crackling 3D forked lightning conduit; `2026` also wraps counter-
    //    spiralling arcane energy ribbons + target halo rings; `10998` wraps
    //    crackling high-voltage arcs directly around the shocked enemy.
    for b in beams {
        if !matches!(b.kind, 2025 | 2026 | 10031 | 10032 | 10035 | 10036 | 10998) {
            continue;
        }
        if b.kind == 10036 {
            // Crisp HDR glowing 3D cyan-gold plasma bolt for `lept_15` player turret shots.
            let mid = b.start.lerp(b.end, 0.55);
            push_tube(
                &[b.start, mid, b.end],
                &[0.06, 0.34, 0.14],
                [0.45, 2.35, 3.25, 0.62],
                vertices,
                &mut lo,
                &mut hi,
            );
            push_tube(
                &[b.start, mid, b.end],
                &[0.025, 0.14, 0.06],
                [3.45, 3.85, 2.85, 0.99],
                vertices,
                &mut lo,
                &mut hi,
            );
            continue;
        }
        let is_storm = b.kind == 2025;
        let is_lockjaw = b.kind == 10998;
        let is_reflux_strike = b.kind == 10031;
        let is_reflux_beam = b.kind == 10032;
        let is_reflux_arc = b.kind == 10035;
        let is_reflux = is_reflux_strike || is_reflux_beam || is_reflux_arc;
        let delta = b.end - b.start;
        let dist = delta.length();
        if dist < 0.08 {
            continue;
        }
        let dir = delta / dist;
        let up_ref = if dir.z.abs() > 0.90 { Vec3::X } else { Vec3::Z };
        let perp_a = up_ref.cross(dir).normalize_or(Vec3::X);
        let perp_b = dir.cross(perp_a).normalize_or(Vec3::Y);
        let ramp = if is_lockjaw {
            1.0
        } else if is_reflux_strike {
            // Blinding instant flash at strike impact, crackling down cleanly over `ttl`.
            (b.ttl / 0.16).clamp(0.18, 1.0)
        } else if is_reflux_beam {
            (b.ttl / 0.12).clamp(0.35, 1.0)
        } else if is_reflux_arc {
            (b.ttl / 0.10).clamp(0.20, 1.0)
        } else if is_storm {
            (b.age / 0.06).clamp(0.65, 1.0)
        } else {
            (b.age / 0.16).clamp(0.35, 1.0)
        };
        let phase = b.handle as f32 * 1.37;

        // Snappy stepped seed gives authentic electric crackle without chaotic flicker.
        let tick = (elapsed
            * if is_lockjaw || is_reflux_arc {
                28.0
            } else if is_storm || is_reflux_strike || is_reflux_beam {
                24.0
            } else {
                18.0
            })
            .floor() as u32;
        let segs = if is_reflux_strike || is_reflux_beam {
            (dist / 1.15).ceil().clamp(12.0, 32.0) as usize
        } else if is_reflux_arc {
            (dist / 0.42).ceil().clamp(6.0, 14.0) as usize
        } else if is_lockjaw {
            (dist / 0.48).ceil().clamp(8.0, 26.0) as usize
        } else if is_storm {
            (dist / 0.85).ceil().clamp(10.0, 28.0) as usize
        } else {
            (dist / 0.55).ceil().clamp(8.0, 22.0) as usize
        };
        let jag_amp = if is_reflux_strike {
            (dist * 0.095).clamp(0.65, 2.15)
        } else if is_reflux_beam {
            (dist * 0.055).clamp(0.55, 1.85)
        } else if is_reflux_arc {
            (dist * 0.14).clamp(0.16, 0.58)
        } else if is_lockjaw {
            (dist * 0.065).clamp(0.16, 0.42)
        } else if is_storm {
            (dist * 0.085).clamp(0.32, 1.15) * ramp
        } else {
            (dist * 0.075).clamp(0.18, 0.55) * ramp
        };

        // Primary 3D crackling lightning bolt (bright white-cyan HDR core + electric plasma sheath)
        let mut bolt_pts = Vec::with_capacity(segs + 1);
        let mut core_r = Vec::with_capacity(segs + 1);
        let mut sheath_r = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let frac = i as f32 / segs as f32;
            let mut p = b.start.lerp(b.end, frac);
            let env = (frac * std::f32::consts::PI).sin();
            if i > 0 && i < segs {
                let s = tick.wrapping_mul(73_856_093) ^ (i as u32).wrapping_mul(19_349_663) ^ (b.handle as u32).wrapping_mul(83_492_791);
                let jx = (hash_f(s) - 0.5) * 2.0 * jag_amp * env;
                let jy = (hash_f(s ^ 0x51a7_33c1) - 0.5) * 2.0 * jag_amp * env;
                let sway = (elapsed * 8.0 - frac * 6.0 + phase).sin() * 0.14 * env;
                p += perp_a * (jx + sway) + perp_b * jy;
            }
            let pulse = 0.78 + 0.32 * (frac * 14.0 - elapsed * 22.0 + phase).sin().max(0.0);
            let w_scale = if is_reflux_strike {
                2.55
            } else if is_reflux_beam {
                3.10
            } else if is_reflux_arc {
                1.05
            } else if is_storm {
                1.35
            } else if is_lockjaw {
                0.88
            } else {
                1.0
            };
            let taper = if is_reflux_arc { (1.0 - frac * 0.65).max(0.25) } else { 1.0 };
            bolt_pts.push(p);
            core_r.push((0.036 + 0.018 * env) * pulse * ramp * w_scale * taper);
            sheath_r.push((0.105 + 0.055 * env) * pulse * ramp * w_scale * taper);
        }
        let sheath_col = if is_reflux_beam {
            [0.65, 0.38, 3.25, 0.46 * ramp]
        } else if is_reflux_strike {
            [0.42, 0.92, 3.40, 0.48 * ramp]
        } else if is_reflux_arc {
            [0.52, 0.85, 3.10, 0.42 * ramp]
        } else if is_lockjaw {
            [0.20, 1.05, 3.15, 0.44]
        } else if is_storm {
            [0.32, 0.85, 2.75, 0.38 * ramp]
        } else {
            [0.24, 0.92, 2.35, 0.36 * ramp]
        };
        let core_col = if is_reflux_strike || is_reflux_beam {
            [3.65, 3.85, 4.75, 0.99 * ramp]
        } else if is_reflux_arc {
            [2.95, 3.45, 4.45, 0.96 * ramp]
        } else if is_lockjaw {
            [2.95, 3.60, 4.45, 0.99]
        } else if is_storm {
            [3.10, 3.45, 4.20, 0.98 * ramp]
        } else {
            [2.45, 3.05, 3.60, 0.96 * ramp]
        };
        push_tube(&bolt_pts, &sheath_r, sheath_col, vertices, &mut lo, &mut hi);
        push_tube(&bolt_pts, &core_r, core_col, vertices, &mut lo, &mut hi);

        // Two forked jagged secondary lightning arcs + dramatic branching forks
        let arc_count = if is_reflux_arc { 1u32 } else { 2u32 };
        for arc_idx in 0..arc_count {
            let arc_tick = ((elapsed * if is_lockjaw || is_reflux_arc { if arc_idx == 0 { 22.0 } else { 31.0 } } else if arc_idx == 0 { 14.0 } else { 21.0 }).floor() as u32).wrapping_add(arc_idx * 977);
            let arc_segs = (segs * 3 / 4).max(5);
            let mut arc_pts = Vec::with_capacity(arc_segs + 1);
            let mut arc_r = Vec::with_capacity(arc_segs + 1);
            let side_bias = if arc_idx == 0 { 1.0 } else { -1.0 };
            for i in 0..=arc_segs {
                let frac = i as f32 / arc_segs as f32;
                let mut p = b.start.lerp(b.end, frac);
                let env = (frac * std::f32::consts::PI).sin();
                if i > 0 && i < arc_segs {
                    let s = arc_tick.wrapping_mul(265_443_5761) ^ (i as u32).wrapping_mul(374_761_393) ^ (b.handle as u32);
                    let ang = frac * 5.2 * side_bias + elapsed * 5.5 * side_bias + arc_idx as f32 * 2.1;
                    let orbit_r = if is_reflux_strike || is_reflux_beam {
                        0.65 + 0.45 * env
                    } else if is_lockjaw || is_reflux_arc {
                        0.19 + 0.12 * env
                    } else {
                        0.28 + 0.14 * env
                    };
                    let orbit = (perp_a * ang.cos() + perp_b * ang.sin()) * orbit_r * env;
                    let jit = (perp_a * (hash_f(s) - 0.5) + perp_b * (hash_f(s ^ 0x9b31_e827) - 0.5)) * (jag_amp * 1.45 * env);
                    p += orbit + jit;
                }
                arc_pts.push(p);
                let aw = if is_reflux_strike || is_reflux_beam { 2.1 } else { 1.0 };
                arc_r.push((0.022 + 0.014 * env) * ramp * aw);
            }
            let col = if is_reflux_beam {
                if arc_idx == 0 {
                    [1.75, 0.65, 3.75, 0.88 * ramp] // intense Leptys violet-blue
                } else {
                    [2.90, 3.25, 4.35, 0.82 * ramp] // white-cyan plasma core arc
                }
            } else if is_reflux {
                if arc_idx == 0 {
                    [0.72, 1.85, 3.85, 0.86 * ramp] // crackling electric azure
                } else {
                    [2.65, 2.95, 4.25, 0.80 * ramp] // hot white-violet fork
                }
            } else if is_lockjaw {
                if arc_idx == 0 {
                    [0.55, 1.95, 3.65, 0.85] // crackling high-voltage cyan-blue
                } else {
                    [2.50, 3.10, 4.05, 0.78] // hot white-cyan fork
                }
            } else if is_storm {
                if arc_idx == 0 {
                    [0.95, 1.85, 3.40, 0.78 * ramp] // crisp electric storm-blue
                } else {
                    [2.45, 2.75, 3.60, 0.70 * ramp] // hot white-cyan fork
                }
            } else if arc_idx == 0 {
                [1.85, 0.38, 2.75, 0.72 * ramp] // crackling royal violet-magenta
            } else {
                [2.50, 1.80, 0.38, 0.65 * ramp] // luminous astral gold
            };
            push_tube(&arc_pts, &arc_r, col, vertices, &mut lo, &mut hi);

            // Crackling branch forks snapping off mid-bolt into thin air
            let fork_count = if is_reflux_strike || is_reflux_beam {
                3
            } else if is_storm || is_lockjaw {
                2
            } else {
                1
            };
            for fk in 0..fork_count {
                let fork_i = ((arc_segs * (fk + 1)) / (fork_count + 1) + (arc_tick as usize % 3)).min(arc_segs - 1);
                let fork_base = arc_pts[fork_i];
                let fs = arc_tick.wrapping_mul(668_265_263) ^ (arc_idx * 4099) ^ (fk as u32 * 8191);
                let f_dir = (dir * 0.55
                    + perp_a * (hash_f(fs) - 0.5) * 1.7
                    + perp_b * (hash_f(fs ^ 0x1357_9bdf) - 0.5) * 1.7)
                    .normalize_or(perp_a);
                let fork_len = if is_reflux_strike || is_reflux_beam {
                    (dist * 0.22).clamp(1.8, 5.2)
                } else if is_reflux_arc {
                    (dist * 0.35).clamp(0.45, 1.4)
                } else {
                    (dist * if is_storm { 0.18 } else if is_lockjaw { 0.14 } else { 0.16 }).clamp(
                        0.35,
                        if is_storm { 2.4 } else if is_lockjaw { 1.05 } else { 1.25 },
                    )
                };
                let f_mid = fork_base + f_dir * (fork_len * 0.52) + perp_b * ((hash_f(fs ^ 0x2468_ace0) - 0.5) * 0.65);
                let f_tip = fork_base + f_dir * fork_len;
                let fw = if is_reflux_strike || is_reflux_beam { 1.9 } else { 1.0 };
                push_tube(
                    &[fork_base, f_mid, f_tip],
                    &[0.028 * ramp * fw, 0.016 * ramp * fw, 0.004],
                    col,
                    vertices,
                    &mut lo,
                    &mut hi,
                );
            }
        }

        if is_reflux_strike {
            // Sizzling radial ground-strike lightning tendrils crawling out from the impact crater!
            for g_idx in 0..5u32 {
                let gs = tick.wrapping_mul(31_415_927) ^ g_idx.wrapping_mul(83_492_791) ^ (b.handle as u32);
                let az = (g_idx as f32 / 5.0) * std::f32::consts::TAU + (hash_f(gs) - 0.5) * 0.55;
                let g_dir = Vec3::new(az.cos(), az.sin(), 0.0);
                let g_side = Vec3::new(-az.sin(), az.cos(), 0.0);
                let g_len = 2.0 + hash_f(gs ^ 0x51a7_33c1) * 2.2;
                let g0 = b.end + Vec3::Z * 0.28;
                let g1 = g0 + g_dir * (g_len * 0.45) + g_side * ((hash_f(gs ^ 0x9b31_e827) - 0.5) * 0.85) + Vec3::Z * 0.35;
                let g2 = g0 + g_dir * g_len + Vec3::Z * 0.08;
                push_tube(
                    &[g0, g1, g2],
                    &[0.055 * ramp, 0.032 * ramp, 0.008],
                    [2.45, 3.15, 4.35, 0.92 * ramp],
                    vertices,
                    &mut lo,
                    &mut hi,
                );
            }
            continue;
        }

        if is_reflux_beam {
            // Wrap Reflux's 50-unit Phase 3 Leptys Mega-Beam in two high-energy
            // counter-spiralling violet/cyan HDR plasma ribbons + muzzle & tip flare rings!
            let h_segs = (dist / 1.4).ceil().clamp(14.0, 36.0) as usize;
            for hi_idx in 0..2u32 {
                let spin = if hi_idx == 0 { 1.0 } else { -1.0 };
                let mut h_pts = Vec::with_capacity(h_segs + 1);
                let mut h_r = Vec::with_capacity(h_segs + 1);
                for i in 0..=h_segs {
                    let frac = i as f32 / h_segs as f32;
                    let env = (frac * std::f32::consts::PI).sin().powf(0.45).max(0.28);
                    let ang = frac * dist * 0.42 * spin - elapsed * 11.5 * spin + phase + hi_idx as f32 * std::f32::consts::PI;
                    let rad = (0.72 + 0.65 * env) * (0.85 + 0.15 * (frac * 10.0 - elapsed * 14.0).sin());
                    let p = b.start.lerp(b.end, frac) + (perp_a * ang.cos() + perp_b * ang.sin()) * rad;
                    h_pts.push(p);
                    h_r.push((0.09 + 0.08 * env) * ramp);
                }
                let h_col = if hi_idx == 0 {
                    [1.65, 0.48, 3.65, 0.72 * ramp]
                } else {
                    [0.36, 2.15, 3.85, 0.68 * ramp]
                };
                push_tube(&h_pts, &h_r, h_col, vertices, &mut lo, &mut hi);
            }
            let r_muzzle = 1.65 + 0.35 * (elapsed * 16.0).sin();
            push_ring(b.start, perp_a, perp_b, r_muzzle, 0.14 * ramp, [1.85, 0.62, 3.85, 0.80 * ramp], vertices, &mut lo, &mut hi);
            let r_tip = 2.1 + 0.55 * (elapsed * 19.0 + 1.2).cos();
            push_ring(b.end, perp_a, perp_b, r_tip, 0.16 * ramp, [0.42, 2.45, 3.95, 0.85 * ramp], vertices, &mut lo, &mut hi);
            continue;
        }

        if is_reflux {
            continue;
        }

        if is_lockjaw {
            // Crackling high-voltage electric arcs snapping directly around the shocked enemy!
            for cage_idx in 0..3u32 {
                let cs = tick.wrapping_mul(41_943_041) ^ cage_idx.wrapping_mul(83_492_791) ^ (b.handle as u32);
                let c_segs = 7usize;
                let mut c_pts = Vec::with_capacity(c_segs + 1);
                let mut c_r = Vec::with_capacity(c_segs + 1);
                let az0 = hash_f(cs) * std::f32::consts::TAU;
                let el0 = (hash_f(cs ^ 0x51a7_33c1) - 0.5) * 1.4;
                let span = 1.65 + hash_f(cs ^ 0x9b31_e827) * 1.3;
                let rad = 0.58 + hash_f(cs ^ 0x1357_9bdf) * 0.42;
                for i in 0..=c_segs {
                    let frac = i as f32 / c_segs as f32;
                    let az = az0 + frac * span;
                    let el = el0 + (frac - 0.5) * 1.1;
                    let s = cs ^ (i as u32).wrapping_mul(19_349_663);
                    let jitter = (hash_f(s) - 0.5) * 0.24;
                    let off = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()) * (rad + jitter);
                    c_pts.push(b.end + off);
                    let env = (frac * std::f32::consts::PI).sin().max(0.25);
                    c_r.push(0.024 * env);
                }
                let c_col = if cage_idx == 0 {
                    [2.80, 3.45, 4.35, 0.94]
                } else {
                    [0.45, 1.85, 3.55, 0.82]
                };
                push_tube(&c_pts, &c_r, c_col, vertices, &mut lo, &mut hi);
            }
            continue;
        }

        if is_storm {
            // Pure storm lightning stops here (no Teensie gift-conjuration plasma helices or target halos).
            continue;
        }

        // Two smooth counter-spiralling 3D arcane plasma helices rushing from Teensie -> gift
        let h_segs = (dist / 0.40).ceil().clamp(10.0, 26.0) as usize;
        for hi_idx in 0..2u32 {
            let spin = if hi_idx == 0 { 1.0 } else { -1.0 };
            let mut h_pts = Vec::with_capacity(h_segs + 1);
            let mut h_r = Vec::with_capacity(h_segs + 1);
            for i in 0..=h_segs {
                let frac = i as f32 / h_segs as f32;
                let env = (frac * std::f32::consts::PI).sin().powf(0.75);
                let ang = frac * dist * 1.35 * spin - elapsed * 7.2 * spin + phase + hi_idx as f32 * std::f32::consts::PI;
                let rad = (0.14 + 0.24 * env) * (0.85 + 0.15 * (frac * 8.0 - elapsed * 9.0).sin());
                let p = b.start.lerp(b.end, frac) + (perp_a * ang.cos() + perp_b * ang.sin()) * rad;
                let bead = ((frac * 4.5 - elapsed * 3.8 + hi_idx as f32 * 0.5).sin().max(0.0)).powi(3);
                h_pts.push(p);
                h_r.push((0.022 + 0.036 * bead) * env.max(0.20) * ramp);
            }
            let h_col = if hi_idx == 0 {
                [0.32, 1.65, 2.45, 0.58 * ramp]
            } else {
                [1.45, 0.45, 2.30, 0.54 * ramp]
            };
            push_tube(&h_pts, &h_r, h_col, vertices, &mut lo, &mut hi);
        }

        // Two counter-tilted glowing 3D conjuration halo rings orbiting the materializing item
        let spin1 = elapsed * 3.2 + phase;
        let r1_u = (Vec3::new(spin1.cos(), spin1.sin(), 0.38 * (spin1 * 0.7).sin())).normalize_or(Vec3::X);
        let r1_v = r1_u.cross(Vec3::new(-spin1.sin(), spin1.cos(), 0.65)).normalize_or(Vec3::Y);
        let r1 = (0.78 + 0.14 * (elapsed * 6.0 + phase).sin()) * ramp;
        push_ring(b.end, r1_u, r1_v, r1, 0.034 * ramp, [0.38, 1.68, 2.55, 0.68 * ramp], vertices, &mut lo, &mut hi);

        let spin2 = -elapsed * 2.5 + phase * 1.4;
        let r2_u = (Vec3::new(spin2.cos(), 0.45 * spin2.sin(), spin2.sin())).normalize_or(Vec3::Y);
        let r2_v = r2_u.cross(Vec3::new(0.55, -spin2.cos(), 0.35)).normalize_or(Vec3::Z);
        let r2 = (0.98 + 0.12 * (elapsed * 5.0 - phase).cos()) * ramp;
        push_ring(b.end, r2_u, r2_v, r2, 0.028 * ramp, [1.85, 0.55, 2.45, 0.58 * ramp], vertices, &mut lo, &mut hi);
    }

    // 2. Final item-spawn conjuration bursts (`LaunchAGO(3500)`): expanding glowing 3D
    //    shockwave rings + radial crackling lightning tendrils fading cleanly over `duration`.
    for burst in bursts {
        let t = (burst.age / burst.duration.max(0.1)).clamp(0.0, 1.0);
        let fade = (1.0 - t).powf(1.4) * (t / 0.08).clamp(0.0, 1.0);
        if fade < 0.02 {
            continue;
        }
        let expand = 0.45 + 2.35 * (1.0 - (1.0 - t).powi(3));
        // Expanding horizontal arcane shockwave ring + tilted golden-violet halo
        push_ring(
            burst.position,
            Vec3::X,
            Vec3::Y,
            expand,
            0.052 * fade,
            [0.45, 1.85, 2.75, 0.80 * fade],
            vertices,
            &mut lo,
            &mut hi,
        );
        let tilt_a = elapsed * 2.8 + burst.seed;
        let tu = Vec3::new(tilt_a.cos(), tilt_a.sin(), 0.55).normalize();
        let tv = tu.cross(Vec3::new(-tilt_a.sin(), tilt_a.cos(), 0.35)).normalize_or(Vec3::Z);
        push_ring(
            burst.position,
            tu,
            tv,
            expand * 0.78,
            0.040 * fade,
            [2.45, 1.75, 0.45, 0.72 * fade],
            vertices,
            &mut lo,
            &mut hi,
        );

        // 6 radial crackling lightning needles bursting outward from the conjured item
        let b_tick = (elapsed * 16.0).floor() as u32;
        for k in 0..6u32 {
            let s = b_tick.wrapping_mul(19_349_663) ^ k.wrapping_mul(73_856_093) ^ (burst.seed.to_bits());
            let az = (k as f32 / 6.0) * std::f32::consts::TAU + burst.seed * 0.3 + (hash_f(s) - 0.5) * 0.4;
            let el = (hash_f(s ^ 0x51a7_33c1) - 0.35) * 1.25;
            let dir = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).normalize_or(Vec3::Z);
            let side = dir.cross(Vec3::Z).normalize_or(Vec3::X);
            let len = expand * (0.75 + 0.45 * hash_f(s ^ 0x9b31_e827));
            let p0 = burst.position + dir * (expand * 0.16);
            let p1 = burst.position + dir * (len * 0.55) + side * ((hash_f(s ^ 0x1357_9bdf) - 0.5) * 0.42);
            let p2 = burst.position + dir * len;
            let col = if k % 2 == 0 {
                [2.20, 2.75, 3.30, 0.85 * fade]
            } else {
                [1.95, 0.52, 2.70, 0.75 * fade]
            };
            push_tube(&[p0, p1, p2], &[0.036 * fade, 0.022 * fade, 0.005], col, vertices, &mut lo, &mut hi);
        }
    }

    // 3. Expanding / converging 3D shockwave & telegraph rings (`LightningRing`):
    //    - Electric blue/violet rings (Reflux scepter rings, sky-strike craters,
    //      telegraph circles): crackling jagged electric white-cyan lightning rings.
    //    - Warm fiery blast rings (`cr > cb * 1.35`, Shock Rocket & bomb Mach rings):
    //      smooth incandescent gold-amber shockwave rings with subtle thermal ripple.
    for ring in lightning_rings {
        let t = (ring.age / ring.duration.max(0.05)).clamp(0.0, 1.0);
        let fade = (t / 0.10).clamp(0.0, 1.0) * (1.0 - t).powf(1.2);
        if fade < 0.02 {
            continue;
        }
        let ease = 1.0 - (1.0 - t).powi(2);
        let r = ring.start_radius + (ring.end_radius - ring.start_radius) * ease;
        let [cr, cg, cb] = ring.color;
        let is_fiery = cr > cb * 1.35;
        let segs = if r > 8.0 || is_fiery { 36usize } else { 24usize };
        let r_tick = (elapsed * 22.0).floor() as u32;
        let jag = if is_fiery {
            (r * 0.014).clamp(0.008, 0.055)
        } else {
            (r * 0.065).clamp(0.05, 0.45)
        };
        let mut pts = Vec::with_capacity(segs + 1);
        let mut core_r = Vec::with_capacity(segs + 1);
        let mut halo_r = Vec::with_capacity(segs + 1);
        let tube_scale = if is_fiery {
            (r * 0.042).clamp(0.045, 0.24)
        } else {
            (r * 0.035).clamp(0.035, 0.22)
        };
        for i in 0..=segs {
            let idx = i % segs;
            let ang = (idx as f32 / segs as f32) * std::f32::consts::TAU;
            let (jr, jz) = if is_fiery {
                // Smooth heat-shimmer ripple along the expanding Mach blast wave.
                let w = (ang * 5.0 + elapsed * 9.0 + ring.seed).sin() * jag;
                let wz = (ang * 3.0 - elapsed * 7.0 + ring.seed * 1.7).cos() * jag * 0.6;
                (w, wz)
            } else {
                let s = r_tick.wrapping_mul(19_349_663) ^ (idx as u32).wrapping_mul(73_856_093) ^ ring.seed.to_bits();
                ((hash_f(s) - 0.5) * 2.0 * jag, (hash_f(s ^ 0x51a7_33c1) - 0.5) * 1.4 * jag)
            };
            let (sn, cs) = ang.sin_cos();
            pts.push(ring.position + Vec3::new(cs * (r + jr), sn * (r + jr), jz));
            core_r.push(tube_scale * 0.55 * fade.max(0.35));
            halo_r.push(tube_scale * (if is_fiery { 1.85 } else { 1.65 }) * fade.max(0.35));
        }
        if is_fiery {
            let subtle = ring.end_radius < 6.0;
            let halo_a = if subtle { 0.24 } else { 0.55 };
            let core_a = if subtle { 0.54 } else { 0.96 };
            let core_col = if subtle { [2.5, 2.3, 1.9, core_a * fade] } else { [4.15, 3.25, 1.65, core_a * fade] };
            push_tube(&pts, &halo_r, [cr * 1.65, cg * 1.50, cb * 1.25, halo_a * fade], vertices, &mut lo, &mut hi);
            push_tube(&pts, &core_r, core_col, vertices, &mut lo, &mut hi);
        } else {
            push_tube(&pts, &halo_r, [cr * 1.9, cg * 2.1, cb * 2.8, 0.45 * fade], vertices, &mut lo, &mut hi);
            push_tube(&pts, &core_r, [2.85, 3.35, 4.30, 0.94 * fade], vertices, &mut lo, &mut hi);
        }
    }

    // 4. Diegetic 3D suit beacon glows (`Tower_40` Phase 1 blue LockJaw / red
    //    Heavy Metal Fist cans — zero text): pulsing base halo + 3 rising translucent
    //    HDR energy rings + 3 spiralling ascending light ribbons wrapping each can.
    for beacon in suit_beacons {
        let [br, bg, bb] = beacon.color;
        let inten = beacon.intensity.clamp(0.4, 2.0);
        let pulse = 0.82 + 0.18 * (elapsed * 4.2 + beacon.seed).sin();
        let base_c = beacon.position + Vec3::Z * 0.25;
        // Pulsing ground/base halo ring hugging the powerup can.
        push_ring(
            base_c,
            Vec3::X,
            Vec3::Y,
            1.28 + 0.14 * pulse,
            0.085 * inten,
            [br * 2.1 * inten, bg * 2.1 * inten, bb * 2.1 * inten, 0.62 * pulse],
            vertices,
            &mut lo,
            &mut hi,
        );
        push_ring(
            base_c,
            Vec3::X,
            Vec3::Y,
            1.28 + 0.14 * pulse,
            0.032 * inten,
            [br * 3.4 + 0.9, bg * 3.4 + 0.9, bb * 3.4 + 0.9, 0.92 * pulse],
            vertices,
            &mut lo,
            &mut hi,
        );
        // 3 staggered rising energy halo rings lifting smoothly around the can.
        for k in 0..3u32 {
            let cyc = (elapsed * 0.72 + beacon.seed * 0.17 + k as f32 / 3.0).fract();
            let env = (cyc / 0.18).min(1.0) * (1.0 - cyc).powf(1.25);
            if env < 0.03 {
                continue;
            }
            let z = 0.22 + cyc * 3.35;
            let rad = 1.08 + 0.42 * (cyc * std::f32::consts::PI).sin();
            let tilt = 0.14 * (elapsed * 1.8 + k as f32 * 2.1 + beacon.seed).sin();
            let u = Vec3::new(1.0, 0.0, tilt).normalize();
            let v = Vec3::new(0.0, 1.0, -tilt * 0.7).normalize();
            push_ring(
                beacon.position + Vec3::Z * z,
                u,
                v,
                rad,
                0.068 * env * inten,
                [br * 2.2 * inten, bg * 2.2 * inten, bb * 2.2 * inten, 0.56 * env],
                vertices,
                &mut lo,
                &mut hi,
            );
            push_ring(
                beacon.position + Vec3::Z * z,
                u,
                v,
                rad,
                0.026 * env * inten,
                [br * 3.2 + 0.8, bg * 3.2 + 0.8, bb * 3.2 + 0.8, 0.88 * env],
                vertices,
                &mut lo,
                &mut hi,
            );
        }
        // 3 gently spiralling luminous vertical beacon ribbons rising around the can.
        const RIB_SEGS: usize = 12;
        for k in 0..3u32 {
            let base_ang = elapsed * 1.9 + beacon.seed + (k as f32 / 3.0) * std::f32::consts::TAU;
            let mut pts = Vec::with_capacity(RIB_SEGS + 1);
            let mut rads = Vec::with_capacity(RIB_SEGS + 1);
            for i in 0..=RIB_SEGS {
                let f = i as f32 / RIB_SEGS as f32;
                let ang = base_ang + f * 2.65;
                let r = 1.06 + 0.18 * (f * std::f32::consts::PI).sin() - 0.14 * f;
                let z = 0.15 + f * 3.45;
                pts.push(beacon.position + Vec3::new(ang.cos() * r, ang.sin() * r, z));
                let w = (f * std::f32::consts::PI).sin().powf(0.7) * 0.055 * inten * pulse;
                rads.push(w.max(0.008));
            }
            push_tube(
                &pts,
                &rads,
                [br * 2.4 * inten, bg * 2.4 * inten, bb * 2.4 * inten, 0.58 * pulse],
                vertices,
                &mut lo,
                &mut hi,
            );
        }
    }

    // 5. Blazing HDR radial molten ember streaks & detonation flare columns for
    //    `lept_15` floor missile/bomb shockwaves and Shock Rocket powerup blasts
    //    (scaled proportionally to `sw.end_radius` for crisp bloom & spark motion).
    for sw in shockwaves {
        if !sw.is_bomb {
            continue;
        }
        let prog = (sw.age / sw.duration.max(0.05)).clamp(0.0, 1.0);
        if prog > 0.82 {
            continue;
        }
        let fade = (1.0 - prog / 0.82).powf(1.3);
        let blast_scale = (sw.end_radius / 22.0).clamp(0.22, 1.4);
        let floor_bound = sw.end_radius >= 14.0;
        let [cr, cg, cb] = sw.color;
        // Brief searing vertical energy flash spire right at ground zero (`prog < 0.34`).
        if prog < 0.34 {
            let flash_e = (1.0 - prog / 0.34).powi(2);
            let h = (10.5 + prog * 18.0) * blast_scale;
            let spire = [sw.position, sw.position + Vec3::Z * (h * 0.45), sw.position + Vec3::Z * h];
            let r_outer = [1.45 * blast_scale * flash_e, 0.95 * blast_scale * flash_e, 0.08 * blast_scale];
            let r_inner = [0.62 * blast_scale * flash_e, 0.36 * blast_scale * flash_e, 0.03 * blast_scale];
            push_tube(&spire, &r_outer, [cr * 2.8, cg * 2.1, cb * 1.4, 0.55 * flash_e], vertices, &mut lo, &mut hi);
            push_tube(&spire, &r_inner, [4.2, 3.8, 2.9, 0.96 * flash_e], vertices, &mut lo, &mut hi);
        }
        // 12 ballistic glowing molten spark streaks arcing outward along the blast wave.
        const SPARKS: u32 = 12;
        for k in 0..SPARKS {
            let h0 = sw.seed.to_bits() ^ k.wrapping_mul(265_443_5761);
            let ang = (k as f32 / SPARKS as f32) * std::f32::consts::TAU + (hash_f(h0) - 0.5) * 0.42;
            let spd_xy = (16.0 + hash_f(h0 ^ 0x51a7_33c1) * 18.0) * blast_scale;
            let v_z = if floor_bound {
                (8.5 + hash_f(h0 ^ 0x9b31_e827) * 11.5) * blast_scale
            } else {
                // Full 3D spherical scatter for Shock Rockets (walls, ceilings, aerial hits).
                ((hash_f(h0 ^ 0x9b31_e827) - 0.25) * 20.0) * blast_scale
            };
            let t_now = sw.age;
            let t_prev = (t_now - 0.075).max(0.0);
            let grav = 11.0 * blast_scale.max(0.55);
            let at = |tt: f32| {
                let d = spd_xy * tt * (1.0 - 0.35 * tt);
                let z_raw = v_z * tt - grav * tt * tt;
                let z = if floor_bound { z_raw.max(0.2) } else { z_raw };
                sw.position + Vec3::new(ang.cos() * d, ang.sin() * d, z)
            };
            let p0 = at(t_prev);
            let p1 = at(t_now);
            if p0.distance_squared(p1) > 0.008 {
                let w = (0.16 * blast_scale.sqrt() * fade).max(0.022);
                push_tube(&[p0, p1], &[w * 0.35, w], [3.6 * cr, 2.8 * cg + 0.7, 1.5 * cb + 0.3, 0.92 * fade], vertices, &mut lo, &mut hi);
            }
        }
    }

    let end_v = vertices.len() as u32;
    if end_v > start_v {
        draws.push(PosedDraw {
            material: magic_material,
            vertices: start_v..end_v,
            center: (lo + hi) * 0.5,
            lo,
            hi,
            force_double_sided: true,
        });
    }
}

/// Emits real 3D dynamic effects above our custom boiling cauldron waterline:
/// 1. Rising translucent glowing emerald-chartreuse 3D potion bubbles (geodesic spheres
///    tagged with `weights.y = 3.0` for `water.wgsl`'s `shade_potion_bubble`) that bud
///    from the brew, wobble lazily upward, and pop cleanly.
/// 2. Glossy glowing 3D potion splash droplets launching in parabolic arcs directly out
///    of each of the 7 3D boiling blisters at the exact moment it bursts (`CAULDRON_POP_U`).
/// 3. Soft swirling emerald-lime cauldron steam wisps drifting gently above the brew.
#[allow(clippy::too_many_arguments)]
pub fn cauldron_effects(
    center: Vec3,
    radius: f32,
    elapsed: f32,
    water_material: usize,
    steam_material: usize,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    let emit_sphere = |pos: Vec3, radii: Vec3, subdivisions: u32, weight_y: f32, alpha: f32, vertices: &mut Vec<Vertex>, draws: &mut Vec<PosedDraw>| {
        let (sv, sn, sc) = smooth_ellipsoid(pos, radii, subdivisions);
        let start = vertices.len() as u32;
        for (vi, uv0, uv1) in sc {
            let p = sv[vi as usize];
            let n = sn[vi as usize];
            vertices.push(Vertex {
                position: p.into(),
                color: [1.0, 1.0, 1.0, alpha],
                uv0,
                uv1,
                weights: [1.0, weight_y],
                wind: [0.0; 4],
                normal: n.into(),
            });
        }
        let end = vertices.len() as u32;
        if end > start {
            draws.push(PosedDraw {
                material: water_material,
                vertices: start..end,
                center: pos,
                lo: pos - radii,
                hi: pos + radii,
                force_double_sided: false,
            });
        }
    };

    // 1. Synchronized 3D pop-splash droplets erupting out of every bursting 3D boil blister.
    let domes = super::level::cauldron_dome_states(radius, elapsed);
    for d in &domes {
        if d.u < super::level::CAULDRON_POP_U || d.u > super::level::CAULDRON_POP_U + 0.34 {
            continue;
        }
        let p = ((d.u - super::level::CAULDRON_POP_U) / 0.34).clamp(0.0, 1.0);
        let origin = center + Vec3::new(d.dx, d.dy, 0.14);
        for k in 0..4u32 {
            let h = d.cycle_id.wrapping_mul(2654435761) ^ k.wrapping_mul(2246822519);
            let ang = ((h & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
            let spd_xy = 0.75 + (((h >> 16) & 0xff) as f32 / 255.0) * 1.15;
            let peak_z = 0.65 + (((h >> 24) & 0xff) as f32 / 255.0) * 0.95;
            let arc_z = 4.0 * peak_z * p * (1.0 - p);
            let pos = origin + Vec3::new(ang.cos() * spd_xy * p, ang.sin() * spd_xy * p, arc_z);
            let r = (0.065 + 0.045 * (1.0 - p)) * (1.0 - (p * 1.15 - 0.15).max(0.0).powi(3));
            if r > 0.015 {
                let stretch = 1.0 + 0.35 * (1.0 - 2.0 * p).abs();
                emit_sphere(pos, Vec3::new(r, r, r * stretch), 1, 1.80, 1.0, vertices, draws);
            }
        }
    }

    // 2. Rising glossy translucent 3D emerald potion bubbles floating upward from the brew.
    const BUBBLE_COUNT: usize = 12;
    for i in 0..BUBBLE_COUNT {
        let seed = ((i as u32).wrapping_add(1)).wrapping_mul(747796405).wrapping_add(2891336453);
        let speed = 0.20 + ((seed & 0xff) as f32 / 255.0) * 0.14;
        let phase = (((seed >> 8) & 0xffff) as f32) / 65535.0;
        let cyc = elapsed * speed + phase;
        let id = cyc.floor() as u32;
        let u = cyc.fract();

        let h1 = (id.wrapping_mul(1664525) ^ seed).wrapping_mul(2246822519);
        let h2 = h1.rotate_left(11).wrapping_mul(2654435761);
        let ang = ((h1 & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
        let r_frac = 0.10 + (((h2 & 0xffff) as f32 / 65535.0).sqrt()) * 0.68;
        let base_r = 0.13 + (((h1 >> 16) & 0xff) as f32 / 255.0) * 0.18;
        let max_h = 2.4 + (((h2 >> 16) & 0xff) as f32 / 255.0) * 4.4;

        // Smooth grow-in out of the brew (0..0.14), gentle drift upward, brief swell & clean pop (0.88..1.0).
        let grow = (u / 0.14).clamp(0.0, 1.0);
        let grow_s = grow * grow * (3.0 - 2.0 * grow);
        let pop_fade = 1.0 - ((u - 0.88) / 0.12).clamp(0.0, 1.0);
        let alpha = grow_s * pop_fade;
        if alpha <= 0.02 {
            continue;
        }
        let wobble_t = elapsed * (2.6 + (i as f32) * 0.21) + phase * std::f32::consts::TAU;
        let drift_x = ang.cos() * r_frac * radius + wobble_t.sin() * 0.28 * u;
        let drift_y = ang.sin() * r_frac * radius + (wobble_t * 0.83).cos() * 0.28 * u;
        let z = 0.05 + u.powf(0.92) * max_h;
        let r = base_r * (0.45 + 0.65 * grow_s) * (1.0 + 0.14 * (1.0 - pop_fade));
        let squash = 1.0 + 0.09 * (wobble_t * 1.4).sin();
        let radii = Vec3::new(r * squash, r * squash, r / squash);
        emit_sphere(center + Vec3::new(drift_x, drift_y, z), radii, 2, 3.0, alpha, vertices, draws);
    }

    // 3. Swirling luminous emerald cauldron steam wisps rising above the brew.
    const STEAM_COUNT: usize = 16;
    let steam_start = vertices.len() as u32;
    let mut s_sum = Vec3::ZERO;
    let mut s_lo = Vec3::splat(f32::INFINITY);
    let mut s_hi = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..STEAM_COUNT {
        let seed = ((i as u32).wrapping_add(17)).wrapping_mul(2654435761);
        let speed = 0.14 + ((seed & 0xff) as f32 / 255.0) * 0.08;
        let phase = (i as f32) / STEAM_COUNT as f32;
        let cyc = elapsed * speed + phase;
        let id = cyc.floor() as u32;
        let u = cyc.fract();

        let h1 = (id.wrapping_mul(1103515245) ^ seed).wrapping_mul(2246822519);
        let ang0 = ((h1 & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
        let rad0 = radius * (0.08 + (((h1 >> 16) & 0xff) as f32 / 255.0) * 0.52);
        // Gentle rising spiral vortex curl above the cauldron mouth.
        let swirl_ang = ang0 + u * 1.35 + (elapsed * 0.45 + phase * 6.28).sin() * 0.25;
        let rad = rad0 * (1.0 - 0.15 * u) + u * 0.65;
        let pos = center + Vec3::new(swirl_ang.cos() * rad, swirl_ang.sin() * rad, 0.45 + u * 6.2);

        let fade_in = (u / 0.22).clamp(0.0, 1.0);
        let fade_out = 1.0 - ((u - 0.35) / 0.65).clamp(0.0, 1.0);
        let alpha = fade_in * fade_in * fade_out * fade_out * 0.085;
        if alpha <= 0.002 {
            continue;
        }
        let size = 1.15 + u * 1.85;
        let spin = (phase * 6.283 + elapsed * (0.28 + (i % 3) as f32 * 0.10)) * if i % 2 == 0 { 1.0 } else { -1.0 };
        let (sn, cs) = spin.sin_cos();
        let a = (right * cs + up * sn) * size;
        let mut b = (-right * sn + up * cs) * size;
        if a.cross(b).dot(eye - pos) < 0.0 {
            b = -b;
        }
        let col = [0.36, 0.96, 0.18, alpha];
        let corner = |p: Vec3, uv: [f32; 2]| Vertex {
            position: p.into(),
            color: col,
            uv0: uv,
            uv1: uv,
            weights: [1.0; 2],
            wind: [0.0; 4],
            normal: [0.0; 3],
        };
        let tl = pos - a + b;
        let tr = pos + a + b;
        let bl = pos - a - b;
        let br = pos + a - b;
        for q in [tl, tr, bl, br] {
            s_lo = s_lo.min(q);
            s_hi = s_hi.max(q);
        }
        s_sum += pos * 6.0;
        vertices.extend([
            corner(tl, [0.0, 0.0]),
            corner(bl, [0.0, 1.0]),
            corner(br, [1.0, 1.0]),
            corner(tl, [0.0, 0.0]),
            corner(br, [1.0, 1.0]),
            corner(tr, [1.0, 0.0]),
        ]);
    }
    let steam_end = vertices.len() as u32;
    if steam_end > steam_start {
        draws.push(PosedDraw {
            material: steam_material,
            vertices: steam_start..steam_end,
            center: s_sum / (steam_end - steam_start) as f32,
            lo: s_lo,
            hi: s_hi,
            force_double_sided: true,
        });
    }
}

/// Lightweight glistening water droplets dripping off Rayman for a few seconds
/// after he climbs out of water (`wetness > 0.12`). Emits at most 8 small
/// alpha-blended teardrop billboards in a single draw call.
#[allow(clippy::too_many_arguments)]
pub fn wet_drips(
    origin: Vec3,
    wetness: f32,
    elapsed: f32,
    material: usize,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    if wetness <= 0.12 || origin.distance_squared(eye) > 35.0 * 35.0 {
        return;
    }
    let count = ((wetness * 8.0).round() as usize).clamp(2, 8);
    let start = vertices.len() as u32;
    let mut sum = Vec3::ZERO;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let view_n = (eye - origin).normalize_or(Vec3::Z);
    for i in 0..count {
        let seed = ((i as u32).wrapping_add(3)).wrapping_mul(747796405).wrapping_add(2891336453);
        let rate = 1.65 + ((seed & 0xff) as f32 / 255.0) * 0.85;
        let phase = (((seed >> 8) & 0xffff) as f32) / 65535.0;
        let cyc = elapsed * rate + phase;
        let id = cyc.floor() as u32;
        let u = cyc.fract();
        let h = (id.wrapping_mul(1664525) ^ seed).wrapping_mul(2246822519);
        let ang = ((h & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
        let rad = 0.14 + (((h >> 16) & 0xff) as f32 / 255.0) * 0.34;
        let z0 = 0.45 + (((h >> 24) & 0xff) as f32 / 255.0) * 1.15;
        // Gravity fall from body/gloves/hoodie down toward feet, fading cleanly at ground.
        let fall = 1.35 * u * u;
        let z = z0 - fall;
        if z < 0.04 {
            continue;
        }
        let fade = (u / 0.15).min(1.0) * (1.0 - ((u - 0.72) / 0.28).clamp(0.0, 1.0));
        let alpha = (fade * wetness * 0.68).clamp(0.0, 0.72);
        if alpha <= 0.03 {
            continue;
        }
        let pos = origin + Vec3::new(ang.cos() * rad, ang.sin() * rad, z);
        let hw = 0.026 + 0.012 * wetness;
        let hh = hw * (1.45 + 0.9 * u);
        let a = right * hw;
        let b = up * hh;
        let tl = pos - a + b;
        let tr = pos + a + b;
        let bl = pos - a - b;
        let br = pos + a - b;
        for q in [tl, tr, bl, br] {
            lo = lo.min(q);
            hi = hi.max(q);
        }
        sum += pos * 6.0;
        let col = [0.78, 0.90, 1.0, alpha];
        let v = |p: Vec3, uv: [f32; 2]| Vertex {
            position: p.into(),
            color: col,
            uv0: uv,
            uv1: uv,
            weights: [1.0; 2],
            wind: [0.0; 4],
            normal: view_n.into(),
        };
        vertices.extend([v(tl, [0.0, 0.0]), v(bl, [0.0, 1.0]), v(br, [1.0, 1.0]), v(tl, [0.0, 0.0]), v(br, [1.0, 1.0]), v(tr, [1.0, 0.0])]);
    }
    let end = vertices.len() as u32;
    if end > start {
        draws.push(PosedDraw {
            material,
            vertices: start..end,
            center: sum / (end - start) as f32,
            lo,
            hi,
            force_double_sided: true,
        });
    }
}

/// Active 3D ballistic water splash burst triggered when Rayman jumps into a
/// water pool (`curtain == false`) or leaps through a vertical waterfall curtain
/// such as `wood_10`'s intro water stream (`curtain == true`).
#[derive(Debug, Clone)]
pub struct WaterSplashBurst {
    pub origin: Vec3,
    /// Directional momentum carried from the jumper into the spray plume.
    pub carry: Vec3,
    /// Surface normal (`Vec3::Z` for pools, waterfall normal for curtains).
    pub normal: Vec3,
    /// Splash energy multiplier (`0.45..=1.8`).
    pub intensity: f32,
    /// True for a waterfall jump-through curtain burst; false for a horizontal pool plunge.
    pub curtain: bool,
    /// Elapsed age in seconds.
    pub age: f32,
    /// Lifetime in seconds.
    pub duration: f32,
    pub seed: u32,
}

/// Emits frothy splash crowns, spray mist puffs, and velocity-elongated flying
/// water droplets for all active [`WaterSplashBurst`] instances in a single
/// alpha-blended draw call (`water_droplet_material`).
#[allow(clippy::too_many_arguments)]
pub fn water_splashes(
    splashes: &[WaterSplashBurst],
    material: usize,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    vertices: &mut Vec<Vertex>,
    draws: &mut Vec<PosedDraw>,
) {
    if splashes.is_empty() {
        return;
    }
    let start = vertices.len() as u32;
    let mut sum = Vec3::ZERO;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);

    let mut push_quad = |pos: Vec3, axis_a: Vec3, axis_b: Vec3, color: [f32; 4]| {
        let view_n = (eye - pos).normalize_or(Vec3::Z);
        let tl = pos - axis_a + axis_b;
        let tr = pos + axis_a + axis_b;
        let bl = pos - axis_a - axis_b;
        let br = pos + axis_a - axis_b;
        for q in [tl, tr, bl, br] {
            lo = lo.min(q);
            hi = hi.max(q);
        }
        sum += pos * 6.0;
        let v = |p: Vec3, uv: [f32; 2]| Vertex {
            position: p.into(),
            color,
            uv0: uv,
            uv1: uv,
            weights: [1.0; 2],
            wind: [0.0; 4],
            normal: view_n.into(),
        };
        vertices.extend([
            v(tl, [0.0, 0.0]),
            v(bl, [0.0, 1.0]),
            v(br, [1.0, 1.0]),
            v(tl, [0.0, 0.0]),
            v(br, [1.0, 1.0]),
            v(tr, [1.0, 0.0]),
        ]);
    };

    for s in splashes {
        if s.age < 0.0 || s.age >= s.duration || s.origin.distance_squared(eye) > 95.0 * 95.0 {
            continue;
        }
        let t = s.age;
        let u = (t / s.duration).clamp(0.0, 1.0);
        let intensity = s.intensity.clamp(0.45, 1.85);
        let n_dir = s.normal.normalize_or(Vec3::Z);
        let ref_axis = if n_dir.z.abs() > 0.85 { Vec3::X } else { Vec3::Z };
        let tang_u = ref_axis.cross(n_dir).normalize_or(Vec3::X);
        let tang_v = n_dir.cross(tang_u).normalize_or(Vec3::Y);

        let hash_f = |i: u32, salt: u32| -> f32 {
            let h = (s.seed.wrapping_mul(1664525) ^ i.wrapping_mul(747796405) ^ salt.wrapping_mul(2246822519))
                .wrapping_mul(2654435761);
            ((h >> 8) & 0xffff) as f32 / 65535.0
        };

        // 1. Expanding aerated whitewater crown / breakthrough mist sheet.
        let mist_count = if s.curtain { 16 } else { 18 };
        let mist_life = (s.duration * 0.62).max(0.35);
        if t < mist_life {
            let mu = (t / mist_life).clamp(0.0, 1.0);
            let fade = (mu / 0.14).min(1.0) * (1.0 - ((mu - 0.35) / 0.65).clamp(0.0, 1.0));
            for i in 0..mist_count {
                let r0 = hash_f(i, 11);
                let r1 = hash_f(i, 23);
                let r2 = hash_f(i, 37);
                let ang = (i as f32 / mist_count as f32) * std::f32::consts::TAU + (r0 - 0.5) * 0.32;
                let radial = tang_u * ang.cos() + tang_v * ang.sin();
                let (pos, size, alpha) = if s.curtain {
                    let spread = (0.30 + 1.15 * r1) * intensity;
                    let vel = radial * (1.2 + 2.0 * r1) * intensity
                        + s.carry * (0.55 + 0.45 * r2)
                        + n_dir * (1.4 + 1.8 * r0) * intensity
                        + Vec3::Z * (0.35 + 1.05 * r0);
                    let p = s.origin + n_dir * 0.35 + radial * (0.22 * spread) + vel * t - Vec3::Z * (4.8 * t * t);
                    let sz = (0.22 + 0.28 * r2) * intensity * (0.62 + 0.95 * mu);
                    (p, sz, (fade * (0.54 + 0.18 * r0)).clamp(0.0, 0.72))
                } else {
                    let out_speed = (1.5 + 2.4 * r1) * intensity;
                    let up_speed = (2.6 + 2.8 * r2) * intensity;
                    let p = s.origin
                        + radial * (0.25 + out_speed * t * 0.72)
                        + s.carry * (t * 0.35)
                        + Vec3::Z * (up_speed * t - 6.8 * t * t).max(-0.08);
                    let sz = (0.26 + 0.34 * r0) * intensity * (0.55 + 1.25 * mu);
                    (p, sz, (fade * (0.54 + 0.20 * r1)).clamp(0.0, 0.76))
                };
                if alpha <= 0.02 {
                    continue;
                }
                let col = [0.84, 0.95, 1.0, alpha];
                push_quad(pos, right * size, up * size, col);
            }
        }

        // 2. Ballistic glistening water droplets arcing outward & downward under gravity,
        //    elongated along their flight velocity vector so they read as crisp liquid spray.
        let drop_count = ((if s.curtain { 34.0 } else { 32.0 }) * intensity.sqrt()).round() as u32;
        let gravity = if s.curtain { 12.5 } else { 15.0 };
        let fade_out = (1.0 - ((u - 0.58) / 0.42).clamp(0.0, 1.0)) * (u / 0.05).min(1.0);
        for i in 0..drop_count {
            let r0 = hash_f(i, 53);
            let r1 = hash_f(i, 71);
            let r2 = hash_f(i, 97);
            let r3 = hash_f(i, 131);
            let ang = (i as f32 / drop_count as f32) * std::f32::consts::TAU + (r0 - 0.5) * 0.45;
            let radial = tang_u * ang.cos() + tang_v * ang.sin();
            let v0 = if s.curtain {
                radial * (1.5 + 3.0 * r1) * intensity
                    + s.carry * (0.55 + 0.65 * r2)
                    + n_dir * ((0.5 + 2.4 * r3) * intensity)
                    + Vec3::Z * (0.45 + 2.1 * r0) * intensity
            } else {
                radial * (1.6 + 3.6 * r1) * intensity
                    + s.carry * 0.35
                    + Vec3::Z * (4.2 + 5.4 * r2) * intensity
            };
            let pos = s.origin + radial * (0.18 + 0.32 * r3) + v0 * t - Vec3::Z * (0.5 * gravity * t * t);
            if !s.curtain && pos.z < s.origin.z - 0.22 {
                continue;
            }
            let vel = v0 - Vec3::Z * (gravity * t);
            let speed = vel.length();
            let hw = (0.048 + 0.068 * r3) * intensity * (1.0 - 0.35 * u);
            let streak = (1.35 + (speed * 0.14).min(2.2)) * hw;
            // Align the droplet's long axis along its screen-projected flight direction.
            let view_dir = (eye - pos).normalize_or(Vec3::Z);
            let along = (vel - view_dir * vel.dot(view_dir)).normalize_or(up);
            let across = view_dir.cross(along).normalize_or(right);
            let alpha = (fade_out * (0.68 + 0.24 * r1)).clamp(0.0, 0.92);
            if alpha <= 0.02 {
                continue;
            }
            let bright = 0.80 + 0.20 * r2;
            let col = [0.76 * bright + 0.16, 0.91 * bright + 0.08, 1.0, alpha];
            push_quad(pos, across * hw, along * streak, col);
        }
    }

    let end = vertices.len() as u32;
    if end > start {
        draws.push(PosedDraw {
            material,
            vertices: start..end,
            center: sum / (end - start) as f32,
            lo,
            hi,
            force_double_sided: true,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r3_data::level::memory::FileId;

    fn sprite(material: Option<Ptr>, look: TrailLook) -> Sprite {
        Sprite { material, look, position: Vec3::new(0.0, 5.0, 0.0), size: 0.5, axes: [Vec3::X, Vec3::Z], color: [1.0, 0.5, 0.25, 0.75], uv: [0.0, 0.0, 1.0, 1.0] }
    }

    #[test]
    fn squares_face_the_eye_and_runs_of_a_material_are_one_draw() {
        let (m1, m2) = (Ptr::new(FileId::Fix, 0x10), Ptr::new(FileId::Fix, 0x20));
        let materials: HashMap<_, _> = [(m1, 3), (m2, 4)].into();
        let sprites = [sprite(Some(m1), TrailLook::Facing), sprite(Some(m1), TrailLook::Across), sprite(None, TrailLook::Facing), sprite(Some(m2), TrailLook::Across)];
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        // looking along +Y from the origin: right is +X, up +Z
        squares(&sprites, &materials, Vec3::ZERO, Vec3::X, Vec3::Z, &mut vertices, &mut draws);
        assert_eq!(vertices.len(), 18);
        assert_eq!(draws.iter().map(|d| (d.material, d.vertices.clone())).collect::<Vec<_>>(), [(3, 0..12), (4, 12..18)]);
        for tri in vertices.chunks_exact(3) {
            let p = tri.iter().map(|v| Vec3::from(v.position)).collect::<Vec<_>>();
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            assert!(normal.dot(-p[0]) > 0.0, "counter-clockwise seen from the eye");
            assert!(p.iter().all(|q| (q.x.abs() - 0.5).abs() < 1e-6 && ((q.z.abs()) - 0.5).abs() < 1e-6));
        }
        assert_eq!(vertices[0].color, [1.0, 0.5, 0.25, 0.75]);
    }

    #[test]
    fn sorcerer_bubbles_emit_outward_refractive_dome_orb_and_conduit() {
        let beams = [
            BeamEffect {
                handle: 7,
                kind: 2021,
                start: Vec3::new(0.0, 0.0, 2.0),
                end: Vec3::new(10.0, 0.0, 2.0),
                material: None,
                width: 0.3,
                ttl: 0.1,
                age: 0.0,
            },
            // Non-2021 beams (e.g. LockJaw lightning) must not generate sorcerer domes.
            BeamEffect {
                handle: 8,
                kind: 10020,
                start: Vec3::new(0.0, 5.0, 2.0),
                end: Vec3::new(6.0, 5.0, 2.0),
                material: None,
                width: 0.2,
                ttl: 0.1,
                age: 0.0,
            },
        ];
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        sorcerer_bubbles(&beams, 1.25, 42, &mut vertices, &mut draws);
        assert_eq!(draws.len(), 3, "dome + hand orb + conduit tube");
        assert!(draws.iter().all(|d| d.material == 42));
        for d in &draws {
            for tri in vertices[d.vertices.start as usize..d.vertices.end as usize].chunks_exact(3) {
                let p: Vec<Vec3> = tri.iter().map(|v| Vec3::from(v.position)).collect();
                let n_avg: Vec3 = tri.iter().map(|v| Vec3::from(v.normal)).sum();
                for v in tri {
                    let len = Vec3::from(v.normal).length();
                    assert!((len - 1.0).abs() < 1e-4, "smooth outward normal must be unit length");
                }
                let face_n = (p[1] - p[0]).cross(p[2] - p[0]);
                assert!(face_n.dot(n_avg) > 0.0, "triangles must be CCW outward-wound");
            }
        }
    }

    #[test]
    fn cauldron_effects_emit_bubbles_droplets_and_steam_above_waterline() {
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        let center = Vec3::new(-0.47, 1.05, 3.82);
        let eye = Vec3::new(9.4, -9.6, 10.4);
        cauldron_effects(center, 5.08, 1.45, 77, 78, eye, Vec3::X, Vec3::Z, &mut vertices, &mut draws);
        let water_draws: Vec<_> = draws.iter().filter(|d| d.material == 77).collect();
        let steam_draws: Vec<_> = draws.iter().filter(|d| d.material == 78).collect();
        assert!(!water_draws.is_empty(), "must emit rising 3D potion bubbles / splash droplets");
        assert_eq!(steam_draws.len(), 1, "must batch soft cauldron steam wisps into one draw");
        // Rising bubbles must be tagged with `weights.y > 2.5` for translucent bubble shading.
        let has_translucent_bubble = water_draws.iter().any(|d| {
            vertices[d.vertices.start as usize..d.vertices.end as usize]
                .iter()
                .all(|v| v.weights[1] > 2.5)
        });
        assert!(has_translucent_bubble, "rising 3D cauldron bubbles must tag weights.y > 2.5");
        // Every emitted 3D bubble & droplet sphere must have CCW outward winding.
        for d in water_draws {
            for tri in vertices[d.vertices.start as usize..d.vertices.end as usize].chunks_exact(3) {
                let p: Vec<Vec3> = tri.iter().map(|v| Vec3::from(v.position)).collect();
                let n_avg: Vec3 = tri.iter().map(|v| Vec3::from(v.normal)).sum();
                assert!((p[1] - p[0]).cross(p[2] - p[0]).dot(n_avg) > 0.0, "cauldron 3D sphere must wind CCW outward");
            }
        }
    }

    #[test]
    fn water_splashes_emit_pool_plunge_and_curtain_spray_billboards() {
        let splashes = [
            WaterSplashBurst {
                origin: Vec3::new(0.0, 0.0, 2.0),
                carry: Vec3::new(2.0, 0.0, 0.0),
                normal: Vec3::Z,
                intensity: 1.2,
                curtain: false,
                age: 0.18,
                duration: 0.95,
                seed: 7,
            },
            WaterSplashBurst {
                origin: Vec3::new(-44.5, 89.5, 26.5),
                carry: Vec3::new(6.0, -3.5, -2.0),
                normal: Vec3::new(0.87, -0.48, 0.03),
                intensity: 1.35,
                curtain: true,
                age: 0.22,
                duration: 1.05,
                seed: 13,
            },
        ];
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        water_splashes(&splashes, 99, Vec3::new(-32.0, 89.0, 23.0), Vec3::Y, Vec3::Z, &mut vertices, &mut draws);
        assert_eq!(draws.len(), 1, "active water splashes should batch into one draw");
        assert_eq!(draws[0].material, 99);
        assert!(vertices.len() >= 180, "expected mist + ballistic droplets, got {} verts", vertices.len());
    }

    #[test]
    fn teensie_magic_emits_3d_lightning_helices_and_conjuration_bursts() {
        let beams = [BeamEffect {
            handle: 11,
            kind: 2026,
            start: Vec3::new(75.5, -51.8, 5.2),
            end: Vec3::new(75.5, -50.3, 3.7),
            material: None,
            width: 0.3,
            ttl: 0.06,
            age: 0.35,
        }];
        let bursts = [MagicBurst {
            position: Vec3::new(75.5, -50.3, 3.7),
            age: 0.25,
            duration: 1.8,
            seed: 4.2,
        }];
        let rings = [r3_sim::LightningRing {
            position: Vec3::new(10.0, -5.0, -26.5),
            start_radius: 0.45,
            end_radius: 4.2,
            age: 0.12,
            duration: 0.42,
            color: [0.55, 0.86, 1.0],
            seed: 1.5,
        }];
        let reflux_beams = [
            beams[0].clone(),
            BeamEffect {
                handle: 22,
                kind: 10031,
                start: Vec3::new(10.0, -5.0, -2.0),
                end: Vec3::new(10.0, -5.0, -26.8),
                material: None,
                width: 0.68,
                ttl: 0.28,
                age: 0.08,
            },
            BeamEffect {
                handle: 23,
                kind: 10032,
                start: Vec3::new(18.0, -14.0, 12.0),
                end: Vec3::new(68.0, -14.0, 12.0),
                material: None,
                width: 0.85,
                ttl: 0.18,
                age: 0.04,
            },
            BeamEffect {
                handle: 24,
                kind: 10035,
                start: Vec3::new(18.0, -14.0, -15.0),
                end: Vec3::new(20.5, -13.0, -13.5),
                material: None,
                width: 0.24,
                ttl: 0.12,
                age: 0.04,
            },
        ];
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        teensie_magic(&reflux_beams, &bursts, &rings, &[], &[], 1.4, 88, &mut vertices, &mut draws);
        assert_eq!(draws.len(), 1, "all 3D Teensie + Reflux lightning arcs, helices & rings batch into one additive HDR draw");
        assert_eq!(draws[0].material, 88);
        assert!(vertices.len() >= 4000, "expected dense 3D tubular lightning + Reflux strikes + rings, got {} verts", vertices.len());
        assert!(vertices.iter().any(|v| v.color[2] > 2.0), "lightning core must emit HDR intensity > 2.0 for bloom");
    }

    #[test]
    fn suit_beacons_and_lept15_turret_bolts_emit_hdr_3d_geometry() {
        let beacons = [
            r3_sim::SuitBeacon {
                position: Vec3::new(0.0, 20.0, -24.0),
                color: [0.16, 0.72, 1.0],
                intensity: 1.05,
                seed: 2.3,
            },
            r3_sim::SuitBeacon {
                position: Vec3::new(15.0, 20.0, -24.0),
                color: [1.0, 0.24, 0.08],
                intensity: 1.15,
                seed: 9.1,
            },
        ];
        let bolt = [BeamEffect {
            handle: 44,
            kind: 10036,
            start: Vec3::new(0.0, 0.0, 10.0),
            end: Vec3::new(0.0, 4.0, 10.0),
            material: None,
            width: 0.26,
            ttl: 0.06,
            age: 0.01,
        }];
        let (mut vertices, mut draws) = (Vec::new(), Vec::new());
        teensie_magic(&bolt, &[], &[], &beacons, &[], 0.75, 88, &mut vertices, &mut draws);
        assert_eq!(draws.len(), 1);
        assert!(vertices.len() >= 2000, "expected dense 3D suit beacon rings/ribbons + plasma bolt, got {} verts", vertices.len());
        assert!(vertices.iter().any(|v| v.color[0] > 2.0 && v.color[0] > v.color[2]), "red suit beacon must emit warm HDR red");
        assert!(vertices.iter().any(|v| v.color[2] > 2.0 && v.color[2] > v.color[0]), "blue suit beacon must emit HDR electric blue");
    }

    #[test]
    fn boss_bubble_shields_and_shockwave_domes_emit_outward_refractive_shells() {
        let shields = [r3_sim::BossBubbleShield {
            center: Vec3::new(0.0, 0.0, 5.0),
            radius: 25.0,
            base_z: 1.0,
            impact_flash: 0.65,
            impact_point: Vec3::new(0.0, 25.0, 10.0),
        }];
        let shockwaves = [r3_sim::ShockwaveBlast {
            position: Vec3::new(12.0, -18.0, 1.5),
            start_radius: 2.2,
            end_radius: 22.0,
            age: 0.14,
            duration: 0.92,
            color: [1.0, 0.56, 0.16],
            light_intensity: 5.6,
            light_radius: 56.0,
            is_bomb: true,
            seed: 4.5,
        }];
        let (mut bv, mut bd) = (Vec::new(), Vec::new());
        boss_bubble_shields(&shields, 1.5, 51, &mut bv, &mut bd);
        assert_eq!(bd.len(), 1);
        assert_eq!(bd[0].material, 51);
        assert_eq!(bv.len(), 1280 * 3, "giant 25u boss bubble must be subdivided to 1280 smooth triangles");
        assert!((bv[0].uv1[0] - 1.0).abs() < 1e-4, "uv1.x must carry floor contact base_z");
        assert!(bv[0].color[3] > 1.5, "color.a must encode impact_flash boost above 1.0");
        for tri in bv.chunks_exact(3) {
            let p: Vec<Vec3> = tri.iter().map(|v| Vec3::from(v.position)).collect();
            let n_avg: Vec3 = tri.iter().map(|v| Vec3::from(v.normal)).sum();
            assert!((p[1] - p[0]).cross(p[2] - p[0]).dot(n_avg) > 0.0, "boss bubble dome must wind CCW outward");
        }

        let (mut sv, mut sd) = (Vec::new(), Vec::new());
        shockwave_domes(&shockwaves, 52, &mut sv, &mut sd);
        assert_eq!(sd.len(), 1);
        assert_eq!(sd[0].material, 52);
        assert_eq!(sv.len(), 1280 * 3);
        assert!(sv[0].uv0[0] > 0.1 && sv[0].uv0[0] < 0.2, "uv0.x must carry normalized expansion progress");
        assert!((sv[0].uv1[0] - 1.5).abs() < 1e-4, "uv1.x must carry ground-stem base_z");
        assert!(sv[0].color[3] > 0.5 && sv[0].color[3] <= 1.0, "color.a must carry shockwave fade");

        // Bomb shockwaves also emit HDR molten spark streaks + vertical flash spire in teensie_magic.
        let (mut mv, mut md) = (Vec::new(), Vec::new());
        teensie_magic(&[], &[], &[], &[], &shockwaves, 1.5, 88, &mut mv, &mut md);
        assert_eq!(md.len(), 1);
        assert!(mv.len() >= 400, "bomb detonation must emit HDR spark streaks and flash spire");
        assert!(mv.iter().any(|v| v.color[0] > 3.0), "bomb flash spire must emit blazing HDR glow for bloom");

        // Shock Rocket powerup explosions emit compact, highly transparent refractive
        // domes, subtle pale blast rings (no electric blue!), and 3D ballistic embers.
        let rocket_sw = [r3_sim::ShockwaveBlast {
            position: Vec3::new(4.0, 2.0, 6.0),
            start_radius: 0.45,
            end_radius: 4.8,
            age: 0.12,
            duration: 0.48,
            color: [0.96, 0.90, 0.82],
            light_intensity: 4.0,
            light_radius: 26.0,
            is_bomb: true,
            seed: 2.2,
        }];
        let fiery_ring = [r3_sim::LightningRing {
            position: Vec3::new(4.0, 2.0, 6.2),
            start_radius: 0.35,
            end_radius: 3.6,
            age: 0.10,
            duration: 0.28,
            color: [1.0, 0.78, 0.52],
            seed: 2.2,
        }];
        let (mut rsv, mut rsd) = (Vec::new(), Vec::new());
        shockwave_domes(&rocket_sw, 52, &mut rsv, &mut rsd);
        assert_eq!(rsd.len(), 1);
        assert_eq!(rsv.len(), 1280 * 3);
        let (mut rmv, mut rmd) = (Vec::new(), Vec::new());
        teensie_magic(&[], &[], &fiery_ring, &[], &rocket_sw, 1.5, 88, &mut rmv, &mut rmd);
        assert_eq!(rmd.len(), 1);
        assert!(rmv.len() >= 1500, "Shock Rocket shockwave + fiery ring must emit dense 3D geometry");
        assert!(
            rmv.iter().all(|v| v.color[0] >= v.color[2]),
            "Shock Rocket fiery blast ring & embers must stay warm amber/gold, never electric blue"
        );
    }
}
