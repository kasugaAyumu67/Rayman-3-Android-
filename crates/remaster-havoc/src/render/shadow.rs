//! Shadows of characters.
//!
//! The levels' own lighting is baked, so only what moves needs a shadow:
//! characters are drawn into a depth map as seen from the sun, and the level
//! shader darkens what lies behind them (`level.wgsl`, `shadow_light`). This
//! file fits the map to the characters near the camera.
//!
//! The map is an orthographic box along the sun's direction around the
//! characters. It is sized in coarse steps and moved in whole texels, so a
//! shadow edge doesn't crawl as characters move and animate.

use glam::Vec3;

use glam::camera::rh::{proj::directx, view};

/// Width and height of the character shadow map, in texels.
pub const MAP_SIZE: u32 = 2048;
/// Width and height of the static world + foliage sun shadow cascade, in texels.
pub const WORLD_MAP_SIZE: u32 = 1024;
/// World-space width/height of the texel-snapped static world shadow box (game units).
pub const WORLD_BOX_SIZE: f32 = 64.0;
/// Depth bias for the wider static world shadow map (game units).
const WORLD_BIAS: f32 = 0.28;
/// The box grows in steps of this many units.
const STEP: f32 = 8.0;
/// Room around the characters, in units.
const MARGIN: f32 = 2.0;
/// How far behind the characters (along the light) shadows are still cast.
const REACH: f32 = 96.0;
/// In front of the nearest character there is nothing to catch.
const LEAD: f32 = 4.0;
/// A receiver this much (units) closer to the light than the stored depth
/// still counts as lit, so surfaces don't shadow themselves.
const BIAS: f32 = 0.08;
/// The sun never gets lower than this (the vertical part of its direction),
/// so shadows don't stretch out beyond use.
const LOWEST_SUN: f32 = 0.3;

/// The light that casts the shadows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sun {
    /// The direction the light travels in (unit).
    pub travel: Vec3,
    /// How much of the light a shadow takes away, 0..1.
    pub strength: f32,
}

impl Sun {
    /// A sun that shines along `travel`, kept high enough and normalised.
    pub fn new(travel: Vec3, strength: f32) -> Sun {
        let mut t = travel.normalize_or(-Vec3::Z);
        if -t.z < LOWEST_SUN {
            // too flat: raise it, keeping its heading
            let flat = Vec3::new(t.x, t.y, 0.0).normalize_or(Vec3::X);
            t = (flat * (1.0 - LOWEST_SUN * LOWEST_SUN).sqrt() - Vec3::Z * LOWEST_SUN).normalize();
        }
        Sun { travel: t, strength: strength.clamp(0.0, 1.0) }
    }
}

/// What the shader reads: the sun's view of the world and the shadow's look
/// (near character cascade + wide static world/foliage sun cascade).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniform {
    pub view_proj: [[f32; 4]; 4],
    /// x: how much light a character shadow takes away (0: no shadows),
    /// y: one texel in texture coordinates, z: depth bias, w: elapsed wind time
    pub params: [f32; 4],
    /// xyz: sun travel direction (unit), w: orthographic depth span (`far - near`) in world units.
    pub sun: [f32; 4],
    /// Static world + wind-swaying foliage sun shadow cascade matrix.
    pub world_view_proj: [[f32; 4]; 4],
    /// x: world shadow strength (0: off), y: 1 / WORLD_MAP_SIZE, z: world depth bias, w: world depth span
    pub world_params: [f32; 4],
}

impl ShadowUniform {
    pub const OFF: ShadowUniform = ShadowUniform {
        view_proj: [[0.0; 4]; 4],
        params: [0.0; 4],
        sun: [0.0, 0.0, -1.0, 1.0],
        world_view_proj: [[0.0; 4]; 4],
        world_params: [0.0; 4],
    };
}

/// Camera uniform written into the shadow pass when rendering the static world cascade.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldShadowPassUniform {
    pub view_proj: [[f32; 4]; 4],
    /// x: wind_x, y: wind_y, z: elapsed time, w: wind active (0 or 1)
    pub params: [f32; 4],
}

/// Fits a texel-snapped orthographic sun shadow cascade around `focus` covering
/// `WORLD_BOX_SIZE` game units for static structures and wind-swaying tree canopies.
pub fn fit_world(focus: Vec3, sun: Sun) -> Option<([[f32; 4]; 4], [f32; 4])> {
    if sun.strength <= 0.05 {
        return None;
    }
    let up = if sun.travel.z.abs() > 0.95 { Vec3::X } else { Vec3::Z };
    let view = view::look_to_mat4(Vec3::ZERO, sun.travel, up);
    let c = view.transform_point3(focus);
    let texel = WORLD_BOX_SIZE / WORLD_MAP_SIZE as f32;
    let snap = |v: f32| (v / texel).round() * texel;
    let (cx, cy) = (snap(c.x), snap(c.y));
    let half = WORLD_BOX_SIZE * 0.5;
    // Span 110u above and 80u below focus so tall Clearleaf canopies & arches cast cleanly
    let near = -c.z - 110.0;
    let far = -c.z + 80.0;
    let proj = directx::orthographic(cx - half, cx + half, cy - half, cy + half, near, far);
    let view_proj = (proj * view).to_cols_array_2d();
    let span = (far - near).max(1.0);
    // Keep world sun shadow subtle & natural (never crushing Rayman 3's baked lighting)
    let strength = (sun.strength * 0.62).clamp(0.16, 0.36);
    Some((view_proj, [strength, 1.0 / WORLD_MAP_SIZE as f32, WORLD_BIAS / span, span]))
}

/// A fitted shadow map: what the shaders read.
#[derive(Debug, Clone, Copy)]
pub struct ShadowFit {
    pub uniform: ShadowUniform,
}

/// Fits a shadow map around `casters` (points of the characters) for `sun`.
/// `None` when there are no casters.
pub fn fit(casters: &[Vec3], sun: Sun) -> Option<ShadowFit> {
    if casters.is_empty() || sun.strength <= 0.0 {
        return None;
    }
    // the view's origin stays where it is (the world's), so the texel grid
    // is fixed in the world and shadow edges hold still as characters move
    let up = if sun.travel.z.abs() > 0.95 { Vec3::X } else { Vec3::Z };
    let view = view::look_to_mat4(Vec3::ZERO, sun.travel, up);
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for &p in casters {
        let v = view.transform_point3(p);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    // a square box, grown in steps
    let extent = (hi.x - lo.x).max(hi.y - lo.y) + 2.0 * MARGIN;
    let size = (extent / STEP).ceil().max(1.0) * STEP;
    let texel = size / MAP_SIZE as f32;
    // in whole texels, so the map doesn't crawl
    let snap = |v: f32| (v / texel).round() * texel;
    let (cx, cy) = (snap((lo.x + hi.x) * 0.5), snap((lo.y + hi.y) * 0.5));
    // the view looks down -z: the nearest caster has the largest z
    let near = -hi.z - LEAD;
    let far = -lo.z + REACH;
    let proj = directx::orthographic(cx - size * 0.5, cx + size * 0.5, cy - size * 0.5, cy + size * 0.5, near, far);
    let view_proj = proj * view;
    let span = (far - near).max(1.0);
    let uniform = ShadowUniform {
        view_proj: view_proj.to_cols_array_2d(),
        params: [sun.strength, 1.0 / MAP_SIZE as f32, BIAS / span, 0.0],
        sun: [sun.travel.x, sun.travel.y, sun.travel.z, span],
        world_view_proj: [[0.0; 4]; 4],
        world_params: [0.0; 4],
    };
    Some(ShadowFit { uniform })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    fn sun() -> Sun {
        Sun::new(Vec3::new(0.3, 0.2, -0.93), 0.5)
    }

    fn matrix(f: &ShadowFit) -> Mat4 {
        Mat4::from_cols_array_2d(&f.uniform.view_proj)
    }

    fn ndc(m: &Mat4, p: Vec3) -> Vec3 {
        let v = *m * p.extend(1.0);
        v.truncate() / v.w
    }

    #[test]
    fn the_casters_fit_in_the_map() {
        let points = [Vec3::new(10.0, 5.0, 0.0), Vec3::new(12.0, 6.0, 2.0), Vec3::new(11.0, 8.0, 1.0)];
        let fit = fit(&points, sun()).unwrap();
        for p in points {
            let n = ndc(&matrix(&fit), p);
            assert!(n.x.abs() <= 1.0 && n.y.abs() <= 1.0 && n.z > 0.0 && n.z < 1.0, "{p}: {n}");
        }
    }

    #[test]
    fn what_lies_behind_a_caster_is_deeper() {
        let caster = Vec3::new(10.0, 5.0, 2.0);
        let fit = fit(&[caster, caster + Vec3::X], sun()).unwrap();
        let on_the_ground_in_its_shadow = caster + sun().travel * 3.0;
        assert!(ndc(&matrix(&fit), on_the_ground_in_its_shadow).z > ndc(&matrix(&fit), caster).z);
        // and what lies in front of it, towards the sun, is shallower
        assert!(ndc(&matrix(&fit), caster - sun().travel * 3.0).z < ndc(&matrix(&fit), caster).z);
    }

    #[test]
    fn the_map_does_not_crawl_while_a_character_moves() {
        let ground = Vec3::new(30.0, 30.0, 0.0);
        let at = |x: f32| {
            let f = fit(&[Vec3::new(x, 5.0, 0.0), Vec3::new(x + 1.0, 6.0, 2.0)], sun()).unwrap();
            ndc(&matrix(&f), ground)
        };
        // the box follows the character in whole texels: a fixed point of the
        // world always lands on the same fraction of a texel
        let texel_fraction = |n: Vec3| ((n.x * MAP_SIZE as f32 * 0.5).rem_euclid(1.0), (n.y * MAP_SIZE as f32 * 0.5).rem_euclid(1.0));
        let first = texel_fraction(at(10.0));
        for x in [10.03, 10.1, 10.9, 11.4] {
            let f = texel_fraction(at(x));
            let near = |a: f32, b: f32| (a - b).abs() < 0.02 || (a - b).abs() > 0.98;
            assert!(near(f.0, first.0) && near(f.1, first.1), "x {x}: {f:?} vs {first:?}");
        }
    }

    #[test]
    fn no_casters_or_no_strength_means_no_shadow() {
        assert!(fit(&[], sun()).is_none());
        assert!(fit(&[Vec3::ZERO], Sun::new(Vec3::NEG_Z, 0.0)).is_none());
    }

    #[test]
    fn a_low_sun_is_raised_and_a_vertical_one_works() {
        let low = Sun::new(Vec3::new(1.0, 0.0, -0.05), 0.4);
        assert!((-low.travel.z - LOWEST_SUN).abs() < 1e-5 && (low.travel.length() - 1.0).abs() < 1e-5);
        assert!(low.travel.x > 0.9);
        // straight down: the box has to pick another "up" and still fit
        let down = fit(&[Vec3::new(1.0, 2.0, 3.0), Vec3::new(2.0, 2.0, 3.0)], Sun::new(Vec3::NEG_Z, 0.5));
        assert!(down.is_some());
    }

    #[test]
    fn the_uniform_matches_the_shader() {
        assert_eq!(std::mem::size_of::<ShadowUniform>(), 176);
        assert_eq!(std::mem::size_of::<WorldShadowPassUniform>(), 80);
    }

    #[test]
    fn world_shadow_cascade_snaps_to_texels() {
        let s = sun();
        let (vp0, p0) = fit_world(Vec3::new(10.0, 20.0, 5.0), s).unwrap();
        let (vp1, _) = fit_world(Vec3::new(10.03, 20.02, 5.0), s).unwrap();
        assert!(p0[0] > 0.1 && p0[0] <= 0.36);
        let m0 = Mat4::from_cols_array_2d(&vp0);
        let m1 = Mat4::from_cols_array_2d(&vp1);
        let probe = Vec3::new(12.0, 22.0, 4.0);
        let n0 = (m0 * probe.extend(1.0)).truncate();
        let n1 = (m1 * probe.extend(1.0)).truncate();
        let frac = |v: f32| (v * WORLD_MAP_SIZE as f32 * 0.5).rem_euclid(1.0);
        let near = |a: f32, b: f32| (a - b).abs() < 0.02 || (a - b).abs() > 0.98;
        assert!(near(frac(n0.x), frac(n1.x)) && near(frac(n0.y), frac(n1.y)));
    }
}
