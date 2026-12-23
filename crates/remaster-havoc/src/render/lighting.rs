//! Lighting of characters from the levels' own lights.
//!
//! Static geometry carries its lighting baked into vertex colours (the PC
//! levels have no lightmaps); characters move, so the game lights them from
//! the lights of the sector they stand in: an **ambient** light, **parallel**
//! lights (the sun, a moon: they shine along their Z axis), and **point**
//! lights (spherical lights, and the hotspot and type 7 lights: full strength
//! inside `near`, fading to nothing at `far`). Light colours can be brighter
//! than 1, and negative: a dark light takes light away.
//!
//! A character takes the lights of the best sector around it (highest
//! priority, then the smallest) that has any. Of the point lights it uses the
//! few that matter most at its place, as the hardware lighting of the time
//! did, and shades each vertex by its normal.

use glam::Vec3;
use r3_data::level::sector::{LightKind, Sector};

use super::shadow::Sun;

/// Point lights that light one character.
const MAX_POINTS: usize = 4;
/// Maximum parallel lights stored inline on [`Lit`] (sectors author 0–2 + optional internal light).
const MAX_PARALLEL: usize = 6;

#[derive(Debug, Clone, Copy, Default)]
struct Point {
    position: Vec3,
    color: Vec3,
    near: f32,
    near_sq: f32,
    far_sq: f32,
    inv_span: f32,
    max_color: f32,
}

impl Point {
    fn new(position: Vec3, color: Vec3, near: f32, far: f32) -> Self {
        let near = near.max(0.0);
        let far = far.max(near);
        let span = far - near;
        Self {
            position,
            color,
            near,
            near_sq: near * near,
            far_sq: far * far,
            inv_span: if span > 1e-6 { 1.0 / span } else { 0.0 },
            max_color: color.abs().max_element(),
        }
    }

    /// How much of the light reaches `p`: 1 inside `near`, 0 from `far`.
    #[inline]
    fn reach(&self, p: Vec3) -> f32 {
        let d2 = self.position.distance_squared(p);
        if d2 >= self.far_sq {
            0.0
        } else if d2 <= self.near_sq {
            1.0
        } else {
            1.0 - (d2.sqrt() - self.near) * self.inv_span
        }
    }
}

#[derive(Debug, Clone, Default)]
struct SectorLights {
    lo: Vec3,
    hi: Vec3,
    volume: f32,
    priority: u8,
    lit: bool,
    ambient: Vec3,
    /// Direction the light travels in, and its colour.
    parallel: Vec<(Vec3, Vec3)>,
    points: Vec<Point>,
}

impl SectorLights {
    #[inline]
    fn is_lit(&self) -> bool {
        self.lit
    }
}

/// The sun at a place: the sector's strongest parallel light, and how much of
/// the light there it is.
///
/// When a sector has no parallel light (caves, night glades) or a purely
/// vertical one `(0, 0, -1)` whose shadow would hide completely beneath a
/// character's shoes, this still produces a gently angled grounded shadow so
/// characters always stay visually anchored to the terrain.
pub fn sun_of(lit: &Lit) -> Sun {
    // Only consider downward-shining parallel lights (`travels.z < -0.05`) as the
    // shadow-casting sun; upward bounce fill lights (e.g. floor bounce `(0, 0, +1)`
    // or `(0, -0.57, +0.82)` in `Flash_20`) must never cast inverted or grazing shadows.
    let strongest = lit.parallel[..lit.parallel_len]
        .iter()
        .filter(|&&(travels, _)| travels.z < -0.05)
        .max_by(|a, b| a.1.element_sum().total_cmp(&b.1.element_sum()));
    let Some(&(mut travels, color)) = strongest else {
        return Sun::new(Vec3::new(-0.22, -0.18, -0.96), 0.42);
    };
    // Purely vertical lights hide shadows directly under feet; give a subtle tilt.
    let horiz = Vec3::new(travels.x, travels.y, 0.0).length();
    if horiz < 0.18 {
        let dir = if horiz > 1e-4 { Vec3::new(travels.x, travels.y, 0.0) / horiz } else { Vec3::new(-0.78, -0.62, 0.0) };
        travels = (dir * 0.24 - Vec3::Z * 0.97).normalize();
    }
    let (sun, ambient) = (color.max(Vec3::ZERO).element_sum() / 3.0, lit.ambient.max(Vec3::ZERO).element_sum() / 3.0);
    let ratio = if sun + ambient > 0.0 { sun / (sun + ambient) } else { 0.45 };
    Sun::new(travels, (ratio * 1.1).clamp(0.42, 0.72))
}

/// All the sectors' lights of a level.
#[derive(Debug, Clone, Default)]
pub struct Lighting {
    sectors: Vec<SectorLights>,
}

/// The light on one character: stack-allocated (zero heap allocations per character).
#[derive(Debug, Clone, Copy)]
pub struct Lit {
    ambient: Vec3,
    parallel: [(Vec3, Vec3); MAX_PARALLEL],
    parallel_len: usize,
    points: [(Point, f32); MAX_POINTS],
    points_len: usize,
}

impl Lit {
    /// A soft light from above, for characters outside every sector with lights.
    pub fn stand_in() -> Lit {
        let mut parallel = [(Vec3::ZERO, Vec3::ZERO); MAX_PARALLEL];
        parallel[0] = (-Vec3::new(0.3, 0.2, 0.93).normalize(), Vec3::splat(0.38));
        Lit {
            ambient: Vec3::splat(0.62),
            parallel,
            parallel_len: 1,
            points: [(Point::default(), 0.0); MAX_POINTS],
            points_len: 0,
        }
    }

    /// Adds the light a character carries for itself (see `InternalLight`):
    /// an ambient glow, and a light that shines along `direction`.
    #[inline]
    pub fn add_own_light(&mut self, ambient: Vec3, direction: Vec3, color: Vec3) {
        self.ambient += ambient;
        if color != Vec3::ZERO && direction.length_squared() > 1e-8 && self.parallel_len < MAX_PARALLEL {
            self.parallel[self.parallel_len] = (direction.normalize(), color);
            self.parallel_len += 1;
        }
    }

    /// The colour (a multiplier of the texture) of a surface at `p` facing `normal`.
    #[inline]
    pub fn shade(&self, p: Vec3, normal: Vec3) -> Vec3 {
        let mut light = self.ambient;
        for &(travels, color) in &self.parallel[..self.parallel_len] {
            light += color * normal.dot(-travels).max(0.0);
        }
        for &(point, reach) in &self.points[..self.points_len] {
            let to = point.position - p;
            let len2 = to.length_squared();
            // a point on the light itself is lit from every side
            let facing = if len2 < 1e-6 { 1.0 } else { (normal.dot(to) * (1.0 / len2.sqrt())).max(0.0) };
            light += point.color * (reach * facing);
        }
        let light = light.max(Vec3::ZERO);
        let peak = light.max_element();
        if peak > 1.0 {
            // Preserve colored lamp hue instead of hard-clipping each channel to flat white,
            // while still reaching `Vec3::ONE` for intense white light.
            let ratio = light / peak;
            let desat = ((peak - 1.0) / (peak + 1.5)).clamp(0.0, 0.45);
            ratio.lerp(Vec3::ONE, desat).clamp(Vec3::ZERO, Vec3::ONE)
        } else {
            light
        }
    }
}

impl Lighting {
    pub fn new(sectors: &[Sector]) -> Lighting {
        let sectors = sectors
            .iter()
            // Virtual sectors are graphic/sky backdrop containers (never spatial
            // gameplay rooms in CPA); excluding them matches `environment.rs` &
            // `r3-sim` and prevents smaller overlapping virtual sectors (like
            // `Flash_20` sector 4) from stealing room lighting from characters.
            .filter(|s| !s.is_virtual && s.border.0.iter().zip(&s.border.1).all(|(lo, hi)| lo <= hi))
            .map(|s| {
                let lo = Vec3::from(s.border.0);
                let hi = Vec3::from(s.border.1);
                let mut out = SectorLights {
                    lo,
                    hi,
                    volume: (hi - lo).max(Vec3::ZERO).element_product(),
                    priority: s.priority,
                    ..Default::default()
                };
                // `Rayman3.exe` `0x501cf0` / `0x496356` filters sector lights for
                // characters by `paint_light && (object_lighted & 0x02) != 0`
                // (`0x01` lights were static-IPO RLI baking lights only), and
                // applies `D3DTOP_MODULATE2X` (`0.75 * 2 = 1.5×`, `0x4951d1`)
                // plus ground/environment bounce on characters. Fall back to all
                // active lights on rare sectors that lack any bit-1 light.
                let has_char_lights = s.lights.iter().any(|l| {
                    l.on && !matches!(l.kind, LightKind::Fog) && l.paint_light && (l.object_lighted & 0x02) != 0
                });
                let mut static_ambient = Vec3::ZERO;
                for l in s.lights.iter().filter(|l| l.on) {
                    let color = Vec3::new(l.color[0], l.color[1], l.color[2]);
                    let is_char = !has_char_lights || (l.paint_light && (l.object_lighted & 0x02) != 0);
                    if !is_char {
                        if matches!(l.kind, LightKind::Ambient) {
                            static_ambient += color;
                        }
                        continue;
                    }
                    let dir_scale = if has_char_lights { 1.50 } else { 1.0 };
                    let amb_scale = if has_char_lights { 1.25 } else { 1.0 };
                    match l.kind {
                        LightKind::Ambient => out.ambient += color * amb_scale,
                        // the light shines along its Z axis
                        LightKind::Parallel | LightKind::ParallelInBox => {
                            let z = l.transform.columns[2];
                            out.parallel.push((Vec3::new(z[0], z[1], z[2]).normalize_or(-Vec3::Z), color * dir_scale));
                        }
                        LightKind::Spherical | LightKind::Hotspot | LightKind::Other(7) => {
                            if color != Vec3::ZERO {
                                out.points.push(Point::new(Vec3::from(l.transform.position()), color, l.near, l.far));
                            }
                        }
                        LightKind::Fog | LightKind::Other(_) => {}
                    }
                }
                if has_char_lights && static_ambient != Vec3::ZERO {
                    // Subtle environment sky/ground bounce from the sector's static ambient
                    // keeps shaded undersides (e.g. wood_10 hot-air balloon & cliff alcoves)
                    // legible without washing out directional 0xB1&2 character shading.
                    out.ambient += static_ambient.max(Vec3::ZERO) * 0.32;
                }
                out.lit = out.ambient != Vec3::ZERO || !out.parallel.is_empty() || !out.points.is_empty();
                out
            })
            .collect();
        Lighting { sectors }
    }

    /// The light at `position`, or the stand-in when no sector with lights is around it.
    pub fn at(&self, position: Vec3) -> Lit {
        let mut best: Option<&SectorLights> = None;
        for s in &self.sectors {
            if !s.is_lit() || !position.cmpge(s.lo).all() || !position.cmple(s.hi).all() {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => s.priority > b.priority || (s.priority == b.priority && s.volume < b.volume),
            };
            if better {
                best = Some(s);
            }
        }
        let Some(s) = best else { return Lit::stand_in() };
        // Select top MAX_POINTS strongest point lights in-place on the stack (zero heap allocs).
        let mut points = [(Point::default(), 0.0); MAX_POINTS];
        let mut strengths = [0.0f32; MAX_POINTS];
        let mut points_len = 0usize;
        for &p in &s.points {
            let r = p.reach(position);
            if r <= 0.0 {
                continue;
            }
            let st = p.max_color * r;
            if points_len < MAX_POINTS {
                let mut idx = points_len;
                while idx > 0 && st > strengths[idx - 1] {
                    points[idx] = points[idx - 1];
                    strengths[idx] = strengths[idx - 1];
                    idx -= 1;
                }
                points[idx] = (p, r);
                strengths[idx] = st;
                points_len += 1;
            } else if st > strengths[MAX_POINTS - 1] {
                let mut idx = MAX_POINTS - 1;
                while idx > 0 && st > strengths[idx - 1] {
                    points[idx] = points[idx - 1];
                    strengths[idx] = strengths[idx - 1];
                    idx -= 1;
                }
                points[idx] = (p, r);
                strengths[idx] = st;
            }
        }
        let mut parallel = [(Vec3::ZERO, Vec3::ZERO); MAX_PARALLEL];
        let parallel_len = s.parallel.len().min(MAX_PARALLEL);
        parallel[..parallel_len].copy_from_slice(&s.parallel[..parallel_len]);
        Lit { ambient: s.ambient, parallel, parallel_len, points, points_len }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(ambient: f32, parallel_in: &[(Vec3, f32)], points_in: Vec<(Point, f32)>) -> Lit {
        let mut parallel = [(Vec3::ZERO, Vec3::ZERO); MAX_PARALLEL];
        let parallel_len = parallel_in.len().min(MAX_PARALLEL);
        for (i, &(d, c)) in parallel_in.iter().take(parallel_len).enumerate() {
            parallel[i] = (d, Vec3::splat(c));
        }
        let mut points = [(Point::default(), 0.0); MAX_POINTS];
        let points_len = points_in.len().min(MAX_POINTS);
        for (i, &p) in points_in.iter().take(points_len).enumerate() {
            points[i] = p;
        }
        Lit { ambient: Vec3::splat(ambient), parallel, parallel_len, points, points_len }
    }

    fn point(at: Vec3, color: f32, near: f32, far: f32) -> Point {
        Point::new(at, Vec3::splat(color), near, far)
    }

    #[test]
    fn a_point_light_fades_between_near_and_far() {
        let p = point(Vec3::ZERO, 1.0, 2.0, 6.0);
        assert_eq!(p.reach(Vec3::new(1.0, 0.0, 0.0)), 1.0);
        assert_eq!(p.reach(Vec3::new(4.0, 0.0, 0.0)), 0.5);
        assert_eq!(p.reach(Vec3::new(6.0, 0.0, 0.0)), 0.0);
        // a light whose near and far are one value is a sharp edge, not a division by zero
        let sharp = point(Vec3::ZERO, 1.0, 3.0, 3.0);
        assert_eq!((sharp.reach(Vec3::new(2.0, 0.0, 0.0)), sharp.reach(Vec3::new(4.0, 0.0, 0.0))), (1.0, 0.0));
    }

    #[test]
    fn a_parallel_light_shines_on_what_faces_it() {
        // travelling down: lights up faces, leaves the underside to the ambient light
        let l = lit(0.2, &[(-Vec3::Z, 0.5)], vec![]);
        assert!((l.shade(Vec3::ZERO, Vec3::Z).x - 0.7).abs() < 1e-6);
        assert!((l.shade(Vec3::ZERO, -Vec3::Z).x - 0.2).abs() < 1e-6);
        // a surface edge-on gets half of nothing: no light
        assert!((l.shade(Vec3::ZERO, Vec3::X).x - 0.2).abs() < 1e-6);
    }

    #[test]
    fn point_lights_light_the_side_that_faces_them() {
        let l = lit(0.0, &[], vec![(point(Vec3::new(5.0, 0.0, 0.0), 0.8, 10.0, 10.0), 1.0)]);
        assert!(l.shade(Vec3::ZERO, Vec3::X).x > 0.79);
        assert_eq!(l.shade(Vec3::ZERO, -Vec3::X).x, 0.0);
    }

    #[test]
    fn dark_lights_take_light_away_and_the_result_stays_in_range() {
        let dark = lit(0.5, &[], vec![(point(Vec3::new(1.0, 0.0, 0.0), -0.4, 5.0, 5.0), 1.0)]);
        assert!((dark.shade(Vec3::ZERO, Vec3::X).x - 0.1).abs() < 1e-6);
        let bright = lit(0.9, &[(-Vec3::Z, 3.0)], vec![]);
        assert_eq!(bright.shade(Vec3::ZERO, Vec3::Z), Vec3::ONE);
        let darker = lit(0.1, &[], vec![(point(Vec3::new(1.0, 0.0, 0.0), -2.0, 5.0, 5.0), 1.0)]);
        assert_eq!(darker.shade(Vec3::ZERO, Vec3::X), Vec3::ZERO);
    }

    fn sector(lo: f32, hi: f32, priority: u8, ambient: f32, points: Vec<Point>) -> SectorLights {
        let lo_v = Vec3::splat(lo);
        let hi_v = Vec3::splat(hi);
        let volume = (hi_v - lo_v).max(Vec3::ZERO).element_product();
        let lit = ambient != 0.0 || !points.is_empty();
        SectorLights { lo: lo_v, hi: hi_v, volume, priority, ambient: Vec3::splat(ambient), parallel: vec![], points, lit }
    }

    #[test]
    fn the_best_sector_around_a_character_lights_it() {
        let lighting = Lighting { sectors: vec![sector(-100.0, 100.0, 1, 0.3, vec![]), sector(-10.0, 10.0, 1, 0.6, vec![]), sector(-5.0, 5.0, 0, 0.9, vec![])] };
        // the smaller sector wins at equal priority, a higher priority beats both
        assert_eq!(lighting.at(Vec3::ZERO).ambient.x, 0.6);
        assert_eq!(lighting.at(Vec3::splat(50.0)).ambient.x, 0.3);
        let prio = Lighting { sectors: vec![sector(-10.0, 10.0, 1, 0.6, vec![]), sector(-100.0, 100.0, 9, 0.3, vec![])] };
        assert_eq!(prio.at(Vec3::ZERO).ambient.x, 0.3);
    }

    #[test]
    fn outside_every_sector_with_lights_the_stand_in_applies() {
        let lighting = Lighting { sectors: vec![sector(-1.0, 1.0, 0, 0.0, vec![])] };
        assert_eq!(lighting.at(Vec3::splat(40.0)).ambient.x, 0.62);
        // a sector with no lights at all doesn't make a character black
        assert_eq!(lighting.at(Vec3::ZERO).ambient.x, 0.62);
    }

    #[test]
    fn the_sun_is_the_strongest_parallel_light_and_a_shadow_takes_its_share() {
        let l = lit(0.3, &[(Vec3::new(0.0, 0.0, -1.0), 0.2), (Vec3::new(0.5, 0.0, -0.9), 0.9)], vec![]);
        let sun = sun_of(&l);
        assert!(sun.travel.x > 0.3, "{:?}", sun.travel);
        assert!(sun.strength >= 0.65 && sun.strength <= 0.75, "{}", sun.strength);
        // even without a parallel light, characters keep a soft grounded shadow
        let fallback = sun_of(&lit(0.5, &[], vec![]));
        assert!(fallback.strength > 0.35 && fallback.strength < 0.5, "{}", fallback.strength);
        // the stand-in light has one
        assert!(sun_of(&Lit::stand_in()).strength > 0.3);
    }

    #[test]
    fn a_character_can_carry_a_light_of_its_own() {
        let mut l = lit(0.1, &[], vec![]);
        l.add_own_light(Vec3::splat(0.2), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.5, 0.0, 0.0));
        let top = l.shade(Vec3::ZERO, Vec3::Z);
        assert!((top.x - 0.8).abs() < 1e-6 && (top.y - 0.3).abs() < 1e-6, "{top:?}");
        // no direction, no colour: only the glow
        let mut glow = lit(0.1, &[], vec![]);
        glow.add_own_light(Vec3::splat(0.2), Vec3::ZERO, Vec3::splat(1.0));
        assert!((glow.shade(Vec3::ZERO, Vec3::Z).x - 0.3).abs() < 1e-6);
    }

    #[test]
    fn only_the_strongest_few_point_lights_are_used() {
        let points: Vec<Point> = (0..10).map(|i| point(Vec3::new(i as f32, 0.0, 0.0), 1.0, 20.0, 20.0)).chain([point(Vec3::new(2.0, 0.0, 0.0), 5.0, 20.0, 20.0)]).collect();
        let lighting = Lighting { sectors: vec![sector(-100.0, 100.0, 0, 0.1, points)] };
        let lit = lighting.at(Vec3::ZERO);
        assert_eq!(lit.points.len(), MAX_POINTS);
        // the five-times-brighter one is among them
        assert!(lit.points.iter().any(|(p, _)| p.color.x == 5.0));
    }

    #[test]
    fn static_only_rli_lights_are_excluded_when_character_lights_exist() {
        use r3_data::level::memory::{FileId, Ptr, Transform};
        use r3_data::level::sector::Light;

        let make_light = |kind: LightKind, color: [f32; 3], object_lighted: u8| Light {
            at: Ptr { file: FileId::Lvl, offset: 0 },
            on: true,
            kind,
            near: 10.0,
            far: 20.0,
            fog_blend_near: 0.0,
            fog_blend_far: 0.0,
            fog_infinite: 0.0,
            transform: Transform {
                kind: 0,
                columns: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                scale: [1.0, 1.0, 1.0, 1.0],
            },
            color: [color[0], color[1], color[2], 1.0],
            paint_light: true,
            object_lighted,
            background_color: [0.0; 4],
        };
        let sec = Sector {
            node: 0,
            lights: vec![
                // Static-only RLI lights (`object_lighted = 0x01`) must NOT stack onto characters.
                make_light(LightKind::Ambient, [0.40, 0.40, 0.40], 0x01),
                make_light(LightKind::Parallel, [0.70, 0.70, 0.70], 0x01),
                // Dynamic character lights (`object_lighted = 0x02`) shade Rayman & enemies cleanly.
                make_light(LightKind::Ambient, [0.14, 0.19, 0.30], 0x02),
                make_light(LightKind::Parallel, [0.13, 0.36, 0.70], 0x02),
            ],
            graphic_sectors: Vec::new(),
            collision_sectors: Vec::new(),
            activity_sectors: Vec::new(),
            sound_transitions: Vec::new(),
            border: ([-50.0; 3], [50.0; 3]),
            priority: 1,
            is_virtual: false,
        };
        let lighting = Lighting::new(&[sec]);
        let lit = lighting.at(Vec3::ZERO);
        // Ambient uses 1.25× dynamic ambient + 0.32× static environment bounce (never full static stack).
        let expected_amb = Vec3::new(0.14, 0.19, 0.30) * 1.25 + Vec3::new(0.40, 0.40, 0.40) * 0.32;
        assert!((lit.ambient - expected_amb).length() < 1e-4, "ambient={:?}, expected={expected_amb:?}", lit.ambient);
        assert_eq!(lit.parallel_len, 1, "static-only 0x01 parallel light must be excluded");
        let top = lit.shade(Vec3::ZERO, Vec3::Z);
        let bottom = lit.shade(Vec3::ZERO, -Vec3::Z);
        assert!(top.z > bottom.z + 0.3, "character lighting must preserve crisp directional shading (top={top:?}, bottom={bottom:?})");
    }

    #[test]
    fn virtual_sectors_never_steal_character_lighting_and_upward_bounce_is_not_sun() {
        use r3_data::level::memory::{FileId, Ptr, Transform};
        use r3_data::level::sector::Light;

        let make_light = |kind: LightKind, color: [f32; 3], z_dir: [f32; 3], object_lighted: u8| Light {
            at: Ptr { file: FileId::Lvl, offset: 0 },
            on: true,
            kind,
            near: 0.0,
            far: 0.0,
            fog_blend_near: 0.0,
            fog_blend_far: 0.0,
            fog_infinite: 0.0,
            transform: Transform {
                kind: 0,
                columns: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [z_dir[0], z_dir[1], z_dir[2], 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                scale: [1.0, 1.0, 1.0, 1.0],
            },
            color: [color[0], color[1], color[2], 1.0],
            paint_light: true,
            object_lighted,
            background_color: [0.0; 4],
        };
        let real_room = Sector {
            node: 0,
            lights: vec![
                make_light(LightKind::Ambient, [0.20, 0.15, 0.20], [0.0, 0.0, 1.0], 0x02),
                make_light(LightKind::Parallel, [1.12, 0.92, 1.04], [0.0, 0.0, -1.0], 0x02),
                make_light(LightKind::Parallel, [0.40, 0.40, 0.40], [0.0, 0.0, 1.0], 0x02),
            ],
            graphic_sectors: vec![1],
            collision_sectors: Vec::new(),
            activity_sectors: Vec::new(),
            sound_transitions: Vec::new(),
            border: ([-60.0; 3], [60.0; 3]),
            priority: 64,
            is_virtual: false,
        };
        // Smaller overlapping virtual sector (mirrors `Flash_20` sector 4) must be ignored.
        let virtual_overlay = Sector {
            node: 1,
            lights: vec![make_light(LightKind::Parallel, [0.27, 0.30, 0.23], [0.0, -0.57, 0.82], 0x02)],
            graphic_sectors: Vec::new(),
            collision_sectors: Vec::new(),
            activity_sectors: Vec::new(),
            sound_transitions: Vec::new(),
            border: ([-50.0; 3], [50.0; 3]),
            priority: 64,
            is_virtual: true,
        };
        let lighting = Lighting::new(&[real_room, virtual_overlay]);
        let l = lighting.at(Vec3::ZERO);
        assert!(l.ambient.x > 0.24, "real room ambient must not be stolen by virtual sector (got {:?})", l.ambient);
        let top = l.shade(Vec3::ZERO, Vec3::Z);
        assert!(top.x > 0.95 && top.y > 0.85, "character top must receive real room key light (got {top:?})");
        let s = sun_of(&l);
        assert!(s.travel.z < -0.90, "sun must pick overhead key light, not upward bounce (got {:?})", s.travel);

        // Even a sector with ONLY an upward floor-bounce parallel light must fall back to an overhead sun.
        let bounce_only = lit(0.3, &[(Vec3::new(0.0, -0.57, 0.82), 0.8)], vec![]);
        let s_bounce = sun_of(&bounce_only);
        assert!(s_bounce.travel.z < -0.90, "upward bounce light must never cast horizon shadows (got {:?})", s_bounce.travel);
    }
}
