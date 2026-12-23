//! The wind in a level, as the shader reads it.
//!
//! Real wind is neither steady nor periodic, so there is no wave function
//! here. The wind has three layers, in the way grass fields in the open
//! look from a hill:
//!
//! * a **steady wind** whose direction wanders and whose strength drifts with
//!   calm spells and stronger spells (random processes, not cycles), varying
//!   over the land in patches that drift along the wind;
//! * **gusts**: fronts that roll through the level. A gust is a travelling
//!   patch with a steep leading edge, a long fading push behind it and a
//!   rebound after (plants swing back past upright), narrow enough that
//!   one can watch it cross a field. They come at random intervals, more
//!   often in stronger wind;
//! * **turbulence**, small and fast, which the shader adds from noise.
//!
//! Plants get no state of their own: where a gust is at a point in time
//! decides how that point moves, so plants a gust passes over bend in turn,
//! one after another, and it costs nothing per plant. The random numbers come
//! from a seeded generator, so the same level shows the same weather unless
//! the player asks for a gust.
//!
//! Each level has a [`Climate`]: its strength (0 is no wind at all) and its
//! turbulence, which sets how far the direction wanders, how often gusts come,
//! how much they differ in direction and size, and how strong the eddies are.

use glam::{Vec2, Vec3};

use crate::climate::Climate;

/// Gusts the shader can hold at once.
pub const MAX_GUSTS: usize = 8;

/// What the shader reads (part of the camera uniform).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WindUniform {
    /// xy: smoothed live wind direction (unit), z: smoothed steady strength 0..1, w: 1 when the wind blows
    pub steady: [f32; 4],
    /// x: turbulence 0..1, yz: CPU-integrated wind advection travel (world units), w: constant mean wind angle (rad)
    pub extra: [f32; 4],
    /// Per gust two vectors. First: xy centre of the front, z amplitude, w the
    /// direction it travels in (radians). Second: x length (along its travel),
    /// y width, z random seed, w unused.
    pub gusts: [[f32; 4]; MAX_GUSTS * 2],
}

impl WindUniform {
    pub const CALM: WindUniform = WindUniform { steady: [1.0, 0.0, 0.0, 0.0], extra: [0.0; 4], gusts: [[0.0; 4]; MAX_GUSTS * 2] };
}

impl WindUniform {
    /// The wind at a point, matching `wind_at` in `level.wgsl`, `scatter.wgsl`,
    /// and `shells.wgsl` (keep all four in step): xy is the push, z how hard it
    /// blows. Plants, 3D grass tufts, shell grass, and cloth all move in unison.
    ///
    /// Uses constant per-level mean axes (`extra[3]`) and CPU-integrated smooth
    /// advection (`extra[1..3]`) for all spatial phases — never `dot(p, live_dir)`
    /// or `live_dir * time`, which would whip phases violently far from origin.
    pub fn at(&self, p: Vec2, time: f32) -> Vec3 {
        let dir = Vec2::new(self.steady[0], self.steady[1]);
        let side = Vec2::new(-dir.y, dir.x);
        let steady = self.steady[2];
        let turbulence = self.extra[0];
        let travel = Vec2::new(self.extra[1], self.extra[2]);
        let mean_angle = self.extra[3];
        let md = Vec2::new(mean_angle.cos(), mean_angle.sin());
        let ms = Vec2::new(-md.y, md.x);
        let q = p - travel;
        let along_q = q.dot(md);
        let across_q = q.dot(ms);
        let breeze = 0.74 + 0.52 * noise2(q * 0.011);
        let swell_a = (along_q * 0.085 + across_q * 0.022 - time * 0.65).sin();
        let swell_b = (along_q * 0.145 - across_q * 0.045 - time * 1.05 + 1.4).sin();
        let swell = 0.92 + 0.34 * (swell_a * 0.68 + swell_b * 0.32);
        let mut push = dir * (steady * breeze * swell);
        let cross_wave = (across_q * 0.065 + along_q * 0.025 - time * 0.52).sin() * 0.65
            + (along_q * 0.045 - time * 0.34 + 2.1).sin() * 0.35;
        push += side * (cross_wave * steady * (0.05 + 0.14 * turbulence));
        let mut blow = steady * breeze * swell;
        for pair in self.gusts.chunks_exact(2) {
            let (a, b) = (pair[0], pair[1]);
            if a[2] <= 0.0 {
                continue;
            }
            let d = p - Vec2::new(a[0], a[1]);
            let gdir = Vec2::new(a[3].cos(), a[3].sin());
            let gside = Vec2::new(-gdir.y, gdir.x);
            let u = -d.dot(gdir) / b[0].max(0.1);
            if u <= -0.50 || u >= 6.0 {
                continue;
            }
            let c = d.dot(gside) / b[1].max(0.1);
            let rag = 0.80 + 0.32 * noise2(Vec2::new(c * 0.9 + b[2], b[2] * 0.7));
            let across_env = (-c * c).exp() * rag;
            // C^2-continuous asymmetric Erlang-3 gust pulse: zero value, slope,
            // and curvature at u = -0.5; smooth peak of 1.0 at u = 0.34; long soft tail.
            let s = ((u + 0.50) / 0.28).clamp(0.0, 24.0);
            let profile = (s * s * s / 27.0) * (3.0 - s).exp();
            let g = a[2] * across_env * profile;
            push += gdir * g;
            blow += g;
        }
        let soft = push / (1.0 + 0.55 * push.length());
        soft.extend(blow.clamp(0.0, 1.5))
    }
}

fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

fn hash2(x: i32, y: i32) -> f32 {
    pcg((x as u32).wrapping_add(pcg(y as u32))) as f32 / 4_294_967_295.0
}

/// Smooth random numbers (value noise) 0..1, the same as `noise2` in `level.wgsl`.
pub fn noise2(p: Vec2) -> f32 {
    let (ix, iy) = (p.x.floor(), p.y.floor());
    let (fx, fy) = (p.x - ix, p.y - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (ix, iy) = (ix as i32, iy as i32);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    lerp(lerp(hash2(ix, iy), hash2(ix + 1, iy), ux), lerp(hash2(ix, iy + 1), hash2(ix + 1, iy + 1), ux), uy)
}

#[derive(Debug, Clone, Copy)]
struct Gust {
    centre: Vec2,
    /// The way it travels, radians.
    angle: f32,
    speed: f32,
    amplitude: f32,
    length: f32,
    width: f32,
    seed: f32,
    /// How far it has travelled.
    travelled: f32,
}

pub struct Wind {
    climate: Climate,
    rng: Rng,
    /// Two-pole smoothed live wind direction (C1 continuous, zero per-frame Brownian jitter).
    angle_target: f32,
    angle_mid: f32,
    angle: f32,
    mean_angle: f32,
    /// Two-pole smoothed steady strength 0..1.
    strength_target: f32,
    strength_mid: f32,
    strength: f32,
    /// Smoothly integrated world-space breeze advection along live wind direction.
    travel: Vec2,
    gusts: Vec<Gust>,
    next_gust: f32,
    /// Seconds since the start.
    time: f32,
}

/// A gust is gone once it has crossed this much land.
const GUST_RANGE: f32 = 700.0;
/// Gusts form this far upwind of the camera.
const UPWIND: f32 = 320.0;

impl Wind {
    /// The weather of a level: the same every time (`seed` from the level's
    /// name), already blowing when the level is shown.
    pub fn new(seed: u64, around: Vec3, climate: Climate) -> Wind {
        let mut rng = Rng(seed | 1);
        let mean_angle = rng.next_f32() * std::f32::consts::TAU;
        let init_strength = climate.strength * (0.8 + 0.4 * rng.next_f32());
        let mut wind = Wind {
            climate,
            angle_target: mean_angle,
            angle_mid: mean_angle,
            angle: mean_angle,
            mean_angle,
            strength_target: init_strength,
            strength_mid: init_strength,
            strength: init_strength,
            travel: Vec2::ZERO,
            gusts: Vec::new(),
            next_gust: 0.0,
            time: 0.0,
            rng,
        };
        // let the weather settle, so gusts are already crossing the land
        for _ in 0..60 {
            wind.update(0.5, around);
        }
        wind
    }

    pub fn update(&mut self, dt: f32, around: Vec3) {
        let dt = dt.min(0.25);
        self.time += dt;
        let Climate { strength: mean, turbulence } = self.climate;
        // Weather targets wander slowly via Ornstein-Uhlenbeck; a 2-pole low-pass
        // filter smooths them into C1-continuous live angle & strength so foliage
        // never suffers per-frame Brownian jitter.
        let pull = -(self.angle_target - self.mean_angle) / 70.0;
        let wander = 0.02 + 0.11 * turbulence;
        self.angle_target += (pull + wander * self.rng.normal() / dt.max(1e-3).sqrt()) * dt;
        let pull = (mean - self.strength_target) / 18.0;
        let drift = (0.01 + 0.05 * turbulence) * (0.5 + mean);
        self.strength_target = (self.strength_target + (pull + drift * self.rng.normal() / dt.max(1e-3).sqrt()) * dt).clamp(0.0, 1.0);

        let smooth_a = 1.0 - (-dt / 3.0).exp();
        self.angle_mid += (self.angle_target - self.angle_mid) * smooth_a;
        self.angle += (self.angle_mid - self.angle) * smooth_a;
        let smooth_s = 1.0 - (-dt / 2.2).exp();
        self.strength_mid += (self.strength_target - self.strength_mid) * smooth_s;
        self.strength = (self.strength + (self.strength_mid - self.strength) * smooth_s).clamp(0.0, 1.0);

        // Continuously integrate breeze advection along the live wind direction.
        self.travel += self.direction() * (3.2 * dt);

        for g in &mut self.gusts {
            g.centre += Vec2::new(g.angle.cos(), g.angle.sin()) * g.speed * dt;
            g.travelled += g.speed * dt;
        }
        let around = around.truncate();
        self.gusts.retain(|g| g.travelled < GUST_RANGE && g.centre.distance(around) < GUST_RANGE * 1.2);

        // new gusts: broad coherent fronts rolling across the level, never choppy or frantic
        self.next_gust -= dt;
        if self.next_gust <= 0.0 {
            if self.gusts.len() < MAX_GUSTS {
                let strong = self.rng.next_f32().powf(1.6);
                let distance = UPWIND * (0.45 + 0.55 * self.rng.next_f32());
                let g = self.make_gust(around, distance, 0.35 + 0.48 * strong);
                self.gusts.push(g);
            }
            // turbulent wind throws gusts more often
            let wait = (2.6 + 6.5 * self.rng.next_f32() * (1.35 - self.strength)) * (1.3 - 0.45 * turbulence);
            self.next_gust = wait;
        }
    }

    /// A gust that reaches `around` in a few seconds (the debug key).
    pub fn gust_now(&mut self, around: Vec3) {
        if self.gusts.len() >= MAX_GUSTS {
            self.gusts.remove(0);
        }
        let g = self.make_gust(around.truncate(), 110.0, 1.25);
        self.gusts.push(g);
    }

    fn make_gust(&mut self, around: Vec2, distance: f32, strength: f32) -> Gust {
        // Keep gusts aligned closely with the prevailing wind so trees, bushes & grass sway in unison.
        let angle = self.angle + (self.rng.next_f32() - 0.5) * 0.35 * self.climate.turbulence;
        let dir = Vec2::new(angle.cos(), angle.sin());
        let side = Vec2::new(-dir.y, dir.x);
        let across = (self.rng.next_f32() - 0.5) * 320.0;
        let speed = 10.0 + 14.0 * strength * (0.8 + 0.4 * self.rng.next_f32());
        Gust {
            centre: around - dir * distance + side * across,
            angle,
            speed,
            amplitude: strength * (0.55 + 0.50 * self.strength),
            length: 70.0 + 95.0 * self.rng.next_f32(),
            width: 65.0 + 95.0 * self.rng.next_f32(),
            seed: self.rng.next_f32() * 100.0,
            travelled: 0.0,
        }
    }

    fn direction(&self) -> Vec2 {
        Vec2::new(self.angle.cos(), self.angle.sin())
    }

    pub fn uniform(&self) -> WindUniform {
        let dir = self.direction();
        let mut u = WindUniform::CALM;
        // no wind in a level with strength 0 (indoors, caves, machines)
        let blows = self.blows();
        u.steady = [dir.x, dir.y, if blows { self.strength } else { 0.0 }, blows as u32 as f32];
        u.extra = [self.climate.turbulence, self.travel.x, self.travel.y, self.mean_angle];
        for (i, g) in self.gusts.iter().enumerate() {
            // Smooth fade-in and fade-out over the gust's life so gusts never pop when spawning or expiring.
            let fade_in = (g.travelled / 75.0).clamp(0.0, 1.0);
            let fade_out = ((GUST_RANGE - g.travelled) / 110.0).clamp(0.0, 1.0);
            let env = fade_in * fade_in * (3.0 - 2.0 * fade_in) * fade_out * fade_out * (3.0 - 2.0 * fade_out);
            u.gusts[i * 2] = [g.centre.x, g.centre.y, g.amplitude * env, g.angle];
            u.gusts[i * 2 + 1] = [g.length, g.width, g.seed, 0.0];
        }
        u
    }

    /// Whether wind blows in this level at all.
    pub fn blows(&self) -> bool {
        self.climate.strength > 0.0
    }

    pub fn gust_count(&self) -> usize {
        self.gusts.len()
    }

    /// Direction in degrees and steady strength, for the overlay.
    pub fn describe(&self) -> (f32, f32) {
        (self.angle.to_degrees().rem_euclid(360.0), self.strength)
    }
}

/// xorshift64*: a few lines, repeatable, plenty for weather.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// 0 up to 1.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Roughly normal (mean 0, deviation 1): the sum of four uniform numbers.
    fn normal(&mut self) -> f32 {
        let s: f32 = (0..4).map(|_| self.next_f32()).sum();
        (s - 2.0) * 1.732
    }
}

/// A repeatable seed from a name.
pub fn seed_of(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_level_has_the_same_weather() {
        let a = Wind::new(seed_of("wood_10"), Vec3::ZERO, Climate::DEFAULT);
        let b = Wind::new(seed_of("wood_10"), Vec3::ZERO, Climate::DEFAULT);
        assert_eq!(a.uniform().steady, b.uniform().steady);
        assert_ne!(Wind::new(seed_of("sea_10"), Vec3::ZERO, Climate::DEFAULT).uniform().steady, a.uniform().steady);
    }

    #[test]
    fn it_blows_but_stays_within_bounds_for_a_long_time() {
        let mut w = Wind::new(7, Vec3::ZERO, Climate::DEFAULT);
        let (mut lo, mut hi) = (1.0f32, 0.0f32);
        for _ in 0..20_000 {
            w.update(0.05, Vec3::ZERO);
            let s = w.uniform().steady[2];
            lo = lo.min(s);
            hi = hi.max(s);
            assert!(w.gust_count() <= MAX_GUSTS);
        }
        // calm spells and stronger spells both happen
        assert!(lo < 0.2 && hi > 0.45, "{lo} {hi}");
    }

    #[test]
    fn gusts_travel_with_the_wind_and_expire() {
        let mut w = Wind::new(3, Vec3::ZERO, Climate::DEFAULT);
        w.gust_now(Vec3::ZERO);
        let dir = Vec2::new(w.uniform().steady[0], w.uniform().steady[1]);
        let before = w.gusts.last().unwrap().centre;
        w.update(1.0, Vec3::ZERO);
        let moved = w.gusts.iter().min_by(|a, b| a.centre.distance(before).total_cmp(&b.centre.distance(before))).unwrap().centre - before;
        assert!(moved.dot(dir) > 5.0);
        for _ in 0..400 {
            w.update(0.25, Vec3::ZERO);
        }
        // everything that was there has crossed the land by now, new ones formed upwind
        assert!(w.gusts.iter().all(|g| g.travelled < GUST_RANGE));
    }

    /// How far the main direction wandered, and the mean strength, over a long time.
    fn weather(climate: Climate) -> (f32, f32) {
        let mut w = Wind::new(11, Vec3::ZERO, climate);
        let start = w.uniform().steady;
        let (mut spread, mut sum, mut n) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..40_000 {
            w.update(0.05, Vec3::ZERO);
            let u = w.uniform().steady;
            spread += (u[0] * start[0] + u[1] * start[1]).clamp(-1.0, 1.0).acos().abs();
            sum += u[2];
            n += 1.0;
        }
        (spread / n, sum / n)
    }

    #[test]
    fn strength_sets_how_hard_it_blows_and_turbulence_how_much_the_direction_wanders() {
        let (calm_dir, calm) = weather(Climate { strength: 0.1, turbulence: 0.1 });
        let (storm_dir, storm) = weather(Climate { strength: 0.8, turbulence: 0.1 });
        let (_, steady) = weather(Climate { strength: 0.4, turbulence: 0.0 });
        let (swirl_dir, _) = weather(Climate { strength: 0.4, turbulence: 1.0 });
        assert!(calm < 0.2 && storm > 0.6 && (steady - 0.4).abs() < 0.1, "{calm} {storm} {steady}");
        assert!(swirl_dir > 2.0 * storm_dir && swirl_dir > 2.0 * calm_dir, "{calm_dir} {storm_dir} {swirl_dir}");
    }

    #[test]
    fn a_level_without_wind_has_none() {
        let mut w = Wind::new(5, Vec3::ZERO, Climate { strength: 0.0, turbulence: 0.0 });
        w.update(1.0, Vec3::ZERO);
        assert_eq!(w.uniform().steady[3], 0.0);
        assert!(w.uniform().steady[2] < 0.01);
    }

    #[test]
    fn noise_is_smooth_and_bounded() {
        let mut last = noise2(Vec2::new(0.0, 3.3));
        for i in 1..2000 {
            let n = noise2(Vec2::new(i as f32 * 0.01, 3.3));
            assert!((0.0..=1.0).contains(&n));
            assert!((n - last).abs() < 0.1, "jump at {i}");
            last = n;
        }
        // negative coordinates work too
        assert!((0.0..=1.0).contains(&noise2(Vec2::new(-4.7, -9.1))));
    }

    #[test]
    fn the_wind_at_a_point_pushes_along_the_wind() {
        let mut w = Wind::new(11, Vec3::ZERO, Climate { strength: 0.6, turbulence: 0.2 });
        w.update(1.0, Vec3::ZERO);
        let u = w.uniform();
        let dir = Vec2::new(u.steady[0], u.steady[1]);
        let mean: f32 = (0..200).map(|i| u.at(Vec2::new(i as f32 * 7.0, 40.0), 3.0).truncate().dot(dir)).sum::<f32>() / 200.0;
        assert!(mean > 0.1, "{mean}");
    }

    #[test]
    fn the_uniform_has_the_layout_the_shader_expects() {
        assert_eq!(std::mem::size_of::<WindUniform>(), 32 + 16 * 2 * MAX_GUSTS);
    }

    #[test]
    fn wind_stays_silky_smooth_far_from_origin_and_at_large_time() {
        // Regression test: in levels like `wood_11` (p ~ (900, -450)) or after
        // minutes of play (t = 300s), Brownian angle noise and the old discontinuous
        // u=0 gust step used to whip plant phases and snap leaves wildly on single frames.
        let p = Vec2::new(900.0, -450.0);
        let mut w = Wind::new(seed_of("wood_11"), p.extend(1000.0), Climate { strength: 0.35, turbulence: 0.65 });
        // Also drive a strong gust straight through `p` so its entire leading edge & peak are tested.
        w.gust_now(p.extend(1000.0));
        let dt = 1.0 / 60.0;
        let mut t = 300.0f32;
        let mut prev2 = w.uniform().at(p, t).truncate();
        w.update(dt, p.extend(1000.0));
        t += dt;
        let mut prev1 = w.uniform().at(p, t).truncate();
        let mut max_step = (prev1 - prev2).length();
        let mut max_jerk = 0.0f32;
        for _ in 0..900 {
            w.update(dt, p.extend(1000.0));
            t += dt;
            let cur = w.uniform().at(p, t).truncate();
            let step = (cur - prev1).length();
            let accel = ((cur - prev1) - (prev1 - prev2)).length();
            max_step = max_step.max(step);
            max_jerk = max_jerk.max(accel);
            prev2 = prev1;
            prev1 = cur;
        }
        assert!(
            max_step < 0.008,
            "wind push at far world coords must vary smoothly frame-to-frame (max 60fps step = {max_step:.5})"
        );
        assert!(
            max_jerk < 0.001,
            "wind push must be C^1-smooth with zero gust-edge snaps (max 60fps 2nd diff = {max_jerk:.5})"
        );
    }
}
