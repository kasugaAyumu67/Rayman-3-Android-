//! Cloth: flags, banners, tents and curtains that the wind moves.
//!
//! The levels hold these as plain meshes in their authored pose. That pose is
//! the cloth's *rest*: with no wind the cloth is exactly the mesh the artists
//! made, and wind displaces it and a weak pull brings it back (the cloth's
//! weight and the fabric's memory of its shape in one). That keeps every flag
//! recognisably the flag of the level and makes sure nothing sags, flies off
//! or ends up somewhere the artists never put it.
//!
//! What can't be left to chance is where the cloth is *fixed*. A flag that
//! isn't held anywhere blows away, and one that is held on the wrong side
//! turns inside out. The fixed points ("pins") come from the level itself:
//!
//! * **contact**: every point that touches other static geometry (the pole, a
//!   tent post, the curtain rail, the ground a tent is staked into) is held;
//! * **top** (opt-in per material): the highest points are held too, for
//!   banners and curtains that hang from their upper edge;
//! * a piece of cloth with no fixed point at all stays a still mesh, and so
//!   does any loose part of a mesh that nothing holds: it doesn't move.
//!
//! The solver is position based (Verlet integration, then distance
//! constraints): particles welded by position, a stretch constraint on every
//! edge, a bend constraint across every pair of triangles that share an edge,
//! and a tether from every free particle to the pin it hangs from that never
//! lets it get farther than the cloth itself reaches.

use std::collections::{HashMap, VecDeque};

use glam::{Vec2, Vec3};

use super::wind::{noise2, WindUniform};
use crate::modern::{ClothLook, ClothPins};

/// Particles closer than this (units) are one particle.
const WELD: f32 = 0.01;
/// The solver's fixed time step.
pub const STEP: f32 = 1.0 / 60.0;
/// Frames that took longer than this many steps are simulated this many
/// steps and no more (the cloth just falls behind).
const MAX_STEPS: u32 = 4;
const ITERATIONS: usize = 6;
/// Velocity lost per second.
const DAMPING: f32 = 1.4;
/// How far a tethered particle may get, relative to the cloth's own reach.
const TETHER_SLACK: f32 = 1.03;
/// More pinned than this and the cloth is held down everywhere: still.
const MAX_PINNED: f32 = 0.7;
/// Wind speed in units per second for a push of 1.
const WIND_SPEED: f32 = 14.0;
/// How strongly air pushes on cloth, per unit of squared speed.
const AIR_PUSH: f32 = 0.6;
/// The "top" rule holds points this close to the highest, as a fraction of
/// the cloth's height.
const TOP_BAND: f32 = 0.1;

#[derive(Debug, Clone, Copy)]
struct Link {
    a: u32,
    b: u32,
    length: f32,
}

#[derive(Debug, Clone, Copy)]
struct Tether {
    /// The pin the particle hangs from.
    pin: u32,
    /// The distance along the cloth from that pin.
    reach: f32,
}

/// Why a piece of cloth stays still.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Still {
    /// Nothing holds it.
    NoPins,
    /// It is held everywhere (or almost): it has nothing left to move.
    HeldEverywhere,
    /// It has no usable triangles.
    Empty,
}

pub struct Cloth {
    rest: Vec<Vec3>,
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    pinned: Vec<bool>,
    stretch: Vec<Link>,
    bend: Vec<Link>,
    tether: Vec<Option<Tether>>,
    triangles: Vec<[u32; 3]>,
    /// The particle of each corner of the mesh, in the mesh's own order.
    corner: Vec<u32>,
    /// Weight of each particle, from the triangles around it.
    mass: Vec<f32>,
    look: ClothLook,
    /// Time passed but not simulated yet.
    owed: f32,
    stretch_k: f32,
    bend_k: f32,
    hold_k: f32,
}

impl Cloth {
    /// Builds the cloth of a mesh: `corners` are its corners' world positions,
    /// three per triangle. `obstacles` are the triangles of everything else
    /// near it that the cloth is fixed to.
    pub fn new(corners: &[Vec3], look: ClothLook, obstacles: &[[Vec3; 3]]) -> Result<Cloth, Still> {
        // weld corners into particles
        let mut index: HashMap<(i32, i32, i32), u32> = HashMap::new();
        let mut rest: Vec<Vec3> = Vec::new();
        let corner: Vec<u32> = corners
            .iter()
            .map(|&p| {
                let key = ((p.x / WELD).round() as i32, (p.y / WELD).round() as i32, (p.z / WELD).round() as i32);
                *index.entry(key).or_insert_with(|| {
                    rest.push(p);
                    rest.len() as u32 - 1
                })
            })
            .collect();
        let triangles: Vec<[u32; 3]> = corner
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect();
        if triangles.is_empty() {
            return Err(Still::Empty);
        }
        let n = rest.len();

        // edges, and the triangles' third corners across each
        let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for t in &triangles {
            for k in 0..3 {
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push(c);
            }
        }
        let link = |a: u32, b: u32| Link { a, b, length: rest[a as usize].distance(rest[b as usize]) };
        let mut stretch: Vec<Link> = edges.keys().map(|&(a, b)| link(a, b)).collect();
        let mut bend = Vec::new();
        for opposite in edges.values() {
            if let [a, b] = opposite[..] {
                if a != b && !edges.contains_key(&(a.min(b), a.max(b))) {
                    bend.push(link(a, b));
                }
            }
        }
        // a stable order, for repeatable results
        stretch.sort_by_key(|l| (l.a, l.b));
        bend.sort_by_key(|l| (l.a, l.b));

        // mass: the area around each particle
        let mut mass = vec![0.0f32; n];
        for t in &triangles {
            let [a, b, c] = t.map(|i| rest[i as usize]);
            let area = (b - a).cross(c - a).length() * 0.5;
            for &i in t {
                mass[i as usize] += area / 3.0;
            }
        }
        let mean = mass.iter().sum::<f32>() / n as f32;
        for m in &mut mass {
            *m = m.max(mean * 0.05).max(1e-6);
        }

        // fixed points
        let mut pinned = vec![false; n];
        let reach = look.reach.max(0.0);
        let near: Vec<&[Vec3; 3]> = {
            let (lo, hi) = bounds(&rest);
            obstacles.iter().filter(|t| overlaps(t, lo - Vec3::splat(reach), hi + Vec3::splat(reach))).collect()
        };
        for (p, pin) in rest.iter().zip(&mut pinned) {
            *pin = near.iter().any(|t| closest_on_triangle(*p, t[0], t[1], t[2]).distance(*p) <= reach);
        }
        if look.pins == ClothPins::Top {
            let (lo, hi) = bounds(&rest);
            let limit = hi.z - ((hi.z - lo.z) * TOP_BAND).max(WELD * 2.0);
            for (p, pin) in rest.iter().zip(&mut pinned) {
                *pin |= p.z >= limit;
            }
        }

        // the parts of the mesh that are not held by anything stay as they are
        let mut graph = vec![Vec::new(); n];
        for l in &stretch {
            graph[l.a as usize].push((l.b, l.length));
            graph[l.b as usize].push((l.a, l.length));
        }
        let mut tether: Vec<Option<Tether>> = vec![None; n];
        let mut distance = vec![f32::INFINITY; n];
        let mut queue: VecDeque<u32> = VecDeque::new();
        for (i, &p) in pinned.iter().enumerate() {
            if p {
                distance[i] = 0.0;
                tether[i] = Some(Tether { pin: i as u32, reach: 0.0 });
                queue.push_back(i as u32);
            }
        }
        if queue.is_empty() {
            return Err(Still::NoPins);
        }
        // distance along the cloth from the nearest pin (relaxed until stable:
        // the graphs are small)
        while let Some(i) = queue.pop_front() {
            let (d, from) = (distance[i as usize], tether[i as usize].unwrap().pin);
            for &(j, length) in &graph[i as usize] {
                if d + length < distance[j as usize] - 1e-6 {
                    distance[j as usize] = d + length;
                    tether[j as usize] = Some(Tether { pin: from, reach: d + length });
                    queue.push_back(j);
                }
            }
        }
        for i in 0..n {
            if tether[i].is_none() {
                // nothing holds this part: it stays where it is
                pinned[i] = true;
            }
        }
        let held = pinned.iter().filter(|&&p| p).count();
        if held as f32 > MAX_PINNED * n as f32 || held == n {
            return Err(Still::HeldEverywhere);
        }

        let s = look.stiffness.clamp(0.0, 1.0);
        Ok(Cloth {
            pos: rest.clone(),
            prev: rest.clone(),
            rest,
            pinned,
            stretch,
            bend,
            tether,
            triangles,
            corner,
            mass,
            look,
            owed: 0.0,
            stretch_k: 0.6 + 0.4 * s,
            bend_k: 0.05 + 0.6 * s * s,
            hold_k: look.hold.clamp(0.0, 1.0).powi(2) * 400.0,
        })
    }

    pub fn particles(&self) -> usize {
        self.rest.len()
    }

    /// How many particles are held, in the cloth and by being loose parts.
    pub fn pins(&self) -> usize {
        self.pinned.iter().filter(|&&p| p).count()
    }

    /// Where a corner of the mesh is now.
    pub fn corner_position(&self, corner: usize) -> Vec3 {
        self.pos[self.corner[corner] as usize]
    }

    /// The cloth's bounding box at rest, widened by how far it can reach.
    pub fn reach_bounds(&self) -> (Vec3, Vec3) {
        let (lo, hi) = bounds(&self.rest);
        let reach = self.tether.iter().flatten().map(|t| t.reach).fold(0.0, f32::max) * TETHER_SLACK;
        (lo - Vec3::splat(reach), hi + Vec3::splat(reach))
    }

    pub fn centre(&self) -> Vec3 {
        let (lo, hi) = bounds(&self.rest);
        (lo + hi) * 0.5
    }

    /// Lets `dt` seconds pass. `air(point, time)` is the wind's velocity.
    pub fn advance(&mut self, dt: f32, time: f32, air: &dyn Fn(Vec3, f32) -> Vec3) {
        self.owed = (self.owed + dt).min(STEP * MAX_STEPS as f32);
        while self.owed >= STEP {
            self.owed -= STEP;
            self.step(time - self.owed, air);
        }
    }

    fn step(&mut self, time: f32, air: &dyn Fn(Vec3, f32) -> Vec3) {
        let n = self.pos.len();
        // air pushing on each triangle, by how fast it moves against the air
        let mut force = vec![Vec3::ZERO; n];
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| self.pos[i as usize]);
            let normal = (b - a).cross(c - a);
            let area2 = normal.length();
            if area2 < 1e-9 {
                continue;
            }
            let normal = normal / area2;
            let centre = (a + b + c) / 3.0;
            let velocity = t.iter().map(|&i| (self.pos[i as usize] - self.prev[i as usize]) / STEP).sum::<Vec3>() / 3.0;
            let normal_speed = normal.dot(air(centre, time) * self.look.wind - velocity);
            // a sheet pushes back with the square of its speed through the air
            let push = normal * (normal_speed * normal_speed.abs() * AIR_PUSH * area2 * 0.5 / 3.0);
            for &i in t {
                force[i as usize] += push;
            }
        }

        let damping = (1.0 - DAMPING * STEP).max(0.0);
        for i in 0..n {
            if self.pinned[i] {
                continue;
            }
            let acceleration = force[i] / self.mass[i] + (self.rest[i] - self.pos[i]) * self.hold_k;
            let next = self.pos[i] + (self.pos[i] - self.prev[i]) * damping + acceleration * (STEP * STEP);
            self.prev[i] = self.pos[i];
            self.pos[i] = next;
        }

        for _ in 0..ITERATIONS {
            for l in &self.stretch {
                relax(&mut self.pos, &self.pinned, *l, self.stretch_k);
            }
            for l in &self.bend {
                relax(&mut self.pos, &self.pinned, *l, self.bend_k);
            }
            // never farther from the pin it hangs from than the cloth reaches
            for (i, t) in self.tether.iter().enumerate() {
                let Some(t) = t else { continue };
                if self.pinned[i] {
                    continue;
                }
                let pin = self.rest[t.pin as usize];
                let d = self.pos[i] - pin;
                let limit = t.reach * TETHER_SLACK;
                if d.length_squared() > limit * limit {
                    self.pos[i] = pin + d.normalize() * limit;
                }
            }
        }

        // anything gone wrong (not a number, or miles away) goes back to the authored pose
        let (lo, hi) = self.reach_bounds();
        let slack = Vec3::splat(1.0);
        if self.pos.iter().any(|p| !p.is_finite() || p.cmplt(lo - slack).any() || p.cmpgt(hi + slack).any()) {
            self.pos.clone_from(&self.rest);
            self.prev.clone_from(&self.rest);
        }
    }

    /// Back to the authored pose.
    pub fn reset(&mut self) {
        self.pos.clone_from(&self.rest);
        self.prev.clone_from(&self.rest);
        self.owed = 0.0;
    }
}

/// Moves two particles towards (or away from) their rest distance.
fn relax(pos: &mut [Vec3], pinned: &[bool], l: Link, stiffness: f32) {
    let (a, b) = (l.a as usize, l.b as usize);
    let (wa, wb) = (if pinned[a] { 0.0 } else { 1.0 }, if pinned[b] { 0.0 } else { 1.0 });
    if wa + wb == 0.0 {
        return;
    }
    let d = pos[b] - pos[a];
    let len = d.length();
    if len < 1e-6 {
        return;
    }
    let correction = d * ((len - l.length) / len * stiffness / (wa + wb));
    pos[a] += correction * wa;
    pos[b] -= correction * wb;
}

/// The wind's velocity (units per second) at a point, as the cloth feels it:
/// the level's wind, flickering the way air does at the scale of a flag.
pub fn air_velocity(field: &WindUniform, p: Vec3, time: f32) -> Vec3 {
    if field.steady[3] == 0.0 {
        return Vec3::ZERO;
    }
    let w = field.at(p.truncate(), time);
    // fast, small eddies on top of the slow weather
    let flicker = 0.75 + 0.55 * noise2(Vec2::new(p.x * 0.55 + time * 2.7, p.y * 0.55 - time * 1.9));
    let lift = noise2(Vec2::new(p.x * 0.4 - time * 2.1, p.y * 0.4 + time * 2.4 + 9.0)) - 0.5;
    Vec3::new(w.x * flicker, w.y * flicker, lift * w.z * 0.7) * WIND_SPEED
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)))
}

fn overlaps(t: &[Vec3; 3], lo: Vec3, hi: Vec3) -> bool {
    let (tlo, thi) = (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]));
    tlo.cmple(hi).all() && thi.cmpge(lo).all()
}

/// The point of triangle `abc` closest to `p`.
fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look() -> ClothLook {
        ClothLook { stiffness: 0.5, hold: 0.35, wind: 1.0, pins: ClothPins::Contact, reach: 0.3 }
    }

    /// A banner hanging in the X–Z plane from z = 0 down to z = -`rows`: a
    /// grid of `cols` × `rows` squares of one unit, two triangles each.
    fn banner(cols: usize, rows: usize) -> Vec<Vec3> {
        let at = |c: usize, r: usize| Vec3::new(c as f32, 0.0, -(r as f32));
        let mut out = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                out.extend([at(c, r), at(c + 1, r), at(c + 1, r + 1), at(c, r), at(c + 1, r + 1), at(c, r + 1)]);
            }
        }
        out
    }

    /// A pole along the banner's top edge.
    fn rail(cols: usize) -> Vec<[Vec3; 3]> {
        let w = cols as f32;
        let (a, b, c, d) = (Vec3::new(-1.0, -0.1, 0.05), Vec3::new(w + 1.0, -0.1, 0.05), Vec3::new(w + 1.0, 0.1, 0.05), Vec3::new(-1.0, 0.1, 0.05));
        vec![[a, b, c], [a, c, d]]
    }

    fn gale(speed: f32) -> impl Fn(Vec3, f32) -> Vec3 {
        move |_, _| Vec3::new(0.0, speed, 0.0)
    }

    fn run(c: &mut Cloth, seconds: f32, air: &dyn Fn(Vec3, f32) -> Vec3) {
        let mut t = 0.0;
        while t < seconds {
            c.advance(STEP, t, air);
            t += STEP;
        }
    }

    #[test]
    fn what_touches_something_is_held() {
        let c = Cloth::new(&banner(4, 3), look(), &rail(4)).unwrap();
        // the top row of five particles is held, nothing else
        assert_eq!(c.pins(), 5);
        assert_eq!(c.particles(), 5 * 4);
    }

    #[test]
    fn cloth_with_nothing_to_hold_it_stays_still() {
        assert_eq!(Cloth::new(&banner(4, 3), look(), &[]).err(), Some(Still::NoPins));
        // far from the rail is not touching it
        let far = [[Vec3::new(0.0, 5.0, 5.0), Vec3::new(1.0, 5.0, 5.0), Vec3::new(1.0, 6.0, 5.0)]];
        assert_eq!(Cloth::new(&banner(4, 3), look(), &far).err(), Some(Still::NoPins));
    }

    #[test]
    fn the_top_rule_holds_the_top_row_without_contact() {
        let top = ClothLook { pins: ClothPins::Top, ..look() };
        let c = Cloth::new(&banner(4, 3), top, &[]).unwrap();
        assert_eq!(c.pins(), 5);
    }

    #[test]
    fn cloth_held_everywhere_stays_still() {
        // a wall the whole banner lies against
        let wall = [[Vec3::new(-5.0, 0.0, 5.0), Vec3::new(10.0, 0.0, 5.0), Vec3::new(10.0, 0.0, -9.0)], [Vec3::new(-5.0, 0.0, 5.0), Vec3::new(10.0, 0.0, -9.0), Vec3::new(-5.0, 0.0, -9.0)]];
        assert_eq!(Cloth::new(&banner(4, 3), look(), &wall).err(), Some(Still::HeldEverywhere));
    }

    #[test]
    fn without_wind_the_cloth_is_the_authored_mesh() {
        let corners = banner(4, 3);
        let mut c = Cloth::new(&corners, look(), &rail(4)).unwrap();
        run(&mut c, 3.0, &gale(0.0));
        for (i, p) in corners.iter().enumerate() {
            assert!(c.corner_position(i).distance(*p) < 1e-4, "corner {i} moved");
        }
    }

    #[test]
    fn wind_pushes_the_free_edge_downwind_and_the_pins_hold() {
        let corners = banner(4, 3);
        let mut c = Cloth::new(&corners, look(), &rail(4)).unwrap();
        run(&mut c, 4.0, &gale(8.0));
        // corner 0 of the first triangle is a top corner (pinned), the last row is free
        assert_eq!(c.corner_position(0), corners[0]);
        let bottom = corners.iter().enumerate().filter(|(_, p)| p.z < -2.9).map(|(i, _)| c.corner_position(i).y).sum::<f32>();
        assert!(bottom > 0.0, "the hem should be blown in +y, got {bottom}");
    }

    #[test]
    fn a_gale_cannot_tear_the_cloth_off_its_pins() {
        let corners = banner(4, 3);
        let mut c = Cloth::new(&corners, look(), &rail(4)).unwrap();
        // a speed no weather reaches, with a swing in it
        run(&mut c, 3.0, &|p, t| Vec3::new((t * 9.0).sin() * 300.0, 300.0, (p.x * 3.0 + t * 7.0).cos() * 200.0));
        let (lo, hi) = c.reach_bounds();
        for i in 0..corners.len() {
            let p = c.corner_position(i);
            assert!(p.is_finite() && p.cmpge(lo - Vec3::ONE).all() && p.cmple(hi + Vec3::ONE).all(), "{p}");
        }
        // and it still hangs from the rail
        for (i, p) in corners.iter().enumerate().filter(|(_, p)| p.z == 0.0) {
            assert_eq!(c.corner_position(i), *p);
        }
    }

    #[test]
    fn the_cloth_never_stretches_much() {
        let corners = banner(4, 6);
        let mut c = Cloth::new(&corners, look(), &rail(4)).unwrap();
        run(&mut c, 4.0, &gale(14.0));
        // the hem stays about as far from the rail as it hangs long
        for (i, p) in corners.iter().enumerate().filter(|(_, p)| p.z < -5.9) {
            let d = c.corner_position(i).distance(Vec3::new(p.x, 0.0, 0.0));
            assert!(d < 6.0 * 1.05 + 0.5, "{d}");
        }
    }

    #[test]
    fn a_loose_part_with_no_pin_stays_where_it_is() {
        // two banners: the second one far from any rail
        let mut corners = banner(2, 2);
        corners.extend(banner(2, 2).into_iter().map(|p| p + Vec3::new(50.0, 0.0, 0.0)));
        let mut c = Cloth::new(&corners, look(), &rail(2)).unwrap();
        run(&mut c, 2.0, &gale(10.0));
        for i in 24..corners.len() {
            assert!(c.corner_position(i).distance(corners[i]) < 1e-4);
        }
        // the first one moved
        assert!((0..24).any(|i| c.corner_position(i).distance(corners[i]) > 0.05));
    }

    #[test]
    fn corners_of_one_vertex_move_together() {
        let corners = banner(3, 3);
        let mut c = Cloth::new(&corners, look(), &rail(3)).unwrap();
        run(&mut c, 2.0, &gale(9.0));
        // no gaps open along the seams between triangles
        for i in 0..corners.len() {
            for j in 0..corners.len() {
                if corners[i] == corners[j] {
                    assert_eq!(c.corner_position(i), c.corner_position(j));
                }
            }
        }
    }

    /// How far (units) the hem of a 3 × 6 banner is blown out of its plane
    /// on average, in the level's wind of `strength`, over 20 seconds.
    fn hem_swing(look: ClothLook, strength: f32) -> f32 {
        use crate::climate::Climate;
        use super::super::wind::Wind;
        let corners = banner(3, 6);
        let mut c = Cloth::new(&corners, look, &rail(3)).unwrap();
        let mut wind = Wind::new(4, Vec3::ZERO, Climate { strength, turbulence: 0.5 });
        // the banner hangs in the X–Z plane, the wind blows along +y
        let mut t = 0.0;
        let (mut sum, mut n) = (0.0, 0);
        while t < 20.0 {
            wind.update(STEP, Vec3::ZERO);
            let mut u = wind.uniform();
            u.steady[0] = 0.0;
            u.steady[1] = 1.0;
            c.advance(STEP, t, &|p, t| air_velocity(&u, p, t));
            if t > 4.0 {
                for (i, p) in corners.iter().enumerate().filter(|(_, p)| p.z < -5.9) {
                    sum += (c.corner_position(i) - *p).length();
                    n += 1;
                }
            }
            t += STEP;
        }
        sum / n as f32
    }

    #[test]
    fn a_light_banner_stirs_in_a_breeze_and_streams_in_a_gale_but_never_leaves_its_rail() {
        let banner_look = ClothLook { hold: 0.15, wind: 1.2, ..look() };
        let (calm, breeze, gale) = (hem_swing(banner_look, 0.05), hem_swing(banner_look, 0.3), hem_swing(banner_look, 0.8));
        assert!(calm < 0.5, "{calm}");
        assert!((0.5..4.0).contains(&breeze), "{breeze}");
        // streaming out nearly flat: about as far as the banner is long, never more
        assert!((3.5..6.5).contains(&gale), "{gale}");
    }

    #[test]
    fn taut_cloth_only_breathes() {
        let tent = ClothLook { hold: 0.45, stiffness: 0.9, wind: 1.2, ..look() };
        let swing = hem_swing(tent, 0.5);
        assert!(swing > 0.05 && swing < 1.0, "{swing}");
    }

    #[test]
    fn closest_point_on_a_triangle() {
        let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
        assert!(closest_on_triangle(Vec3::new(0.2, 0.2, 3.0), a, b, c).distance(Vec3::new(0.2, 0.2, 0.0)) < 1e-6);
        assert_eq!(closest_on_triangle(Vec3::new(-1.0, -1.0, 0.0), a, b, c), a);
        assert!(closest_on_triangle(Vec3::new(2.0, 2.0, 0.0), a, b, c).distance(Vec3::new(0.5, 0.5, 0.0)) < 1e-6);
    }

    #[test]
    fn the_air_is_still_in_a_level_without_wind() {
        assert_eq!(air_velocity(&WindUniform::CALM, Vec3::new(3.0, 4.0, 5.0), 2.0), Vec3::ZERO);
    }
}
