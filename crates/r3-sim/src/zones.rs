//! Zones: the spheres and boxes characters carry to touch each other with,
//! apart from the body that moves them through the level.
//!
//! A character has four lists of zones (see [`CollSet`]): *detection* zones
//! (ZDD) that notice a character standing inside them, *exchange* zones (ZDE)
//! that hit other exchange zones (a punch, an enemy's body, a switch), the
//! movement body (ZDM) and *static* zones (ZDR). Which zones are on follows
//! the state: changing state switches on the zones the family lists for that
//! state, for each kind (exe 0x45bb10), unless the state's animation says to
//! leave them. Scripts force single zones on or off over that
//! (`ForceActivationZDE(n)`, `ForceDesactivationZDE(n)`,
//! `LibereActivationZDE(n)` hands it back to the state); scripts number
//! zones from 1.
//!
//! What the conditions ask, as the exe answers them (0x4f5ee0, 0x4f6060):
//!
//! - a detection zone holds a character when the character's position, taken
//!   into the zone owner's frame, lies inside one of the zone's spheres or
//!   boxes, and the character is in the world (0x45ba80 asks its game info,
//!   byte 0x29 bit 2, which the engine sets when it puts a character in its
//!   sector's list and clears when it takes it out);
//! - two exchange zones touch when one of their spheres or boxes overlap in
//!   the world. A *type* is a mask of the zone material's bits: an element
//!   counts when it has all the mask's bits (a mask of 0 takes any).
//!
//! Zones on the channels of a character (the `…Module…` conditions) aren't
//! done.

use std::sync::Arc;

use glam::{Mat3, Mat4, Vec3};
use r3_data::level::collision::{CollSet, Material, Mesh, ZoneKind};
use r3_data::level::memory::Ptr;
use std::collections::HashMap;

use crate::value::Value;
use crate::world::{ActorId, World};

/// One sphere or box of a zone, in its owner's frame, with the bits of its
/// material (what types it answers to).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Sphere { centre: Vec3, radius: f32, bits: u16 },
    Box { min: Vec3, max: Vec3, bits: u16 },
}

impl Shape {
    fn bits(&self) -> u16 {
        match *self {
            Shape::Sphere { bits, .. } | Shape::Box { bits, .. } => bits,
        }
    }

    /// Of the type `mask` (0x43e740): all its bits, or any shape for 0.
    fn is(&self, mask: u16) -> bool {
        mask == 0 || self.bits() & mask == mask
    }

    /// Half-extents of a box, or `(r, r, r)` for a sphere (`LitDimensionZD*`).
    pub fn dimension(&self) -> Vec3 {
        match *self {
            Shape::Sphere { radius, .. } => Vec3::splat(radius),
            Shape::Box { min, max, .. } => (max - min) * 0.5,
        }
    }

    /// Where the shape's middle is, in its owner's frame (0x4d5080).
    pub fn centre(&self) -> Vec3 {
        match *self {
            Shape::Sphere { centre, .. } => centre,
            Shape::Box { min, max, .. } => (min + max) * 0.5,
        }
    }

    /// Returns a copy of this shape translated so its center sits at `centre`
    /// (`FixePositionZDE`).
    pub fn recentered(&self, centre: Vec3) -> Shape {
        match *self {
            Shape::Sphere { radius, bits, .. } => Shape::Sphere { centre, radius, bits },
            Shape::Box { min, max, bits } => {
                let half = (max - min) * 0.5;
                Shape::Box { min: centre - half, max: centre + half, bits }
            }
        }
    }

    fn holds(&self, p: Vec3) -> bool {
        match *self {
            Shape::Sphere { centre, radius, .. } => p.distance_squared(centre) <= radius * radius,
            Shape::Box { min, max, .. } => p.cmpge(min).all() && p.cmple(max).all(),
        }
    }

    /// The shape placed in the world by its owner's transformation.
    fn placed(&self, m: &Mat4) -> Placed {
        let axes = Mat3::from_mat4(*m);
        match *self {
            Shape::Sphere { centre, radius, .. } => {
                let scale = axes.x_axis.length().max(axes.y_axis.length()).max(axes.z_axis.length());
                Placed::Sphere { centre: m.transform_point3(centre), radius: radius * scale }
            }
            Shape::Box { min, max, .. } => {
                let half = (max - min) * 0.5;
                let (x, y, z) = (axes.x_axis, axes.y_axis, axes.z_axis);
                Placed::Box {
                    centre: m.transform_point3((min + max) * 0.5),
                    axes: [x.normalize_or(Vec3::X), y.normalize_or(Vec3::Y), z.normalize_or(Vec3::Z)],
                    half: half * Vec3::new(x.length(), y.length(), z.length()),
                }
            }
        }
    }
}

/// A shape in the world: a sphere, or a box turned with its owner.
#[derive(Debug, Clone, Copy)]
enum Placed {
    Sphere { centre: Vec3, radius: f32 },
    Box { centre: Vec3, axes: [Vec3; 3], half: Vec3 },
}

impl Placed {
    fn overlaps(&self, other: &Placed) -> bool {
        match (*self, *other) {
            (Placed::Sphere { centre: a, radius: ra }, Placed::Sphere { centre: b, radius: rb }) => a.distance_squared(b) <= (ra + rb) * (ra + rb),
            (Placed::Sphere { centre, radius }, Placed::Box { centre: c, axes, half }) | (Placed::Box { centre: c, axes, half }, Placed::Sphere { centre, radius }) => {
                // the box's point nearest the sphere's centre
                let d = centre - c;
                let mut nearest = c;
                for k in 0..3 {
                    nearest += axes[k] * d.dot(axes[k]).clamp(-half[k], half[k]);
                }
                nearest.distance_squared(centre) <= radius * radius
            }
            (Placed::Box { centre: ca, axes: a, half: ha }, Placed::Box { centre: cb, axes: b, half: hb }) => boxes_overlap(ca, a, ha, cb, b, hb),
        }
    }
}

/// Two turned boxes overlap unless one of the fifteen axes of the separating
/// axis test keeps them apart.
fn boxes_overlap(ca: Vec3, a: [Vec3; 3], ha: Vec3, cb: Vec3, b: [Vec3; 3], hb: Vec3) -> bool {
    let d = cb - ca;
    let reach = |axis: Vec3, axes: &[Vec3; 3], half: Vec3| (0..3).map(|k| half[k] * axes[k].dot(axis).abs()).sum::<f32>();
    let mut candidates: Vec<Vec3> = a.iter().chain(b.iter()).copied().collect();
    for x in a {
        for y in b {
            let c = x.cross(y);
            if c.length_squared() > 1e-8 {
                candidates.push(c.normalize());
            }
        }
    }
    candidates.into_iter().all(|axis| d.dot(axis).abs() <= reach(axis, &a, ha) + reach(axis, &b, hb))
}

/// A character's zones, as its collision set lists them: for each kind, the
/// zones (each a few shapes), and which are on in each state of the family.
#[derive(Debug, Clone, Default)]
pub struct ZoneSet {
    pub zones: [Vec<Vec<Shape>>; 4],
    pub activations: [Vec<Vec<u16>>; 4],
    pub initial: [Vec<u16>; 4],
    pub forced: [u32; 4],
}

impl ZoneSet {
    pub fn new(set: &CollSet, materials: &HashMap<Ptr, Material>) -> ZoneSet {
        let shapes = |mesh: &Mesh| -> Vec<Shape> {
            let bits = |m: Option<Ptr>| m.and_then(|m| materials.get(&m)).map_or(0, |m| m.flags());
            let at = |i: u16| mesh.vertices.get(i as usize).map(|v| Vec3::from(*v));
            let spheres = mesh.spheres.iter().filter_map(|s| Some(Shape::Sphere { centre: at(s.centre)?, radius: s.radius, bits: bits(s.material) }));
            let boxes = mesh.boxes.iter().filter_map(|b| Some(Shape::Box { min: at(b.min)?, max: at(b.max)?, bits: bits(b.material) }));
            spheres.chain(boxes).collect()
        };
        ZoneSet {
            zones: ZoneKind::ALL.map(|k| set.zones(k).iter().map(shapes).collect()),
            activations: set.activations.clone(),
            initial: set.initial.clone(),
            forced: set.forced,
        }
    }
}

/// Which of a character's zones are on.
#[derive(Debug, Clone)]
pub struct Zones {
    pub set: Arc<ZoneSet>,
    /// For each kind, the zones the state switched on.
    pub on: [Vec<u16>; 4],
    /// For each kind, two bits a zone: 1 on, 2 off, whatever the state.
    pub forced: [u32; 4],
    /// Per-ZDE-index local center overrides set by `FixePositionZDE`.
    pub zde_overrides: Vec<Option<Vec3>>,
}

impl Zones {
    pub fn new(set: Arc<ZoneSet>) -> Zones {
        Zones { on: set.initial.clone(), forced: set.forced, set, zde_overrides: Vec::new() }
    }

    /// Overrides the local center of ZDE zone `z` (0-based), as set by `FixePositionZDE`.
    pub fn set_zde_position(&mut self, z: usize, centre: Vec3) {
        if z >= self.set.zones[ZoneKind::Zde as usize].len() {
            return;
        }
        if self.zde_overrides.len() <= z {
            self.zde_overrides.resize(z + 1, None);
        }
        self.zde_overrides[z] = Some(centre);
    }

    /// Resolves a shape in zone `z`, applying any `FixePositionZDE` center override.
    pub fn resolve_shape(&self, kind: ZoneKind, z: usize, shape: &Shape) -> Shape {
        if kind == ZoneKind::Zde {
            if let Some(Some(centre)) = self.zde_overrides.get(z) {
                return shape.recentered(*centre);
            }
        }
        *shape
    }

    /// Whether zone `z` (from 0) of a kind is on (0x45b890).
    pub fn is_on(&self, kind: ZoneKind, z: usize) -> bool {
        let k = kind as usize;
        if z >= self.set.zones[k].len() {
            return false;
        }
        match self.forced[k].checked_shr(2 * z as u32).unwrap_or(0) & 3 {
            1 => true,
            0 => self.on[k].contains(&(z as u16)),
            _ => false,
        }
    }

    /// The zones of a kind that are on, with their shapes.
    pub fn on(&self, kind: ZoneKind) -> impl Iterator<Item = (usize, &[Shape])> + '_ {
        self.set.zones[kind as usize].iter().enumerate().filter(move |(z, _)| self.is_on(kind, *z)).map(|(z, s)| (z, s.as_slice()))
    }

    /// Forces zone `z` (from 0) on (1), off (2) or back to the state (0).
    pub fn force(&mut self, kind: ZoneKind, z: usize, status: u32) {
        if z >= 16 {
            return;
        }
        let shift = 2 * z as u32;
        let f = &mut self.forced[kind as usize];
        *f = (*f & !(3 << shift)) | (status & 3) << shift;
    }

    /// Whether zone `z` (from 0) of a kind was explicitly forced off (`ForceDesactivationZD*`).
    pub fn is_forced_off(&self, kind: ZoneKind, z: usize) -> bool {
        z < 16 && (self.forced[kind as usize] >> (2 * z as u32)) & 3 == 2
    }

    /// Bitmask of active zones (indices 0..32) of a kind.
    pub fn active_mask(&self, kind: ZoneKind) -> u32 {
        let mut mask = 0u32;
        for z in 0..self.set.zones[kind as usize].len().min(32) {
            if self.is_on(kind, z) {
                mask |= 1 << z;
            }
        }
        mask
    }

    /// The zones a state switches on, its place in the family.
    pub fn enter_state(&mut self, place: u16) {
        for k in 0..4 {
            self.on[k] = self.set.activations[k].get(place as usize).cloned().unwrap_or_default();
        }
    }
}

/// Which zone a condition asks about: one by number, or all of a type.
#[derive(Debug, Clone, Copy)]
enum Which {
    Number(usize),
    Type(u16),
}

impl World {
    /// The character's zones of a kind that are on, placed in the world,
    /// keeping the shapes `which` asks for.
    fn placed_zones(&self, a: ActorId, kind: ZoneKind, which: Which) -> Vec<Placed> {
        let actor = &self.actors[a];
        let Some(zones) = actor.zones.as_ref() else { return Vec::new() };
        let m = actor.render_transform();
        zones
            .on(kind)
            .filter(|(z, _)| !matches!(which, Which::Number(n) if n != *z))
            .flat_map(|(z, shapes)| {
                shapes
                    .iter()
                    .filter(|s| !matches!(which, Which::Type(t) if !s.is(t)))
                    .map(|s| zones.resolve_shape(kind, z, s).placed(&m))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Whether `b` stands inside a detection zone of `a` that is on (zone `n`
    /// from 0, or any).
    ///
    /// Matches `Rayman3.exe` (`0x45ba80`): allows `a == b` (used by `ODA_Director`
    /// for bit-33 cutaway cameras whose `Perso_2` references themselves, e.g.
    /// `SET_GenCamera_Exit0`) and checks sector presence (`other.active`) rather
    /// than `awake(b)` (since `ODA_GenCamera` actors carry `NO_AI`).
    pub fn detects(&self, a: ActorId, zone: Option<usize>, b: ActorId) -> bool {
        let (actor, other) = (&self.actors[a], &self.actors[b]);
        if !other.active {
            return false;
        }
        let Some(zones) = actor.zones.as_ref() else { return false };
        let local = actor.render_transform().inverse().transform_point3(other.position());
        zones.on(ZoneKind::Zdd).filter(|(z, _)| zone.is_none_or(|n| n == *z)).any(|(_, shapes)| shapes.iter().any(|s| s.holds(local)))
    }

    /// Whether exchange zones of `a` and `b` touch.
    fn exchange(&self, a: ActorId, wa: Which, b: ActorId, wb: Which) -> bool {
        if a == b
            || !self.actors[a].active
            || !self.actors[b].active
            || self.actors[a].is_parked_hidden()
            || self.actors[b].is_parked_hidden()
        {
            return false;
        }
        let (za, zb) = (self.placed_zones(a, ZoneKind::Zde, wa), self.placed_zones(b, ZoneKind::Zde, wb));
        za.iter().any(|x| zb.iter().any(|y| x.overlaps(y)))
    }

    /// The characters that could be touched: active, with zones.
    fn zoned(&self) -> impl Iterator<Item = ActorId> + '_ {
        (0..self.actors.len()).filter(|&i| self.actors[i].active && !self.actors[i].template && self.actors[i].zones.is_some())
    }

    /// All active characters whose exchange zone matching `mask` overlaps `a`'s
    /// 0-based exchange zone `zone_no` (`ListAffectPersoTypeZDE`).
    pub(crate) fn actors_touching_zde_type(&self, a: ActorId, zone_no: usize, mask: u16) -> Vec<r3_data::level::memory::Ptr> {
        self.zoned()
            .filter(|&b| self.exchange(a, Which::Number(zone_no), b, Which::Type(mask)))
            .map(|b| self.actors[b].data)
            .collect()
    }

    pub(crate) fn zone_condition(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<bool> {
        let actor = |i: usize| self.actor_of_value(args.get(i)?);
        // scripts count zones from 1
        let number = |i: usize| args.get(i).map(|v| v.int()).filter(|&n| n >= 1).map(|n| n as usize - 1);
        let mask = |i: usize| args.get(i).map_or(0, |v| v.int() as u16);
        let both = |f: &dyn Fn(ActorId, ActorId) -> bool, a: Option<ActorId>, b: Option<ActorId>| a.zip(b).is_some_and(|(a, b)| f(a, b));
        let touched = match name {
            "CollidePersoZDDNoWithPerso" => match number(1) {
                Some(n) => both(&|a, b| self.detects(a, Some(n), b), actor(0), actor(2)),
                None => false,
            },
            "CollidePersoAllZDDWithPerso" => both(&|a, b| self.detects(a, None, b), actor(0), actor(1)),
            "CollidePersoZDDWithAnyPerso" => match (actor(0), number(1)) {
                (Some(a), Some(n)) => self.zoned().any(|b| b != a && self.detects(a, Some(n), b)),
                _ => false,
            },
            "CollidePersoZDENoWithPersoZDENo" => match (number(1), number(3)) {
                (Some(n), Some(m)) => both(&|a, b| self.exchange(a, Which::Number(n), b, Which::Number(m)), actor(0), actor(2)),
                _ => false,
            },
            "CollidePersoZDENoWithPersoTypeZDE" => match number(1) {
                Some(n) => both(&|a, b| self.exchange(a, Which::Number(n), b, Which::Type(mask(3))), actor(0), actor(2)),
                None => false,
            },
            "CollidePersoTypeZDEWithPersoTypeZDE" => both(&|a, b| self.exchange(a, Which::Type(mask(1)), b, Which::Type(mask(3))), actor(0), actor(2)),
            "CollidePersoAllZDEWithPersoAllZDE" => both(&|a, b| self.exchange(a, Which::Type(0), b, Which::Type(0)), actor(0), actor(1)),
            "CollidePersoTypeZDEWithPersoAllZDE" => both(&|a, b| self.exchange(a, Which::Type(mask(1)), b, Which::Type(0)), actor(0), actor(2)),
            "CollidePersoAllZDEWithPersoTypeZDE" => both(&|a, b| self.exchange(a, Which::Type(0), b, Which::Type(mask(2))), actor(0), actor(1)),
            "CollidePersoZDENoWithTypeZDE" => match (actor(0), number(1)) {
                (Some(a), Some(n)) => self.zoned().any(|b| self.exchange(a, Which::Number(n), b, Which::Type(mask(2)))),
                _ => false,
            },
            _ => return None,
        };
        if touched && self.touches.is_some() {
            let (first, second) = (args.first().and_then(|v| self.actor_of_value(v)), args.iter().skip(1).find_map(|v| self.actor_of_value(v)));
            if let Some(log) = self.touches.as_mut() {
                log.push((me, name.to_owned(), first, second));
            }
        }
        Some(touched)
    }

    pub(crate) fn zone_function(&mut self, name: &str, args: &[Value], _me: ActorId) -> Option<Value> {
        let kind = match name {
            "GetCenterZDEType" => ZoneKind::Zde,
            "GetCenterZDMType" => ZoneKind::Zdm,
            "GetCenterZDRType" => ZoneKind::Zdr,
            "GetCenterZDDType" => ZoneKind::Zdd,
            _ => return None,
        };
        // (character, type): the middle of the first zone on with a shape of
        // that type, in the character's frame (scaled with it); 0x4d4db0
        let a = args.first().and_then(|v| self.actor_of_value(v));
        let mask = args.get(1).map_or(0, |v| v.int() as u16);
        let centre = a.and_then(|a| {
            let actor = &self.actors[a];
            let zones = actor.zones.as_ref()?;
            let (z, shapes) = zones.on(kind).find(|(_, shapes)| shapes.iter().any(|s| s.is(mask)))?;
            let shape = zones.resolve_shape(kind, z, shapes.first()?);
            Some(shape.centre() * actor.scale)
        });
        Some(Value::Vector(centre.unwrap_or(Vec3::ZERO)))
    }

    pub(crate) fn zone_procedure(&mut self, name: &str, args: &[Value], me: ActorId) -> bool {
        if name == "FixePositionZDE" {
            // `FixePositionZDE(actor, zone_1based, local_pos)` — moves ZDE zone
            // `zone_1based - 1` to `local_pos` in `actor`'s frame (used by Reflux
            // in `Knaar_60` and `Tower_40`).
            let target = args.first().and_then(|v| self.actor_of_value(v)).unwrap_or(me);
            let n = args.get(1).map_or(0, |v| v.int());
            let pos = args.get(2).map_or(Vec3::ZERO, Value::vector);
            if let (Some(zones), true) = (self.actors[target].zones.as_mut(), n >= 1) {
                zones.set_zde_position(n as usize - 1, pos);
            }
            return true;
        }
        let Some(rest) = name.strip_prefix("ForceActivation").map(|k| (k, 1)).or_else(|| name.strip_prefix("ForceDesactivation").map(|k| (k, 2))).or_else(|| name.strip_prefix("LibereActivation").map(|k| (k, 0))) else {
            return false;
        };
        let kind = match rest.0 {
            "ZDD" => ZoneKind::Zdd,
            "ZDM" => ZoneKind::Zdm,
            "ZDE" => ZoneKind::Zde,
            "ZDR" => ZoneKind::Zdr,
            _ => return false,
        };
        // (zone from 1), on the character running the script (0x4c2040)
        let n = args.first().map_or(0, |v| v.int());
        if let (Some(zones), true) = (self.actors[me].zones.as_mut(), n >= 1) {
            zones.force(kind, n as usize - 1, rest.1);
        }
        true
    }
}
