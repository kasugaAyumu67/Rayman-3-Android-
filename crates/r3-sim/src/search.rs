//! What scripts look for around a character: the nearest one with some
//! custom bits set (`PersoLePlusProche`, and `…Extended` for the upper 32
//! bits), and the best target in a cone (`CibleLaPlusProche…`), within the
//! range the mind gave (`ACTIndiquePlageValeur`) and leaving out the one it
//! named (`SetCharacterNotResearched`). The exe searches the characters of
//! the sector and its neighbours (0x4d2860, 0x4d22b0); here every character
//! in the level is a candidate, which only differs past the neighbouring
//! sectors.
use glam::Vec3;

use crate::value::Value;
use crate::world::{ActorId, World};

/// What the mind thinking now searches; each mind starts its turn with none
/// of it (0x45d6e0 clears both before the reflex).
#[derive(Debug, Clone, Copy, Default)]
pub struct Search {
    /// Nearer than this is left out, farther than that too (0: no limit).
    pub range: (f32, f32),
    pub skip: Option<ActorId>,
}

impl World {
    pub(crate) fn search_function(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<Value> {
        let (aim, rest) = match name.strip_prefix("PersoLePlusProche") {
            Some(rest) => (false, rest),
            None => (true, name.strip_prefix("CibleLaPlusProche")?),
        };
        let (angles, rest) = rest.strip_prefix("AvecAngles").map_or((false, rest), |r| (true, r));
        let shift = match rest {
            "" => 0,
            "Extended" => 32,
            _ => return None,
        };
        let mask = (args.first().map_or(0, |v| v.int()) as u32 as u64) << shift;
        let found = if aim {
            let float = |i: usize| args.get(i).map_or(0.0, Value::float);
            let cone = |i: usize| if angles { float(i).to_radians().cos() } else { Aim::DEFAULT_CONE };
            let aim = Aim { mask, weights: [float(1), float(2), float(3)], direction: args.get(4).map_or(Vec3::ZERO, Value::vector), cone: (cone(5), cone(6)) };
            self.target(me, &aim)
        } else {
            self.nearest(me, mask)
        };
        Some(Value::Ptr(found.map(|a| self.actors[a].data)))
    }

    /// Whether a character can be found at all: not the searcher, not the
    /// one left out, in the world and with the requested custom bits.
    /// Combat/interactive searches (bit 38 = lock-on, bit 46 = fist/rocket,
    /// bit 49 = grapple, bit 51 = bounce/stomp, bit 56 = pickup, bit 62 = melee
    /// kick) skip parked hidden+non-collidable actors (`spo = 0x3`, e.g.
    /// unspawned wave enemies in `Tower_20`), while non-combat marker searches
    /// (e.g. Globox finding `MIC_mGlobAccessoire` via bit 54) keep working.
    fn candidate(&self, me: ActorId, a: ActorId, mask: u64) -> bool {
        const COMBAT_TARGET_BITS: u64 =
            (1u64 << 37) | (1u64 << 45) | (1u64 << 48) | (1u64 << 50) | (1u64 << 55) | (1u64 << 61);
        let actor = &self.actors[a];
        if a == me || Some(a) == self.search.skip || !actor.active || actor.template || actor.custom_bits & mask != mask {
            return false;
        }
        if mask & COMBAT_TARGET_BITS != 0 && actor.is_parked_hidden() {
            return false;
        }
        true
    }

    /// Within the search range: a limit of about 0 is none (0x4d27ae).
    fn in_range(&self, d: f32) -> bool {
        let (near, far) = self.search.range;
        (near.abs() < 1e-3 || d > near) && (far.abs() < 1e-3 || d < far)
    }

    /// The best target in a cone (`CibleLaPlusProche…`, 0x4d2588). The
    /// cone's frame is the searcher's, turned to look along the direction
    /// (its own way for a null one) as the exe turns it: forward is −Y, the
    /// side X = Y × the old Z and up Z = X × Y, not made unit length again
    /// (when the direction points nearly straight down, Z = old X × Y first).
    /// A character in that frame at (x, y, z) must lie in front within the
    /// cone's angle to the side (−y > cos · |(x, y)|) and up or down
    /// (−y > cos · |(y, z)|); of those the highest score wins, the weights
    /// over its distance to the side, over the ground and in all:
    /// `w0 / max(|x|, 1) + w1 / max(|(x, y)|, 1) + w2 / max(|(x, y, z)|, 1)`.
    pub fn target(&self, me: ActorId, aim: &Aim) -> Option<ActorId> {
        let actor = &self.actors[me];
        let from = actor.position();
        let own = actor.rotation();
        let (x, y, z) = if aim.direction == Vec3::ZERO {
            (own.x_axis, own.y_axis, own.z_axis)
        } else {
            let y = -aim.direction.normalize();
            if (own.z_axis.dot(y) - 1.0).abs() < 0.002 {
                let z = own.x_axis.cross(y);
                (y.cross(z), y, z)
            } else {
                let x = y.cross(own.z_axis);
                (x, y, x.cross(y))
            }
        };
        let mut best: Option<(ActorId, f32)> = None;
        for a in 0..self.actors.len() {
            if !self.candidate(me, a, aim.mask) || !self.actors[a].visible() {
                continue;
            }
            let d = self.actors[a].position() - from;
            let (lx, ly, lz) = (x.dot(d), y.dot(d), z.dot(d));
            let flat = (lx * lx + ly * ly).sqrt();
            if -ly <= aim.cone.0 * flat || -ly <= aim.cone.1 * (ly * ly + lz * lz).sqrt() {
                continue;
            }
            let distance = (flat * flat + lz * lz).sqrt();
            // Giant boss shield/body (`Tower_40` `YAM_mRefBlob` shield sits 6u in front
            // of Reflux's center; `YAM_mRefluxTow40`'s torso is 4u wide): measure lock-on
            // range from the front surface so Rayman can lock on cleanly in the arena.
            let range_dist = match self.actors[a].model.as_deref() {
                Some(m) if m.eq_ignore_ascii_case("YAM_mRefBlob") => (distance - 6.0).max(0.5),
                Some(m) if m.eq_ignore_ascii_case("YAM_mRefluxTow40") => (distance - 4.0).max(0.5),
                _ => distance,
            };
            let [side_weight, flat_weight, weight] = aim.weights;
            let score = side_weight / lx.abs().max(1.0) + flat_weight / flat.max(1.0) + weight / distance.max(1.0);
            if best.is_none_or(|(_, b)| score > b) && self.in_range(range_dist) {
                best = Some((a, score));
            }
        }
        best.map(|(a, _)| a)
    }

    /// The character nearest to `me` with all the custom bits of `mask` set,
    /// within the search range.
    pub fn nearest(&self, me: ActorId, mask: u64) -> Option<ActorId> {
        let from = self.actors[me].position();
        let is_fist = self.actors[me].model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YAM_Poing"));
        let mut best: Option<(ActorId, f32)> = None;
        for a in 0..self.actors.len() {
            if !self.candidate(me, a, mask) {
                continue;
            }
            let d = self.actors[a].position().distance(from);
            // Generous Shock Rocket homing attract radius onto Master Kaag's
            // cockpit lock (`LAU_mGenLockMastercag`) and recessed ceiling/wall
            // switches (`MAT_Gen_Switch_Mural`, e.g. `menu_20`'s shaft switch),
            // doubling their 6u lock range to 12u so steered rockets reliably
            // snap onto the target instead of clipping narrow shaft walls.
            let range_d = if is_fist {
                match self.actors[a].model.as_deref() {
                    Some(m)
                        if m.eq_ignore_ascii_case("LAU_mGenLockMastercag")
                            || m.eq_ignore_ascii_case("MAT_Gen_Switch_Mural") =>
                    {
                        d * 0.5
                    }
                    Some(m) if m.eq_ignore_ascii_case("YAM_mRefBlob") => (d - 6.0).max(0.5),
                    Some(m) if m.eq_ignore_ascii_case("YAM_mRefluxTow40") => (d - 4.0).max(0.5),
                    _ => d,
                }
            } else {
                d
            };
            if self.in_range(range_d) && best.is_none_or(|(_, b)| d < b) {
                best = Some((a, d));
            }
        }
        best.map(|(a, _)| a)
    }
}

/// What `CibleLaPlusProche…` aims with: the custom bits, the weights of the
/// score (to the side, over the ground, in all), the way to look (null: the
/// searcher's own) and the cosines of the cone's half angles, to the side
/// and up or down.
#[derive(Debug, Clone, Copy)]
pub struct Aim {
    pub mask: u64,
    pub weights: [f32; 3],
    pub direction: Vec3,
    pub cone: (f32, f32),
}

impl Aim {
    /// The cone of the versions without angles (0x4d2860): about 26.6°.
    pub const DEFAULT_CONE: f32 = 0.8944;
}
