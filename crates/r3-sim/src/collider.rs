//! Colliders: the messages characters leave each other. A script writes one
//! into another character (`"Rayman".(SetColliderType(50, 14))`, then its
//! numbers, vectors and characters); the receiver notices it with
//! `HitByCollider()`, reads it with `GetColliderType()`, `GetColliderReal(i)`
//! and the like, and clears it with `ReinitCollider()`.
//!
//! The first number of every write is a priority: a message only replaces or
//! fills one of the same or a lower priority. That is how a cut scene keeps
//! the camera (priority 500) while Rayman tells it every tick how to follow
//! him (priority 100), until the cut scene hands it back. Which kinds there
//! are is the scripts' business: for Rayman 14 is the walk into a level, 13
//! a teleport, 0 being hurt; for the camera 3 is following Rayman.

use glam::Vec3;

use crate::value::Value;
use crate::world::{ActorId, World};

/// How many numbers, vectors and characters a message holds.
const SLOTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    /// True from the moment a `SetCollider*` write is accepted until
    /// `HitByCollider()` consumes it (or `ReinitCollider()` clears it).
    /// Matches `Rayman3.exe` (`0x4f6aa7` -> `0x4622a0` / `0x462370`), where
    /// `HitByCollider()` resets the pending priority byte to 0 while leaving
    /// `kind`, `reals`, `vectors`, and `actors` intact for subsequent reads.
    pub hit: bool,
    pub priority: i32,
    pub kind: i32,
    pub reals: [f32; SLOTS],
    pub vectors: [Vec3; SLOTS],
    pub actors: [Option<ActorId>; SLOTS],
}

impl Collider {
    fn new(priority: i32, kind: i32) -> Collider {
        Collider {
            hit: true,
            priority,
            kind,
            reals: [0.0; SLOTS],
            vectors: [Vec3::ZERO; SLOTS],
            actors: [None; SLOTS],
        }
    }
}

fn slot(v: &Value) -> Option<usize> {
    usize::try_from(v.int()).ok().filter(|&i| i < SLOTS)
}

impl World {
    /// The message being written with `priority`, if it may be: none is
    /// waiting, or the waiting one doesn't rank higher.
    fn collider_to_fill(&mut self, a: ActorId, priority: i32) -> Option<&mut Collider> {
        let c = &mut self.actors[a].collider;
        match c {
            Some(m) if m.priority > priority => None,
            Some(m) => {
                m.hit = true;
                m.priority = priority;
                Some(m)
            }
            None => {
                *c = Some(Collider::new(priority, 0));
                c.as_mut()
            }
        }
    }

    pub(crate) fn collider_condition(&mut self, name: &str, me: ActorId) -> Option<bool> {
        Some(match name {
            "HitByCollider" => {
                let god_player = self.cheats.god_mode && self.is_player_actor(me);
                if let Some(c) = self.actors[me].collider.as_mut() {
                    let was_hit = c.hit;
                    c.hit = false;
                    c.priority = 0;
                    if god_player && c.kind == 0 {
                        false
                    } else {
                        was_hit
                    }
                } else {
                    false
                }
            }
            _ => return None,
        })
    }

    pub(crate) fn collider_function(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<Value> {
        let c = self.actors[me].collider;
        let i = args.first().and_then(slot);
        Some(match name {
            "GetColliderType" => Value::Int(c.map_or(0, |c| c.kind)),
            "GetColliderReal" => Value::Float(c.zip(i).map_or(0.0, |(c, i)| c.reals[i])),
            "GetColliderVector" => Value::Vector(c.zip(i).map_or(Vec3::ZERO, |(c, i)| c.vectors[i])),
            "GetColliderActor" => match c.zip(i).and_then(|(c, i)| c.actors[i]) {
                Some(a) => Value::Ptr(Some(self.actors[a].data)),
                None => Value::NOBODY,
            },
            _ => return None,
        })
    }

    pub(crate) fn collider_procedure(&mut self, name: &str, args: &[Value], me: ActorId, caller: ActorId) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let priority = arg(0).int();
        let caller_is_player = self.is_player_attack_source(caller);
        let can_ohk_target = self.cheats.one_hit_kill
            && !self.is_player_or_global(me)
            && !self.is_system_actor(me);
        let is_reflux_boss = self.actors[me].model.as_deref().is_some_and(|md| {
            md.eq_ignore_ascii_case("YAM_mRefluxTow40")
                || md.eq_ignore_ascii_case("YAM_GenLockTow40")
        });
        let ohk_damage = if is_reflux_boss { 1000.0 } else { 255.0 };
        match name {
            "SetColliderType" => {
                let kind = arg(1).int();
                if let Some(m) = self.collider_to_fill(me, priority) {
                    m.kind = kind;
                    if kind == 0 {
                        self.actors[me].last_collider_from_player = caller_is_player;
                    }
                }
            }
            "SetColliderReal" => {
                if let Some(i) = slot(&arg(1)) {
                    let mut value = arg(2).float();
                    let from_player = caller_is_player || self.actors[me].last_collider_from_player;
                    if let Some(m) = self.collider_to_fill(me, priority) {
                        // In Rayman 3, kind-0 damage colliders pass attack type in slot 0
                        // (`0` = normal punch/melee kick, `7` = fire, `32` = rocket) and
                        // damage amount in slot 1 (`YLT_RaymanModel.rule[35]` kick = `4f`,
                        // `YAM_Poing` punch = `4f`..`255f`). Boost slot 1 only for player
                        // attacks so melee kicks and punches one-hit kill while preserving
                        // elemental attack types in slot 0 and never boosting enemy-on-enemy hits.
                        if can_ohk_target && from_player && m.kind == 0 && i == 1 && value > 0.0 {
                            value = value.max(ohk_damage);
                        }
                        m.reals[i] = value;
                    }
                }
            }
            "SetColliderVector" => {
                if let Some(i) = slot(&arg(1)) {
                    let value = arg(2).vector();
                    if let Some(m) = self.collider_to_fill(me, priority) {
                        m.vectors[i] = value;
                    }
                }
            }
            "SetColliderActor" => {
                if let Some(i) = slot(&arg(1)) {
                    let who = self.actor_of_value(&arg(2));
                    let who_is_player = who.is_some_and(|w| self.is_player_attack_source(w));
                    let mut set_from_player = None;
                    if let Some(m) = self.collider_to_fill(me, priority) {
                        m.actors[i] = who;
                        if i == 0 && m.kind == 0 {
                            let from_player = caller_is_player || who_is_player;
                            set_from_player = Some(from_player);
                            if can_ohk_target && from_player && m.reals[1] > 0.0 {
                                m.reals[1] = m.reals[1].max(ohk_damage);
                            }
                        }
                    }
                    if let Some(fp) = set_from_player {
                        self.actors[me].last_collider_from_player = fp;
                    }
                }
            }
            "ReinitCollider" => self.actors[me].collider = None,
            _ => return false,
        }
        true
    }
}
