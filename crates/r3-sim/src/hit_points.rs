//! Hit points as the engine keeps them: bytes in the standard game info,
//! the hit points now (0x1d), their maximum now (0x1e), the highest the
//! maximum goes (0x1f), and what the first two start as (0x34, 0x35). The
//! calls take the character first (procedures 0x4bad00 and 0x4baf00,
//! functions 0x4dc380); what is added or taken is a byte.
use crate::value::Value;
use crate::world::{ActorId, World};

impl World {
    fn ohk_applies(&self, target: ActorId, caller: ActorId) -> bool {
        if !self.cheats.one_hit_kill || self.is_player_or_global(target) || self.is_system_actor(target) {
            return false;
        }
        if caller != target {
            self.is_player_attack_source(caller)
        } else {
            self.actors[target].last_collider_from_player
        }
    }

    pub(crate) fn hit_points_procedure(&mut self, name: &str, args: &[Value], caller: ActorId) -> bool {
        let known = matches!(
            name,
            "SetHitPoints"
                | "SetHitPointsInit"
                | "SetHitPointsToInitValue"
                | "SetHitPointsToMaxValue"
                | "AddHitPoints"
                | "SubHitPoints"
                | "SetHitPointsMax"
                | "SetHitPointsMaxToInitValue"
                | "SetHitPointsMaxToMaxValue"
                | "AddHitPointsMax"
                | "SubHitPointsMax"
        );
        if !known {
            return false;
        }
        let n = byte(args.get(1));
        if let Some(a_id) = args.first().and_then(|v| self.actor_of_value(v)) {
            let protect = self.cheats.god_mode && self.is_player_or_global(a_id);
            let ohk = self.ohk_applies(a_id, caller);
            let a = &mut self.actors[a_id];
            match name {
                "SetHitPoints" => {
                    if protect && a.hit_points > 0 && n < a.hit_points {
                        // God Mode prevents scripts from lowering player HP.
                    } else if ohk && a.hit_points > 0 && n < a.hit_points {
                        a.hit_points = 0;
                    } else {
                        a.hit_points = n;
                    }
                }
                "SetHitPointsInit" => a.hit_points_init.0 = n,
                "SetHitPointsToInitValue" => a.hit_points = a.hit_points_init.0,
                "SetHitPointsToMaxValue" => a.hit_points = a.hit_points_max,
                "AddHitPoints" => add(a, n),
                "SubHitPoints" => {
                    if !protect {
                        if ohk && n > 0 {
                            a.hit_points = 0;
                        } else {
                            a.hit_points = (a.hit_points - n).max(0);
                        }
                    }
                }
                "SetHitPointsMax" => a.hit_points_max = n,
                "SetHitPointsMaxToInitValue" => a.hit_points_max = a.hit_points_init.1,
                "SetHitPointsMaxToMaxValue" => a.hit_points_max = a.hit_points_limit,
                "AddHitPointsMax" => a.hit_points_max = (a.hit_points_max + n).min(a.hit_points_limit),
                // and the hit points come down to the new maximum (0x58ffa5)
                _ => {
                    if !protect {
                        a.hit_points_max = (a.hit_points_max - n).max(0);
                        add(a, 0);
                    }
                }
            }
        }
        true
    }

    pub(crate) fn hit_points_function(&mut self, name: &str, args: &[Value], caller: ActorId) -> Option<Value> {
        let a: Option<ActorId> = args.first().and_then(|v| self.actor_of_value(v));
        let n = byte(args.get(1));
        let value = match (name, a) {
            ("GetHitPoints" | "AddAndGetHitPoints" | "SubAndGetHitPoints" | "GetHitPointsMax" | "AddAndGetHitPointsMax" | "SubAndGetHitPointsMax", None) => 0,
            ("GetHitPoints", Some(a)) => self.actors[a].hit_points,
            ("AddAndGetHitPoints", Some(a)) => {
                add(&mut self.actors[a], n);
                self.actors[a].hit_points
            }
            ("SubAndGetHitPoints", Some(a_id)) => {
                let protect = self.cheats.god_mode && self.is_player_or_global(a_id);
                let ohk = self.ohk_applies(a_id, caller);
                let a = &mut self.actors[a_id];
                if !protect {
                    if ohk && n > 0 {
                        a.hit_points = 0;
                    } else {
                        a.hit_points = (a.hit_points - n).max(0);
                    }
                }
                a.hit_points
            }
            ("GetHitPointsMax", Some(a)) => self.actors[a].hit_points_max,
            ("AddAndGetHitPointsMax", Some(a)) => {
                let a = &mut self.actors[a];
                a.hit_points_max = (a.hit_points_max + n).min(a.hit_points_limit);
                a.hit_points_max
            }
            ("SubAndGetHitPointsMax", Some(a_id)) => {
                let protect = self.cheats.god_mode && self.is_player_or_global(a_id);
                let a = &mut self.actors[a_id];
                if !protect {
                    a.hit_points_max = (a.hit_points_max - n).max(0);
                    add(a, 0);
                }
                a.hit_points_max
            }
            _ => return None,
        };
        Some(Value::Int(value))
    }
}

/// Adds up to the maximum (0x58fe70).
fn add(a: &mut crate::world::Actor, n: i32) {
    a.hit_points = (a.hit_points + n).min(a.hit_points_max);
}

/// A number as the engine stores it in a byte (floats are rounded down
/// first, 0x54b354).
fn byte(v: Option<&Value>) -> i32 {
    v.map_or(0, |v| v.int()) as u8 as i32
}
