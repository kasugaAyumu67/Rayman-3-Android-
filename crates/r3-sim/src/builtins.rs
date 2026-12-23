//! What the functions, procedures and conditions the scripts call do, and
//! the fields they read and write.
//!
//! Only what does not need collision, the camera, sound or the player's input
//! is done here: those come with their own steps. A call to anything else is
//! counted in [`World::unimplemented`] and gives a neutral value (nothing,
//! zero, false), so scripts run on.

use std::cmp::Ordering;
use std::sync::Arc;

use glam::Vec3;
use r3_data::level::ai::{Ai, Tree};
use r3_data::level::memory::Ptr;

use crate::interp::Cx;
use crate::value::Value;
use crate::world::{ActorId, World};

fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    let whole = |v: &Value| matches!(v, Value::Int(_) | Value::Bool(_));
    if whole(a) && whole(b) {
        Some(a.int().cmp(&b.int()))
    } else {
        a.float().partial_cmp(&b.float())
    }
}

/// `PS2_MagicBox(what, _, _)`: despite the name, on PC a switch of questions
/// to the program (function 237; its handler, which it shares with
/// `FormatMemCard` and `GetDefaultLanguage`, is at 0x4d5820 in the exe). What
/// the exe answers:
///
/// - 1531, 1612, 1615, 4001, 6000: 1. Rayman's running jump and his shot ask
///   1531 at random (`if RandomInt(0, n) then if PS2_MagicBox(1531) ...`), so
///   anything else here loses jumps and shots.
/// - 1532: 0 on a genuine install; returning 1 triggers Rayman 3's anti-piracy
///   check in `GlobalActorModel`, which stacks blinding full-screen cloud
///   overlays (`LaunchAGO(125, ..., 0x140ad0, 50+i)`) from world 3 onwards.
/// - 4000: a flag the program raises for one call; it is never raised here.
/// - 6001 and 6003: 0, after telling the program to leave a level revisited
///   from the menu and the credits (game flow comes with its own step);
///   6002: what the program keeps of a level revisited, 0 when none is.
/// - 1000 (a byte from the program), 2101 (opens a web page): no level
///   calls them; 0, and no page is opened.
/// - Anything else, such as 1530: 0.
/// Custom bit `n` of 64, as scripts number them: from 1.
fn custom_bit(n: i32) -> Option<u64> {
    (1..=64).contains(&n).then(|| 1u64 << (n - 1))
}

fn magic_box(what: i32) -> i32 {
    match what {
        1531 | 1612 | 1615 | 4001 | 6000 => 1,
        _ => 0,
    }
}

/// What the original did to save time and memory (level of detail lists and the
/// like) and has no meaning here: these calls are left out on purpose.
const IGNORED: &[&str] = &[
    "SetDynamicAlwaysActive",
    "ActiveBrainDuringTransitions",
    "ChangeScreenClip",
    "ChangeScreenSize",
    "ChangeScreenPos",
    "SetDefaultFormatCharacter",
    "MonitoringSetVariable",
    "SetAnalogJoystickAxes",
    "SetAnalogJoystickAxes2",
    "ActiveJoystickAnal",
    "MultiPlayer_SetNumberOfPlayers",
    "SetSuperimposed",
    "SinEffect_SetState",
    "SinEffect_SetAmplitude",
    "SinEffect_SetSinusPreMultiplier",
    "SinEffect_SetFreq3DMesh",
    "SinEffect_SetFreq",
    "SinEffect_SetRLIBase",
    "SinEffect_SetRLIAmplitude",
    "ActivePortal",
    "DeactivePortal",
    "FFBStopAllEffectForAllPad",
    "FFBStopEffect",
    "FFBPauseAllEffectForAllPad",
    "FFBResumeAllEffectForAllPad",
    "TransparentDisplay",
    "SetTransparency",
    "SetFogColor",
    "SetFogNearFarInf",
    "DrawSegment",
    "PlayAutoDemo",
    "InitKeyBoardDirections",
    "PadSetCenterposition",
    "SetPadCalibration",
    "ExitFromDemo",
    "TakePicture",
    "MultiPlayer_LanceIcone",
    "MultiPlayer_SetPlayerForViewport",
    "IgnoreTraceFlagForNextPicking",
];

impl World {
    /// The arguments of a call, evaluated in the scope of the script.
    fn args(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Vec<Value> {
        let scope = Cx::of(cx.scope);
        t.children.iter().map(|c| self.eval(ai, c, scope)).collect()
    }

    pub(crate) fn arg_actor(&self, args: &[Value], i: usize) -> Option<ActorId> {
        args.get(i).and_then(|v| self.actor_of_value(v))
    }

    // ---- conditions

    pub(crate) fn condition(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Value {
        let Some(name) = t.node.name() else {
            self.missing("Condition", "of unknown number");
            return Value::Bool(false);
        };
        let scope = Cx::of(cx.scope);
        // the ones that do not look at everything
        match name {
            "Cond_And" => {
                let a = t.children.first().is_some_and(|c| self.eval(ai, c, scope).truthy());
                return Value::Bool(a && t.children.get(1).is_some_and(|c| self.eval(ai, c, scope).truthy()));
            }
            "Cond_Or" => {
                let a = t.children.first().is_some_and(|c| self.eval(ai, c, scope).truthy());
                return Value::Bool(a || t.children.get(1).is_some_and(|c| self.eval(ai, c, scope).truthy()));
            }
            _ => {}
        }
        // a user event of the animation, and where it happened (the channel's
        // place, then which way it looks) into the variables given
        if let "UserEvent_IsSet" | "UserEvent_IsSet2" | "UserEvent_IsSet3" = name {
            let n = t.children.first().map_or(-1, |c| self.eval(ai, c, cx).int());
            let me = cx.me;
            let Some(n) = u32::try_from(n).ok().filter(|n| *n < 32) else { return Value::Bool(false) };
            if self.actors[me].user_events & (1 << n) == 0 {
                return Value::Bool(false);
            }
            if t.children.len() > 1 {
                let channel = self.actors[me].user_event_channels[n as usize];
                let m = self.channel_transform(me, channel).unwrap_or(self.actors[me].transform);
                if let Some(target) = t.children.get(1) {
                    self.assign(ai, target, Value::Vector(m.w_axis.truncate()), cx);
                }
                if let Some(target) = t.children.get(2) {
                    self.assign(ai, target, Value::Vector(-m.y_axis.truncate().normalize_or_zero()), cx);
                }
            }
            return Value::Bool(true);
        }
        if self.game_flow_ast_procedure(name, ai, t, cx) {
            return Value::Void;
        }
        let args = self.args(ai, t, cx);
        let me = cx.me;
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let b = match name {
            "Cond_Not" => !arg(0).truthy(),
            "Cond_XOR" => arg(0).truthy() != arg(1).truthy(),
            "Cond_Equal" => arg(0).same(&arg(1)),
            "Cond_Different" => !arg(0).same(&arg(1)),
            "Cond_Lesser" => compare(&arg(0), &arg(1)) == Some(Ordering::Less),
            "Cond_Greater" => compare(&arg(0), &arg(1)) == Some(Ordering::Greater),
            "Cond_LesserOrEqual" => matches!(compare(&arg(0), &arg(1)), Some(Ordering::Less | Ordering::Equal)),
            "Cond_GreaterOrEqual" => matches!(compare(&arg(0), &arg(1)), Some(Ordering::Greater | Ordering::Equal)),
            "IsValidObject" | "IsPersoActive" | "Alw_IsMine" => self.arg_actor(&args, 0).is_some_and(|a| self.actors[a].active),
            "IsValidWayPoint" => arg(0).ptr().is_some_and(|p| self.waypoints.contains_key(&p)),
            "IsValidAction" => arg(0).ptr().is_some_and(|p| self.states.contains_key(&p)),
            "IsValidText" => matches!(arg(0), Value::Text(ref s) if !s.is_empty()),
            "IsValidGraph" | "IsValidSPO" | "IsValidVMT" => arg(0).ptr().is_some(),
            "IsSameSPO" => arg(0).ptr().is_some() && arg(0).ptr() == arg(1).ptr(),
            "IsActivable" => self.actors[me].active && self.actors[me].custom_bits & crate::world::custom_bits::NO_AI == 0,
            "IsAlreadyHandled" => self.arg_actor(&args, 0).is_some_and(|a| self.actors[a].last_handled_frame == self.clock.frame),
            "ListEmptyTest" => match args.first() {
                Some(Value::Array(items)) => !items.iter().any(|v| self.actor_of_value(v).is_some_and(|a| self.actors[a].active)),
                _ => true,
            },
            "IsInComport" | "IsInReflexComport" => {
                let reflex = name == "IsInReflexComport";
                let (who, comport) = if args.len() >= 2 { (self.arg_actor(&args, 0), arg(1).ptr()) } else { (Some(me), arg(0).ptr()) };
                let direct = who
                    .and_then(|a| self.actors[a].mind.as_ref())
                    .is_some_and(|m| (if reflex { m.reflex } else { m.rule }) == comport && comport.is_some());
                direct
                    || (!reflex
                        && self.camera.mode == 1
                        && self.camera.fp_view.is_some()
                        && who.is_some_and(|a| self.actors[a].name.eq_ignore_ascii_case("StdCamer"))
                        && comport.and_then(|p| self.ai.behavior_ref(p)).is_some_and(|r| !r.reflex && r.index == 9))
            }
            // `Rayman3.exe` `0x4575a0` compares `3DData->0x08` (`action_root`,
            // the requested logical action) against the argument rather than
            // the transient `3DData->0x04` playback state (which auto-chains
            // along `State.next` or plays a `via` transition state).
            "IsInAction" => self.actors[me].action_root.or(self.actors[me].state).is_some_and(|s| Some(s) == arg(0).ptr()),
            "CheckActionEnd" | "CheckAnimEnd" => self.actors[me].action_ended,
            // numbered from 1 (0x4f7598)
            "IsCustomBitSet" => custom_bit(arg(0).int()).is_some_and(|b| self.actors[me].custom_bits & b != 0),
            "IsCurrentStateCustomBitSet" => {
                let cur = self.actors[me]
                    .state
                    .and_then(|s| self.states.get(&s))
                    .map_or(0, |s| s.custom_bits);
                let ended = if self.actors[me].action_ended {
                    self.actors[me].ended_state_custom_bits
                } else {
                    0
                };
                ((cur | ended) as i32) & arg(0).int() != 0
            }
            // beyond the too-far limit from the main character
            "IsTooFar" => self.too_far(me),
            "IsTimeElapsed" => (self.clock.time_ms as i64) - (arg(0).int() as i64) >= arg(1).int() as i64,
            "HasTheCapability" => {
                let (v, m) = (arg(0).int(), arg(1).int());
                v & m == m
            }
            "HasOneOfTheCapabilities" => arg(0).int() & arg(1).int() != 0,
            "HasTheCapabilityNumber" => u32::try_from(arg(1).int()).ok().is_some_and(|n| n < 32 && (arg(0).int() >> n) & 1 == 1),
            "IsNullVector" => arg(0).vector().length_squared() < 1e-12,
            "IsInModel" => self.actors[me].mind.as_ref().is_some_and(|m| Some(m.model) == arg(0).ptr()),
            "IsInFamily" => arg(0).ptr().is_some() && self.actors[me].family_ptr == arg(0).ptr(),
            "IsCinePlaying" => {
                let name = match arg(0) {
                    Value::Text(s) => s,
                    _ => std::sync::Arc::from(""),
                };
                self.is_cine_playing(&name)
            }
            "HierIsSonOfActor" => self.arg_actor(&args, 0).is_some_and(|parent| self.actors[me].father == Some(parent)),
            "CollideWithThisPerso" => self.arg_actor(&args, 0).is_some_and(|other| self.actors_touching(me, other)),
            "CollideWithPerso" => {
                if let Some(other) = self.actors[me].frame_collision_actor {
                    let zdr_hit = self.actors[me].frame_collision_point.is_some()
                        && self.actors[other].active
                        && !self.actors[other].template;
                    if zdr_hit || (self.can_collide_actor(me) && self.can_collide_actor(other)) {
                        self.actors[me].last_collision_actor = Some(other);
                        true
                    } else {
                        self.actors[me].frame_collision_actor = None;
                        self.actors[me].frame_collision_point = None;
                        false
                    }
                } else {
                    let found = (0..self.actors.len()).find(|&other| other != me && self.actors_touching(me, other));
                    if let Some(other) = found {
                        self.actors[me].frame_collision_actor = Some(other);
                        self.actors[me].last_collision_actor = Some(other);
                        true
                    } else {
                        false
                    }
                }
            }
            other => match self
                .network_condition(other, &args)
                .or_else(|| self.physics_condition(other, &args, me))
                .or_else(|| self.collider_condition(other, me))
                .or_else(|| self.zone_condition(other, &args, me))
                .or_else(|| self.sub_anim_condition(other, &args, me))
                .or_else(|| self.camera_condition(other, &args))
                .or_else(|| self.sound_condition(other, &args))
                .or_else(|| self.game_flow_condition(other))
            {
                Some(b) => b,
                None => {
                    // collisions, buttons, sound...
                    self.missing("Condition", other);
                    false
                }
            },
        };
        Value::Bool(b)
    }

    // ---- functions

    pub(crate) fn function(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Value {
        let Some(name) = t.node.name() else {
            self.missing("Function", "of unknown number");
            return Value::Void;
        };
        let scope = Cx::of(cx.scope);
        if name == "TernOp" {
            let pick = if t.children.first().is_some_and(|c| self.eval(ai, c, scope).truthy()) { 1 } else { 2 };
            return t.children.get(pick).map_or(Value::Void, |c| self.eval(ai, c, scope));
        }
        if self.game_flow_ast_procedure(name, ai, t, cx) {
            return Value::Void;
        }
        let args = self.args(ai, t, cx);
        let me = cx.me;
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let f = |i: usize| args.get(i).map_or(0.0, |v| v.float());
        let pos_of = |this: &World, a: Option<ActorId>| a.map(|a| this.actors[a].position());
        match name {
            "GetTime" => Value::Int(self.clock.time_ms as i32),
            "GetElapsedTime" => Value::Int(self.clock.time_ms as i32 - arg(0).int()),
            // CPA's `GetDeltaT()` returns milliseconds as a Real (`f32`), so scripts
            // like `FRG_SwitchPafAccu.rule[2]` (`Float_1 += GetDeltaT() / 100`) do
            // float division instead of integer `16 / 100 == 0`.
            "GetDeltaT" => Value::Float(self.clock.delta_ms as f32),
            "GetFrameLength" => Value::Float(1.0 / 60.0),
            "GetPersoAbsolutePosition" | "GetMyAbsolutePosition" => Value::Vector(self.actors[me].position()),
            // where a module (a channel of its animation, by id) is: Rayman's
            // hands, which his flying fist comes back to
            "GetModuleAbsolutePosition" => {
                let channel = i16::try_from(arg(0).int()).ok().and_then(|c| self.channel_transform(me, c));
                Value::Vector(channel.map_or(self.actors[me].position(), |m| m.w_axis.truncate()))
            }
            "GetPersoSighting" => Value::Vector(self.actors[me].sighting()),
            "GetPersoHorizon" => Value::Vector(self.actors[me].rotation().x_axis),
            "GetPersoBanking" => Value::Vector(self.actors[me].rotation().z_axis),
            "DistanceToPerso" | "DistanceToPersoCenter" | "DistanceXToPerso" | "DistanceYToPerso" | "DistanceZToPerso" | "DistanceXYToPerso" | "DistanceXZToPerso" | "DistanceYZToPerso"
            | "DistanceXToPersoCenter" | "DistanceYToPersoCenter" | "DistanceZToPersoCenter" | "DistanceXYToPersoCenter" | "DistanceXZToPersoCenter" | "DistanceYZToPersoCenter" => {
                match self.arg_actor(&args, 0) {
                    Some(other) => {
                        // Exe 0x4de100 + 0x4de010: transforms `(me.pos - other.pos)` into
                        // `other`'s local coordinate frame (so e.g. `MainActor.(DistanceXToPerso(cam))`
                        // measures how far left/right the player is relative to the camera).
                        let d = self.actors[me].position() - self.actors[other].position();
                        let local = self.actors[other].rotation().transpose() * d;
                        let val = if name.contains("XY") {
                            local.x.hypot(local.y)
                        } else if name.contains("XZ") {
                            local.x.hypot(local.z)
                        } else if name.contains("YZ") {
                            local.y.hypot(local.z)
                        } else if name.contains("DistanceX") {
                            local.x
                        } else if name.contains("DistanceY") {
                            local.y
                        } else if name.contains("DistanceZ") {
                            local.z
                        } else if name == "DistanceToPerso"
                            && Some(other) == self.main_actor
                            && self.actors[other].model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("Mic_mSnowSurf"))
                            && self.actors[me].model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("NIK_mPickup"))
                        {
                            // Widen standalone gem pickup envelope (e.g. green gems) during
                            // `mount_4x` high-speed snowboarding where the tight behind-the-back
                            // camera makes depth hard to judge; sweep from `prev_transform` so
                            // 32 u/s motion never skips past a gem between ticks.
                            let a = self.actors[other].prev_transform.w_axis.truncate();
                            let b = self.actors[other].position();
                            let ab = b - a;
                            let len_sq = ab.length_squared();
                            let t = if len_sq > 1e-6 { (self.actors[me].position() - a).dot(ab).clamp(0.0, len_sq) / len_sq } else { 1.0 };
                            let seg_d = self.actors[me].position().distance(a + ab * t);
                            (seg_d - 2.4).max(0.0)
                        } else {
                            d.length()
                        };
                        Value::Float(val)
                    }
                    None => Value::Float(1.0e6),
                }
            }
            "GetAngleAroundZToPerso" => match pos_of(self, self.arg_actor(&args, 0)) {
                Some(other) => {
                    let d = other - self.actors[me].position();
                    let facing = self.actors[me].sighting();
                    let angle = d.y.atan2(d.x) - facing.y.atan2(facing.x);
                    Value::Float((angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI)
                }
                None => Value::Float(0.0),
            },
            "GetWPAbsolutePosition" => arg(0).ptr().and_then(|p| self.wp_position(p)).map_or(Value::Vector(Vec3::ZERO), Value::Vector),
            "GetRadiusWP" => arg(0).ptr().and_then(|p| self.waypoints.get(&p)).map_or(Value::Float(0.0), |w| Value::Float(w.radius)),
            "DistanceToWP" => arg(0).ptr().and_then(|p| self.wp_position(p)).map_or(Value::Float(1.0e6), |pos| Value::Float((pos - self.actors[me].position()).length())),
            "GenerateObject" => match self.arg_actor(&args, 0) {
                Some(template) => match self.generate_by(Some(me), template, arg(1).vector()) {
                    Some(a) => Value::Ptr(Some(self.actors[a].data)),
                    None => {
                        // every one of its kind is in the level already
                        self.missing("GenerateObject", "with no free character");
                        Value::NOBODY
                    }
                },
                None => Value::NOBODY,
            },
            "GetOneCustomLong" => self.actors[me].custom.get(&(b'l', arg(0).int())).cloned().unwrap_or(Value::Int(0)),
            "GetOneCustomFloat" => self.actors[me].custom.get(&(b'f', arg(0).int())).cloned().unwrap_or(Value::Float(0.0)),
            "GetOneCustomVector" => self.actors[me].custom.get(&(b'v', arg(0).int())).cloned().unwrap_or(Value::Vector(Vec3::ZERO)),
            "Int" => Value::Int(arg(0).float() as i32),
            "Real" => Value::Float(arg(0).float()),
            "RandomInt" => {
                let (lo, hi) = (arg(0).int(), arg(1).int());
                let (lo, hi) = (lo.min(hi), lo.max(hi));
                Value::Int(lo + (self.random() as u64 % ((hi - lo) as u64 + 1)) as i32)
            }
            "RandomReal" => {
                let (lo, hi) = (f(0), f(1));
                Value::Float(lo + (hi - lo) * (self.random() as f32 / u32::MAX as f32))
            }
            // of degrees (the exe multiplies by π/180 first): Rayman's entry
            // through a door hops along Sinus(ms × 0.18), half a turn a second
            "Sinus" => Value::Float(f(0).to_radians().sin()),
            "Cosinus" => Value::Float(f(0).to_radians().cos()),
            "Square" => Value::Float(f(0) * f(0)),
            "SquareRoot" => Value::Float(f(0).max(0.0).sqrt()),
            "DegreeToRadian" => Value::Float(f(0).to_radians()),
            "RadianToDegree" => Value::Float(f(0).to_degrees()),
            "MinimumReal" => Value::Float(f(0).min(f(1))),
            "MaximumReal" => Value::Float(f(0).max(f(1))),
            "AbsoluteValue" => match arg(0) {
                Value::Int(i) => Value::Int(i.wrapping_abs()),
                other => Value::Float(other.float().abs()),
            },
            "Sign" => Value::Float(if f(0) > 0.0 { 1.0 } else if f(0) < 0.0 { -1.0 } else { 0.0 }),
            "LimitRealInRange" => Value::Float(f(0).clamp(f(1).min(f(2)), f(1).max(f(2)))),
            "Modulo" => {
                // wraps into the range
                let (lo, hi) = (f(1), f(2));
                let range = hi - lo;
                Value::Float(if range > 0.0 { f(0) - range * ((f(0) - lo) / range).floor() } else { f(0) })
            }
            "TernSup" => if f(0) > f(1) { arg(2) } else { arg(3) },
            "TernInf" => if f(0) < f(1) { arg(2) } else { arg(3) },
            "AbsoluteVector" | "VecteurLocalToGlobal" => Value::Vector(self.actors[me].rotation() * arg(0).vector()),
            "RelativeVector" | "VecteurGlobalToLocal" => Value::Vector(self.actors[me].rotation().transpose() * arg(0).vector()),
            "Normalize" => Value::Vector(arg(0).vector().normalize_or_zero()),
            "GetVectorNorm" => Value::Float(arg(0).vector().length()),
            "DotProduct" => Value::Float(arg(0).vector().dot(arg(1).vector())),
            "CrossProduct" => Value::Vector(arg(0).vector().cross(arg(1).vector())),
            // value * k + target * (1 - k), k being what is left of the factor after this tick
            "TemporalRealCombination" => {
                let k = f(1).clamp(0.0, 1.0).powf(self.clock.delta_ms as f32 / (1000.0 / 60.0));
                Value::Float(f(0) * k + f(2) * (1.0 - k))
            }
            "TemporalVectorCombination" => {
                let k = f(1).clamp(0.0, 1.0).powf(self.clock.delta_ms as f32 / (1000.0 / 60.0));
                Value::Vector(arg(0).vector() * k + arg(2).vector() * (1.0 - k))
            }
            "VectorCombination" => Value::Vector(arg(0).vector() * f(1) + arg(2).vector() * (1.0 - f(1))),
            "ScaledVector" => Value::Vector(arg(0).vector() * f(1)),
            // by degrees: scripts turn the stick a quarter with 90
            "RotateVector" => {
                let axis = arg(2).vector().normalize_or_zero();
                if axis == Vec3::ZERO {
                    arg(0)
                } else {
                    Value::Vector(glam::Quat::from_axis_angle(axis, f(1).to_radians()) * arg(0).vector())
                }
            }
            "GetNbFrame" => Value::Int(self.actors[me].state.and_then(|s| self.states.get(&s)).map_or(0, |s| s.frames as i32)),
            "GetCurrentFrame" => Value::Int(self.actors[me].frame.max(0.0) as i32),
            "GetSpeedAnim" => Value::Vector(self.anim_speed(me)),
            "GetTooFarLimit" => Value::Float(self.actors[me].too_far),
            "GetCapabilities" => {
                let who = self.arg_actor(&args, 0).unwrap_or(me);
                Value::Int(self.actors[who].way.capabilities as i32)
            }
            "HierGetFather" => Value::Ptr(self.actors[me].father.map(|p| self.actors[p].data)),
            "GetTractionFactor" => Value::Int(self.actors[me].traction_factor),
            "GetLastCollisionActor" => {
                let who = self.arg_actor(&args, 0).unwrap_or(me);
                Value::Ptr(self.actors[who].last_collision_actor.map(|a| self.actors[a].data))
            }
            "CINEGetGenerateEvent" => {
                let key = match arg(0) {
                    Value::Text(ref s) => s.trim().to_ascii_lowercase(),
                    _ => String::new(),
                };
                Value::Int(self.cine_events.get(&key).copied().unwrap_or(0))
            }
            "GetCurrentLanguageId" | "GetDefaultLanguage" => Value::Int(self.language_index as i32),
            "GetNbLanguages" => Value::Int(self.language_tables.len().max(1) as i32),
            "GetLanguageText" => {
                let idx = arg(0).int();
                let name = (idx >= 0)
                    .then(|| self.language_tables.get(idx as usize).map(|(n, _)| Arc::from(n.as_str())))
                    .flatten()
                    .unwrap_or_else(|| Arc::from("English"));
                Value::Text(name)
            }
            // World-space UV scroll velocity on the collided IPO (`Rayman3.exe`
            // `0x45d310` → `0x4fcfe0`), transformed into `me`'s local axes.
            // `Mic_mRailsurf` calls `ChangePersoAnySighting(VecteurLocalToGlobal(666 * GetScrollSpeed(0)))`
            // to lock Rayman's heading strictly along Teensie Highway rails.
            "GetScrollSpeed" | "MTGetScrollSpeed" => {
                let kind = arg(0).int();
                let report = self.actors[me].motion.report;
                let world_scroll = crate::physics::touch_of(self, me, &report, kind)
                    .and_then(|t| t.spo.map(|spo| self.collision.scroll_at(spo, t.mover, t.point)))
                    .unwrap_or(Vec3::ZERO);
                Value::Vector(self.actors[me].rotation().transpose() * world_scroll)
            }
            "MonitoringSetVariable" | "FFBCreateAndLaunchConstantEffect" => Value::Int(0),
            // How many active objects were generated by `of` (`Rayman3.exe` tracks
            // per-generator active spawns so e.g. `Swamp_82` `SET_mGenPiranhaSolo`
            // caps its piranhas via `CountGeneratedObjects(Me) <= 10` instead of
            // exhausting the `always_slots` pool). If a template is passed directly,
            // count active copies of that template.
            "CountGeneratedObjects" => match self.arg_actor(&args, 0) {
                Some(of) => {
                    let count = if self.actors[of].template {
                        let (model, family) = (self.actors[of].mind.as_ref().map(|m| m.model), self.actors[of].family.clone());
                        self.actors
                            .iter()
                            .filter(|a| a.active && a.family == family && a.mind.as_ref().map(|m| m.model) == model)
                            .count()
                    } else {
                        self.actors
                            .iter()
                            .filter(|a| a.active && a.generated_by == Some(of))
                            .count()
                    };
                    Value::Int(count as i32)
                }
                None => Value::Int(0),
            },
            "EmptyString" => Value::text(""),
            "StringCompare" => match (arg(0), arg(1)) {
                (Value::Text(a), Value::Text(b)) => Value::Int(match a.cmp(&b) {
                    Ordering::Less => -1,
                    Ordering::Equal => 0,
                    Ordering::Greater => 1,
                }),
                _ => Value::Int(0),
            },
            "PS2_MagicBox" => {
                let what = arg(0).int();
                let ans = match what {
                    6001 => {
                        self.game_flow.revisit_env = 0;
                        0
                    }
                    6002 => self.game_flow.revisit_env,
                    _ => magic_box(what),
                };
                Value::Int(ans)
            }
            "GetBooleanInArray" => {
                let b = match (arg(0), usize::try_from(arg(1).int())) {
                    (Value::Array(items), Ok(idx)) => match items.first() {
                        Some(Value::Bool(_)) => items.get(idx).is_some_and(Value::truthy),
                        _ => {
                            let (word, bit) = (idx / 32, idx % 32);
                            items.get(word).is_some_and(|w| ((w.int() as u32) >> bit) & 1 != 0)
                        }
                    },
                    _ => false,
                };
                Value::Bool(b)
            }
            "GetNumberOfBooleanInArray" => {
                let count = match arg(0) {
                    Value::Array(items) => {
                        let start = arg(1).int().max(0) as usize;
                        let end = arg(2).int().max(0) as usize;
                        let mut n = 0i32;
                        let is_bool = matches!(items.first(), Some(Value::Bool(_)));
                        for idx in start..end {
                            let set = if is_bool {
                                items.get(idx).is_some_and(Value::truthy)
                            } else {
                                let (word, bit) = (idx / 32, idx % 32);
                                items.get(word).is_some_and(|w| ((w.int() as u32) >> bit) & 1 != 0)
                            };
                            if set {
                                n += 1;
                            }
                        }
                        n
                    }
                    _ => 0,
                };
                Value::Int(count)
            }
            "GivePersoInList" => match (args.first(), usize::try_from(arg(1).int()).ok()) {
                (Some(Value::Array(items)), Some(i)) => items.get(i).cloned().unwrap_or(Value::NOBODY),
                _ => Value::NOBODY,
            },
            "And" => Value::Int(arg(0).int() & arg(1).int()),
            "TernEq" => if arg(0).same(&arg(1)) { arg(2) } else { arg(3) },
            "ColorRedGreenBlue" => {
                let (r, g, b) = (arg(0).int() & 0xff, arg(1).int() & 0xff, arg(2).int() & 0xff);
                Value::Int(r | (g << 8) | (b << 16))
            }
            "GetTransitionSectorID" => Value::Int(0),
            "InputRealAnalogicValueX" => Value::Float(self.input.stick[0]),
            "SinEffect_GetSinusPosition" => Value::Float(0.0),
            "AGO_GetHandle" => Value::Int(self.effects.last_handle),
            "CapabilityAtBitNumber" =>Value::Int(u32::try_from(arg(0).int()).ok().filter(|n| *n < 32).map_or(0, |n| 1i32.wrapping_shl(n))),
            other => match self
                .spatial_function(other, &args, me)
                .or_else(|| self.network_function(other, &args, me))
                .or_else(|| self.physics_function(other, &args, me))
                .or_else(|| self.collider_function(other, &args, me))
                .or_else(|| self.zone_function(other, &args, me))
                .or_else(|| self.search_function(other, &args, me))
                .or_else(|| self.hit_points_function(other, &args, cx.me))
                .or_else(|| self.cheap_function(other, &args, me))
                .or_else(|| self.camera_function(other, &args))
                .or_else(|| self.sound_function(other, &args))
                .or_else(|| self.game_flow_function(other, &args))
            {
                Some(v) => v,
                None => {
                    self.missing("Function", other);
                    Value::Void
                }
            },
        }
    }

    // ---- procedures

    pub(crate) fn procedure(&mut self, ai: &Ai, t: &Tree, cx: Cx) -> Value {
        let Some(name) = t.node.name() else {
            self.missing("Procedure", "of unknown number");
            return Value::Void;
        };
        if name == "SetCurrentValueAsInit" {
            if let Some(var) = t.children.first() {
                if let Some(mind) = self.actors[cx.scope].mind.as_mut() {
                    if let (Some(v), Some(slot)) = (mind.vars.get(var.node.param as usize).cloned(), mind.initial.get_mut(var.node.param as usize)) {
                        *slot = v;
                    }
                }
            }
            return Value::Void;
        }
        if self.game_flow_ast_procedure(name, ai, t, cx) {
            return Value::Void;
        }
        let args = self.args(ai, t, cx);
        let me = cx.me;
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        match name {
            "None" | "FinBoucle" | "Boucle" => {}
            "ChangeMyComport" => self.change_comport(me, Some(arg(0).ptr()), None),
            "ChangeMyComportReflex" => self.change_comport(me, None, Some(arg(0).ptr())),
            "ChangeMyComportAndMyReflex" => self.change_comport(me, Some(arg(0).ptr()), Some(arg(1).ptr())),
            "ChangeComport" => {
                if let Some(a) = self.arg_actor(&args, 0) {
                    self.change_comport(a, Some(arg(1).ptr()), None);
                }
            }
            "ChangeComportReflex" => {
                if let Some(a) = self.arg_actor(&args, 0) {
                    self.change_comport(a, None, Some(arg(1).ptr()));
                }
            }
            "ChangeAction" | "ChangeActionForce" | "ChangeActionSmooth" | "ChangeActionForceSmooth" | "ChangeActionSmoothNL" | "ChangeActionForceSmoothNL" | "ChangeActionWithEvents"
            | "ChangeActionWithEventsSmooth" | "ChangeActionWithEventsSmoothNL" | "ChangeActionSmoothProportional" | "ChangeActionSmoothSymetric" | "ChangeActionSmoothNoSpeed" => {
                // Smooth variants blend from the old animation over the given frame count;
                // Force variants restart from frame 0 even when already in the target state.
                let smooth = if name.contains("Smooth") { arg(1).float().max(0.0) } else { 0.0 };
                let force = name.contains("Force");
                self.change_action_from(me, arg(0).ptr(), name == "ChangeActionSmoothProportional", smooth, force);
            }
            "ChangeActionRandom" => {
                // Picks a random valid state pointer among args (or enters the
                // given state at a random starting frame if only one is supplied).
                let states: Vec<Ptr> = args.iter().filter_map(|v| v.ptr()).filter(|p| self.states.contains_key(p)).collect();
                if let Some(&chosen) = states.get(if states.len() > 1 { self.random() as usize % states.len() } else { 0 }) {
                    let was_same = self.actors[me].state == Some(chosen);
                    self.change_action_from(me, Some(chosen), false, 0.0, false);
                    if !was_same && states.len() == 1 {
                        let frames = self.states.get(&chosen).map_or(0.0, |i| i.frames);
                        if frames > 1.0 {
                            let frac = (self.random() as f32 / u32::MAX as f32) * (frames - 1.0);
                            self.actors[me].frame = frac;
                        }
                    }
                }
            }
            "FogActivate" => {
                self.fog_active = arg(0).truthy();
            }
            "HierFreezeEngine" => {
                self.engine_frozen_by = if arg(0).truthy() { Some(me) } else { None };
            }
            "ChangeLanguage" | "SetCurrentLanguage" => {
                let idx = arg(0).int();
                if idx >= 0 {
                    self.set_language_index(idx as usize);
                }
            }
            "SetActionReturn" => self.actors[me].action_return = arg(0).int(),
            // the exe (0x4c5a30, 0x485c30) takes hundredths, and the first
            // layer's offset is then fixed there instead of scrolling
            "FixeDecalageTexture" => {
                if let Some(material) = arg(0).ptr() {
                    self.texture_offsets.insert(material, [arg(1).float() * 0.01, arg(2).float() * 0.01]);
                }
            }
            "LaunchAGO" => {
                let kind = arg(0).int();
                let pos = arg(1).vector();
                let dir = arg(2).vector();
                let mat = arg(3).ptr();
                let val = arg(4).float();
                // Lock-on reticle effects (`10005` outer ring, `10033` inner
                // crosshair): Rayman's script also emits them for passive
                // pre-targets (`Perso_152`). Gate emissions to active strafe
                // lock-on (`Perso_147`) OR while carrying an object, while
                // allowing `lept_15` `NIN_m_RefluxLept15`'s vulnerable crystal
                // back weak-spot marker to display freely.
                let is_reflux_weakspot = self.actors[me]
                    .model
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_RefluxLept15"));
                if matches!(kind, 10005 | 10033)
                    && !is_reflux_weakspot
                    && self.lock_target_position().is_none()
                    && !self.is_carrying_object()
                {
                    return Value::Void;
                }
                // `Mic_mGenBonus` emits floating `sfx\ago_bonus.tga` (`4012`)
                // indicators above enemies that drop a powerup can on death.
                // Suppress the icon while the carrying enemy (`Perso_0`) is
                // still unspawned/invisible (e.g. `PSY_YAM_M_CagouSnipeBase_checkpoint`
                // parked hidden out of bounds in `mount_50` until `rule[11]` spawns it).
                if kind == 4012
                    && self.actors[me].model.as_deref() == Some("Mic_mGenBonus")
                {
                    let hidden_owner = self.actors[me]
                        .mind
                        .as_ref()
                        .and_then(|m| m.vars.first())
                        .and_then(|v| self.actor_of_value(v))
                        .is_some_and(|owner| !self.actors[owner].visible());
                    if hidden_owner {
                        self.effects.alloc_handle();
                        return Value::Void;
                    }
                }
                // Track LockJaw electric shock materials (`YAM_Poing.macro[23]`) and
                // emit crackling 3D electric lightning & sparks along the grappled
                // chain whenever `Boolean_8` (active electric shock) is set.
                let model = self.actors[me].model.as_deref();
                let is_fist = model == Some("YAM_Poing");
                let is_reflux = model.is_some_and(|m| {
                    m.eq_ignore_ascii_case("YAM_mRefluxTow40")
                        || m.eq_ignore_ascii_case("LAU_mRefluxPremier")
                        || m.eq_ignore_ascii_case("YAM_mRefBlob")
                        || m.eq_ignore_ascii_case("YAM_mRefluxProj")
                        || m.eq_ignore_ascii_case("NIN_m_RefluxLept15")
                        || m.eq_ignore_ascii_case("NIN_m_RefLept15_Shield")
                        || m.eq_ignore_ascii_case("NIN_m_Mine_Lept15")
                        || m.eq_ignore_ascii_case("NIN_m_Bomb_Lept15")
                        || m.eq_ignore_ascii_case("NIN_m_SniperLept_15")
                });
                let is_reflux_lept15 = model.is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_RefluxLept15"));
                let is_bomb_lept15 = model.is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_Bomb_Lept15"));
                let is_space_ship = model.is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_SpaceFight"));
                let is_lept_shot = model.is_some_and(|m| m.eq_ignore_ascii_case("ALW_m_Shoot_Last_10"));
                if is_fist {
                    if kind == 50 && pos.length_squared() < 1e-4 && dir.length_squared() < 1e-4 && mat.is_some() {
                        self.effects.lockjaw_lightning_mat = mat;
                    } else if kind == 10017 && mat.is_some() {
                        self.effects.lockjaw_spark_mat = mat;
                    }
                }
                if is_bomb_lept15 && kind == 10021 {
                    // `lept_15` floor missile/bomb detonation: full refractive shockwave
                    // dome + dynamic point light + towering volumetric blast & glow!
                    self.effects.emit_bomb_explosion(pos);
                } else if is_bomb_lept15 && matches!(kind, 45 | 55 | 10018) {
                    // Replaced cleanly by `emit_bomb_explosion` (no low-res 2D detonation cards).
                } else if is_reflux_lept15 && matches!(kind, 2021 | 2025) {
                    // `lept_15` `NIN_m_RefluxLept15.rule[3]` fires `2025` + `2021` from
                    // Reflux toward the ship whenever you bump his 25u repel zone, which
                    // reads as an awkward white line. Replace it with a localized impact
                    // ripple right on his iridescent 25u soap-bubble shield!
                    let r_pos = self.actors[me].position();
                    let shield_center = Vec3::new(r_pos.x, r_pos.y, 5.0);
                    self.effects.emit_shield_repel_ripple(shield_center, 25.0, dir);
                } else if is_reflux && kind == 55 && val >= 2.0 {
                    // Reflux scepter tip, back crystal, and charged fists emit crackling
                    // 3D volumetric electric arcs instead of spammy tiny drifting puffs.
                    self.effects.emit_reflux_corona(pos, val, mat);
                } else if is_reflux && kind == 45 && val >= 4.0 {
                    // Reflux blazing fist sweeps (`Tower_40` Phase 2/3 & `lept_15` `rule[5]`):
                    // render as a roaring 3D raymarched volumetric fire aura!
                    self.effects.emit_volumetric_fx(
                        pos,
                        Vec3::new(0.0, 0.0, 0.85),
                        1.85,
                        2.10,
                        crate::VolumetricFxKind::SolarFire,
                        0.26,
                        1.4,
                    );
                } else if is_reflux && kind == 10017 && dir.x >= 15.0 {
                    // `Tower_40` Phase 3 giant 27.5u electric barrier dome (`rule[24]`).
                    self.effects.emit_reflux_barrier_dome(pos, dir.x, mat);
                } else if is_reflux && kind == 10017 && dir.x >= 0.5 {
                    // Reflux scepter energy ring (`rule[12]`).
                    self.effects.emit_reflux_ring(pos, dir.x, mat);
                } else if is_reflux && kind == 2021 {
                    self.effects.launch(2025, pos, dir, mat, val.abs().max(3.5));
                } else if is_reflux && kind == 10025 {
                    // Phase 1->2 scepter blast (`rule[6]`): dramatic volumetric arcane explosion.
                    self.effects.emit_volumetric_explosion(pos, 2.2, true);
                } else if (is_reflux || is_space_ship) && kind == 10021 {
                    // `lept_15` mine, sniper & ship detonations: volumetric fiery blast + smoke!
                    self.effects.emit_volumetric_explosion(pos, 1.35, false);
                } else if is_lept_shot && kind == 4012 {
                    // `lept_15` player turret shots: crisp glowing 3D cyan-gold plasma bolts!
                    let heading = self.actors[me].sighting();
                    self.effects.emit_turret_bolt(pos, heading, mat);
                } else if is_fist && kind == 10026 {
                    // Shock Rocket powerup (`YAM_Poing.rule[4]` enemy/switch hit or wall/floor impact):
                    // emit a full 3D refractive shockwave + dynamic HDR flash light + multi-lobe
                    // volumetric fireballs + billowing smoke plumes (deduped across the twin calls),
                    // while keeping the legacy 10026 sprites for Classic 2003 mode.
                    self.effects.emit_rocket_explosion(pos);
                    self.effects.launch(kind, pos, dir, mat, val);
                } else if is_reflux && kind == 10999 && dir.length_squared() >= 1e-4 {
                    // `Knaar_60` `LAU_mRefluxPremier.rule[14]` scepter-to-hand lightning:
                    // render as 3D volumetric storm lightning (`2025`), not LockJaw chains.
                    self.effects.launch(2025, pos, dir, mat, val.abs().max(1.2));
                } else if !self.effects.launch(kind, pos, dir, mat, val) {
                    self.missing("Procedure", "LaunchAGO (other kinds)");
                }
                if is_fist && kind == 10999 && dir.length_squared() >= 1e-4 {
                    let has_lockjaw = self
                        .find_global()
                        .and_then(|g| self.actors[g].mind.as_ref())
                        .and_then(|m| m.vars.first())
                        .is_some_and(|v| v.int() == 2);
                    let shocking = has_lockjaw
                        && self.actors[me]
                            .mind
                            .as_ref()
                            .and_then(|m| m.vars.get(8))
                            .is_some_and(Value::truthy);
                    if shocking {
                        self.effects.emit_lockjaw_lightning(pos, dir, val < 0.0);
                    }
                }
            }
            "AGO_Kill" => self.effects.kill(arg(0).int()),
            "AGO_ReInit" => {
                self.effects.reinit(arg(0).int(), arg(1).int(), arg(2).vector(), arg(3).vector(), arg(4).ptr(), arg(5).float());
            }
            // numbered from 1 (0x4bc5e5)
            "ChangeOneCustomBit" => {
                if let Some(bit) = custom_bit(arg(0).int()) {
                    if arg(1).truthy() {
                        self.actors[me].custom_bits |= bit;
                    } else {
                        self.actors[me].custom_bits &= !bit;
                    }
                }
            }
            "ChangeManyCustomBits" => {
                // the bits of the mask take the value of the same bits in the second number
                let (mask, values) = (arg(0).int() as u32 as u64, arg(1).int() as u32 as u64);
                let a = &mut self.actors[me];
                a.custom_bits = (a.custom_bits & !mask) | (values & mask);
            }
            "SetBrainComputeFrequency" => {
                let freq = arg(0).int().clamp(1, u16::MAX as i32) as u16;
                self.actors[me].brain_freq = freq;
                // We are already thinking this frame, so schedule the next
                // thought `freq` frames from now (a subsequent `ChangeMyComport`
                // still resets `brain_tick = 0` so the new rule runs right away).
                self.actors[me].brain_tick = if freq > 1 { 1 } else { 0 };
            }
            "SetLightComputeFrequency" => {}
            "SetMainActor" => {
                // `Rayman3.exe` (`0x451ee4..0x451f23`): `SetMainActor` queues
                // the change to take effect at the start of the next frame
                // right before active sectors update.
                if let Some(a) = self.arg_actor(&args, 0) {
                    self.pending_main_actor = Some(a);
                }
            }
            // the top 32 custom bits, with the mask and values like the lower ones
            "ChangeManyCustomBitsExtended" => {
                let (mask, values) = ((arg(0).int() as u32 as u64) << 32, (arg(1).int() as u32 as u64) << 32);
                let a = &mut self.actors[me];
                a.custom_bits = (a.custom_bits & !mask) | (values & mask);
            }
            "ChangeTooFarLimit" => self.actors[me].too_far = arg(0).float(),
            // how far it sees, for the calls that look for something
            "ACTIndiquePlageValeur" | "WPIndiquePlageValeur" => self.search.range = (arg(0).float(), arg(1).float()),
            "SetCharacterNotResearched" => self.search.skip = self.arg_actor(&args, 0),
            "ChangeRandomFrame" => {
                let frames = self.actors[me].state.and_then(|s| self.states.get(&s)).map_or(0.0, |s| s.frames);
                if frames > 0.0 {
                    self.actors[me].frame = (self.random() as f32 / u32::MAX as f32) * frames;
                }
            }
            "ChangeCurrFrame" => {
                let frames = self.actors[me].state.and_then(|s| self.states.get(&s)).map_or(0.0, |s| s.frames);
                if frames > 0.0 {
                    self.actors[me].frame = (arg(0).float().max(0.0)).min(frames - 0.001);
                }
            }
            "ForcePersoHandling" => {
                // `Rayman3.exe` (`0x4ba95b`): if the target was already marked
                // handled on this frame, roll back its handled frame and defer
                // it to run again after the remaining actors this tick.
                if let Some(a) = self.arg_actor(&args, 0) {
                    if self.actors[a].last_handled_frame == self.clock.frame {
                        self.actors[a].last_handled_frame = self.clock.frame.saturating_sub(1);
                        if !self.deferred_minds.contains(&a) {
                            self.deferred_minds.push(a);
                        }
                    }
                }
            }
            "ToggleCinemascopeOn" => self.cinemascope = true,
            "ToggleCinemascopeOff" => self.cinemascope = false,
            // hints for what to draw when the original ran short of time or memory
            n if IGNORED.contains(&n) => {}
            "ChangeOneCustomLong" => {
                self.actors[me].custom.insert((b'l', arg(0).int()), Value::Int(arg(1).int()));
            }
            "ChangeOneCustomFloat" => {
                self.actors[me].custom.insert((b'f', arg(0).int()), Value::Float(arg(1).float()));
            }
            "ChangeOneCustomVector" => {
                self.actors[me].custom.insert((b'v', arg(0).int()), Value::Vector(arg(1).vector()));
            }
            // the engine (0x50ab40) also stops the character: its speed is
            // zeroed and dynamics are suppressed for the tick so gravity or
            // collision push-back doesn't fight a scripted path.
            // `FixePositionPersoWithInterpol` preserves existing momentum on
            // small positional constraints (<= 1.5u, e.g. `Mic_mSnowSurf.rule[6]`
            // centering onto the snow trough right before `ProposeSpeedY(-32)`).
            "FixePositionPerso" | "FixePositionPersoWithInterpol" => {
                if let Some(a) = self.arg_actor(&args, 0) {
                    let prev_pos = self.actors[a].position();
                    let new_pos = arg(1).vector();
                    let moved_sq = prev_pos.distance_squared(new_pos);
                    self.actors[a].set_position(new_pos);
                    if name == "FixePositionPerso" || moved_sq > 2.25 {
                        self.actors[a].speed = Vec3::ZERO;
                    }
                    self.actors[a].position_fixed = true;
                    // Clear stale wall/ceiling/ground contacts on large teleports
                    // (> 1.5u) so post-crash/post-cutscene transitions (e.g.
                    // `Mic_mSnowSurf.rule[3]` -> `FixePositionPerso(+3u)` -> `rule[5]`)
                    // never re-trigger on a wall from before the relocation.
                    // Smaller normal push-offs (e.g. `Mic_mRazorFly.rule[1]`'s
                    // `FixePositionPerso(Me, Position + GetNormalCollideVector())`)
                    // are cleared after the actor's scripts finish inside `move_actor`
                    // so same-tick `GetNormalCollideVector()` / `GetCollidePoint()`
                    // reads remain valid while preventing an infinite bounce loop.
                    if moved_sq > 2.25 {
                        self.actors[a].motion.report.wall = None;
                        self.actors[a].motion.report.ceiling = None;
                        self.actors[a].motion.report.ground = None;
                    }
                    self.update_actor_sector(a, prev_pos);
                }
            }
            "KillPerso" | "KillPersoAndClearVariable" | "DeletePersoFromGame" => {
                if let Some(a) = self.arg_actor(&args, 0) {
                    self.kill_actor(a);
                }
            }
            "DesactivateObject" => {
                if let Some(a) = self.arg_actor(&args, 0).or(Some(me)) {
                    self.deactivate_actor(a);
                }
            }
            "ActivateObject" => {
                if let Some(a) = self.arg_actor(&args, 0) {
                    self.actors[a].active = true;
                }
            }
            "BatchSetPersoAtPerso" => {
                if let Some(other) = self.arg_actor(&args, 0) {
                    let prev = self.actors[me].position();
                    let tf = self.actors[other].transform;
                    self.actors[me].transform = tf;
                    self.actors[me].prev_transform = tf;
                    self.actors[me].speed = Vec3::ZERO;
                    self.update_actor_sector(me, prev);
                }
            }
            "SetCapabilities" => self.actors[me].way.capabilities = arg(0).int() as u32,
            "AddCapabilities" => self.actors[me].way.capabilities |= arg(0).int() as u32,
            "SubCapabilities" => self.actors[me].way.capabilities &= !(arg(0).int() as u32),
            "SetTractionFactor" => self.actors[me].traction_factor = arg(0).int(),
            "DisplayShadow" => self.actors[me].show_shadow = arg(0).truthy(),
            "SetNoCollisionWithProjectile" | "SetNoCollisionZdeWithProjectile" => {
                self.actors[me].no_collision_with_projectile = arg(0).truthy();
            }
            "SetNoCollisionWithSecondCharact" => self.actors[me].no_collision_with_second_charact = arg(0).truthy(),
            "ActiveZDR" => {
                if let Some(z) = self.actors[me].zones.as_mut() {
                    z.force(r3_data::level::collision::ZoneKind::Zdr, 0, if arg(0).truthy() { 1 } else { 2 });
                }
            }
            "EndTransition" => self.actors[me].blend = None,
            "ActivateBut" => {
                if let Some(p) = arg(0).ptr() {
                    self.disabled_buttons.remove(&p);
                }
            }
            "DeactivateBut" => {
                if let Some(p) = arg(0).ptr() {
                    self.disabled_buttons.insert(p);
                }
            }
            "ForcePersoAveragePosition" => {
                self.actors[me].prev_transform = self.actors[me].transform;
            }
            "ACT_SetDrawFlag" => {
                if let Some(mask) = u32::try_from(arg(0).int()).ok().filter(|b| *b < 32).map(|b| 1u32 << b) {
                    if arg(1).truthy() {
                        self.actors[me].spo_flags |= mask;
                    } else {
                        self.actors[me].spo_flags &= !mask;
                    }
                }
            }
            "CallSubRoutine" => {}
            // in percent: 100 plays the animation at its own speed
            "FactorAnimationFrameRate" => self.actors[me].anim_rate = arg(0).float().max(0.0) / 100.0,
            "FreezeAnim" => self.actors[me].anim_frozen = true,
            "UnFreezeAnim" => self.actors[me].anim_frozen = false,
            "ChangeCurrentObjectTable" => {
                self.actors[me].object_table = arg(0).ptr();
                self.actors[me].object_swaps.clear();
            }
            "ReinitTableObjects" => {
                self.actors[me].object_table = None;
                self.actors[me].object_swaps.clear();
            }
            "SwapLinkTableObjects" => {
                let (a, b) = (arg(0).int(), arg(1).int());
                if a >= 0 && b >= 0 && a != b {
                    self.actors[me].object_swaps.push((a as u16, b as u16));
                }
            }
            "SkinMaterial" => {
                self.actors[me].skin_material = arg(0).ptr();
            }
            "SkinIndex" => {
                if let Some(mat) = self.actors[me].skin_material {
                    // 1-based in scripts (`SkinIndex(1)` = frame 0, `SkinIndex(2)` = frame 1).
                    let idx = arg(0).int().saturating_sub(1).max(0) as usize;
                    self.material_skins.insert(mat, idx);
                }
            }
            "ScrollingOnOff" => {
                if let Some(mat) = arg(0).ptr() {
                    self.material_scrolling.insert(mat, arg(1).truthy());
                }
            }
            "HierSetFather" => {
                self.actors[me].father = self.arg_actor(&args, 0);
            }
            "HierFreeFather" => {
                self.actors[me].father = None;
                self.actors[me].motion.platform = None;
            }
            "HierSetPlatformType" => {
                self.actors[me].platform_type = arg(0).int();
            }
            "HierControlLink" => {
                self.actors[me].hier_control_link = arg(0).truthy();
            }
            "HierListOfSon" => {}
            "PrintInLogWindow" => {
                if let Value::Text(s) = arg(0) {
                    log::debug!("{}: {s}", self.actors[cx.scope].name);
                }
            }
            other => {
                if !self.spatial_procedure(other, &args, me)
                    && !self.network_procedure(other, &args)
                    && !self.physics_procedure(other, &args, me)
                    && !self.collider_procedure(other, &args, me, cx.me)
                    && !self.sub_anim_procedure(other, &args, me)
                    && !self.zone_procedure(other, &args, me)
                    && !self.hit_points_procedure(other, &args, cx.me)
                    && !self.cheap_procedure(other, &args)
                    && !self.camera_procedure(other, &args, me)
                    && !self.sound_procedure(other, &args, me)
                    && !self.game_flow_procedure(other, &args, me)
                {
                    // physics, camera, sound, text on screen...
                    self.missing("Procedure", other);
                }
            }
        }
        Value::Void
    }

    /// Puts a character in other behaviours. `None` leaves one as it is.
    /// Switching to the behaviour already running is a no-op (`Rayman3.exe` `0x4bc218`).
    pub fn change_comport(&mut self, a: ActorId, rule: Option<Option<Ptr>>, reflex: Option<Option<Ptr>>) {
        let Some(mind) = self.actors[a].mind.as_mut() else { return };
        let mut changed_rule = false;
        let mut changed_any = false;
        if let Some(rule) = rule {
            if mind.rule != rule {
                mind.prev_rule = mind.rule;
                mind.rule = rule;
                mind.rule_wait = None;
                mind.changes[0] += 1;
                changed_rule = true;
                changed_any = true;
            }
        }
        if let Some(reflex) = reflex {
            if mind.reflex != reflex {
                mind.prev_reflex = mind.reflex;
                mind.reflex = reflex;
                mind.reflex_wait = None;
                mind.changes[1] += 1;
                changed_any = true;
            }
        }
        if changed_any {
            mind.switches += 1;
        }
        if changed_rule {
            self.actors[a].brain_tick = 0;
            if self.main_actor == Some(a) {
                let (prev, next) = self.actors[a]
                    .mind
                    .as_ref()
                    .map_or((None, None), |m| (m.prev_rule, m.rule));
                let from_climb = prev
                    .and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|b| !b.reflex && matches!(b.index, 48 | 69));
                let to_mantle = next
                    .and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|b| !b.reflex && matches!(b.index, 2 | 3 | 17 | 18));
                if from_climb && to_mantle {
                    let f = self.actors[a].sighting();
                    let dir = Vec3::new(f.x, f.y, 0.0).normalize_or_zero();
                    let pos = self.actors[a].position();
                    // Only activate top-ledge mantle assist when there is an actual
                    // walkable ledge with clear headroom ahead of the ladder/wall
                    // (never shove Rayman into a solid wall when jumping mid-wall,
                    // such as `Fact_22`'s rising-lava climb panels).
                    if dir != Vec3::ZERO && self.input.stick[1] > 0.25 && self.input.stick[0].abs() < 0.70 {
                        if let Some(ledge_z) = self.find_climb_top_ledge(pos, dir) {
                            self.ladder_mantle_assist = 0.85;
                            self.ladder_mantle_dir = dir;
                            self.ladder_mantle_ledge_z = ledge_z;
                            // Wait to push forward onto the ledge until Rayman rises
                            // near the lip so we don't slam him into the climbable
                            // wall below the ledge and trigger an early wall re-grab.
                            if pos.z >= ledge_z - 0.85 {
                                self.pad.global = dir * self.pad.force.max(self.input.stick[1] * 100.0);
                            } else {
                                self.pad.global = Vec3::ZERO;
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- fields

    pub(crate) fn field(&mut self, name: Option<&'static str>, a: ActorId) -> Value {
        let actor = &self.actors[a];
        match name {
            Some("Position") => Value::Vector(actor.position()),
            Some("Orientation") => Value::Vector(actor.sighting()),
            Some("Speed") => Value::Vector(actor.speed),
            Some("NormSpeed") => Value::Float(actor.speed.length()),
            Some("AbsoluteAxisX") => Value::Vector(actor.rotation().x_axis),
            Some("AbsoluteAxisY") => Value::Vector(actor.rotation().y_axis),
            Some("AbsoluteAxisZ") => Value::Vector(actor.rotation().z_axis),
            Some("PrevComportIntell") => Value::Ptr(actor.mind.as_ref().and_then(|m| m.prev_rule)),
            Some("PrevComportReflex") => Value::Ptr(actor.mind.as_ref().and_then(|m| m.prev_reflex)),
            Some("ShadowScaleX") | Some("ShadowScaleY") => Value::Float(1.0),
            Some("PadGlobalVector") => Value::Vector(self.pad.global),
            Some("PadHorizontalAxis") => Value::Float(self.pad.horizontal),
            Some("PadVerticalAxis") => Value::Float(self.pad.vertical),
            Some("PadAnalogForce") => Value::Float(self.pad.force),
            Some("PadTrueAnalogForce") => Value::Float(self.pad.true_force),
            Some("PadRotationAngle") => Value::Float(self.pad.rotation),
            Some("PadSector") => Value::Int(self.pad.sector),
            Some("SystemDate") | Some("SystemTime") => Value::Int(0),
            other => {
                self.missing("Field", other.unwrap_or("?"));
                Value::Void
            }
        }
    }

    pub(crate) fn set_field(&mut self, name: Option<&'static str>, a: ActorId, value: Value) {
        match name {
            Some("Position") => self.actors[a].set_position(value.vector()),
            Some("Speed") => self.actors[a].speed = value.vector(),
            Some("PadGlobalVector") => self.pad.global = value.vector(),
            Some("PadHorizontalAxis") => self.pad.horizontal = value.float(),
            Some("PadVerticalAxis") => self.pad.vertical = value.float(),
            Some("PadAnalogForce") => self.pad.force = value.float(),
            Some("PadTrueAnalogForce") => self.pad.true_force = value.float(),
            Some("PadRotationAngle") => self.pad.rotation = value.float(),
            Some("PadSector") => self.pad.sector = value.int(),
            other => self.missing("Assignment to field", other.unwrap_or("?")),
        }
    }
}
