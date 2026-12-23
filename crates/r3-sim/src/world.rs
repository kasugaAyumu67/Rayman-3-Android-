//! The simulated level: its characters (actors), their minds and the clock
//! the scripts run by.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat3, Mat4, Vec3};
use r3_data::level::ai::{Ai, DsgValue, Tree};
use r3_data::level::graph::Graph;
use r3_data::level::anim::AnimBank;
use r3_data::level::character::{AnimEvent, Characters, Mechanics, Transition};
use r3_data::level::collision::{CollSet, Collision, ZoneKind};
use r3_data::level::memory::Ptr;
use r3_data::level::scene::{NodeId, NodeKind};
use r3_data::level::Level;

use crate::collide::CollisionWorld;
use crate::controls::Controls;
use crate::dynamics::{Body, BodySphere, Motion, Move};
use crate::interp::Wait;
use crate::subanim::{SubAnim, SubAnimInfo};
use crate::zones::{ZoneSet, Zones};
use crate::value::Value;

pub type ActorId = usize;

/// Optional gameplay cheats toggled from the Pause -> Cheats menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cheats {
    /// Player cannot lose HP or flinch from enemy attacks.
    pub god_mode: bool,
    /// Any damage dealt to an enemy, boss, or cage eliminates it in one hit.
    pub one_hit_kill: bool,
    /// Active Laser-Washing Powder suit never expires from time (overwritten
    /// only by collecting a new suit, dying, or entering a new level).
    pub infinite_suit_time: bool,
    /// Boosts Rayman's jump impulse by ~1.65x.
    pub super_jump: bool,
    /// Hold Jump while helicoptering to fly/ascend indefinitely.
    pub infinite_helicopter: bool,
    /// Increases Rayman's movement speed by ~1.55x.
    pub super_speed: bool,
    /// Every punch fires at full golden max charge without holding Shoot.
    pub instant_charge_fist: bool,
    /// Keeps an active combo gauge from expiring while chaining points.
    pub infinite_combo: bool,
}

impl Cheats {
    pub fn any_active(&self) -> bool {
        self.active_count() > 0
    }

    pub fn active_count(&self) -> usize {
        [
            self.god_mode,
            self.one_hit_kill,
            self.infinite_suit_time,
            self.super_jump,
            self.infinite_helicopter,
            self.super_speed,
            self.instant_charge_fist,
            self.infinite_combo,
        ]
        .into_iter()
        .filter(|&b| b)
        .count()
    }
}

/// What a smooth change of state (`ChangeActionSmooth(state, frames)`)
/// blends from: the old animation, held where it was, giving way to the new
/// one over that many of the new one's frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlendFrom {
    /// The old animation, in the same bank.
    pub animation: u16,
    pub frame: f32,
    /// Frames of the new animation it takes.
    pub frames: f32,
    /// The new animation's frames a second.
    pub speed: f32,
    /// Seconds since the change.
    pub elapsed: f32,
}

impl BlendFrom {
    /// How far the new animation has taken over, `extra` seconds on.
    pub fn weight(&self, extra: f32) -> f32 {
        ((self.elapsed + extra) * self.speed / self.frames).clamp(0.0, 1.0)
    }
}

/// What the engine knows of a state (action) of a family, for the clock.
#[derive(Debug, Clone, Copy)]
pub struct StateInfo {
    /// Length of its animation in frames (0 when it has none).
    pub frames: f32,
    /// Frames a second.
    pub speed: f32,
    /// The state that follows by itself when the animation ends.
    pub next: Option<Ptr>,
    pub custom_bits: u8,
    /// What the physics does in this state.
    pub mechanics: Option<Mechanics>,
    /// Its animation: the bank and the animation in it.
    pub animation: Option<(usize, u16)>,
}

#[derive(Debug, Clone, Copy)]
pub struct Waypoint {
    pub position: Vec3,
    pub radius: f32,
    /// Optional parent `SuperObject` pointer (`GAM_tdstWayPoint+0x10`). When
    /// present, `position` is local to that actor/SPO and resolved to world
    /// space on demand by [`World::wp_position`].
    pub parent: Option<Ptr>,
}

/// Engine-read bits of `stdGame.customBits` (lower 32 bits, 0-based; scripts
/// number them from 1 in `ChangeOneCustomBit`). Checked in `Rayman3.exe` at
/// `0x45d850` (brain & dynamics) and `0x4517b0`/`0x451a73` (animation & update).
pub mod custom_bits {
    /// Bit 12 (1-based): character is off-screen / out of camera frustum.
    /// Checked by `ODA_mDarkLum` and `YAM_CagProjectile` to despawn cleanly.
    pub const NOT_ON_SCREEN: u64 = 1 << 11;
    /// Both bits set: skip both AI and dynamics (`0x45d89a`).
    pub const FROZEN_PAIR: u64 = 0x0000_1800;
    /// Bit 14 (1-based): stop animation (`0x45181d`).
    pub const NO_ANIM: u64 = 1 << 13;
    /// Bit 16 (1-based): stop mechanics / dynamics (`0x45d8d7`).
    pub const NO_MECHANICS: u64 = 1 << 15;
    /// Bit 17 (1-based): stop AI / brain (`0x45d8aa`).
    pub const NO_AI: u64 = 1 << 16;
    /// Bit 18 (1-based, `0x20000`): destroy actor (`KillPerso`) as soon as its
    /// current animation ends (`Rayman3.exe` `0x45d876` -> `0x457bd0` -> `0x449010`;
    /// used by `Mic_mCaggarde` death `ChangeManyCustomBits(229376, 229376)` so
    /// `FRG_Bonus_Grappin_C` spawns `FRG_LumGrappin_C` in `swamp_83`).
    pub const KILL_ON_ANIM_END: u64 = 1 << 17;
    /// Bit 19 (1-based): stop animation when beyond `too_far` (`0x451836`).
    pub const NO_ANIM_TOO_FAR: u64 = 1 << 18;
    /// Bit 20 (1-based): stop AI when beyond `too_far` (`0x45d8b2`).
    pub const NO_AI_TOO_FAR: u64 = 1 << 19;
    /// Bit 21 (1-based): keep updating (`StdCamer`, `ODA_Director`, `global`; `0x451a73`).
    #[allow(dead_code)]
    pub const ALWAYS_UPDATE: u64 = 1 << 20;
    /// Bit 23 (1-based): stop mechanics when beyond `too_far` (`0x45d8df`).
    pub const NO_MECHANICS_TOO_FAR: u64 = 1 << 22;
    /// Bit 55 (1-based, extended bit 22 = `0x0040_0000`): actor is currently
    /// driven by an active cutscene track (`Rayman3.exe` `0x45ea08` clears it
    /// when the track ends; e.g. `SET_mBego.rule[19]` waits on `!IsCustomBitSet(55)`).
    pub const IN_CINE: u64 = 1 << 54;
}

/// How a character plays, as its standard game info starts it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GameInit {
    pub hit_points: i32,
    pub hit_points_max: i32,
    /// The highest the maximum goes.
    pub hit_points_limit: i32,
    /// What the hit points and their maximum start as.
    pub hit_points_init: (i32, i32),
    /// Its mind only runs within this distance of the main character (0:
    /// anywhere).
    pub too_far: f32,
    /// Its mind runs wherever the main character is.
    pub always_active: bool,
    /// The custom bits it starts with.
    pub custom_bits: u64,
    /// Whether the character has a `perso->dynam` dynamics block (`0x45d78d`).
    /// Actors without one (e.g. `MIC_mGlobAccessoire` markers/bubbles) never run
    /// gravity or collision mechanics even if their animation state carries gravity.
    pub has_dynamics: bool,
    /// Initial SuperObject flags (`bit 0` no collision, `bit 1` invisible) from
    /// the character's scene node (e.g. `NIN_m_BouletShadow` in `Swamp_51` starts
    /// with `0x2` = invisible so only its shadow renders, not a duplicate Razoff).
    pub spo_flags: u32,
    /// `StdGame+0x11 == 1`: re-initialize to initial state/position on `KillPerso`
    /// (`Rayman3.exe` `0x448f90` -> `0x448bc0(perso, 4)`), keeping `active = true`.
    pub reinit_on_kill: bool,
}

impl Default for GameInit {
    fn default() -> GameInit {
        GameInit {
            hit_points: 1,
            hit_points_max: 1,
            hit_points_limit: 1,
            hit_points_init: (1, 1),
            too_far: 0.0,
            always_active: false,
            custom_bits: 0,
            has_dynamics: true,
            spo_flags: 0,
            reinit_on_kill: false,
        }
    }
}

/// A character as the level places it.
#[derive(Debug, Clone)]
pub struct ActorInit {
    pub node: NodeId,
    /// Where its super object is (what DSG `Perso` / `PersoArray` slots store).
    pub spo_at: Option<Ptr>,
    /// Where its data is: how scripts name it.
    pub data: Ptr,
    pub name: String,
    pub model: Option<String>,
    pub family: Option<String>,
    pub transform: Mat4,
    pub state: Option<Ptr>,
    /// In the world that plays, not in the pool of characters waiting to be generated.
    pub active: bool,
    /// A character of the always pool: it never plays itself, and
    /// `GenerateObject` puts copies of it in the pool's slots.
    pub template: bool,
    pub game: GameInit,
}

/// What [`World::from_parts`] is made of.
pub struct Parts {
    pub ai: Arc<Ai>,
    pub actors: Vec<ActorInit>,
    pub states: HashMap<Ptr, StateInfo>,
    pub waypoints: HashMap<Ptr, Waypoint>,
    pub graphs: HashMap<Ptr, Graph>,
    /// The super objects scripts move (static objects of the level).
    pub spos: Vec<SpoInit>,
    pub texts: Vec<Arc<str>>,
    /// Seeds the random numbers scripts use.
    pub seed: u64,
}

/// A static object of the level that scripts move, turn and hide.
#[derive(Debug, Clone)]
pub struct SpoInit {
    pub node: NodeId,
    /// Where scripts find it.
    pub at: Ptr,
    /// Where the level puts it.
    pub world: Mat4,
    /// Initial super-object flags (`bit 0` no collision, `bit 1` invisible).
    pub flags: u32,
    /// The scene nodes that go with it (its children): they move as it does.
    pub followers: Vec<NodeId>,
}

/// A super object (a placed object of the level) that scripts move.
#[derive(Debug, Clone)]
pub struct Spo {
    pub node: NodeId,
    pub at: Ptr,
    /// Where it is now, and where the level put it.
    pub world: Mat4,
    pub rest: Mat4,
    /// Bit set of the super object's flags: bit 0 no collision, bit 1 invisible.
    pub flags: u32,
    /// Changes by one whenever it moves, turns or changes its flags.
    pub version: u32,
    /// Descendant tracked `Spo` indices in the scene tree (`SPO_ChangeFlagRecursively`).
    pub children: Vec<usize>,
}

impl Spo {
    pub const NO_COLLISION: u32 = 1 << 0;
    pub const INVISIBLE: u32 = 1 << 1;

    pub fn visible(&self) -> bool {
        self.flags & Self::INVISIBLE == 0
    }

    /// What takes the object from where the level put it to where it is.
    pub fn delta(&self) -> Mat4 {
        self.world * self.rest.inverse()
    }
}

/// The light a character carries for itself (`ActivateInternalLight`,
/// `SetInternalLightParams`): scripts light up Rayman's surroundings in
/// cut scenes, the glow of a fly, the colours of the credits.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InternalLight {
    /// 0 is off.
    pub mode: i32,
    pub ambient: Vec3,
    /// What it shines along.
    pub direction: Vec3,
    pub color: Vec3,
}

/// The way (list of waypoints) a character walks along, built by scripts.
#[derive(Debug, Clone, Default)]
pub struct Way {
    pub graph: Option<Ptr>,
    /// What the traveller can do: arcs asking for more are not taken.
    pub capabilities: u32,
    pub path: Vec<Ptr>,
    pub index: i32,
    /// Walking past the end starts again at the beginning.
    pub circular: bool,
}

/// A character's mind while it runs.
#[derive(Debug, Clone)]
pub struct MindState {
    pub model: Ptr,
    /// The behaviours in force (the rule and the reflex).
    pub rule: Option<Ptr>,
    pub reflex: Option<Ptr>,
    /// The ones before them.
    pub prev_rule: Option<Ptr>,
    pub prev_reflex: Option<Ptr>,
    /// The ones it starts with.
    pub(crate) start: (Option<Ptr>, Option<Ptr>),
    pub vars: Vec<Value>,
    pub initial: Vec<Value>,
    /// Suspended meta-action (`TIME_FrozenWait`…) in this behaviour: the script
    /// index it paused in and its resume path. A suspended script pauses the
    /// whole behaviour until the wait finishes (subsequent scripts in the same
    /// behaviour do not run early).
    pub(crate) rule_wait: Option<(usize, Wait)>,
    pub(crate) reflex_wait: Option<(usize, Wait)>,
    /// How often the behaviours were changed.
    pub(crate) switches: u32,
    /// How often the rule, and the reflex, were changed.
    pub(crate) changes: [u32; 2],
    /// How many turns it has thought (the exe counts them at 3dData+0x158,
    /// before each turn); `IfN` tests the low byte.
    pub(crate) turns: u16,
}

/// Per-channel (bone/module) transform override set by scripts
/// (`SetModuleAbsolutePosition`, `RotateModuleAround*`, `ChangeModuleSighting`,
/// `ZoomModule`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelOverride {
    pub world_position: Option<Vec3>,
    pub local_offset: Vec3,
    pub world_rotation: Option<Mat3>,
    pub extra_rotation: Mat3,
    pub scale: Option<Vec3>,
    /// Whether this override propagates down to descendant animation channels
    /// (e.g. `SetModuleAbsolutePosition`'s 3rd arg = 1 moves fingers with palms).
    pub propagate: bool,
}

impl Default for ChannelOverride {
    fn default() -> Self {
        Self {
            world_position: None,
            local_offset: Vec3::ZERO,
            world_rotation: None,
            extra_rotation: Mat3::IDENTITY,
            scale: None,
            propagate: true,
        }
    }
}

impl ChannelOverride {
    /// Apply this override on top of a channel's animated world matrix.
    /// Applies `local_offset` (`RelativeMoveModule`) in the bone's pre-`extra_rotation`
    /// frame so combined spin+hop overrides (like `Mic_mRayKart.rule[4]`'s
    /// `RotateModuleAroundX` + upward `+Z` `RelativeMoveModule`) lift the kart
    /// into the air instead of slamming it underground when upside-down.
    pub fn apply(&self, base: Mat4) -> Mat4 {
        let base_scale = Vec3::new(
            base.x_axis.truncate().length(),
            base.y_axis.truncate().length(),
            base.z_axis.truncate().length(),
        );
        let base_rot = self.world_rotation.unwrap_or_else(|| crate::spatial::rot_of(&base));
        let mut rot = base_rot * self.extra_rotation;
        let s = self.scale.unwrap_or(base_scale);
        rot = Mat3::from_cols(rot.x_axis * s.x, rot.y_axis * s.y, rot.z_axis * s.z);
        let mut pos = self.world_position.unwrap_or_else(|| base.w_axis.truncate());
        if self.local_offset != Vec3::ZERO {
            pos += base_rot * self.local_offset;
        }
        crate::spatial::compose(rot, pos)
    }
}

/// Computes effective world-space channel matrices for `pose`, propagating
/// [`ChannelOverride`]s down the animation's channel hierarchy so moving or
/// rotating a parent bone (such as Rayman's palm during ledge grab) carries
/// its child bones (fingers) rigidly with it.
pub fn apply_channel_overrides(character: Mat4, pose: &r3_data::level::anim::Pose, overrides: Option<&HashMap<i16, ChannelOverride>>) -> Vec<Mat4> {
    let mut out = Vec::with_capacity(pose.channels.len());
    apply_channel_overrides_into(character, pose, overrides, &mut out);
    out
}

/// Zero-allocation counterpart of [`apply_channel_overrides`] when `overrides` is empty.
pub fn apply_channel_overrides_into(
    character: Mat4,
    pose: &r3_data::level::anim::Pose,
    overrides: Option<&HashMap<i16, ChannelOverride>>,
    out: &mut Vec<Mat4>,
) {
    let n = pose.channels.len();
    out.clear();
    out.reserve(n);
    for c in &pose.channels {
        out.push(character * Mat4::from_cols_array_2d(&c.world));
    }
    let Some(overrides) = overrides.filter(|m| !m.is_empty()) else {
        return;
    };
    let bases = out.clone();
    let mut delta = vec![Mat4::IDENTITY; n];
    let mut done = vec![false; n];

    fn resolve_ch(
        i: usize,
        pose: &r3_data::level::anim::Pose,
        bases: &[Mat4],
        overrides: &HashMap<i16, ChannelOverride>,
        eff: &mut [Mat4],
        delta: &mut [Mat4],
        done: &mut [bool],
        depth: usize,
    ) {
        if done[i] {
            return;
        }
        done[i] = true;
        let parent_delta = match pose.channels[i].parent {
            Some(p) if depth < 64 && p < pose.channels.len() => {
                resolve_ch(p, pose, bases, overrides, eff, delta, done, depth + 1);
                delta[p]
            }
            _ => Mat4::IDENTITY,
        };
        let inherited = parent_delta * bases[i];
        let ov = overrides.get(&pose.channels[i].id);
        eff[i] = match ov {
            Some(o) => o.apply(inherited),
            None => inherited,
        };
        let propagates = ov.map_or(true, |o| o.propagate);
        if propagates && eff[i] != bases[i] {
            let d = eff[i] * bases[i].inverse();
            if d.is_finite() {
                delta[i] = d;
            }
        }
    }

    for i in 0..n {
        resolve_ch(i, pose, &bases, overrides, out, &mut delta, &mut done, 0);
    }
}

/// Active cutscene animation override driven by [`crate::CinePlayer`].
#[derive(Debug, Clone, Copy)]
pub struct CineAnimOverride {
    pub bank: usize,
    pub a3d: u16,
    pub frame: f32,
    pub fps: f32,
}

#[derive(Debug, Clone)]
pub struct Actor {
    pub node: NodeId,
    pub data: Ptr,
    pub name: String,
    pub model: Option<String>,
    pub family: Option<String>,
    /// Pointer to this character's `Family` record in level/fix memory (`IsInFamily`).
    pub family_ptr: Option<Ptr>,
    pub transform: Mat4,
    pub speed: Vec3,
    /// What it is doing and how far into its animation.
    pub state: Option<Ptr>,
    pub frame: f32,
    /// When participating in a playing in-engine cutscene (`StartCine`),
    /// overrides the actor's bank/animation/frame directly.
    pub cine_anim: Option<CineAnimOverride>,
    /// The sub-animations it plays over its state's (see [`crate::subanim`]).
    pub sub_anims: Vec<SubAnim>,
    /// The animation a smooth change of state blends from.
    pub blend: Option<BlendFrom>,
    /// Its animation ended (or came round) since the last tick.
    pub action_ended: bool,
    /// State custom bits of the state that just ended on this tick (preserved
    /// across `state -> rest_loop` chaining so `if (CheckAnimEnd()) { if (IsCurrentStateCustomBitSet(...)) }`
    /// still observes the completed state's flags, e.g. `CagouSnipe.state39 -> state26`).
    pub(crate) ended_state_custom_bits: u8,
    /// The user events (by bit) its animation passed this tick, for
    /// `UserEvent_IsSet`, and the channel each happened on.
    pub user_events: u32,
    pub(crate) user_event_channels: [i16; 32],
    pub action_return: i32,
    /// Factor on the animation's speed.
    pub anim_rate: f32,
    /// Animation paused by `FreezeAnim` / resumed by `UnFreezeAnim`.
    pub anim_frozen: bool,
    /// Root state requested by the last explicit `ChangeAction*` call (preserved
    /// across automatic `State.next` chains so non-force calls like `Mic_mGlobox`
    /// `ChangeActionSmooth(globox.state0, 5)` do not restart an 8-state idle chain).
    pub(crate) action_root: Option<Ptr>,
    /// Completed loop cycles in the current animation state (for periodic `AnimEvent`s).
    pub(crate) anim_cycle: u32,
    pub custom_bits: u64,
    pub custom: HashMap<(u8, i32), Value>,
    pub hit_points: i32,
    pub hit_points_max: i32,
    /// The highest the maximum goes (`SetHitPointsMaxToMaxValue`).
    pub hit_points_limit: i32,
    /// What the hit points and their maximum go back to.
    pub hit_points_init: (i32, i32),
    /// Size factors (`ZoomPerso`).
    pub scale: Vec3,
    /// Channels hidden by `DeactivateChannel(id)` (restored by `ActivateChannel`).
    pub hidden_channels: HashSet<i16>,
    /// Per-channel transform overrides (`SetModuleAbsolutePosition`, `RotateModule*`, `ZoomModule`).
    pub channel_overrides: HashMap<i16, ChannelOverride>,
    /// Active alternate object table (`ChangeCurrentObjectTable`), or `None` for initial.
    pub object_table: Option<Ptr>,
    /// Active object-table slot swaps (`SwapLinkTableObjects(a, b)`), in order.
    pub object_swaps: Vec<(u16, u16)>,
    /// Material last selected by `SkinMaterial`, targeted by the next `SkinIndex`.
    pub(crate) skin_material: Option<Ptr>,
    /// The flags of its super object, like [`Spo::flags`].
    pub spo_flags: u32,
    pub internal_light: InternalLight,
    /// The message another character left it (see [`crate::Collider`]).
    pub collider: Option<crate::Collider>,
    pub way: Way,
    /// How far from the player it stays awake.
    pub too_far: f32,
    /// Awake wherever the player is.
    pub always_active: bool,
    /// Its zones and which are on (see [`crate::zones`]).
    pub zones: Option<crate::zones::Zones>,
    /// Script traction/target class factor (`SetTractionFactor` / `GetTractionFactor`).
    pub traction_factor: i32,
    /// Whether this actor casts/draws its ground shadow (`DisplayShadow`).
    pub show_shadow: bool,
    /// Skip projectile collision (`SetNoCollisionWithProjectile`).
    pub no_collision_with_projectile: bool,
    /// Skip secondary character collision (`SetNoCollisionWithSecondCharact`).
    pub no_collision_with_second_charact: bool,
    /// Last actor this character collided with (`GetLastCollisionActor`).
    pub last_collision_actor: Option<ActorId>,
    /// Actor this character collided with during the current tick (`CollideWithPerso`).
    pub frame_collision_actor: Option<ActorId>,
    /// Exact contact `(point, normal)` from an actor-backed `ZDR` (`actor_movers`)
    /// collision this tick / last collision (`GetCollidePoint2(3)` on planks/crates).
    pub last_collision_point: Option<(Vec3, Vec3)>,
    pub frame_collision_point: Option<(Vec3, Vec3)>,
    /// Parent actor in CPA's actor hierarchy (`HierSetFather` / `HierFreeFather`
    /// / `HierGetFather` / `HierIsSonOfActor`, or a platform actor stood on).
    pub father: Option<ActorId>,
    /// Actor platform mode (`HierSetPlatformType`: 0 = none, non-zero = walkable platform).
    pub platform_type: i32,
    /// Whether this actor follows its `father`'s transform (`HierControlLink`).
    pub hier_control_link: bool,
    /// Plays in the level; the others wait in the pool for `GenerateObject`.
    pub active: bool,
    /// A template of the always pool (see [`ActorInit::template`]).
    pub template: bool,
    /// The always pool's slot a copy of a template is in.
    pub slot: Option<usize>,
    /// The actor that spawned this copy via `GenerateObject` (for `CountGeneratedObjects(Me)`).
    pub generated_by: Option<ActorId>,
    pub mind: Option<MindState>,
    /// What of it touches the level, and how it moves.
    pub body: Option<Body>,
    /// Whether `perso->dynam != NULL` (`0x45d78d`); actors without a dynamics
    /// component skip gravity/mechanics in `move_actor`.
    pub has_dynamics: bool,
    pub motion: Motion,
    /// Where it was before the last tick, for drawing between ticks.
    pub prev_transform: Mat4,
    /// Set for the current tick when `FixePositionPerso` or
    /// `FixePositionPersoWithInterpol` explicitly places the actor, suppressing
    /// post-mind dynamics/collision push-back on that tick (`Rayman3.exe`
    /// `0x50ab40`, e.g. `Swamp_50` `ODA_GenArrival` walking through the doorway).
    pub(crate) position_fixed: bool,
    /// Set for the current tick when a script explicitly carried this actor via
    /// `SetSPOCoordinatesAndMoveType1/2` / `RotateSPO…Type1/2` (`spo_move_passengers`),
    /// so `move_actor` syncs `motion.platform` to the post-script SPO pose instead
    /// of applying the same platform delta a second time (2× drift) or reversing
    /// `Mic_ScrollConveyor`'s snap-back `SetSPOCoordinates`.
    pub(crate) spo_carried_this_tick: bool,
    /// Simulation frame (`World::clock.frame`) in which this actor's mind was
    /// last handled (`stdGame+0x14`, queried by `IsAlreadyHandled` and reset by
    /// `ForcePersoHandling`).
    pub(crate) last_handled_frame: u64,
    /// Think cadence set by `SetBrainComputeFrequency(n)` (1 = every frame,
    /// `n > 1` = every `n`-th frame so sound emitters/turtles run at authored pace).
    pub(crate) brain_freq: u16,
    pub(crate) brain_tick: u16,
    /// Current non-virtual sector tracking this actor continuously across
    /// overlapping sector AABBs (`Rayman3.exe` `0x59067b..0x5906f0`).
    pub current_sector: Option<NodeId>,
    /// Whether the most recent incoming damage collider came from a player
    /// attack source (Rayman, fists, vehicles), preserved across `ReinitCollider`
    /// so `one_hit_kill` never leaks onto enemy-vs-enemy fights (e.g. `Swamp_81` intro).
    pub(crate) last_collider_from_player: bool,
    /// `StdGame+0x11 == 1`: non-always actors reset to `start` on `KillPerso`
    /// instead of becoming inactive (`Wood_50` `LAU_CagouSnipeCRS_01..06`).
    pub reinit_on_kill: bool,
    /// What it is put back to when generated or re-initialized.
    pub(crate) start: Start,
}

#[derive(Debug, Clone)]
pub(crate) struct Start {
    pub(crate) state: Option<Ptr>,
    pub(crate) custom_bits: u64,
    pub(crate) transform: Mat4,
    pub(crate) spo_flags: u32,
}

impl Actor {
    pub fn position(&self) -> Vec3 {
        self.transform.w_axis.truncate()
    }

    pub fn set_position(&mut self, p: Vec3) {
        self.transform.w_axis = p.extend(1.0);
    }

    /// Where and how it is drawn: its place and facing, and its size.
    pub fn render_transform(&self) -> Mat4 {
        self.transform * Mat4::from_scale(self.scale)
    }

    /// Its super object isn't hidden.
    pub fn visible(&self) -> bool {
        self.active && self.spo_flags & Spo::INVISIBLE == 0
    }

    /// True when a script parked/disabled this actor by setting both
    /// `NO_COLLISION` (`bit 0`) and `INVISIBLE` (`bit 1`) on its SPO
    /// (e.g. unspawned wave enemies in `Tower_20`, `Tower_10`, `Wood_50`).
    pub fn is_parked_hidden(&self) -> bool {
        let both = Spo::NO_COLLISION | Spo::INVISIBLE;
        (self.spo_flags & both) == both
    }

    /// Turns it to look along `forward`, upright.
    pub fn face(&mut self, forward: Vec3) {
        self.transform = crate::spatial::facing(&self.transform, forward, true);
    }

    /// The way it looks, along its −Y axis: where it walks to when the speed
    /// asks for forward, and where the camera of a character looks.
    pub fn sighting(&self) -> Vec3 {
        -self.rotation().y_axis
    }

    /// The axes of its orientation, normalised.
    pub fn rotation(&self) -> Mat3 {
        Mat3::from_cols(self.transform.x_axis.truncate().normalize_or(Vec3::X), self.transform.y_axis.truncate().normalize_or(Vec3::Y), self.transform.z_axis.truncate().normalize_or(Vec3::Z))
    }
}

/// What the player does with the pad and keys.
#[derive(Debug, Clone, Default)]
pub struct Input {
    /// Stick: right and forward, -1 to 1.
    pub stick: [f32; 2],
    /// The stick in the world, as the camera sees it (length 0 to 1).
    pub world_stick: Vec3,
    /// Keys held, by DirectInput scan code (the codes the game's bindings
    /// name: 46 is C, the game's jump key; 57 space, its shooting key).
    pub keys: HashSet<u16>,
    /// Buttons of the first pad held, by the game's numbers (14 jumps, 15
    /// shoots).
    pub pad_buttons: HashSet<u16>,
    pub mouse_buttons: HashSet<u16>,
}

/// The stick as scripts see it this tick (`PadGlobalVector`,
/// `PadAnalogForce`...), in the game's units: read from the input when the
/// tick starts; scripts may scale it for the rest of the tick (Rayman's
/// landing does `PadGlobalVector *= 0.25`, and the same to the others).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PadReading {
    /// In the world as the camera sees it, up to 100 long.
    pub global: Vec3,
    /// Right and forward, -100 to 100.
    pub horizontal: f32,
    pub vertical: f32,
    /// How far it is pushed, 0 to 100.
    pub force: f32,
    pub true_force: f32,
    /// Degrees from where the main character looks to where the stick
    /// points, a turn to the left positive: a running rule turns Rayman by
    /// it once it passes 7.
    pub rotation: f32,
    /// 8-way analog stick compass sector (`0` = neutral, `1..=8` = 45° sectors).
    pub sector: i32,
}

#[derive(Debug, Clone)]
pub struct Clock {
    /// Milliseconds since the level started.
    pub time_ms: u32,
    /// What the last tick took.
    pub delta_ms: u32,
    pub frame: u64,
    pub(crate) seconds: f64,
}

pub struct World {
    pub(crate) ai: Arc<Ai>,
    pub actors: Vec<Actor>,
    /// Number of placed + template actors loaded from the level before any
    /// runtime `GenerateObject` pool slots are appended (used for idempotent
    /// full-state quicksave/quickload).
    pub(crate) initial_actor_count: usize,
    pub(crate) by_data: HashMap<Ptr, ActorId>,
    /// The character the player plays (what scripts call `MainActor`).
    pub main_actor: Option<ActorId>,
    /// Queued `SetMainActor` target applied at the start of the next frame right
    /// before active sectors refresh (`Rayman3.exe` `0x451ee4..0x451f23`).
    pub(crate) pending_main_actor: Option<ActorId>,
    pub(crate) states: HashMap<Ptr, StateInfo>,
    /// What the animations of states do at their frames (only states whose
    /// animation has events).
    pub(crate) state_events: HashMap<Ptr, Arc<[AnimEvent]>>,
    /// The ways from a state to others through a third (only states that
    /// have some).
    pub(crate) transitions: HashMap<Ptr, Arc<[Transition]>>,
    /// Each family's sub-animations, by family name.
    pub(crate) sub_animations: HashMap<String, Arc<[SubAnimInfo]>>,
    /// Whether the behaviour that runs now is a reflex (else a rule).
    pub(crate) running_reflex: bool,
    /// The always pool's slots: the character data each copy of a template
    /// takes as its own while it plays (see [`ActorInit::template`]).
    pub(crate) always_slots: Vec<Ptr>,
    /// The animations, for where a channel is when an event happens.
    pub(crate) banks: Arc<Vec<AnimBank>>,
    pub waypoints: HashMap<Ptr, Waypoint>,
    pub graphs: HashMap<Ptr, Graph>,
    /// The objects of the level that scripts move.
    pub spos: Vec<Spo>,
    pub(crate) spo_by_at: HashMap<Ptr, usize>,
    /// For each scene node of an object that scripts move (and of what is
    /// attached to it), which of `spos` moves it.
    pub(crate) spo_of_node: HashMap<NodeId, usize>,
    pub(crate) texts: Vec<Arc<str>>,
    /// All full language tables from `fix.lvl` (`(name, entries)`) for runtime
    /// language switching.
    pub(crate) language_tables: Vec<(String, Vec<Arc<str>>)>,
    /// Active index into `language_tables`.
    pub(crate) language_index: usize,
    /// Video table from `fix.lvl`: `(logical_name, bik_filename)`.
    pub(crate) videos: Vec<(String, String)>,
    /// Number of wipeouts (`BEN_TonyHawk` fall/respawn) on the current Teensie Highway.
    pub sk8_fails: u32,
    /// Set to `true` after every 10th wipeout (once respawn settles) so the UI can
    /// offer skipping the Teensie Highway with full score.
    pub sk8_skip_prompt_pending: bool,
    pub(crate) prev_sk8_wipeout: bool,
    pub(crate) sk8_wait_respawn: bool,
    pub(crate) tony_hawk_actor: Option<ActorId>,
    /// True once the Shock Rocket launch click has been released (so re-pressing
    /// Left Click / Square / X immediately engages speed boost in flight).
    pub(crate) shock_rocket_boost_armed: bool,
    /// Live viewer camera `(position, forward)` pushed by the renderer each frame so
    /// `NOT_ON_SCREEN` (custom bit 12) matches what the player actually sees on screen
    /// in orbit, scripted, first-person, and free-camera modes.
    view_camera: Option<(Vec3, Vec3)>,
    pub clock: Clock,
    pub input: Input,
    pub pad: PadReading,
    /// What the level's surfaces are for bodies.
    pub collision: CollisionWorld,
    /// The game's input actions and what validates them.
    pub controls: Controls,
    /// The input of the tick before, for what was just pressed.
    pub(crate) input_before: Input,
    /// The actions validated this tick and the tick before.
    pub(crate) held_now: HashSet<Ptr>,
    pub(crate) held_before: HashSet<Ptr>,
    /// Input actions disabled by `DeactivateBut` (re-enabled by `ActivateBut`).
    pub(crate) disabled_buttons: HashSet<Ptr>,
    /// Black bars above and below the picture, as the cut scenes have them.
    pub cinemascope: bool,
    /// The game's camera controller (`StdCamer` and its `Cam_*` calls).
    pub camera: crate::CameraState,
    /// Sound commands and state (`SND_*` calls and animation sound events).
    pub sound: crate::SoundState,
    /// Game flow, persistent save state (`SAV2_*`, `R3*`), map transitions, and HUD texts (`JffTxt_*`).
    pub game_flow: crate::GameFlow,
    /// The effects scripts launched (`LaunchAGO`).
    pub effects: crate::Effects,
    /// Lightweight prop/pickup lists (`CreateCheapCharacterList`).
    pub cheap_lists: Vec<crate::CheapList>,
    /// Where scripts put the texture of a visual material
    /// (`FixeDecalageTexture`): its first layer moved by u, v (texture
    /// widths). Rayman's ring of power slides in as he charges his fist.
    pub texture_offsets: HashMap<Ptr, [f32; 2]>,
    /// Active 0-based skin texture index per visual material (`SkinMaterial` + `SkinIndex`).
    pub material_skins: HashMap<Ptr, usize>,
    /// Texture scroll enable/disable per visual material (`ScrollingOnOff`).
    pub material_scrolling: HashMap<Ptr, bool>,
    /// For each state, its place in its family (which zones it switches on)
    /// and whether it leaves the zones as they are.
    pub(crate) state_places: HashMap<Ptr, (u16, bool)>,
    pub(crate) rng: u64,
    /// What scripts called that the simulation does not do yet, and how often.
    pub unimplemented: HashMap<(&'static str, &'static str), u64>,
    /// What the mind thinking now searches: how near (`ACTIndiquePlageValeur`,
    /// 0 for no limit) and who it leaves out (`SetCharacterNotResearched`).
    /// Each mind starts its turn without either (0x45d6e0).
    pub(crate) search: crate::search::Search,
    /// The turn of the mind thinking now, for `IfN` (0x5e69dc).
    pub(crate) turn: u8,
    /// When set, the zone tests that found a touch, for tracing: (asking
    /// character, condition, first character, second character).
    pub touches: Option<Vec<(ActorId, String, Option<ActorId>, Option<ActorId>)>>,
    pub(crate) behaviours: HashMap<Ptr, Arc<Vec<Vec<Tree>>>>,
    pub(crate) macros: HashMap<Ptr, Arc<Vec<Tree>>>,
    /// Cutscene event counters queried by `CINEGetGenerateEvent`.
    pub(crate) cine_events: HashMap<String, i32>,
    /// Real-time in-engine cutscene player (`StartCine` / `IsCinePlaying` / `EndCine`).
    pub cine: crate::CinePlayer,
    /// Distance fog enabled (`FogActivate`).
    pub fog_active: bool,
    /// Actor that froze the simulation via `HierFreezeEngine(1)` (e.g.
    /// `GlobalActorModel` during the Teensie cage medallion popup). While set,
    /// only the freezer (`global` / `ODA_Director`) continues ticking.
    pub engine_frozen_by: Option<ActorId>,
    /// Level sectors (for sector-entry music/ambiance transitions & visibility).
    pub(crate) sectors: Vec<r3_data::level::sector::Sector>,
    /// Current non-virtual sector containing `main_actor`.
    pub(crate) current_sector: Option<NodeId>,
    /// Non-virtual sectors whose actors are active for the current frame
    /// (`{current_sector} ∪ current_sector.activity_sectors`, `Rayman3.exe`
    /// `0x452850` / `0x4529f0..0x452a65`).
    pub(crate) active_sectors: HashSet<NodeId>,
    /// World transforms of all scene-graph SuperObjects (including static IPOs
    /// not in `spos`), so `GetSPOCoordinates` / `GetSPOSighting` resolve
    /// `GetSPO_GetCollidedSPO` for static level ledges as well as moving SPOs.
    pub(crate) static_spos: HashMap<Ptr, Mat4>,
    /// Actors rescheduled by `ForcePersoHandling` to run again after the main
    /// mind pass on the current frame.
    pub(crate) deferred_minds: Vec<ActorId>,
    /// Short timer (seconds) and locked horizontal facing direction after Rayman
    /// exits a ladder/climbable wall (`rule[69]`/`rule[48]`) into his top-ledge
    /// mantle hop (`rule[17]` -> `rule[18]`/`rule[2]`/`rule[3]`), steering
    /// `pad.global` into the ledge while holding up until landing so free-orbit
    /// camera yaw never sends him sideways or drops him back down the ladder.
    pub(crate) ladder_mantle_assist: f32,
    pub(crate) ladder_mantle_dir: Vec3,
    pub(crate) ladder_mantle_ledge_z: f32,
    /// Active gameplay cheats (Pause -> Cheats).
    pub cheats: Cheats,
}

impl World {
    /// The level's characters with their minds, as the level starts (English).
    pub fn new(level: &Level, ai: Arc<Ai>, characters: &Characters) -> World {
        Self::new_with_language(level, ai, characters, "English")
    }

    /// The level's characters with their minds, using the requested `fix.lvl`
    /// language name (e.g. `"English"`, `"French"`, `"Spanish"`, `"Italian"`,
    /// `"German"`).
    pub fn new_with_language(level: &Level, ai: Arc<Ai>, characters: &Characters, language: &str) -> World {
        let mut actors = Vec::new();
        let mut states = HashMap::new();
        let mut state_events = HashMap::new();
        let mut transitions = HashMap::new();
        let mut sub_animations = HashMap::new();
        let mut state_places = HashMap::new();
        let model_of: HashMap<NodeId, usize> = characters.characters.iter().enumerate().map(|(i, c)| (c.node, i)).collect();
        for c in &characters.characters {
            let bank = &characters.banks[c.bank];
            let family = level.scene.nodes[c.node].character.as_ref().and_then(|i| i.family.clone());
            if let Some(family) = family.filter(|_| !c.sub_animations.is_empty()) {
                sub_animations.entry(family).or_insert_with(|| {
                    c.sub_animations
                        .iter()
                        .map(|s| SubAnimInfo {
                            animation: (c.bank, s.animation),
                            frames: s.frames.max(1) as f32,
                            speed: s.speed as f32,
                            events: Arc::from(s.events.as_slice()),
                        })
                        .collect::<Arc<[_]>>()
                });
            }
            for (at, s) in &c.states {
                state_places.insert(*at, (s.index, s.keeps_zones));
                let frames = s.animation.and_then(|a| bank.frames(a as usize)).unwrap_or(0) as f32;
                states.entry(*at).or_insert(StateInfo {
                    frames,
                    speed: s.speed as f32,
                    // Preserve self-loops (`Some(*at)`) distinct from one-shot
                    // terminal states (`None`, e.g. `Teensy.state1` cage break
                    // and `rayman.state49` death animation).
                    next: s.next.filter(|n| c.states.contains_key(n)),
                    custom_bits: s.custom_bits,
                    mechanics: s.mechanics,
                    animation: s.animation.map(|a| (c.bank, a)),
                });
                if !s.events.is_empty() {
                    state_events.entry(*at).or_insert_with(|| Arc::from(s.events.as_slice()));
                }
                if !s.transitions.is_empty() {
                    transitions.entry(*at).or_insert_with(|| Arc::from(s.transitions.as_slice()));
                }
            }
        }
        for (id, node) in level.scene.nodes.iter().enumerate() {
            let (Some(info), Some(data)) = (&node.character, node.data) else { continue };
            if node.kind != NodeKind::Character {
                continue;
            }
            let model = model_of.get(&id).map(|&i| &characters.characters[i]);
            let transform = match model {
                Some(m) => Mat4::from_cols_array_2d(&m.transform),
                None => {
                    let placement = level.header.fix_character_placements.iter().find(|(at, _)| *at == node.at).map(|(_, t)| t.columns);
                    Mat4::from_cols_array_2d(&placement.unwrap_or_else(|| level.scene.world_transform(id)))
                }
            };
            let inactive = level.scene.roots.inactive_dynamic_world.is_some_and(|root| {
                let mut at = id;
                loop {
                    if at == root {
                        break true;
                    }
                    match level.scene.nodes[at].parent {
                        Some(p) => at = p,
                        None => break false,
                    }
                }
            });
            let game = GameInit {
                hit_points: info.hit_points as i32,
                hit_points_max: info.hit_points_max as i32,
                hit_points_limit: info.hit_points_limit as i32,
                hit_points_init: (info.hit_points_init as i32, info.hit_points_max_init as i32),
                too_far: info.too_far as f32,
                always_active: info.flags & 0x40 != 0 || level.header.always_active.contains(&data),
                custom_bits: info.custom_bits,
                has_dynamics: info.dynamics.is_some(),
                spo_flags: node.flags & 0x03,
                reinit_on_kill: info.init_type == 1,
            };
            actors.push(ActorInit {
                active: !inactive,
                template: level.always.templates.iter().any(|&(_, t)| t == id),
                game,
                node: id,
                spo_at: Some(node.at),
                data,
                name: node.title(),
                model: info.model.clone(),
                family: info.family.clone(),
                transform,
                state: model.and_then(|m| m.state).or_else(|| model.and_then(|m| m.states.keys().min().copied())),
            });
        }
        let language_tables: Vec<(String, Vec<Arc<str>>)> = level
            .fix
            .languages
            .iter()
            .filter(|l| l.texts.entries.len() >= 100)
            .map(|l| (l.name.clone(), l.texts.entries.iter().map(|t| Arc::from(t.as_str())).collect()))
            .collect();
        let language_index = language_tables
            .iter()
            .position(|(n, _)| n.eq_ignore_ascii_case(language))
            .unwrap_or(0);
        let mut texts: Vec<Arc<str>> = language_tables
            .get(language_index)
            .map(|(_, entries)| entries.clone())
            .or_else(|| level.fix.languages.first().map(|l| l.texts.entries.iter().map(|t| Arc::from(t.as_str())).collect()))
            .unwrap_or_default();
        if !level.fix.misc_texts.entries.is_empty() {
            let base = r3_data::level::fix::MISC_TEXT_OFFSET as usize;
            let empty: Arc<str> = Arc::from("");
            if texts.len() < base {
                texts.resize(base, empty);
            }
            for (i, t) in level.fix.misc_texts.entries.iter().enumerate() {
                let idx = base + i;
                if idx < texts.len() {
                    texts[idx] = Arc::from(t.as_str());
                } else {
                    texts.push(Arc::from(t.as_str()));
                }
            }
        }
        let refs = ai.references();
        let graphs = match r3_data::level::graph::read_graphs(&level.memory, refs.graphs.iter().copied()) {
            Ok(g) => g,
            Err(e) => {
                log::warn!("{}: the waypoint graphs can't be read: {e}", level.name);
                HashMap::new()
            }
        };
        let mut places = refs.waypoints.clone();
        places.extend(graphs.values().flat_map(|g| g.nodes.iter().filter_map(|n| n.waypoint)));
        let waypoints = read_waypoints(level, places);
        let mut spo_ptrs = refs.super_objects.clone();
        if let Ok(cines) = r3_data::level::cine::Cinematics::read(level) {
            for c in &cines.entries {
                for t in &c.tracks {
                    for &(spo, _) in &t.spo_links {
                        spo_ptrs.insert(spo);
                    }
                }
            }
        }
        let mut spo_list: Vec<Ptr> = spo_ptrs.iter().copied().collect();
        spo_list.sort();
        let spos = spo_list
            .iter()
            .filter_map(|&at| {
                let node = level.scene.nodes.iter().position(|n| n.at == at)?;
                let mut followers = Vec::new();
                let mut stack: Vec<NodeId> = level.scene.nodes[node].children.clone();
                while let Some(n) = stack.pop() {
                    if matches!(level.scene.nodes[n].kind, NodeKind::Ipo | NodeKind::Ipo2) && !spo_ptrs.contains(&level.scene.nodes[n].at) {
                        followers.push(n);
                    }
                    stack.extend(level.scene.nodes[n].children.iter().copied());
                }
                let flags = level.scene.nodes[node].flags & 0x03;
                Some(SpoInit { node, at, world: Mat4::from_cols_array_2d(&level.scene.world_transform(node)), flags, followers })
            })
            .collect();
        let seed = level.name.bytes().fold(0x9e37_79b9_7f4a_7c15u64, |h, b| (h ^ b as u64).wrapping_mul(0x1000_0000_01b3));
        let mut world = World::from_parts(Parts { ai, actors, states, waypoints, graphs, spos, texts, seed });
        world.language_tables = language_tables;
        world.language_index = language_index;
        world.videos = level.fix.videos.clone();
        // Resolve waypoints parented to static (non-actor, non-mover) SuperObjects
        // once into world space; dynamic actor/SPO parents stay live in `wp_position`.
        for w in world.waypoints.values_mut() {
            if let Some(parent) = w.parent {
                if !world.by_data.contains_key(&parent) && !world.spo_by_at.contains_key(&parent) {
                    if let Some(node) = level.scene.nodes.iter().position(|n| n.at == parent) {
                        let mat = Mat4::from_cols_array_2d(&level.scene.world_transform(node));
                        w.position = mat.transform_point3(w.position);
                        w.parent = None;
                    }
                }
            }
        }
        // Record scene-tree descendant `Spo` indices for `SPO_ChangeFlagRecursively`.
        for i in 0..world.spos.len() {
            let root = world.spos[i].node;
            let mut kids = Vec::new();
            let mut stack: Vec<NodeId> = level.scene.nodes[root].children.clone();
            while let Some(n) = stack.pop() {
                if let Some(&child_spo) = world.spo_by_at.get(&level.scene.nodes[n].at) {
                    if child_spo != i {
                        kids.push(child_spo);
                    }
                }
                stack.extend(level.scene.nodes[n].children.iter().copied());
            }
            world.spos[i].children = kids;
        }
        world.state_places = state_places;
        world.sectors = r3_data::level::sector::Sector::read_all(&level.memory, &level.scene).unwrap_or_default();
        world.attach_physics(level);
        world.state_events = state_events;
        world.transitions = transitions;
        world.sub_animations = sub_animations;
        world.always_slots = level.always.slots.clone();
        world.banks = Arc::new(characters.banks.clone());
        world.cine = crate::CinePlayer::from_level(level);
        for a in 0..world.actors.len() {
            let pos = world.actors[a].position();
            world.actors[a].current_sector = world.sector_at(pos);
        }
        // `mount_50` ships an unreferenced stray `PSY_YAM_mPowerz_I8` powerup can
        // floating out of bounds against the cliff wall at `[104.8, 265.5, 159.3]`
        // (no ground beneath it, never referenced by any script). Hide it cleanly.
        if level.name.eq_ignore_ascii_case("mount_50") {
            if let Some(a) = world.actors.iter_mut().find(|a| a.name == "PSY_YAM_mPowerz_I8") {
                a.active = false;
                a.spo_flags |= Spo::INVISIBLE;
            }
        }
        // `Tower_40` Xowar secret room: `YAM_mBestXowar_I1` ships with a translation-only
        // identity matrix (`sighting = -Y`), running sideways straight into the stone wall
        // while the green treadmill belt beneath it (`node 136 part 9`, X = 1455..1483,
        // Y = -100.6..-88.6) scrolls along `-X`. Rotate it +90° around +Z (`sighting = +X`)
        // and center it on the belt width so it runs lengthwise in sync with the moving belt.
        if level.name.eq_ignore_ascii_case("tower_40") {
            if let Some(a) = world.actors.iter_mut().find(|a| {
                a.name == "YAM_mBestXowar_I1"
                    || a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YAM_mBestXowar"))
            }) {
                let p = a.position();
                let mut m = Mat4::from_mat3(Mat3::from_cols(Vec3::Y, Vec3::NEG_X, Vec3::Z));
                m.w_axis = Vec3::new(p.x, -94.64, p.z).extend(1.0);
                a.transform = m;
                a.prev_transform = m;
            }
        }
        world.current_sector = world.main_actor.and_then(|m| world.actors[m].current_sector);
        world.rebuild_active_sectors();
        world.sound.pending_initial_sound = level.header.initial_sound_event;
        let fam_by_idx: HashMap<u32, Ptr> = level.families.iter().map(|f| (f.index, f.at)).collect();
        for actor in &mut world.actors {
            if let Some(info) = level.scene.nodes.get(actor.node).and_then(|n| n.character.as_ref()) {
                actor.family_ptr = fam_by_idx.get(&info.family_index).copied();
            }
        }
        world
    }

    /// Reads what the physics needs: the level's collision meshes, the
    /// characters' bodies and the names of the input actions.
    fn attach_physics(&mut self, level: &Level) {
        let mut node_spo: HashMap<NodeId, Ptr> = HashMap::with_capacity(level.scene.nodes.len());
        let non_virtual_sectors: HashSet<NodeId> = self.sectors.iter().filter(|s| !s.is_virtual).map(|s| s.node).collect();
        let mut sector_of_node: HashMap<NodeId, NodeId> = HashMap::new();
        self.static_spos.clear();
        for (idx, n) in level.scene.nodes.iter().enumerate() {
            node_spo.insert(idx, n.at);
            self.static_spos.insert(n.at, Mat4::from_cols_array_2d(&level.scene.world_transform(idx)));
            let mut cur = Some(idx);
            while let Some(nid) = cur {
                if non_virtual_sectors.contains(&nid) {
                    sector_of_node.insert(idx, nid);
                    break;
                }
                cur = level.scene.nodes[nid].parent;
            }
        }
        match Collision::read(level) {
            Ok(c) => {
                self.collision = CollisionWorld::new(&c, &self.spo_of_node, &node_spo, &sector_of_node, &self.sectors);
                if let Ok(geo) = r3_data::level::geometry::StaticGeometry::read(level) {
                    self.collision.attach_scroll_surfaces(&geo, &node_spo);
                }
                let actor_of_node: HashMap<NodeId, usize> = self
                    .actors
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| !a.template)
                    .map(|(i, a)| (a.node, i))
                    .collect();
                let projectile_pass_actors: HashSet<usize> = self
                    .actors
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| {
                        a.model
                            .as_deref()
                            .is_some_and(|m| m.eq_ignore_ascii_case("LAU_mMastercagSnipe"))
                    })
                    .map(|(i, _)| i)
                    .collect();
                self.collision.attach_actor_zdr(&c, &actor_of_node, &projectile_pass_actors);
                self.collision.follow_actors(&self.actors);
            }
            Err(e) => log::warn!("{}: no collision: {e}", level.name),
        }
        let mut materials = HashMap::new();
        let mut zone_sets: HashMap<Ptr, Arc<ZoneSet>> = HashMap::new();
        for actor in &mut self.actors {
            let Ok(Some(at)) = level.memory.cursor(actor.data.add(0x14)).ptr() else { continue };
            let set = match CollSet::read(&level.memory, at, &mut materials) {
                Ok(s) => s,
                Err(e) => {
                    log::warn!("{}: collision set of {}: {e}", level.name, actor.name);
                    continue;
                }
            };
            let spheres: Vec<BodySphere> = set
                .zdm
                .iter()
                .filter_map(|zone| {
                    let s = zone.spheres.first()?;
                    let c = zone.vertices.get(s.centre as usize)?;
                    let flags = s.material.and_then(|p| materials.get(&p)).map_or(0, |m| m.flags());
                    Some(BodySphere { centre: Vec3::from(*c), radius: s.radius, flags })
                })
                .collect();
            if !spheres.is_empty() {
                actor.body = Some(Body { spheres });
            }
            let mut zones = zone_sets.entry(at).or_insert_with(|| Arc::new(ZoneSet::new(&set, &materials))).clone();
            // QOL hitbox improvements for `Wood_50` Master Kaag & player-controlled Stomper:
            // - `LAU_mGenLockMastercag`: enlarge cockpit Shock Rocket target ZDE (2.0 -> 3.8)
            //   so steered rockets reliably hit instead of grazing past and wasting a cycle.
            // - `LAU_mGenEcrasement`: enlarge Stomper foot crush ZDE (0.4, r=1.2 -> 1.0, r=2.6)
            //   to match the giant visual stomper boots when crushing sniper Hoodlums.
            if actor.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("LAU_mGenLockMastercag")) {
                let mut custom = (*zones).clone();
                for z in &mut custom.zones[ZoneKind::Zde as usize] {
                    for s in z {
                        if let crate::zones::Shape::Sphere { radius, .. } = s {
                            *radius = radius.max(3.8);
                        }
                    }
                }
                zones = Arc::new(custom);
            } else if actor.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("LAU_mGenEcrasement")) {
                let mut custom = (*zones).clone();
                for z in &mut custom.zones[ZoneKind::Zde as usize] {
                    for s in z {
                        if let crate::zones::Shape::Sphere { centre, radius, .. } = s {
                            centre.z = centre.z.max(1.0);
                            *radius = radius.max(2.6);
                        }
                    }
                }
                zones = Arc::new(custom);
            } else if actor.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YAM_mRefBlob")) {
                // `Tower_40` Phase 1 Reflux shield: enlarge `ZDE[1]` from tiny `r=1.0`
                // at `(0, -6.0, 5.5)` to match the visible glowing shield front so
                // LockJaw reliably latches onto it during arena combat.
                let mut custom = (*zones).clone();
                for z in &mut custom.zones[ZoneKind::Zde as usize] {
                    for s in z {
                        if let crate::zones::Shape::Sphere { centre, radius, .. } = s {
                            if centre.y < -2.0 {
                                centre.z = centre.z.min(4.5);
                                *radius = radius.max(3.4);
                            }
                        }
                    }
                }
                zones = Arc::new(custom);
            } else if actor.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YAM_mRefluxTow40")) {
                // `Tower_40` Phase 1 vulnerable Reflux torso: enlarge `ZDE[0]` sphere
                // (`r=2.0 -> 4.5`) so Heavy Metal Fist punches connect reliably.
                let mut custom = (*zones).clone();
                for z in &mut custom.zones[ZoneKind::Zde as usize] {
                    for s in z {
                        if let crate::zones::Shape::Sphere { radius, .. } = s {
                            *radius = radius.max(4.5);
                        }
                    }
                }
                zones = Arc::new(custom);
            }
            actor.zones = Some(Zones::new(zones));
        }
        self.controls = Controls::new(&level.fix.entry_actions);
    }

    /// The address of an input action by name.
    pub fn action(&self, name: &str) -> Option<Ptr> {
        self.controls.find(name)
    }

    /// Switches the active in-game text table by `fix.lvl` language name
    /// (case-insensitive, e.g. `"German"`, `"French"`). Preserves `misc_texts`
    /// (`>= MISC_TEXT_OFFSET`) and updates any cached DSG `TextRef` variables
    /// whose string matches the previous language table.
    pub fn set_language(&mut self, language: &str) -> bool {
        let Some(idx) = self.language_tables.iter().position(|(n, _)| n.eq_ignore_ascii_case(language)) else {
            return false;
        };
        self.set_language_index(idx)
    }

    /// Switches the active in-game text table by 0-based language index.
    pub fn set_language_index(&mut self, idx: usize) -> bool {
        if idx >= self.language_tables.len() {
            return false;
        }
        if idx == self.language_index {
            return true;
        }
        let prev_table = self.language_tables.get(self.language_index).map(|(_, t)| t.clone());
        let new_table = self.language_tables[idx].1.clone();
        if self.texts.len() < new_table.len() {
            self.texts.resize(new_table.len(), Arc::from(""));
        }
        for (i, s) in new_table.iter().enumerate() {
            self.texts[i] = s.clone();
        }
        // Refresh cached DSG TextRef variables that still hold a string from the previous table.
        if let Some(prev) = prev_table {
            let mut remap: HashMap<&str, &Arc<str>> = HashMap::new();
            for (old_s, new_s) in prev.iter().zip(new_table.iter()) {
                if !old_s.is_empty() && old_s != new_s {
                    remap.entry(old_s.as_ref()).or_insert(new_s);
                }
            }
            if !remap.is_empty() {
                for actor in &mut self.actors {
                    let Some(mind) = actor.mind.as_mut() else { continue };
                    for v in mind.vars.iter_mut().chain(mind.initial.iter_mut()) {
                        if let Value::Text(cur) = v {
                            if let Some(next) = remap.get(cur.as_ref()) {
                                *cur = (*next).clone();
                            }
                        }
                    }
                }
            }
        }
        self.language_index = idx;
        true
    }

    /// Active 0-based index into `fix.lvl`'s language table.
    pub fn language_index(&self) -> usize {
        self.language_index
    }

    /// Name of the active `fix.lvl` language (if any language tables were loaded).
    pub fn language_name(&self) -> Option<&str> {
        self.language_tables.get(self.language_index).map(|(n, _)| n.as_str())
    }

    pub fn from_parts(parts: Parts) -> World {
        let Parts { ai, actors: inits, states, waypoints, graphs, spos: spo_inits, texts, seed } = parts;
        let mut actors = Vec::with_capacity(inits.len());
        let mut by_data = HashMap::new();
        // DSG `Perso` and `PersoArray` initializers in level files store each
        // character's SuperObject address (`node.at`), while script `PersoRef`
        // literals, `Me`, and `GenerateObject` use its `Perso` data address
        // (`node.data`). Canonicalize DSG character pointers to `node.data`
        // so both `IsValidObject(Perso_x)` and `Perso_x == Me` match the exe.
        let spo_to_data: HashMap<Ptr, Ptr> = inits.iter().filter_map(|i| Some((i.spo_at?, i.data))).collect();
        let canonicalize_perso = |ty: r3_data::level::ai::DsgType, v: Value| -> Value {
            use r3_data::level::ai::DsgType;
            match (ty, v) {
                (DsgType::Perso, Value::Ptr(Some(p))) => Value::Ptr(Some(spo_to_data.get(&p).copied().unwrap_or(p))),
                (DsgType::PersoArray, Value::Array(items)) => Value::Array(
                    items
                        .into_iter()
                        .map(|it| match it {
                            Value::Ptr(Some(p)) => Value::Ptr(Some(spo_to_data.get(&p).copied().unwrap_or(p))),
                            other => other,
                        })
                        .collect(),
                ),
                (_, other) => other,
            }
        };
        for init in inits {
            let mind = ai.minds.iter().find(|m| m.node == init.node).and_then(|m| {
                let model = ai.model(m.model)?;
                let convert = |values: &[DsgValue]| -> Vec<Value> {
                    model.dsg.entries.iter().zip(values).map(|(e, v)| canonicalize_perso(e.ty, Value::from_dsg(e.ty, v, &texts))).collect()
                };
                let vars = convert(&m.values);
                let initial = if m.initial.is_empty() { vars.clone() } else { convert(&m.initial) };
                let (rule, reflex) = (m.rule.or(m.default_rule), m.reflex.or(m.default_reflex));
                Some(MindState {
                    model: m.model,
                    rule,
                    reflex,
                    prev_rule: None,
                    prev_reflex: None,
                    start: (rule, reflex),
                    vars,
                    initial,
                    rule_wait: None,
                    reflex_wait: None,
                    switches: 0,
                    changes: [0; 2],
                    turns: 0,
                })
            });
            let id = actors.len();
            by_data.insert(init.data, id);
            if let Some(spo) = init.spo_at {
                by_data.entry(spo).or_insert(id);
            }
            actors.push(Actor {
                node: init.node,
                data: init.data,
                name: init.name,
                model: init.model,
                family: init.family,
                family_ptr: None,
                transform: init.transform,
                speed: Vec3::ZERO,
                state: init.state,
                frame: 0.0,
                cine_anim: None,
                sub_anims: Vec::new(),
                blend: None,
                action_ended: false,
                ended_state_custom_bits: 0,
                user_events: 0,
                user_event_channels: [0; 32],
                action_return: 0,
                anim_rate: 1.0,
                anim_frozen: false,
                action_root: init.state,
                anim_cycle: 0,
                custom_bits: init.game.custom_bits,
                custom: HashMap::new(),
                hit_points: init.game.hit_points,
                hit_points_max: init.game.hit_points_max,
                hit_points_limit: init.game.hit_points_limit,
                hit_points_init: init.game.hit_points_init,
                scale: Vec3::ONE,
                hidden_channels: HashSet::new(),
                channel_overrides: HashMap::new(),
                object_table: None,
                object_swaps: Vec::new(),
                skin_material: None,
                spo_flags: init.game.spo_flags,
                internal_light: InternalLight::default(),
                collider: None,
                way: Way::default(),
                too_far: init.game.too_far,
                always_active: init.game.always_active,
                zones: None,
                traction_factor: 0,
                show_shadow: true,
                no_collision_with_projectile: false,
                no_collision_with_second_charact: false,
                last_collision_actor: None,
                frame_collision_actor: None,
                last_collision_point: None,
                frame_collision_point: None,
                father: None,
                platform_type: 0,
                hier_control_link: false,
                active: init.active && !init.template,
                template: init.template,
                slot: None,
                generated_by: None,
                reinit_on_kill: init.game.reinit_on_kill,
                start: Start {
                    state: init.state,
                    custom_bits: init.game.custom_bits,
                    transform: init.transform,
                    spo_flags: init.game.spo_flags,
                },
                mind,
                body: None,
                has_dynamics: init.game.has_dynamics,
                motion: Motion::default(),
                prev_transform: init.transform,
                position_fixed: false,
                spo_carried_this_tick: false,
                last_handled_frame: 0,
                brain_freq: 1,
                brain_tick: 0,
                current_sector: None,
                last_collider_from_player: false,
            });
        }
        let tony_hawk_actor = actors.iter().position(|a| a.name == "BEN_TonyHawk");
        let main_actor = actors.iter().position(|a| a.name.eq_ignore_ascii_case("rayman")).or_else(|| actors.iter().position(|a| a.family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("rayman"))));
        let mut spos = Vec::with_capacity(spo_inits.len());
        let mut spo_by_at = HashMap::new();
        let mut spo_of_node = HashMap::new();
        for init in spo_inits {
            spo_by_at.insert(init.at, spos.len());
            spo_of_node.insert(init.node, spos.len());
            for f in init.followers {
                spo_of_node.entry(f).or_insert(spos.len());
            }
            spos.push(Spo { node: init.node, at: init.at, world: init.world, rest: init.world, flags: init.flags, version: 0, children: Vec::new() });
        }
        // Sanitize corrupted `(0, 0, z)` rest-position caches in `NIK_mSpoBreakDoor`
        // `VectorArray_14` (e.g. `Tower_10`'s `PSY_NIK_mSpoBreakDoor_ForceEND` slot 3
        // stores `(0, 0, 22.819)` instead of `(-79.72, 0.08, 22.80)`, which warps door
        // shard `node=306` 80u across the level into the rotating sail lift room).
        // Clearing the corrupted entry to `Vec3::ZERO` lets `NIK_mSpoBreakDoor`'s own
        // `if IsNullVector(...)` capture the SPO's authentic rest coordinates.
        for actor in &mut actors {
            if actor.model.as_deref() != Some("NIK_mSpoBreakDoor") {
                continue;
            }
            let Some(mind) = actor.mind.as_mut() else { continue };
            let spo_ptrs: [Option<Ptr>; 6] = std::array::from_fn(|k| mind.vars.get(k).and_then(Value::ptr));
            if let Some(Value::Array(vecs)) = mind.vars.get_mut(14) {
                for (k, ptr) in spo_ptrs.into_iter().enumerate() {
                    let Some(p) = ptr else { continue };
                    let Some(&si) = spo_by_at.get(&p) else { continue };
                    let Some(slot) = vecs.get_mut(k) else { continue };
                    let cached = slot.vector();
                    let rest = spos[si].rest.w_axis.truncate();
                    if cached.x.abs() < 1e-3 && cached.y.abs() < 1e-3 && rest.distance(cached) > 30.0 {
                        *slot = Value::Vector(Vec3::ZERO);
                    }
                }
            }
        }
        let initial_actor_count = actors.len();
        World {
            ai,
            actors,
            initial_actor_count,
            by_data,
            main_actor,
            pending_main_actor: None,
            states,
            state_events: HashMap::new(),
            transitions: HashMap::new(),
            sub_animations: HashMap::new(),
            running_reflex: false,
            always_slots: Vec::new(),
            banks: Arc::new(Vec::new()),
            waypoints,
            graphs,
            spos,
            spo_by_at,
            spo_of_node,
            texts,
            language_tables: Vec::new(),
            language_index: 0,
            videos: Vec::new(),
            sk8_fails: 0,
            sk8_skip_prompt_pending: false,
            prev_sk8_wipeout: false,
            sk8_wait_respawn: false,
            tony_hawk_actor,
            shock_rocket_boost_armed: false,
            view_camera: None,
            clock: Clock { time_ms: 0, delta_ms: 0, frame: 0, seconds: 0.0 },
            input: Input::default(),
            pad: PadReading::default(),
            collision: CollisionWorld::default(),
            controls: Controls::default(),
            input_before: Input::default(),
            held_now: HashSet::new(),
            held_before: HashSet::new(),
            disabled_buttons: HashSet::new(),
            cinemascope: false,
            camera: crate::CameraState::default(),
            sound: crate::SoundState::default(),
            game_flow: crate::GameFlow::default(),
            effects: crate::Effects::default(),
            cheap_lists: Vec::new(),
            texture_offsets: HashMap::new(),
            material_skins: HashMap::new(),
            material_scrolling: HashMap::new(),
            state_places: HashMap::new(),
            rng: seed | 1,
            unimplemented: HashMap::new(),
            touches: None,
            search: Default::default(),
            turn: 0,
            behaviours: HashMap::new(),
            macros: HashMap::new(),
            cine_events: HashMap::new(),
            cine: crate::CinePlayer::default(),
            fog_active: true,
            engine_frozen_by: None,
            sectors: Vec::new(),
            current_sector: None,
            active_sectors: HashSet::new(),
            static_spos: HashMap::new(),
            deferred_minds: Vec::new(),
            ladder_mantle_assist: 0.0,
            ladder_mantle_dir: Vec3::ZERO,
            ladder_mantle_ledge_z: 0.0,
            cheats: Cheats::default(),
        }
    }

    pub fn actor_of(&self, data: Ptr) -> Option<ActorId> {
        self.by_data.get(&data).copied()
    }

    /// What the engine knows of a state.
    pub fn state_info(&self, state: Ptr) -> Option<&StateInfo> {
        self.states.get(&state)
    }

    /// The actor with this name (a character's instance name).
    pub fn find(&self, name: &str) -> Option<ActorId> {
        self.actors.iter().position(|a| a.name.eq_ignore_ascii_case(name))
    }

    /// World position of Rayman's current lock-on target (`Perso_147`), if any.
    pub fn lock_target_position(&self) -> Option<Vec3> {
        let main = self.main_actor?;
        let mind = self.actors[main].mind.as_ref()?;
        let ptr = mind.vars.get(147)?.ptr()?;
        let target = self.actor_of(ptr)?;
        let actor = &self.actors[target];
        (actor.active && !actor.template).then(|| actor.position())
    }

    /// True while Rayman is carrying an object (e.g. a plum in `Perso_167`),
    /// where `YLT_RaymanModel` uses soft target `Perso_152` to draw the throw
    /// targeting icon (`LaunchAGO(10005 / 10033)`).
    pub fn is_carrying_object(&self) -> bool {
        let Some(main) = self.main_actor else { return false };
        let Some(mind) = self.actors[main].mind.as_ref() else { return false };
        let Some(ptr) = mind.vars.get(167).and_then(Value::ptr) else { return false };
        self.actor_of(ptr).is_some_and(|a| self.actors[a].active && !self.actors[a].template)
    }

    /// Which object that scripts move a scene node belongs to: the node itself
    /// or the one it is attached to.
    pub fn spo_for_node(&self, node: NodeId) -> Option<usize> {
        self.spo_of_node.get(&node).copied()
    }

    /// The actor that stands for a scene node.
    pub fn actor_for_node(&self, node: NodeId) -> Option<ActorId> {
        self.actors.iter().position(|a| a.node == node)
    }

    /// How far into its animation an actor is `extra` seconds from the last
    /// step, for showing steps smoothly. Stays inside the animation.
    /// The animation a smooth change blends from, as drawn `extra` seconds
    /// on: (animation, frame, how far the new one has taken over).
    pub fn display_blend(&self, a: ActorId, extra: f32) -> Option<(u16, f32, f32)> {
        self.actors[a].blend.map(|b| (b.animation, b.frame, b.weight(extra)))
    }

    pub fn display_frame(&self, a: ActorId, extra: f32) -> f32 {
        let actor = &self.actors[a];
        if actor.anim_frozen {
            return actor.frame;
        }
        match actor.state.and_then(|s| self.states.get(&s)) {
            Some(info) if info.frames > 0.0 => (actor.frame + extra * info.speed * actor.anim_rate).min(info.frames - 0.001).max(0.0),
            _ => actor.frame,
        }
    }

    /// Brings a character of the pool of `template`'s kind into the level at
    /// a place, as if it had just started. `None` when none is free.
    pub fn generate(&mut self, template: ActorId, at: Vec3) -> Option<ActorId> {
        self.generate_by(None, template, at)
    }

    /// Like [`World::generate`], recording the `generator` actor that invoked
    /// `GenerateObject` so `CountGeneratedObjects(Me)` counts its live children.
    pub fn generate_by(&mut self, generator: Option<ActorId>, template: ActorId, at: Vec3) -> Option<ActorId> {
        let spawned = if self.actors[template].template {
            self.generate_copy(template, at)?
        } else {
            let (model, family) = {
                let t = &self.actors[template];
                (t.mind.as_ref().map(|m| m.model), t.family.clone())
            };
            let free = (0..self.actors.len()).find(|&i| {
                let a = &self.actors[i];
                !a.active && !a.template && a.family == family && a.mind.as_ref().map(|m| m.model) == model
            })?;
            self.restart(free, at);
            free
        };
        self.actors[spawned].generated_by = generator;
        Some(spawned)
    }

    /// A copy of an always template in a slot of the pool: one of its
    /// copies that ended, else a slot no copy has taken, else a copy of
    /// another template that ended. `None` when all are playing.
    fn generate_copy(&mut self, template: ActorId, at: Vec3) -> Option<ActorId> {
        let node = self.actors[template].node;
        let ended = |a: &Actor| !a.active && a.slot.is_some();
        if let Some(i) = self.actors.iter().position(|a| ended(a) && a.node == node) {
            self.restart(i, at);
            return Some(i);
        }
        let taken: HashSet<usize> = self.actors.iter().filter_map(|a| a.slot).collect();
        let (index, slot) = match (0..self.always_slots.len()).find(|s| !taken.contains(s)) {
            Some(slot) => (self.actors.len(), slot),
            None => {
                let i = self.actors.iter().position(ended)?;
                (i, self.actors[i].slot?)
            }
        };
        let mut copy = self.actors[template].clone();
        copy.template = false;
        copy.slot = Some(slot);
        copy.data = self.always_slots[slot];
        if index == self.actors.len() {
            self.actors.push(copy);
        } else {
            self.actors[index] = copy;
        }
        self.by_data.insert(self.always_slots[slot], index);
        self.restart(index, at);
        Some(index)
    }

    /// Puts a character back as it starts, playing at `at`.
    fn restart(&mut self, i: ActorId, at: Vec3) {
        self.clear_sub_animations(i);
        let a = &mut self.actors[i];
        a.active = true;
        a.generated_by = None;
        a.set_position(at);
        a.speed = Vec3::ZERO;
        a.scale = Vec3::ONE;
        a.spo_flags = a.start.spo_flags;
        a.brain_freq = 1;
        a.brain_tick = 0;
        a.state = a.start.state;
        a.action_root = a.start.state;
        a.anim_cycle = 0;
        a.frame = 0.0;
        a.cine_anim = None;
        a.blend = None;
        a.action_ended = false;
        a.ended_state_custom_bits = 0;
        a.anim_frozen = false;
        a.custom_bits = a.start.custom_bits;
        // the engine's restart puts the hit points back (0x4634b5)
        a.hit_points = a.hit_points_init.0;
        a.hit_points_max = a.hit_points_init.1;
        a.custom.clear();
        a.hidden_channels.clear();
        a.channel_overrides.clear();
        a.father = None;
        a.motion = Motion::default();
        a.collider = None;
        a.last_collider_from_player = false;
        a.last_collision_actor = None;
        a.frame_collision_actor = None;
        a.last_collision_point = None;
        a.frame_collision_point = None;
        if let Some(z) = a.zones.as_mut() {
            *z = crate::zones::Zones::new(z.set.clone());
        }
        a.prev_transform = a.transform;
        if let Some(m) = a.mind.as_mut() {
            (m.rule, m.reflex) = m.start;
            (m.prev_rule, m.prev_reflex) = (None, None);
            m.vars = m.initial.clone();
            m.rule_wait = None;
            m.reflex_wait = None;
            m.turns = 0;
            m.switches += 1;
        }
        self.cine.last_ref.remove(&i);
        // Activate the starting state's collision zones (`ALW_Poing_I2`,
        // `ALW_CagProjectile_I1`, etc. start with empty `initial` zones and rely
        // on the initial state's zone activation list).
        if let Some(st) = self.actors[i].state {
            self.enter_zones(i, st);
        }
    }

    /// Farther from the main character than its too-far limit (`Rayman3.exe`
    /// `0x451bd0`, which sums `|dx| + |dy| + |dz|` — Manhattan / L1 distance).
    pub fn too_far(&self, a: ActorId) -> bool {
        let actor = &self.actors[a];
        match self.main_actor {
            Some(m) if actor.too_far > 0.0 && m != a => {
                let d = (actor.position() - self.actors[m].position()).abs();
                d.x + d.y + d.z >= actor.too_far
            }
            _ => false,
        }
    }

    /// Whether `a` lives in a sector activated by `current_sector`'s
    /// `activity_sectors` list (`Rayman3.exe` `0x452850` -> `0x452ab0` -> `0x451a37`).
    /// Fix/always-active/pool/root/cutscene actors remain active across all sectors,
    /// and every actor is allowed its initial `turns == 0` setup tick so hidden
    /// triggers/props (e.g. `swamp_83` `FRG_LumGrappin_C`) run their init `rule[0]`.
    fn in_active_sector(&self, a: ActorId) -> bool {
        if self.active_sectors.is_empty() || self.main_actor == Some(a) {
            return true;
        }
        let actor = &self.actors[a];
        if actor.always_active
            || actor.slot.is_some()
            || actor.data.file == r3_data::level::memory::FileId::Fix
            || actor.custom_bits & (custom_bits::ALWAYS_UPDATE | custom_bits::IN_CINE) != 0
            || actor.cine_anim.is_some()
            || actor.name.eq_ignore_ascii_case("World")
            || actor.mind.as_ref().is_some_and(|m| m.turns == 0)
        {
            return true;
        }
        match actor.current_sector {
            Some(sec) if self.active_sectors.contains(&sec) => true,
            Some(_) => {
                // Keep actors awake when they just received an incoming hit
                // collider (e.g. a distant ceiling switch struck by a Shock Rocket).
                if actor.collider.as_ref().is_some_and(|c| c.hit) {
                    return true;
                }
                // Keep cheap-character list owners (`NIK_mPickup` gem managers)
                // awake whenever any active gem/item in their list sits inside
                // an active sector (e.g. `menu_30` `FRG_Pickup_Manager_Red`
                // parked in sector 51 while its spiral-stair red gems extend
                // into sector 105).
                if self.cheap_lists.iter().any(|list| {
                    list.owner == a
                        && list.items.iter().any(|item| {
                            if !item.active {
                                return false;
                            }
                            let pt = item.position.to_array();
                            self.sectors.iter().any(|s| {
                                !s.is_virtual && self.active_sectors.contains(&s.node) && s.contains(pt)
                            })
                        })
                }) {
                    return true;
                }
                // Only re-scan all sectors if the actor actually moved (e.g. direct
                // teleport via `Actor::set_position` in tests or cine tracks).
                let p = actor.position();
                if p == actor.prev_transform.w_axis.truncate() {
                    return false;
                }
                let pt = [p.x, p.y, p.z];
                self.sectors
                    .iter()
                    .any(|s| !s.is_virtual && self.active_sectors.contains(&s.node) && s.contains(pt))
            }
            None => true,
        }
    }

    /// Whether a character's mind runs this tick, matching `Rayman3.exe`
    /// (`0x45d89a..0x45d8c2` and `0x451a37`):
    /// - actors in inactive sectors (outside `current_sector` + `activity_sectors`)
    ///   stay asleep until the player enters a linked sector;
    /// - bit 17 (`NO_AI`) or both bits 12+13 (`FROZEN_PAIR`) always stop the mind;
    /// - bit 20 (`NO_AI_TOO_FAR`) puts the mind to sleep beyond `too_far`
    ///   (unless `always_active` / `ALWAYS_UPDATE`);
    /// - otherwise the mind runs unconditionally (so actors like
    ///   `YAM_GenGratificator_I1`, pickups, and enemies run their init `rule[0]`
    ///   at level start before setting `NO_AI_TOO_FAR` themselves).
    pub fn awake(&self, a: ActorId) -> bool {
        if !self.in_active_sector(a) {
            return false;
        }
        let actor = &self.actors[a];
        let bits = actor.custom_bits;
        if bits & custom_bits::NO_AI != 0 || (bits & custom_bits::FROZEN_PAIR) == custom_bits::FROZEN_PAIR {
            return false;
        }
        if bits & custom_bits::NO_AI_TOO_FAR != 0 {
            return !self.too_far(a);
        }
        true
    }

    /// Whether a character's dynamics/mechanics run this tick (`0x45d8d7`, `0x45d78d`).
    fn dynamics_enabled(&self, a: ActorId) -> bool {
        if !self.actors[a].has_dynamics {
            return false;
        }
        let bits = self.actors[a].custom_bits;
        if bits & custom_bits::NO_MECHANICS != 0 || (bits & custom_bits::FROZEN_PAIR) == custom_bits::FROZEN_PAIR {
            return false;
        }
        if bits & custom_bits::NO_MECHANICS_TOO_FAR != 0 && self.too_far(a) {
            return false;
        }
        true
    }

    /// Whether a character's animation advances this tick (`0x45181d`).
    fn anim_enabled(&self, a: ActorId) -> bool {
        let bits = self.actors[a].custom_bits;
        if bits & custom_bits::NO_ANIM != 0 {
            return false;
        }
        if bits & custom_bits::NO_ANIM_TOO_FAR != 0 && self.too_far(a) {
            // During cutscenes (`cinemascope`), Rayman is often parked far away
            // (e.g. `Tower_40` Phase 1->2 teleports Rayman 121u to `WayPoint_14`)
            // while visible cutscene actors (`YAM_mRay_Cine_I1`, `YAM_mRefluxTow40_I1`)
            // animate right in front of the active cutscene camera. Keep `NO_AI_TOO_FAR`
            // strictly anchored to `main_actor`, and only allow animations near the camera.
            let near_cine_cam = (self.cinemascope || self.cine.active_camera.is_some())
                && self.actors[a].visible()
                && self.camera.updated
                && {
                    let d = (self.actors[a].position() - self.camera.position).abs();
                    d.x + d.y + d.z < self.actors[a].too_far.max(90.0)
                };
            if !near_cine_cam {
                return false;
            }
        }
        true
    }

    /// Deactivates an actor (`DesactivateObject`): always sets `active = false`
    /// without re-initializing.
    pub(crate) fn deactivate_actor(&mut self, a: ActorId) {
        self.reset_cheap_lists_of(a);
        self.clear_camera_target_if(a);
        self.clear_sub_animations(a);
        self.actors[a].active = false;
        self.actors[a].generated_by = None;
        self.sound.stop_actor(a);
    }

    /// Destroys an actor (`KillPerso` / `KillPersoAndClearVariable` /
    /// `DeletePersoFromGame` / `KILL_ON_ANIM_END`). Matches `Rayman3.exe`
    /// `0x448f90`: non-always actors with `StdGame+0x11 == 1` (`reinit_on_kill`)
    /// are re-initialized in place (`0x448bc0(perso, 4)`) back to their initial
    /// transform/mind/state with `active = true` so wave controllers (e.g.
    /// `Wood_50` `LAU_mGestionSnipers_Wood50`) detect the kill and reuse them.
    pub(crate) fn kill_actor(&mut self, a: ActorId) {
        self.reset_cheap_lists_of(a);
        self.clear_camera_target_if(a);
        self.clear_sub_animations(a);
        self.sound.stop_actor(a);
        if self.actors[a].slot.is_none() && self.actors[a].reinit_on_kill {
            let start_tf = self.actors[a].start.transform;
            self.actors[a].transform = start_tf;
            let pos = start_tf.w_axis.truncate();
            self.restart(a, pos);
        } else {
            self.actors[a].active = false;
            self.actors[a].generated_by = None;
        }
    }

    pub fn ai(&self) -> &Arc<Ai> {
        &self.ai
    }

    /// Advances the simulation by `dt` seconds: animations first, then every
    /// mind runs its behaviours once, then the characters move and the
    /// effects age.
    pub fn step(&mut self, dt: f32) {
        self.clock.seconds += dt as f64;
        let time = (self.clock.seconds * 1000.0).round() as u32;
        self.clock.delta_ms = time.saturating_sub(self.clock.time_ms);
        self.clock.time_ms = time;
        self.clock.frame += 1;
        if let Some(initial_ev) = self.sound.pending_initial_sound.take() {
            self.sound.emit_theme_event(initial_ev);
        }
        self.read_input(dt);
        let frozen_by = self.engine_frozen_by;
        let runs_while_frozen = |actors: &[Actor], a: ActorId| -> bool {
            let Some(owner) = frozen_by else { return true };
            a == owner
                || actors[a].name.eq_ignore_ascii_case("global")
                || actors[a].name.eq_ignore_ascii_case("ODA_Director")
        };
        if frozen_by.is_none() {
            self.step_cines(dt);
        }
        if let Some(next_main) = self.pending_main_actor.take() {
            self.main_actor = Some(next_main);
        }
        // Match `Rayman3.exe` (`0x451ee4..0x451f23`): apply any pending
        // `SetMainActor` and refresh the active sector set from `main_actor`
        // BEFORE minds run (and before `prev_transform` is overwritten for this
        // tick so teleports via `FixePositionPerso` or `set_position` are
        // detected as non-continuous jumps into the destination sector).
        self.refresh_active_sectors();
        for a in 0..self.actors.len() {
            self.actors[a].prev_transform = self.actors[a].transform;
            self.actors[a].position_fixed = false;
            self.actors[a].spo_carried_this_tick = false;
            if !runs_while_frozen(&self.actors, a) {
                continue;
            }
            // Module/channel overrides (`SetModuleAbsolutePosition`,
            // `RotateModuleAround*`, `SetFullModuleOrientation`, `ZoomModule`)
            // modify the fresh animated channel matrices each frame in CPA;
            // clearing them before minds run prevents runaway accumulation
            // (such as Rayman's ledge-grab hand raycast feedback loop) and
            // stale head rotations.
            if self.actors[a].active {
                self.actors[a].channel_overrides.clear();
            }
            // `LAU_mFioleCag_Sht` (Hoodboomer thrown potion bottles): when thrown along a
            // waypoint bounce path (`rule[3]`, e.g. `XAP_CagArtiDonkeyKong` on `moor_60`'s
            // tower stairs) with `Boolean_7 == false`, `rule[1]` sets `NO_ANIM` while
            // `macro@lvl:0x33f254` skips `RotatePersoAroundY` whenever `WayPoint_0` is valid,
            // leaving the bottle rigidly upright. Re-enabling its authored 16-frame tumbling
            // animation (`FioleCag_Sht.state1`, `anim[0]`) lets waypoint-bouncing bottles spin.
            if self.actors[a].active
                && self.actors[a].custom_bits & custom_bits::NO_ANIM != 0
                && self.actors[a].model.as_deref() == Some("LAU_mFioleCag_Sht")
                && self.actors[a].mind.as_ref().is_some_and(|m| {
                    m.vars.first().is_some_and(|v| v.ptr().is_some())
                        && !m.vars.get(7).is_some_and(|v| v.truthy())
                })
            {
                self.actors[a].custom_bits &= !custom_bits::NO_ANIM;
            }
            if self.actors[a].active && self.actors[a].cine_anim.is_none() && self.anim_enabled(a) {
                self.advance_animation(a, dt);
            }
            // Match `Rayman3.exe` (`0x45d876` -> `0x457bd0` -> `0x449010`):
            // custom bit 18 (`0x20000`) destroys the actor when its animation ends.
            if self.actors[a].active
                && self.actors[a].custom_bits & custom_bits::KILL_ON_ANIM_END != 0
                && self.actors[a].action_ended
            {
                self.kill_actor(a);
            }
        }
        self.update_screen_visibility();
        self.sample_actor_cine_camera();
        self.apply_cheats_before_minds();
        self.intercept_director_shake();
        let ai = self.ai.clone();
        self.deferred_minds.clear();
        // Match `Rayman3.exe` (`0x451f8c` -> `0x451cf0`, then `0x451a10`):
        // 1. Always-pool generated actors (`slot.is_some()`, e.g. `YAM_Poing`
        //    grappling fist) run FIRST so `IsAlreadyHandled(Perso_90)` is true
        //    when `Rayman` runs in `YLT_RaymanModel.rule[6]` (LockJaw swing).
        // 2. Non-always `fix` actors (`global`, `Rayman`, `StdCamer`, `ODA_Director`).
        // 3. Non-always `lvl` actors (so level scripts can override them on tick 1).
        for pass in 0..3u8 {
            for a in 0..self.actors.len() {
                if !runs_while_frozen(&self.actors, a) {
                    continue;
                }
                let in_pass = match pass {
                    0 => self.actors[a].slot.is_some(),
                    1 => self.actors[a].slot.is_none() && self.actors[a].data.file == r3_data::level::memory::FileId::Fix,
                    _ => self.actors[a].slot.is_none() && self.actors[a].data.file != r3_data::level::memory::FileId::Fix,
                };
                if in_pass && self.actors[a].mind.is_some() && self.actors[a].active && self.awake(a) {
                    let freq = self.actors[a].brain_freq;
                    let run_now = if freq <= 1
                        || self.actors[a].collider.as_ref().is_some_and(|c| c.hit)
                        || self.actors[a].mind.as_ref().is_some_and(|m| m.turns == 0)
                    {
                        true
                    } else {
                        let tick = self.actors[a].brain_tick;
                        self.actors[a].brain_tick = tick.wrapping_add(1) % freq;
                        tick == 0
                    };
                    if run_now {
                        // Stabilize rear turrets (`Tower_30` `Mic_mRazorFly.rule[2]` and
                        // `lept_15` `NIN_m_SpaceFight.rule[1]`):
                        // - `script[3]` randomly corrupts aim angles by `RandomReal(-7..7)` /
                        //   `(-4.5..4.5)` every 60ms while firing, teleporting the reticle
                        //   erratically even with zero mouse movement (while shots already
                        //   receive ±0.02 bullet spread).
                        // - Hit-shake oscillates `Float_34` / `Float_28 *= -0.9`, strobing the
                        //   camera vertically at 60Hz.
                        let turret_kind = self.actors[a].model.as_deref().and_then(|m| {
                            let ri = self.actors[a]
                                .mind
                                .as_ref()
                                .and_then(|md| md.rule)
                                .and_then(|r| ai.behavior_ref(r))
                                .filter(|b| !b.reflex)
                                .map(|b| b.index)?;
                            if m.eq_ignore_ascii_case("Mic_mRazorFly") && ri == 2 {
                                Some((2usize, 27usize, 28usize, -32.0f32, 34usize))
                            } else if m.eq_ignore_ascii_case("NIN_m_SpaceFight") && ri == 1 {
                                Some((1usize, 18usize, 19usize, -15.0f32, 28usize))
                            } else {
                                None
                            }
                        });
                        let turret_aim = turret_kind.map(|(rule_want, yaw_i, pitch_i, pitch_min, shake_i)| {
                            let mind = self.actors[a].mind.as_mut().unwrap();
                            let dt_ms = self.clock.delta_ms as f32;
                            let fy = mind.vars.get(yaw_i).map_or(0.0, Value::float);
                            let fp = mind.vars.get(pitch_i).map_or(0.0, Value::float);
                            let fy_next = (fy + dt_ms * 0.0012 * self.pad.horizontal).clamp(-32.0, 32.0);
                            let fp_next = (fp + dt_ms * -0.0012 * self.pad.vertical).clamp(pitch_min, 15.0);
                            if let Some(fs) = mind.vars.get_mut(shake_i) {
                                let v = fs.float();
                                if v.abs() > 0.09 {
                                    *fs = Value::Float(v.signum() * 0.09);
                                }
                            }
                            (rule_want, yaw_i, pitch_i, shake_i, fy_next, fp_next)
                        });
                        self.actors[a].last_handled_frame = self.clock.frame;
                        self.run_mind(&ai, a);
                        if let Some((rule_want, yaw_i, pitch_i, shake_i, fy_next, fp_next)) = turret_aim {
                            let still_turret = self.actors[a]
                                .mind
                                .as_ref()
                                .and_then(|m| m.rule)
                                .and_then(|r| ai.behavior_ref(r))
                                .is_some_and(|b| !b.reflex && b.index == rule_want);
                            if still_turret {
                                if let Some(mind) = self.actors[a].mind.as_mut() {
                                    if let Some(v) = mind.vars.get_mut(yaw_i) {
                                        *v = Value::Float(fy_next);
                                    }
                                    if let Some(v) = mind.vars.get_mut(pitch_i) {
                                        *v = Value::Float(fp_next);
                                    }
                                    if let Some(fs) = mind.vars.get_mut(shake_i) {
                                        let damped = fs.float().abs() * 0.72;
                                        *fs = Value::Float(if damped < 0.005 { 0.0 } else { damped });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Re-run any actor deferred via `ForcePersoHandling` (bounded to 2
        // passes to prevent runaway self-deferral loops).
        for _ in 0..2 {
            if self.deferred_minds.is_empty() {
                break;
            }
            let pending = std::mem::take(&mut self.deferred_minds);
            for a in pending {
                if !runs_while_frozen(&self.actors, a) {
                    continue;
                }
                if self.actors[a].mind.is_some() && self.actors[a].active && self.awake(a) {
                    self.actors[a].last_handled_frame = self.clock.frame;
                    self.run_mind(&ai, a);
                }
            }
        }
        if frozen_by.is_none() {
            self.intercept_director_shake();
            self.apply_cheats_after_minds();
            self.assist_shock_rocket();
            self.assist_lockjaw_and_reflux();
            self.assist_lept15_effects();
            self.fix_mastercag_squish_recovery();
            // Improve player-controlled Stomper (`Wood_50` `LAU_mMastercagSnipe`)
            // turning radius ("Wendekreis"): `rule[23]` restricts turns to one-foot
            // half-stride windows with sluggish 0.96 smoothing. Allow smooth turning
            // toward the stick throughout player-controlled movement rules (`19/23/27`).
            if self.pad.force > 10.0 {
                let dir = Vec3::new(self.pad.global.x, self.pad.global.y, 0.0);
                if dir.length_squared() > 1e-4 {
                    for a in 0..self.actors.len() {
                        if !self.actors[a].active {
                            continue;
                        }
                        if self.actors[a]
                            .model
                            .as_deref()
                            .is_some_and(|m| m.eq_ignore_ascii_case("LAU_mMastercagSnipe"))
                            && self.actors[a]
                                .mind
                                .as_ref()
                                .and_then(|m| m.rule)
                                .and_then(|r| self.ai.behavior_ref(r))
                                .is_some_and(|b| !b.reflex && matches!(b.index, 19 | 23 | 27))
                        {
                            // Bridge the off-foot half-stride (`!Boolean_35`) so the
                            // contraption keeps a tight, predictable turning circle
                            // without stacking extra spin on top of `rule[23]`'s own
                            // stride-window `TemporalVectorCombination` turn.
                            let stride_turn_active = self.actors[a]
                                .mind
                                .as_ref()
                                .and_then(|m| m.vars.get(35))
                                .is_some_and(Value::truthy);
                            let stick_mag = (self.pad.force / 100.0).clamp(0.0, 1.0);
                            let rate = if stride_turn_active { 0.40 } else { 1.55 };
                            self.actors[a].transform = crate::dynamics::turn_toward(
                                self.actors[a].transform,
                                dir,
                                rate * stick_mag * dt,
                            );
                        }
                    }
                }
            }
            self.collision.follow(&self.spos);
            self.collision.follow_actors(&self.actors);
            for actor in &mut self.actors {
                actor.frame_collision_actor = None;
                actor.frame_collision_point = None;
            }
            for a in 0..self.actors.len() {
                self.move_actor(a, dt);
            }
            self.stabilize_knaaren_and_floors();
            self.guard_mount_50_sequence();
            self.ground_mastercag_feet(dt);
            self.update_sector_audio();
            self.sample_actor_cine_camera();
            self.apply_cine_camera();
            self.separate_bodies();
        }
        self.camera.tick_shake(dt);
        self.effects.update(dt);
        self.sound.tick(dt);
        self.game_flow.tick(dt);
        self.track_teensie_highway_fails();
    }

    /// Resolves a script video key (e.g. `"video3"`) via `fix.lvl`'s video table
    /// to its `.bik` filename (e.g. `"menu10.bik"`).
    pub fn resolve_video_filename(&self, key: &str) -> String {
        if let Some((_, file)) = self.videos.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
            return file.clone();
        }
        if key.to_ascii_lowercase().ends_with(".bik") {
            key.to_string()
        } else {
            format!("{key}.bik")
        }
    }

    /// Keeps collisionless Knaaren (`EbK_Knaaren_Simple` and `ODA_NewFollower`,
    /// both `body == None`) upright and inside corridor walls, and keeps
    /// `NIN_m_SPODalle` collapse tremor intervals smooth even at high player speed.
    fn stabilize_knaaren_and_floors(&mut self) {
        for a in 0..self.actors.len() {
            if !self.actors[a].active || self.actors[a].template {
                continue;
            }
            let Some(model) = self.actors[a].model.as_deref() else { continue };
            if model.eq_ignore_ascii_case("EbK_Knaaren_Simple") || model.eq_ignore_ascii_case("ODA_NewFollower") {
                let is_follower = model.eq_ignore_ascii_case("ODA_NewFollower");
                let rule_idx = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                // Keep walking/chasing Knaaren upright (max gentle slope pitch ±18°)
                // so `ChangePersoAnySighting` never tips them sideways/upside-down.
                if is_follower || !matches!(rule_idx, Some(8 | 9)) {
                    let sight = self.actors[a].sighting();
                    let horiz_len = Vec3::new(sight.x, sight.y, 0.0).length();
                    if horiz_len > 1e-3 {
                        let max_z = horiz_len * 0.32;
                        if sight.z.abs() > max_z || self.actors[a].rotation().z_axis.z < 0.92 {
                            let clamped = Vec3::new(sight.x, sight.y, sight.z.clamp(-max_z, max_z)).normalize();
                            self.actors[a].transform = crate::spatial::facing(&self.actors[a].transform, clamped, false);
                        }
                    }
                }
                // `ODA_NewFollower` walks at a fixed ±2..3u lateral offset from its
                // leader `Perso_0` with `body = None`; clamp that lateral offset
                // inside corridor walls so followers never clip into stone walls.
                if is_follower {
                    let leader = self.actors[a]
                        .mind
                        .as_ref()
                        .and_then(|m| m.vars.first())
                        .and_then(|v| v.ptr())
                        .and_then(|p| self.actor_of(p));
                    if let Some(lid) = leader.filter(|&l| self.actors[l].active) {
                        let lpos = self.actors[lid].position();
                        let fpos = self.actors[a].position();
                        let from = lpos + Vec3::Z * 1.8;
                        let to = Vec3::new(fpos.x, fpos.y, lpos.z + 1.8);
                        if from.distance_squared(to) > 0.25 {
                            if let Some(hit) = self.collision.ray(from, to, false) {
                                if hit.normal.z.abs() < 0.55 {
                                    let dir = (to - from).normalize_or_zero();
                                    let safe_dist = (hit.distance - 0.95).max(0.0);
                                    let clamped = from + dir * safe_dist;
                                    self.actors[a].set_position(Vec3::new(clamped.x, clamped.y, fpos.z));
                                }
                            }
                        }
                    }
                }
            } else if model.eq_ignore_ascii_case("NIN_m_SPODalle") {
                // Clamp pre-fall tremor interval `Int_20 >= 35ms` so Super Speed cheat
                // cannot push `Int_20 = (15 - speed) * 5` negative.
                if let Some(m) = self.actors[a].mind.as_mut() {
                    if let Some(v) = m.vars.get_mut(20) {
                        if v.int() < 35 {
                            *v = Value::Int(35);
                        }
                    }
                }
            }
        }
    }

    /// Prevents `mount_50`'s linear wave controller (`PSY_SequenceMount50_I1`)
    /// from stalling before the courtyard encounter (`148..216, 184..225, 143..208`)
    /// where `AHO_mGenSoundFightMulti_10Sn01` / `13SnE02` play fight music:
    /// 1. `rule[13]` waits on `"PSY_ODA_GenCamera_ShowBossFly".(IsCustomBitSet(33))`,
    ///    which can be missed when `ShowBossFly` ranks #4..#7 in `ODA_Director`'s
    ///    3-nearest-camera query (e.g. near `Ball04`/`Ball07`/`ForceGI`) or skipped
    ///    between `SetBrainComputeFrequency(8)` ticks. Once either TwinBF boss is
    ///    fighting or defeated, advance straight to `rule[5]`.
    /// 2. If Rayman enters the courtyard past `PSY_NIK_mSpoBreakDoor_sorcier`
    ///    (`x > 118, y in 170..260, z > 130`) while `PSY_SequenceMount50_I1` is
    ///    still in a pre-courtyard rule (e.g. player ran past `mongolfiere` after
    ///    smashing the door or skipped an optional early enemy), unhide Wave 1
    ///    (`endword01`, `96`, `dogdick`, `dogdik2`, `Bombarde_01`) via `rule[7]`'s
    ///    exact `macro@lvl:0x47c4b4` masks and advance to `rule[12]` so Waves 2..4
    ///    spawn naturally in order.
    fn guard_mount_50_sequence(&mut self) {
        let Some(seq) = self.find("PSY_SequenceMount50_I1") else { return };
        let Some(main) = self.main_actor else { return };
        let (model_ptr, rule_idx) = {
            let Some(mind) = self.actors[seq].mind.as_ref() else { return };
            let Some(cur_rule) = mind.rule else { return };
            let Some(b) = self.ai.behavior_ref(cur_rule) else { return };
            if b.reflex {
                return;
            }
            (mind.model, b.index)
        };
        let rule_ptr = |idx: usize| -> Option<Ptr> {
            self.ai.model(model_ptr)?.rules.get(idx).map(|r| r.at)
        };
        // 1. Unstick `rule[13]` (waiting for `ShowBossFly` bit 33) if TwinBF bosses
        //    are already awake in combat or defeated (`bit 34`).
        if rule_idx == 13 {
            let t1_dead_or_fighting = self.find("PSY_SET_mTwinBF_I1").is_some_and(|id| {
                let a = &self.actors[id];
                let bit34 = a.custom_bits & (1u64 << 33) != 0;
                let fighting = a.mind.as_ref().and_then(|m| m.rule).and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|b| !b.reflex && matches!(b.index, 1..=7 | 10..=14));
                bit34 || fighting
            });
            let t2_dead = self.find("PSY_SET_mTwinBF_I2").is_some_and(|id| self.actors[id].custom_bits & (1u64 << 33) != 0);
            if t1_dead_or_fighting || t2_dead {
                if let Some(r5) = rule_ptr(5) {
                    if let Some(m) = self.actors[seq].mind.as_mut() {
                        m.rule = Some(r5);
                        m.rule_wait = None;
                    }
                }
                return;
            }
        }
        // 2. Rayman entered the courtyard past `PSY_NIK_mSpoBreakDoor_sorcier`:
        //    ensure Wave 1 courtyard enemies are unhidden so fight music matches live enemies.
        let p = self.actors[main].position();
        if matches!(rule_idx, 6 | 1 | 2 | 3 | 4 | 13 | 14 | 5 | 7)
            && p.x > 118.0
            && p.y > 170.0
            && p.y < 260.0
            && p.z > 130.0
        {
            // Exact `macro@lvl:0x47c4b4` unmask: clear custom bits 17 (`NO_AI`), 14, 16 (`NO_MECHANICS`),
            // and SPO flags 0 (invisible) & 1 (no collide).
            const UNHIDE_CUSTOM_MASK: u64 = (1u64 << 16) | (1u64 << 13) | (1u64 << 15);
            for name in [
                "PSY_YAM_M_CagouSnipeBase_endword01",
                "PSY_YAM_M_CagouSnipeBase_96",
                "PSY_LAU_mCagArtilleur_I1_dogdick",
                "PSY_LAU_mCagArtilleur_dogdik2",
                "PSY_YAM_mBombarde_01",
            ] {
                if let Some(id) = self.find(name) {
                    let a = &mut self.actors[id];
                    a.custom_bits &= !UNHIDE_CUSTOM_MASK;
                    a.spo_flags &= !(Spo::INVISIBLE | (1 << 1));
                }
            }
            if let Some(r12) = rule_ptr(12) {
                if let Some(m) = self.actors[seq].mind.as_mut() {
                    m.rule = Some(r12);
                    m.rule_wait = None;
                }
            }
        }
    }

    /// rising edge when hitting the void) and raises `sk8_skip_prompt_pending`
    /// right after respawn on every 10th failure (10, 20, 30, ...).
    fn track_teensie_highway_fails(&mut self) {
        let Some(tony) = self.tony_hawk_actor else { return };
        let wiping_out = (self.actors[tony].custom_bits & (1u64 << 29)) != 0;
        if wiping_out && !self.prev_sk8_wipeout {
            self.sk8_fails = self.sk8_fails.saturating_add(1);
            if self.sk8_fails > 0 && self.sk8_fails % 10 == 0 {
                self.sk8_wait_respawn = true;
            }
        } else if !wiping_out && self.prev_sk8_wipeout && self.sk8_wait_respawn {
            self.sk8_wait_respawn = false;
            self.sk8_skip_prompt_pending = true;
        }
        self.prev_sk8_wipeout = wiping_out;
    }

    /// Full target/bonus score for the active Teensie Highway (`6000` for `sk8_00`,
    /// `8000` for `sk8_10`, `16000` for `sk8_20`, read from `"global".Int_121`).
    pub fn sk8_full_score(&self) -> i32 {
        let par = self
            .actors
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel"))
            .and_then(|g| g.mind.as_ref())
            .and_then(|m| m.vars.get(121))
            .map(Value::int)
            .unwrap_or(0);
        if par > 0 { par } else { 8000 }
    }

    /// Awards the active Teensie Highway's full score and queues the level's
    /// authentic exit transition (`BEN_Changemap_1` -> `Wood_11` / `Swamp_60` / `Knaar_10`).
    pub fn skip_teensie_highway_with_full_score(&mut self) -> Option<String> {
        let bonus = self.sk8_full_score();
        // Add full highway score to live Gratificator stage score and save totals.
        if let Some(grat) = self
            .actors
            .iter_mut()
            .find(|a| a.model.as_deref() == Some("YAM_GenGratificator") || a.name.starts_with("YAM_GenGratificator"))
        {
            if let Some(mind) = grat.mind.as_mut() {
                if let Some(slot) = mind.vars.get_mut(36) {
                    *slot = Value::Int(slot.int().saturating_add(bonus));
                }
            }
        }
        let mut live_env: Option<usize> = None;
        if let Some(g) = self
            .actors
            .iter_mut()
            .find(|a| a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel"))
        {
            if let Some(mind) = g.mind.as_mut() {
                let env_num = mind.vars.get(123).map_or(0, Value::int);
                if (1..=9).contains(&env_num) {
                    live_env = Some(env_num as usize);
                }
                if let Some(slot) = mind.vars.get_mut(125) {
                    *slot = Value::Int(slot.int().saturating_add(bonus));
                }
            }
        }
        let env_idx = live_env.unwrap_or_else(|| self.game_flow.save.current_env.clamp(1, 9) as usize);
        self.game_flow.save.scores[env_idx] = self.game_flow.save.scores[env_idx].saturating_add(bonus);
        let sum_scores: i32 = self.game_flow.save.scores[1..=9].iter().sum();
        self.game_flow.save.scores[0] = self.game_flow.save.scores[0].saturating_add(bonus).max(sum_scores);
        self.sync_live_progress_to_save();
        self.game_flow.save.dirty = true;

        // Read exit map target directly from `BEN_Changemap_1` (DSG `Text_0`), with fallback.
        let target = self
            .find("BEN_Changemap_1")
            .or_else(|| self.find("ODA_NIN_m_ChangeMap_I1"))
            .and_then(|id| self.actors[id].mind.as_ref())
            .and_then(|m| m.vars.first())
            .and_then(|v| match v {
                Value::Text(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => None,
            })
            .or_else(|| match env_idx {
                1 => Some("Wood_11".to_string()),
                2 => Some("Swamp_60".to_string()),
                4 => Some("Knaar_10".to_string()),
                _ => None,
            })?;
        self.sk8_skip_prompt_pending = false;
        self.sk8_wait_respawn = false;
        self.game_flow.pending_map = Some(target.clone());
        Some(target)
    }

    /// True when the active level is the boat battle stage (`Sea_10` — "The Looming Sea").
    pub fn is_boat_level(&self) -> bool {
        self.actors.iter().any(|a| a.model.as_deref() == Some("Levelsea_10"))
            || self.find("PSY_NIN_m_ChangeMap_To_mount_50").is_some()
    }

    /// Full target score for `Sea_10` ("The Looming Sea", authored as `3600` in
    /// `Levelsea_10.rule[0]` → `"global".Int_121`).
    pub fn sea_10_full_score(&self) -> i32 {
        let par = self
            .actors
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel"))
            .and_then(|g| g.mind.as_ref())
            .and_then(|m| m.vars.get(121))
            .map(Value::int)
            .unwrap_or(0);
        if par > 0 && par < 10_000 { par } else { 3600 }
    }

    /// Skips the boat level (`Sea_10` — "The Looming Sea") with its full score
    /// (`+3,600`), restores Rayman's saved HP from `Levelsea_10` (so the ship's
    /// 100-HP hull bar does not overwrite Rayman's real health), and queues the
    /// authentic exit transition to `mount_50` ("Snowy Slopes").
    pub fn skip_sea_10_with_full_score(&mut self) -> Option<String> {
        if !self.is_boat_level() {
            return None;
        }
        let bonus = self.sea_10_full_score();

        // Restore Rayman's real HP saved in `Levelsea_10` (`Int_42` = current, `Int_43` = max)
        // before syncing save state, matching `Levelsea_10.rule[8]`.
        let saved_hp = self
            .actors
            .iter()
            .find(|a| a.model.as_deref() == Some("Levelsea_10"))
            .and_then(|w| w.mind.as_ref())
            .and_then(|m| {
                let cur = m.vars.get(42).map(Value::int).unwrap_or(0);
                let max = m.vars.get(43).map(Value::int).unwrap_or(0);
                (cur > 0 && max > 0 && max < 100).then_some((cur, max))
            });
        if let Some((cur, max)) = saved_hp {
            if let Some(g) = self
                .actors
                .iter_mut()
                .find(|a| a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel"))
            {
                g.hit_points = cur;
                g.hit_points_max = max;
                if let Some(mind) = g.mind.as_mut() {
                    if let Some(v) = mind.vars.get_mut(59) {
                        *v = Value::Int(cur);
                    }
                    if let Some(v) = mind.vars.get_mut(60) {
                        *v = Value::Int(cur);
                    }
                    if let Some(v) = mind.vars.get_mut(61) {
                        *v = Value::Int(max);
                    }
                }
            }
            self.game_flow.save.scalars.insert("save current life".to_owned(), cur);
            self.game_flow.save.scalars.insert("save max life".to_owned(), max);
        }

        // Add full boat-level score to live Gratificator stage score and save totals.
        if let Some(grat) = self
            .actors
            .iter_mut()
            .find(|a| a.model.as_deref() == Some("YAM_GenGratificator") || a.name.starts_with("YAM_GenGratificator"))
        {
            if let Some(mind) = grat.mind.as_mut() {
                if let Some(slot) = mind.vars.get_mut(36) {
                    *slot = Value::Int(slot.int().saturating_add(bonus));
                }
            }
        }
        let mut live_env: Option<usize> = None;
        if let Some(g) = self
            .actors
            .iter_mut()
            .find(|a| a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel"))
        {
            if let Some(mind) = g.mind.as_mut() {
                let env_num = mind.vars.get(123).map_or(0, Value::int);
                if (1..=9).contains(&env_num) {
                    live_env = Some(env_num as usize);
                }
                if let Some(slot) = mind.vars.get_mut(125) {
                    *slot = Value::Int(slot.int().saturating_add(bonus));
                }
            }
        }
        let env_idx = live_env.unwrap_or(7);
        self.game_flow.save.scores[env_idx] = self.game_flow.save.scores[env_idx].saturating_add(bonus);
        let sum_scores: i32 = self.game_flow.save.scores[1..=9].iter().sum();
        self.game_flow.save.scores[0] = self.game_flow.save.scores[0].saturating_add(bonus).max(sum_scores);
        self.sync_live_progress_to_save();
        self.game_flow.save.dirty = true;

        let target = "mount_50".to_string();
        self.game_flow.pending_map = Some(target.clone());
        Some(target)
    }

    /// Which input actions are validated, from what the player holds, and
    /// where the stick is.
    fn read_input(&mut self, dt: f32) {
        let [x, y] = self.input.stick;
        let force = (x * x + y * y).sqrt().min(1.0) * 100.0;
        let sector = if force < 10.0 {
            0
        } else {
            let ang = (y.atan2(x)).rem_euclid(std::f32::consts::TAU);
            1 + (((ang + std::f32::consts::FRAC_PI_8) / std::f32::consts::FRAC_PI_4) as i32 % 8)
        };
        let mut global = self.input.world_stick * 100.0;
        if self.ladder_mantle_assist > 0.0 {
            self.ladder_mantle_assist = (self.ladder_mantle_assist - dt).max(0.0);
            let mantle_state = self.main_actor.and_then(|m| {
                let a = &self.actors[m];
                let in_jump = !a.motion.on_ground
                    && a.mind
                        .as_ref()
                        .and_then(|mind| mind.rule)
                        .and_then(|r| self.ai.behavior_ref(r))
                        .is_some_and(|b| !b.reflex && matches!(b.index, 2 | 3 | 17 | 18));
                in_jump.then_some((a.position().z, a.speed.z))
            });
            if let (Some((z, vz)), true) = (mantle_state, y > 0.25 && x.abs() < 0.70 && self.ladder_mantle_dir != Vec3::ZERO) {
                if z >= self.ladder_mantle_ledge_z - 0.85 || vz <= 1.0 {
                    // Feet are approaching or above the ledge lip: drive cleanly onto the ledge.
                    global = self.ladder_mantle_dir * force.max(y * 100.0);
                } else {
                    // Still rising below the lip: let Rayman climb vertically past the
                    // climbable wall instead of pinning him against `0x40` and re-grabbing.
                    global = Vec3::ZERO;
                }
            } else {
                self.ladder_mantle_assist = 0.0;
                self.ladder_mantle_dir = Vec3::ZERO;
            }
        }
        self.promote_climb_wall_top_vault();
        self.pad = PadReading { global, horizontal: x * 100.0, vertical: y * 100.0, force, true_force: force, rotation: 0.0, sector };
        self.pad.rotation = self.pad_rotation();
        self.held_before = std::mem::take(&mut self.held_now);
        self.held_now = self.controls.validated(&self.input, &self.input_before, &self.held_before);
        self.input_before = self.input.clone();
        self.sync_global_progression_to_save();
    }

    /// Probes directly ahead and above Rayman while climbing to check if a
    /// genuine walkable top ledge with clear headroom exists within vault reach.
    pub(crate) fn find_climb_top_ledge(&self, pos: Vec3, dir: Vec3) -> Option<f32> {
        use r3_data::level::collision::flags as surface;
        let dir = Vec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        // Check 1.3u and 2.1u forward into the ledge from `pos.z + 4.8` down to `pos.z + 1.2`.
        for dist in [1.35f32, 2.15f32] {
            let xy = Vec3::new(pos.x + dir.x * dist, pos.y + dir.y * dist, 0.0);
            let top = xy + Vec3::Z * (pos.z + 4.8);
            let bot = xy + Vec3::Z * (pos.z + 1.1);
            let Some(hit) = self.collision.ray_where(top, bot, true, |f| {
                f & (surface::NO_COLLISION | surface::WATER) == 0
            }) else {
                continue;
            };
            if hit.normal.z < 0.65 {
                continue;
            }
            let ledge_z = hit.point.z;
            if ledge_z < pos.z + 1.2 || ledge_z > pos.z + 4.2 {
                continue;
            }
            // Confirm clear headroom above the ledge so we never vault into an overhang/wall.
            let head_clear = self
                .collision
                .ray_where(
                    Vec3::new(hit.point.x, hit.point.y, ledge_z + 0.35),
                    Vec3::new(hit.point.x, hit.point.y, ledge_z + 2.1),
                    true,
                    |f| f & (surface::NO_COLLISION | surface::WATER) == 0,
                )
                .is_none();
            if head_clear {
                return Some(ledge_z);
            }
        }
        None
    }

    /// On climbable walls (`rule[48]`, where Ubisoft omitted `0x0080` so
    /// `Boolean_112 == 0`, e.g. `Fact_22`'s rising-lava top wall), reaching the
    /// top while holding UP stalls Rayman dead 2.5u below the walkable floor.
    /// When `find_climb_top_ledge` confirms a walkable floor with clear headroom
    /// right at the top edge and the climbable surface ends above `pos.z + 2.5`,
    /// set `Boolean_112 = 1` so `YLT_RaymanModel`'s native `macro 0x111614`
    /// vaults Rayman smoothly onto the ledge.
    fn promote_climb_wall_top_vault(&mut self) {
        use r3_data::level::collision::flags as surface;
        let Some(main) = self.main_actor else { return };
        if self.input.stick[1] <= 0.45 || self.input.stick[0].abs() >= 0.65 {
            return;
        }
        let a = &self.actors[main];
        let in_rule48 = a
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && b.index == 48);
        if !in_rule48 {
            return;
        }
        let already_set = a.mind.as_ref().and_then(|m| m.vars.get(112)).is_some_and(|v| v.truthy());
        if already_set {
            return;
        }
        let pos = a.position();
        let dir = Vec3::new(a.sighting().x, a.sighting().y, 0.0).normalize_or_zero();
        if dir == Vec3::ZERO {
            return;
        }
        // Only right at the top of the climbable panel (same probe as `macro 0x111604`).
        let probe_from = pos - dir * 2.0 + Vec3::Z * 2.5;
        let probe_to = probe_from + dir * 5.0;
        let climb_continues = self
            .collision
            .ray_where(probe_from, probe_to, true, |f| f & surface::CLIMBABLE_WALL != 0)
            .is_some();
        if !climb_continues && self.find_climb_top_ledge(pos, dir).is_some() {
            if let Some(slot) = self.actors[main].mind.as_mut().and_then(|m| m.vars.get_mut(112)) {
                *slot = Value::Bool(true);
            }
        }
    }

    /// Guard against `Wood_50` `LAU_mMastercagSnipe.rule[17]` leaving `Rayman`
    /// stranded with `NO_AI` (bit 17) when exiting its stomp-finisher sequence
    /// via `rule[7]` (blue switch triggered), `rule[9]`, or `rule[6]` (only
    /// the `rule[14]` taunt branch clears `Boolean_49` and `MainActor` bit 17).
    /// Also stops uncontrolled `state174` drift while `NO_AI` holds Rayman
    /// under Master Kaag's foot and lets Jump-mashing (`Action_Sauter`) count
    /// toward `YLT_RaymanModel.rule[12]`'s `Int_186` squish recovery.
    fn fix_mastercag_squish_recovery(&mut self) {
        let Some(main) = self.main_actor else { return };
        let ray_squished = self.actors[main]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && b.index == 12);
        let Some(mc) = self.actors.iter().position(|a| {
            a.active && a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("LAU_mMastercagSnipe"))
        }) else {
            return;
        };
        let mc_rule = self.actors[mc]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index);
        // Phase-1 active rules outside the 2-hop stomp finisher (`rule[10/17/22]`)
        // and outside Phase-2 cockpit riding (`rule[12/18/19/20/23..27/30/31/33]`).
        let phase1_non_stomp = matches!(mc_rule, Some(2 | 5 | 6 | 7 | 9 | 13 | 14 | 16 | 21 | 28 | 29));
        if phase1_non_stomp {
            if let Some(mind) = self.actors[mc].mind.as_mut() {
                if mind.vars.get(49).is_some_and(Value::truthy) {
                    mind.vars[49] = Value::Bool(false);
                }
            }
            if ray_squished && (self.actors[main].custom_bits & custom_bits::NO_AI != 0) {
                self.actors[main].custom_bits &= !custom_bits::NO_AI;
            }
        }
        // While Master Kaag legitimately holds `NO_AI` on squished Rayman during
        // `rule[10/17/22]`, prevent `state174` animation root motion from blindly
        // gliding Rayman away without steering and count Jump taps (`Int_186`) so
        // recovery triggers promptly once the stomp finishes.
        if ray_squished && (self.actors[main].custom_bits & custom_bits::NO_AI != 0) {
            self.actors[main].speed.x = 0.0;
            self.actors[main].speed.y = 0.0;
            if let Some(anim) = &mut self.actors[main].motion.animated {
                anim.x = 0.0;
                anim.y = 0.0;
            }
            let jump_tapped = self.controls.find("Action_Sauter").is_some_and(|p| {
                self.held_now.contains(&p) && !self.held_before.contains(&p)
            });
            if jump_tapped {
                if let Some(mind) = self.actors[main].mind.as_mut() {
                    if let Some(slot) = mind.vars.get_mut(186) {
                        *slot = Value::Int(slot.int() + 1);
                    }
                }
            }
        }
    }

    /// Keep `Wood_50`'s Master Kaag contraption (`LAU_mMastercagSnipe`) feet
    /// flush on the arena floor instead of clipping through it.
    ///
    /// Two mechanisms otherwise push its boots underground:
    /// 1. Walk states (`state12/15/16/26`, `mech = 0x2825`) enable `GRAVITY`
    ///    while `macro@lvl:0x151dfc` moves ZDM `sphere[0]` up with `Module(0x5)`
    ///    (`+5.6u` when Foot 1 lifts!). Since `dynamics::Move` only resolves
    ///    `body.spheres[0]`, gravity drops the contraption into the floor while
    ///    Foot 2 is planted, and even with both feet down `sphere[0].z - radius`
    ///    sits `0.29u` above the boot soles.
    /// 2. The arena floor rises up to `0.8u` around its perimeter relative to
    ///    center `Float_134`, while non-gravity states pin root Z to `Float_134`.
    fn ground_mastercag_feet(&mut self, dt: f32) {
        const BOOT_SOLE_BELOW_ANKLE: f32 = 2.05;
        let Some(mc) = self.actors.iter().position(|a| {
            a.active
                && a.cine_anim.is_none()
                && a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("LAU_mMastercagSnipe"))
        }) else {
            return;
        };
        let mc_rule = self.actors[mc]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index);
        // Skip intro/defeat/flight cutscenes where the contraption is lifted or falling.
        if matches!(mc_rule, Some(0..=4 | 11 | 12 | 15 | 25 | 26 | 33 | 34)) {
            return;
        }
        let root_z = self.actors[mc].position().z;
        let arena_ref_z = self.actors[mc]
            .mind
            .as_ref()
            .and_then(|m| m.vars.get(134))
            .map(Value::float)
            .filter(|z| z.is_finite() && *z < -0.5)
            .unwrap_or(-3.2);
        let foot5 = self.channel_transform(mc, 5).map(|m| m.w_axis.truncate());
        let foot6 = self.channel_transform(mc, 6).map(|m| m.w_axis.truncate());
        let mut max_penetration = 0.0f32;
        let mut min_clearance = f32::INFINITY;
        let mut probed = false;
        for foot in [foot5, foot6].into_iter().flatten() {
            let sole_z = foot.z - BOOT_SOLE_BELOW_ANKLE;
            // Probe ONLY static level terrain (never moving actor colliders
            // such as `Mastercag`'s own `Perso_4`/`Perso_5` foot meshes, which
            // otherwise create a self-lifting feedback loop into the sky!).
            let probe_top = arena_ref_z + 1.8;
            let probe_bot = arena_ref_z - 2.0;
            if let Some(hit) = self.collision.ray_static_where(
                Vec3::new(foot.x, foot.y, probe_top),
                Vec3::new(foot.x, foot.y, probe_bot),
                true,
                |f| f & (r3_data::level::collision::flags::NO_COLLISION | r3_data::level::collision::flags::WATER) == 0,
            ) {
                if hit.normal.z > 0.70 && hit.point.z <= arena_ref_z + 1.25 && hit.point.z >= arena_ref_z - 1.5 {
                    probed = true;
                    let pen = hit.point.z - sole_z;
                    if pen > max_penetration {
                        max_penetration = pen;
                    }
                    min_clearance = min_clearance.min(sole_z - hit.point.z);
                }
            }
        }
        if !probed {
            return;
        }
        if max_penetration > 0.002 {
            // Never lift root higher than `arena_ref_z + 1.35` from grounding.
            let target_z = (root_z + max_penetration).min(arena_ref_z + 1.35);
            if target_z > root_z {
                self.actors[mc].transform.w_axis.z = target_z;
            }
            if self.actors[mc].speed.z < 0.0 {
                self.actors[mc].speed.z = 0.0;
            }
            self.actors[mc].motion.on_ground = true;
        } else if min_clearance > 0.03
            && !matches!(mc_rule, Some(9 | 10 | 22 | 24))
            && self.actors[mc].speed.z <= 0.05
        {
            // Gently settle back onto lower terrain (e.g. stepping down from an
            // outer dirt rise back to the central hatch) without snapping jumps.
            let drop = min_clearance.min(10.0 * dt);
            self.actors[mc].transform.w_axis.z -= drop;
        }
    }

    /// Persist cage-freed counts and completed 6-cage max-HP extensions from
    /// `"global"` (`GlobalActorModel`) immediately into `self.game_flow.save`
    /// so players keep extended lifebars even if they quit or switch maps
    /// before reaching a level-exit autosave trigger.
    fn sync_global_progression_to_save(&mut self) {
        let Some(g) = self.actors.iter().find(|a| {
            a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel")
        }) else {
            return;
        };
        let Some(mind) = &g.mind else { return };
        // Wait until `GlobalActorModel.rule[0]` has finished loading the save.
        if !mind.vars.get(126).is_some_and(Value::truthy) {
            return;
        }
        let g_hp = mind.vars.get(60).map_or(0, Value::int);
        let g_max = mind.vars.get(61).map_or(0, Value::int);
        let saved_max = self.game_flow.save.scalars.get("save max life").copied().unwrap_or(0);
        if saved_max > 0 && g_max > saved_max {
            self.game_flow.save.scalars.insert("save max life".to_owned(), g_max);
            self.game_flow.save.scalars.insert("save current life".to_owned(), g_hp.max(g_max));
            self.game_flow.save.dirty = true;
        }
        let g_cages_total = mind.vars.get(129).map_or(0, Value::int);
        if g_cages_total > self.game_flow.save.cages[0] {
            self.game_flow.save.cages[0] = g_cages_total;
            let env_idx = mind.vars.get(124).map_or(0, Value::int);
            let g_cages_env = mind.vars.get(128).map_or(0, Value::int);
            if let Ok(ei) = usize::try_from(env_idx) {
                if ei > 0 && ei < self.game_flow.save.cages.len() && g_cages_env > self.game_flow.save.cages[ei] {
                    self.game_flow.save.cages[ei] = g_cages_env;
                }
            }
            if let Some(Value::Array(arr)) = mind.vars.get(46) {
                let words: Vec<i32> = arr.iter().map(Value::int).collect();
                self.game_flow.save.arrays.insert("global save".to_owned(), words);
            }
            self.game_flow.save.dirty = true;
        }
    }

    /// True while Rayman is gliding with his helicopter hair (`YLT_RaymanModel.rule[4]`,
    /// `UByte_0 == 23`) or flying with the Throttle Copter suit (`rule[30]` / `rule[47]`,
    /// `UByte_0 == 24`). Used to drive height-capped downdraft ripples on water below him.
    pub fn is_player_helicoptering(&self) -> bool {
        let Some(id) = self.main_actor else { return false };
        let actor = &self.actors[id];
        if !actor.active {
            return false;
        }
        let Some(mind) = actor.mind.as_ref() else { return false };
        if mind
            .rule
            .and_then(|r| self.ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 4 | 30 | 47))
        {
            return true;
        }
        matches!(mind.vars.first().map(Value::int), Some(23 | 24))
    }

    pub(crate) fn is_player_actor(&self, a: ActorId) -> bool {
        self.main_actor == Some(a)
            || self.actors[a].name.eq_ignore_ascii_case("Rayman")
            || self.actors[a].family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("Rayman"))
    }

    /// True when `a` is an attack originating from the player (Rayman's melee
    /// kick, `YAM_Poing` fists/rockets, bit-52 player projectiles/weapons,
    /// player-generated objects, or player-driven vehicles like RayKart/stomper).
    pub(crate) fn is_player_attack_source(&self, a: ActorId) -> bool {
        if self.is_player_actor(a) {
            return true;
        }
        let act = &self.actors[a];
        if act.custom_bits & (1u64 << 51) != 0 {
            return true;
        }
        if act.generated_by.is_some_and(|g| self.is_player_actor(g)) {
            return true;
        }
        act.model.as_deref().is_some_and(|m| {
            m.eq_ignore_ascii_case("YAM_Poing")
                || m.eq_ignore_ascii_case("Mic_mRayKart")
                || m.eq_ignore_ascii_case("MIC_mMaitreCag")
        })
    }

    pub(crate) fn is_player_or_global(&self, a: ActorId) -> bool {
        self.is_player_actor(a)
            || self.actors[a].name.eq_ignore_ascii_case("global")
            || self.actors[a].model.as_deref() == Some("GlobalActorModel")
    }

    pub(crate) fn is_system_actor(&self, a: ActorId) -> bool {
        let act = &self.actors[a];
        act.name.eq_ignore_ascii_case("StdCamer")
            || act.name.eq_ignore_ascii_case("ODA_Director")
            || act.name.eq_ignore_ascii_case("World")
            || act.model.as_deref() == Some("YAM_GenGratificator")
            || act.name.starts_with("YAM_GenGratificator")
    }

    pub(crate) fn find_global(&self) -> Option<ActorId> {
        self.actors.iter().position(|a| {
            a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel")
        })
    }

    /// Active Laser-Washing Powder suit (`0..=4`), or `None` when wearing normal clothes.
    pub fn active_suit(&self) -> Option<u8> {
        let g = self.find_global()?;
        let mind = self.actors[g].mind.as_ref()?;
        let kind = mind.vars.first().map_or(5, Value::int);
        let dur = mind.vars.get(2).map_or(-1, Value::int);
        if (0..=4).contains(&kind) && dur > 0 {
            Some(kind as u8)
        } else {
            None
        }
    }

    /// Equips a Laser-Washing Powder suit (`0` Heavy Metal Fist, `1` Throttle Copter,
    /// `2` LockJaw, `3` Shock Rocket, `4` Vortex) or clears it (`None`).
    /// `YLT_RaymanModel`'s reflex watches `global.Int_0 != Int_2` and automatically
    /// switches Rayman's visual costume, gear, and capabilities on the next tick.
    pub fn equip_suit(&mut self, kind: Option<u8>) {
        let ray_z = self.main_actor.map_or(0.0, |m| self.actors[m].position().z);
        let Some(g) = self.find_global() else { return };
        let Some(mind) = self.actors[g].mind.as_mut() else { return };
        if mind.vars.len() < 3 {
            return;
        }
        match kind.filter(|&k| k <= 4) {
            Some(k) => {
                let dur_ms = match k {
                    0 => 24_000, // Heavy Metal Fist
                    1 => 3_000,  // Throttle Copter
                    2 => 48_000, // LockJaw
                    3 => 15_000, // Shock Rocket
                    _ => 12_000, // Vortex
                };
                mind.vars[0] = Value::Int(k as i32);
                mind.vars[1] = Value::Int(self.clock.time_ms as i32);
                mind.vars[2] = Value::Int(dur_ms);
                if k == 3 {
                    // Populate Shock Rocket altitude cap (`global.Float_3`) and
                    // explosion camera hold duration (`global.Int_4`) matching
                    // `YAM_mPowerz.rule[4]` so cheat-equipped rockets climb freely.
                    if let Some(v) = mind.vars.get_mut(3) {
                        *v = Value::Float(ray_z + 45.0);
                    }
                    if let Some(v) = mind.vars.get_mut(4) {
                        *v = Value::Int(1000);
                    }
                }
            }
            None => {
                mind.vars[0] = Value::Int(5);
                mind.vars[2] = Value::Int(-1);
            }
        }
    }

    /// Assists active Shock Rockets (`YAM_Poing` with `Boolean_3 == true`):
    /// 1. Boosts forward flight speed (`1.85x`) while Shoot (Left Click / PS5 Square /
    ///    Xbox X, CPA pad button 15) is held in flight (`rule[4]`).
    /// 2. Fixes `YAM_Poing.rule[4]`'s homing aim onto recessed wall/ceiling switches
    ///    (`MAT_Gen_Switch_Mural`, e.g. `menu_20`'s angled ceiling shaft) where the
    ///    script transforms `GetCenterZDEType(Perso_21, 1)` by the rocket's own
    ///    pitched matrix instead of the switch's matrix, bending rockets into the
    ///    upper shaft wall.
    /// 3. Delivers the Shock Rocket impact hit onto any nearby un-triggered
    ///    `MAT_Gen_Switch_Mural` when a rocket strikes the switch's SPO or
    ///    detonates right beside it (`rule[4]` / `rule[10]`).
    fn assist_shock_rocket(&mut self) {
        let Some(rid) = self.shock_rocket_actor() else {
            self.shock_rocket_boost_armed = false;
            return;
        };
        let rule_idx = self.actors[rid]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index);
        let shoot_held = self.input.pad_buttons.contains(&15) || self.input.mouse_buttons.contains(&0);

        if rule_idx != Some(4) {
            self.shock_rocket_boost_armed = false;
            self.actors[rid].motion.overrides.speed_max = None;
        }

        // 1. Flight boost on Left Click / Square (PS5) / X (Xbox) during `YAM_Poing.rule[4]`.
        if rule_idx == Some(4) {
            if !shoot_held {
                self.shock_rocket_boost_armed = true;
            }
            let launch_ms = self.actors[rid]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(17))
                .map_or(0, Value::int)
                .max(0) as u32;
            let elapsed_ms = self.clock.time_ms.saturating_sub(launch_ms);
            if shoot_held && (self.shock_rocket_boost_armed || elapsed_ms >= 160) {
                const BOOST_MULT: f32 = 1.85;
                for axis in &mut self.actors[rid].motion.imposed.axes {
                    if let Some(v) = axis.as_mut() {
                        *v *= BOOST_MULT;
                    }
                }
                self.actors[rid].motion.overrides.speed_max = Some(Vec3::splat(40.0));
            } else {
                self.actors[rid].motion.overrides.speed_max = None;
            }

            // 2. Correct `MAT_Gen_Switch_Mural` homing vector to target the switch's
            //    world-space ZDE center instead of rotating by the rocket's own pitch.
            let target_id = self.actors[rid]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(21))
                .and_then(|v| v.ptr())
                .and_then(|p| self.actor_of(p));
            if let Some(sw_id) = target_id {
                if self.actors[sw_id]
                    .model
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("MAT_Gen_Switch_Mural"))
                {
                    let sw_pos = self.actors[sw_id].position();
                    let local_center = self.actors[sw_id]
                        .zones
                        .as_ref()
                        .and_then(|z| {
                            z.on(r3_data::level::collision::ZoneKind::Zde)
                                .flat_map(|(_, shapes)| shapes.iter())
                                .next()
                                .map(|s| s.centre() * self.actors[sw_id].scale)
                        })
                        .unwrap_or(Vec3::ZERO);
                    let world_target = sw_pos + self.actors[sw_id].rotation() * local_center;
                    let rocket_pos = self.actors[rid].position();
                    let to_target = world_target - rocket_pos;
                    if to_target.length_squared() > 1e-4 {
                        let dir = to_target.normalize();
                        self.actors[rid].transform = crate::spatial::facing(&self.actors[rid].transform, dir, false);
                        let speed = self.actors[rid]
                            .motion
                            .imposed
                            .apply(Vec3::ZERO, self.actors[rid].rotation())
                            .length()
                            .max(15.0);
                        self.actors[rid].motion.imposed = crate::dynamics::Request::world(dir * speed);
                    }
                }
            }
        }

        // 3. Blast/SPO impact hit delivery onto `MAT_Gen_Switch_Mural` switches
        //    when a flying/exploding rocket hits the switch panel SPO or detonates
        //    within splash range (handles narrow angled shafts like `menu_20`).
        let impacted = rule_idx == Some(10) || !self.actors[rid].motion.report.nothing();
        let in_flight_or_impact = matches!(rule_idx, Some(4 | 10));
        if in_flight_or_impact && impacted {
            let rpos = self.actors[rid].position();
            let hit_spos: [Option<Ptr>; 3] = [
                self.actors[rid].motion.report.wall.and_then(|t| t.mover.map(|i| self.spos[i].at).or(t.spo)),
                self.actors[rid].motion.report.ceiling.and_then(|t| t.mover.map(|i| self.spos[i].at).or(t.spo)),
                self.actors[rid].motion.report.ground.and_then(|t| t.mover.map(|i| self.spos[i].at).or(t.spo)),
            ];
            let mut best_sw: Option<(ActorId, f32)> = None;
            for sw_id in 0..self.actors.len() {
                let sw = &self.actors[sw_id];
                if !sw.active || sw.template {
                    continue;
                }
                if !sw.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("MAT_Gen_Switch_Mural")) {
                    continue;
                }
                // Already triggered (`bit 33`) or no longer a target (`extended bit 13` = bit 45).
                if sw.custom_bits & (1u64 << 32) != 0 || sw.custom_bits & (1u64 << 45) == 0 {
                    continue;
                }
                let sw_spo1 = sw.mind.as_ref().and_then(|m| m.vars.get(1)).and_then(|v| v.ptr());
                let direct_spo_hit = sw_spo1.is_some() && hit_spos.contains(&sw_spo1);
                let local_center = sw
                    .zones
                    .as_ref()
                    .and_then(|z| {
                        z.on(r3_data::level::collision::ZoneKind::Zde)
                            .flat_map(|(_, shapes)| shapes.iter())
                            .next()
                            .map(|s| s.centre() * sw.scale)
                    })
                    .unwrap_or(Vec3::ZERO);
                let world_center = sw.position() + sw.rotation() * local_center;
                let dist = rpos.distance(world_center).min(rpos.distance(sw.position()));
                if (direct_spo_hit || dist <= 3.2) && best_sw.is_none_or(|(_, bd)| dist < bd) {
                    best_sw = Some((sw_id, dist));
                }
            }
            if let Some((sw_id, _)) = best_sw {
                // Deliver the exact Shock Rocket hit collider (`YAM_Poing.rule[4]` script 1).
                self.actors[sw_id].custom_bits &= !custom_bits::NO_AI;
                self.actors[sw_id].last_collider_from_player = true;
                self.actors[sw_id].collider = Some(crate::Collider {
                    hit: true,
                    priority: 250,
                    kind: 0,
                    reals: [32.0, 255.0, 0.0, 0.0],
                    vectors: [Vec3::ZERO; 4],
                    actors: [Some(rid), None, None, None],
                });
            }
        }
    }

    /// Improves LockJaw electrocution ergonomics (`YAM_Poing.rule[8]`) and
    /// Reflux's Awakening (`Tower_40`) boss combat & lightning effects:
    /// 1. Extends LockJaw reach (`Float_36`) to 26.5u when targeting giant
    ///    `YAM_mRefBlob` (whose shield extends 6u in front of Reflux's center).
    /// Intercepts `ODA_Director`'s legacy `Boolean_108` / collider `kind == 2`
    /// earthquake shake (`macro@fix:0x157580` -> `0x157578`) and replaces it
    /// with a smooth, non-destructive view-time micro-shake (`CameraState::shake_*`)
    /// so boss ground slams (`Tower_40` Phase 2 `rule[18]`, Phase 3 `rule[25]`,
    /// etc.) never fling `StdCamer` upward or lock it out of place.
    fn intercept_director_shake(&mut self) {
        let Some(dir_id) = self.find("ODA_Director") else {
            return;
        };
        let mut trigger: Option<(f32, f32)> = None;
        if let Some(col) = self.actors[dir_id].collider.as_ref() {
            if col.hit && col.kind == 2 {
                let amp = col.reals[0].abs().max(20.0);
                let dur_ms = col.reals[1].abs().max(400.0);
                trigger = Some((amp, dur_ms));
                self.actors[dir_id].collider = None;
            }
        }
        if let Some(mind) = self.actors[dir_id].mind.as_mut() {
            let active = mind.vars.get(108).is_some_and(Value::truthy);
            let f106 = mind.vars.get(106).map_or(0.0, Value::float);
            let f107 = mind.vars.get(107).map_or(0.0, Value::float);
            if active || f106.abs() > 0.01 {
                if trigger.is_none() {
                    trigger = Some((f106.abs().max(20.0), f107.abs().max(500.0)));
                }
                if let Some(v) = mind.vars.get_mut(108) {
                    *v = Value::Bool(false);
                }
                if let Some(v) = mind.vars.get_mut(106) {
                    *v = Value::Float(0.0);
                }
                if let Some(v) = mind.vars.get_mut(107) {
                    *v = Value::Float(0.0);
                }
            }
        }
        if let Some((amp, dur_ms)) = trigger {
            let trauma = (amp / 55.0).clamp(0.32, 0.85);
            let duration = (dur_ms * 0.00055).clamp(0.35, 0.68);
            self.trigger_camera_shake(trauma, duration);
        }
    }

    /// 2. Delivers an immediate initial shock + lightning flash on latching in
    ///    `YAM_Poing.rule[8]`, and pulses continuous electric shocks every 220ms
    ///    while holding Shoot (in addition to native tap-to-shock).
    /// 3. Makes One-Hit Kill cheat shatter `YAM_mRefBlob` in 1 shock (`Int_11 = 0`)
    ///    and finish `YAM_mRefluxTow40` Phase 1/2 in 1 Heavy Metal Fist hit.
    /// 4. Emits crackling 3D ground lightning crawlers (`Int_0 == 1`), sky-strike
    ///    floor telegraph rings (`Int_0 == 2`), Phase 1 blue/red suit beacons,
    ///    Phase 1->2 cutscene safeguards, Phase 2 jump dodge forgiveness, and
    ///    Phase 3 continuous mega-beam / barrier / dissolve crystal embers.
    fn assist_lockjaw_and_reflux(&mut self) {
        self.effects.suit_beacons.clear();
        self.effects.arcane_dissolve_stage = 0.0;
        let now = self.clock.time_ms as i32;
        let holding_shoot = self.input.pad_buttons.contains(&15);
        let has_lockjaw = self
            .find_global()
            .and_then(|g| self.actors[g].mind.as_ref())
            .and_then(|m| m.vars.first())
            .is_some_and(|v| v.int() == 2);

        // 1 & 2. LockJaw (`YAM_Poing`) flight range & hold/initial shock in `rule[8]`.
        if has_lockjaw {
            let mut shocks: Vec<(ActorId, ActorId, bool)> = Vec::new();
            for a in 0..self.actors.len() {
                if !self.actors[a].active || self.actors[a].template {
                    continue;
                }
                if self.actors[a].model.as_deref() != Some("YAM_Poing") {
                    continue;
                }
                let rule_idx = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                if rule_idx == Some(1) {
                    // Flying LockJaw: give enough reach to hit `YAM_mRefBlob`'s shield from 26u.
                    let targeting_blob = self.actors[a].mind.as_ref().is_some_and(|m| {
                        [15usize, 16].into_iter().any(|slot| {
                            m.vars
                                .get(slot)
                                .and_then(|v| v.ptr())
                                .and_then(|p| self.actor_of(p))
                                .is_some_and(|tid| {
                                    self.actors[tid]
                                        .model
                                        .as_deref()
                                        .is_some_and(|md| md.eq_ignore_ascii_case("YAM_mRefBlob"))
                                })
                        })
                    });
                    if targeting_blob {
                        if let Some(mind) = self.actors[a].mind.as_mut() {
                            // `Float_36` accumulates distance travelled and aborts at `> 19.5`.
                            // Starting at `-7.0` extends reach to `26.5u` to match giant Reflux.
                            if mind.turns <= 2 {
                                if let Some(v) = mind.vars.get_mut(36) {
                                    if v.float() >= 0.0 && v.float() < 4.0 {
                                        *v = Value::Float(-7.0);
                                    }
                                }
                            }
                        }
                    }
                } else if rule_idx == Some(8) {
                    // Latched LockJaw (`rule[8]`): trigger an immediate shock + lightning
                    // on entry, and pulse shocks every 220ms while holding Shoot.
                    let (target_ptr, shocking, last_shock, left_hand) = {
                        let Some(mind) = self.actors[a].mind.as_ref() else { continue };
                        let tp = mind.vars.get(21).and_then(|v| v.ptr());
                        let sh = mind.vars.get(8).is_some_and(Value::truthy);
                        let t18 = mind.vars.get(18).map_or(0, Value::int);
                        let lh = mind.vars.get(5).is_some_and(Value::truthy);
                        (tp, sh, t18, lh)
                    };
                    let Some(target) = target_ptr.and_then(|p| self.actor_of(p)) else {
                        continue;
                    };
                    if !self.actors[target].active {
                        continue;
                    }
                    let elapsed = now.saturating_sub(last_shock);
                    let just_latched = !shocking && elapsed <= 45;
                    let hold_pulse = holding_shoot && elapsed >= 220;
                    if just_latched || hold_pulse {
                        if let Some(mind) = self.actors[a].mind.as_mut() {
                            if let Some(v) = mind.vars.get_mut(8) {
                                *v = Value::Bool(true);
                            }
                            if let Some(v) = mind.vars.get_mut(18) {
                                *v = Value::Int(now);
                            }
                        }
                        shocks.push((a, target, left_hand));
                    }
                }
            }
            for (poing_id, target_id, left_hand) in shocks {
                // Deliver the exact `YAM_Poing.rule[8]` electric shock collider.
                self.actors[target_id].last_collider_from_player = true;
                self.actors[target_id].collider = Some(crate::Collider {
                    hit: true,
                    priority: 250,
                    kind: 0,
                    reals: [0.0, 4.0, 0.0, 0.0],
                    vectors: [Vec3::ZERO, Vec3::NEG_X, Vec3::ZERO, Vec3::ZERO],
                    actors: [Some(poing_id), None, None, None],
                });
                if let Some(main) = self.main_actor {
                    let start = self.actors[main].position() + Vec3::Z * 1.4;
                    let end = self.actors[poing_id].position();
                    self.effects.emit_lockjaw_lightning(start, end, left_hand);
                }
            }
        }

        // 3. One-Hit Kill support for `Tower_40` Reflux shield (`YAM_mRefBlob`),
        //    which decrements `Int_11` by 1 per LockJaw shock ignoring collider damage.
        if self.cheats.one_hit_kill {
            for a in 0..self.actors.len() {
                if !self.actors[a].active || self.actors[a].template {
                    continue;
                }
                if self.actors[a]
                    .model
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("YAM_mRefBlob"))
                {
                    if let Some(mind) = self.actors[a].mind.as_mut() {
                        let max_hp = mind.vars.get(2).map_or(18, Value::int);
                        if let Some(v) = mind.vars.get_mut(11) {
                            let cur = v.int();
                            if cur > 0 && cur < max_hp {
                                // `YAM_mRefBlob.macro@0x3a6b58` checks `Int_11 == 0` exactly.
                                *v = Value::Int(0);
                            }
                        }
                    }
                }
            }
        }

        // 4. Emit vivid 3D volumetric lightning tendrils & telegraphs for active
        //    Reflux lightning projectiles (`ALW_mRefluxProj_I1` in `Tower_40`).
        for a in 0..self.actors.len() {
            if !self.actors[a].active || self.actors[a].template {
                continue;
            }
            if !self.actors[a]
                .model
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case("YAM_mRefluxProj"))
            {
                continue;
            }
            let (kind, rule_idx) = {
                let Some(mind) = self.actors[a].mind.as_ref() else { continue };
                let k = mind.vars.first().map_or(0, Value::int);
                let ri = mind
                    .rule
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                (k, ri)
            };
            let pos = self.actors[a].position();
            if kind == 1 && matches!(rule_idx, Some(1 | 2)) {
                let sight = self.actors[a].sighting();
                self.effects.emit_reflux_ground_crawler(pos, sight);
            } else if kind == 2 && rule_idx == Some(4) {
                self.effects.emit_reflux_strike_telegraph(pos);
            }
        }

        // 5. `Tower_40` Reflux (`YAM_mRefluxTow40`):
        //    - Phase 1 ONLY non-text diegetic suit beacons (blue cans while shield up,
        //      red cans while shield down).
        //    - Phase 1->2 cutscene safeguard (`YAM_mRay_Cine_I1` stays active & animating).
        //    - Phase 2 ground punch (`rule[18]`) jump-dodge forgiveness.
        //    - Phase 3 continuous 27.5u electric barrier (`rule[24]`), continuous
        //      50u Leptys mega-beam + charge vortex (`rule[25]`), and disappearing
        //      block crystal-dissolve stage + rising amethyst embers (`rule[28/21/22]`).
        let reflux_id = self.actors.iter().position(|a| {
            a.active
                && !a.template
                && a.model
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("YAM_mRefluxTow40"))
        });
        if let Some(rid) = reflux_id {
            let rule_idx = self.actors[rid]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| self.ai.behavior_ref(r))
                .filter(|b| !b.reflex)
                .map(|b| b.index);
            let reflux_pos = self.actors[rid].position();

            // 5a. Phase 1 ONLY diegetic suit beacon glows (ZERO text!).
            if !self.cinemascope && matches!(rule_idx, Some(1 | 4 | 12 | 13)) {
                let shield_down = rule_idx == Some(4);
                let (names, color, intensity): (&[&str], [f32; 3], f32) = if shield_down {
                    (
                        &["OLI_PowerCan_Phase1_1", "OLI_PowerCan_Phase1_2", "YAM_PowerCan_Phase1_3", "YAM_PowerCan_Phase1_4"],
                        [1.0, 0.24, 0.08],
                        1.15,
                    )
                } else {
                    (
                        &["OLI_GrapCan_Phase1_1", "OLI_GrapCan_Phase1_2", "YAM_GrapCan_Phase1_3", "YAM_GrapCan_Phase1_4"],
                        [0.16, 0.72, 1.0],
                        1.05,
                    )
                };
                for (i, &name) in names.iter().enumerate() {
                    if let Some(cid) = self.find(name) {
                        let ca = &self.actors[cid];
                        if ca.active && ca.visible() {
                            self.effects.suit_beacons.push(crate::SuitBeacon {
                                position: ca.position(),
                                color,
                                intensity,
                                seed: (i as f32) * 1.73 + if shield_down { 9.1 } else { 2.3 },
                            });
                        }
                    }
                }
            }

            // 5b. Phase 1->2 cutscene reliability (`rule[6] -> rule[31] -> rule[32] -> rule[33] -> rule[5]`):
            // Ensure Reflux and `YAM_mRay_Cine_I1` keep animating cleanly at 1.0x rate and never stall.
            if matches!(rule_idx, Some(6 | 30 | 31 | 32 | 33 | 29)) {
                if self.actors[rid].anim_rate <= 0.05 {
                    self.actors[rid].anim_rate = 1.0;
                }
                if matches!(rule_idx, Some(31 | 32 | 33 | 29)) {
                    if let Some(rc) = self.find("YAM_mRay_Cine_I1") {
                        self.actors[rc].active = true;
                        self.actors[rc].custom_bits &= !custom_bits::NO_ANIM;
                        if self.actors[rc].anim_rate <= 0.05 {
                            self.actors[rc].anim_rate = 1.0;
                        }
                    }
                }
            } else if matches!(rule_idx, Some(1 | 5 | 15 | 16)) {
                // Once Reflux is firmly back in active gameplay, prevent leaked `Int_190 > 0`
                // from keeping cinemascope bars stuck on.
                let turns = self.actors[rid].mind.as_ref().map_or(0, |m| m.turns);
                if turns > 6 && self.cinemascope {
                    if let Some(dir_id) = self.find("ODA_Director") {
                        if let Some(mind) = self.actors[dir_id].mind.as_mut() {
                            if let Some(v) = mind.vars.get_mut(190) {
                                if v.int() > 0 {
                                    *v = Value::Int(0);
                                }
                            }
                        }
                    }
                    self.cinemascope = false;
                }
            }

            // 5c. Phase 2 ground punch (`rule[18]`) jump-dodge forgiveness:
            // When Rayman is clearly airborne (jumping over the shockwave), make sure `Int_53 >= 105`
            // so the script reliably registers the dodge instead of flinging Rayman anyway.
            if rule_idx == Some(18) {
                if let Some(main_id) = self.main_actor {
                    let ray = &self.actors[main_id];
                    if !ray.motion.on_ground && ray.speed.z > 0.75 {
                        if let Some(mind) = self.actors[rid].mind.as_mut() {
                            if let Some(v) = mind.vars.get_mut(53) {
                                if v.int() < 105 {
                                    *v = Value::Int(105);
                                }
                            }
                        }
                    }
                }
            }

            // 5d. Phase 3 giant 27.5u electric dome barrier (`rule[24]`): keep crackling
            // continuously for the full 9 seconds instead of flashing once at launch.
            if rule_idx == Some(24) {
                self.effects.emit_reflux_barrier_dome(reflux_pos + Vec3::Z * 30.0, 27.5, None);
            }

            // 5e. Phase 3 sweeping 50u Leptys Mega-Beam (`rule[25]`):
            // `rule[25].script[1]` only calls `LaunchAGO(10032)` ONCE on `UserEvent_IsSet(0)`,
            // while `script[2]` damages Rayman continuously while `Boolean_82 == true`.
            // Continuously render the charging vortex (`!Boolean_82`) and the full live
            // sweeping beam (`Boolean_82`) every tick!
            if rule_idx == Some(25) {
                let (beam_on, vec79, beam_len) = self.actors[rid]
                    .mind
                    .as_ref()
                    .map(|m| {
                        let b82 = m.vars.get(82).is_some_and(Value::truthy);
                        let v79 = m.vars.get(79).map_or(Vec3::ZERO, Value::vector);
                        let f83 = m.vars.get(83).map_or(0.0, Value::float);
                        (b82, v79, f83)
                    })
                    .unwrap_or((false, Vec3::ZERO, 0.0));
                if !beam_on {
                    let scepter = self
                        .channel_transform(rid, 0x1f)
                        .map(|m| m.w_axis.truncate() + Vec3::Z * 2.0)
                        .unwrap_or_else(|| reflux_pos + Vec3::Z * 26.0);
                    self.effects.emit_volumetric_fx(
                        scepter,
                        Vec3::ZERO,
                        2.6,
                        2.8,
                        crate::VolumetricFxKind::LeptysArcane,
                        0.18,
                        3.5,
                    );
                    self.effects.emit_reflux_strike_telegraph(scepter);
                } else {
                    let start = if vec79.length_squared() > 1.0 {
                        vec79 + Vec3::Z * 3.0
                    } else {
                        self.channel_transform(rid, 0x11)
                            .map(|m| m.w_axis.truncate() + Vec3::Z * 6.0)
                            .unwrap_or_else(|| reflux_pos + Vec3::Z * 28.0)
                    };
                    let sight_raw = self.actors[rid].sighting();
                    let sight_xy = Vec3::new(sight_raw.x, sight_raw.y, 0.0).normalize_or(Vec3::Y);
                    let len = beam_len.clamp(14.0, 56.0);
                    self.effects.launch(10032, start, sight_xy * len, None, 2.8);
                    let tip = start + sight_xy * len;
                    self.effects.emit_volumetric_fx(
                        start,
                        Vec3::ZERO,
                        2.3,
                        2.3,
                        crate::VolumetricFxKind::LeptysArcane,
                        0.12,
                        4.0,
                    );
                    self.effects.emit_volumetric_fx(
                        tip,
                        Vec3::ZERO,
                        2.1,
                        2.1,
                        crate::VolumetricFxKind::CyanPlasma,
                        0.12,
                        4.0,
                    );
                }
            }

            // 5f. Phase 3 disappearing spiral platforms (`rule[28]`, `rule[21]`, `rule[22]`):
            // Communicate exact dissolve act (`Int_71`: 1 = crystallize, 2 = shatter-dissolve)
            // to the shader AND spawn rising amethyst/cyan crystal embers off the active block!
            if matches!(rule_idx, Some(28 | 21 | 22)) {
                let (stage, spo_ptr) = self.actors[rid]
                    .mind
                    .as_ref()
                    .map(|m| {
                        let i71 = m.vars.get(71).map_or(0, Value::int);
                        let p = m
                            .vars
                            .get(75)
                            .and_then(Value::ptr)
                            .or_else(|| m.vars.get(74).and_then(Value::ptr));
                        (i71, p)
                    })
                    .unwrap_or((0, None));
                if matches!(stage, 1 | 2) {
                    self.effects.arcane_dissolve_stage = stage as f32;
                    if let Some(sp) = spo_ptr.and_then(|p| self.spo_by_at.get(&p).copied()) {
                        let center = self.spos[sp].world.w_axis.truncate();
                        if center.is_finite() && center.length_squared() > 1.0 {
                            self.effects.emit_dissolve_embers(center, 4.2, stage == 2);
                        }
                    }
                }
            }
        }
    }

    /// Emits 3D raymarched volumetric fireballs, arcane plasma comets, hand-charge
    /// flames, and weak-spot glows for `lept_15`'s final flying bossfight.
    fn assist_lept15_effects(&mut self) {
        self.effects.boss_shields.clear();
        for a in 0..self.actors.len() {
            if !self.actors[a].active || self.actors[a].template {
                continue;
            }
            let Some(model) = self.actors[a].model.as_deref() else { continue };
            // `NIN_m_Mine_Lept15` sets `ActChangeSpoFlag(1, 1)` on its own actor body
            // and draws via `SuperObject_1`, so never filter mines out by `visible()`.
            if model.eq_ignore_ascii_case("NIN_m_Mine_Lept15") {
                let rule_idx = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                let pos = self.actors[a].position();
                if rule_idx == Some(1) {
                    // Homing fireballs hurled by Reflux toward the flying ship: roaring volumetric fire comet!
                    let trail_vel = -self.actors[a].sighting().normalize_or(Vec3::Y) * 2.0 + Vec3::Z * 0.4;
                    self.effects.emit_volumetric_fx(
                        pos,
                        trail_vel,
                        2.55,
                        2.65,
                        crate::VolumetricFxKind::SolarFire,
                        0.12,
                        1.8,
                    );
                } else if rule_idx == Some(2) {
                    // Orbiting Leptys mines circling Reflux: crackling volumetric arcane plasma orb!
                    self.effects.emit_volumetric_fx(
                        pos,
                        Vec3::ZERO,
                        2.25,
                        2.35,
                        crate::VolumetricFxKind::LeptysArcane,
                        0.12,
                        1.8,
                    );
                }
            } else if !self.actors[a].visible() {
                continue;
            } else if model.eq_ignore_ascii_case("NIN_m_Bomb_Lept15") {
                let rule_idx = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                if rule_idx == Some(1) {
                    let pos = self.actors[a].position();
                    self.effects.emit_volumetric_fx(
                        pos,
                        Vec3::new(0.0, 0.0, 0.6),
                        1.75,
                        1.85,
                        crate::VolumetricFxKind::CyanPlasma,
                        0.12,
                        1.4,
                    );
                }
            } else if model.eq_ignore_ascii_case("NIN_m_RefluxLept15") {
                let rule_idx = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .filter(|b| !b.reflex)
                    .map(|b| b.index);
                if rule_idx == Some(3) && !self.cinemascope {
                    // Ground bombing phase (`NIN_m_RefluxLept15.rule[3]`): show Reflux's
                    // exact 25.0u XY repel perimeter with an iridescent soap-bubble shield
                    // centered at the ship's flight altitude (`z = 5.0`), flashing when bumped.
                    let pos = self.actors[a].position();
                    let center = Vec3::new(pos.x, pos.y, 5.0);
                    const REPEL_RADIUS: f32 = 25.0;
                    let repelling = (self.actors[a].custom_bits & (1u64 << 28)) != 0;
                    let impact_flash = if repelling {
                        let start_ms = self.actors[a]
                            .mind
                            .as_ref()
                            .and_then(|m| m.vars.get(23))
                            .map_or(self.clock.time_ms as i32, Value::int);
                        let dt_ms = (self.clock.time_ms as i64 - start_ms as i64).clamp(0, 750) as f32;
                        (1.0 - dt_ms / 750.0).clamp(0.0, 1.0).powi(2)
                    } else {
                        0.0
                    };
                    let ship_pos = self
                        .main_actor
                        .map(|m| self.actors[m].position())
                        .unwrap_or(center + Vec3::X * REPEL_RADIUS);
                    let dir = Vec3::new(ship_pos.x - center.x, ship_pos.y - center.y, (ship_pos.z - center.z) * 0.35)
                        .normalize_or(Vec3::X);
                    self.effects.boss_shields.push(crate::BossBubbleShield {
                        center,
                        radius: REPEL_RADIUS,
                        base_z: pos.z.min(1.2),
                        impact_flash,
                        impact_point: center + dir * REPEL_RADIUS,
                    });
                } else if rule_idx == Some(5) {
                    if let Some(hand) = self.channel_transform(a, 0x1b).map(|m| m.w_axis.truncate()) {
                        self.effects.emit_volumetric_fx(
                            hand,
                            Vec3::new(0.0, 0.0, 0.9),
                            2.45,
                            2.65,
                            crate::VolumetricFxKind::SolarFire,
                            0.14,
                            2.2,
                        );
                    }
                }
                // Highlight Reflux's vulnerable back crystal (`Module(0x25)`) with a subtle
                // volumetric arcane core whenever his shield is down.
                const SHIELD_BIT_33: u64 = 1u64 << 32;
                let shield_up = self.actors.iter().any(|s| {
                    s.active
                        && s.model
                            .as_deref()
                            .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_RefLept15_Shield"))
                        && (s.custom_bits & SHIELD_BIT_33) != 0
                });
                if !shield_up {
                    if let Some(back) = self.channel_transform(a, 0x25).map(|m| m.w_axis.truncate()) {
                        self.effects.emit_volumetric_fx(
                            back,
                            Vec3::ZERO,
                            1.85,
                            1.95,
                            crate::VolumetricFxKind::LeptysArcane,
                            0.14,
                            2.0,
                        );
                    }
                }
            }
        }
    }

    /// Restores full health and expands the health bar to Rayman's maximum (80 HP).
    pub fn refill_and_max_health(&mut self) {
        if let Some(g) = self.find_global() {
            let act = &mut self.actors[g];
            let cap = act.hit_points_limit.max(80);
            act.hit_points_limit = cap;
            act.hit_points_max = 80.min(cap).max(act.hit_points_max);
            act.hit_points = act.hit_points_max;
            if let Some(mind) = act.mind.as_mut() {
                if let Some(v) = mind.vars.get_mut(60) {
                    *v = Value::Int(act.hit_points);
                }
                if let Some(v) = mind.vars.get_mut(61) {
                    *v = Value::Int(act.hit_points_max);
                }
            }
        }
        if let Some(m) = self.main_actor {
            let act = &mut self.actors[m];
            if act.hit_points_max > 0 {
                act.hit_points = act.hit_points_max;
            }
        }
    }

    /// Unlocks the Grimace power (`global.Boolean_6 = true`) early.
    pub fn unlock_grimace(&mut self) {
        if let Some(g) = self.find_global() {
            if let Some(mind) = self.actors[g].mind.as_mut() {
                if let Some(v) = mind.vars.get_mut(6) {
                    *v = Value::Bool(true);
                }
            }
        }
    }

    /// Whether the Grimace power (`global.Boolean_6`) is currently unlocked.
    pub fn is_grimace_unlocked(&self) -> bool {
        self.find_global()
            .and_then(|g| self.actors[g].mind.as_ref())
            .and_then(|m| m.vars.get(6))
            .is_some_and(Value::truthy)
    }

    /// Grants bonus score directly to the live level gratificator and save state.
    pub fn add_cheat_score(&mut self, delta: i32) {
        if delta <= 0 {
            return;
        }
        let mut updated_live = false;
        for act in &mut self.actors {
            if act.model.as_deref() == Some("YAM_GenGratificator") || act.name.starts_with("YAM_GenGratificator") {
                if let Some(mind) = act.mind.as_mut() {
                    if let Some(v) = mind.vars.get_mut(36) {
                        *v = Value::Int(v.int().saturating_add(delta));
                        updated_live = true;
                    }
                }
            }
        }
        if updated_live {
            self.sync_live_progress_to_save();
        } else {
            let env = self.game_flow.save.current_env.clamp(1, 9) as usize;
            if let Some(slot) = self.game_flow.save.scores.get_mut(env) {
                *slot = slot.saturating_add(delta);
                self.game_flow.save.dirty = true;
            }
        }
    }

    fn refresh_infinite_suit_and_god_hp(&mut self) {
        if let Some(g) = self.find_global() {
            if self.cheats.god_mode && self.actors[g].hit_points_max > 0 {
                self.actors[g].hit_points = self.actors[g].hit_points_max;
            }
            if self.cheats.infinite_suit_time {
                if let Some(mind) = self.actors[g].mind.as_mut() {
                    let kind = mind.vars.first().map_or(5, Value::int);
                    let dur = mind.vars.get(2).map_or(-1, Value::int);
                    if (0..=4).contains(&kind) && dur > 0 {
                        if let Some(v) = mind.vars.get_mut(1) {
                            *v = Value::Int(self.clock.time_ms as i32);
                        }
                    }
                }
            }
        }
    }

    fn apply_cheats_before_minds(&mut self) {
        if !self.cheats.any_active() {
            return;
        }
        self.refresh_infinite_suit_and_god_hp();
        if self.cheats.infinite_combo {
            let now_ms = self.clock.time_ms as i32;
            for act in &mut self.actors {
                if act.model.as_deref() == Some("YAM_GenGratificator") || act.name.starts_with("YAM_GenGratificator") {
                    if let Some(mind) = act.mind.as_mut() {
                        let active = mind.vars.get(29).is_some_and(Value::truthy);
                        let dur = mind.vars.get(25).map_or(0, Value::int);
                        if active && dur > 0 {
                            if let Some(v) = mind.vars.get_mut(26) {
                                *v = Value::Int(now_ms);
                            }
                        }
                    }
                }
            }
        }
        if self.cheats.infinite_helicopter && self.is_player_helicoptering() {
            if let Some(main) = self.main_actor {
                if let Some(mind) = self.actors[main].mind.as_mut() {
                    if let (Some(max_v), Some(cur_v)) = (mind.vars.get(62).cloned(), mind.vars.get_mut(63)) {
                        *cur_v = max_v;
                    }
                }
            }
        }
        if self.cheats.instant_charge_fist {
            if let Some(ray) = self.find("Rayman") {
                if let Some(mind) = self.actors[ray].mind.as_mut() {
                    // Left fist charge (`Int_136`, charging flag `Boolean_137`)
                    let left_charging = mind.vars.get(137).is_some_and(Value::truthy)
                        || mind.vars.get(136).is_some_and(|v| v.int() > 0);
                    if left_charging {
                        if let Some(v) = mind.vars.get_mut(136) {
                            *v = Value::Int(2000);
                        }
                    }
                    // Right fist charge (`Int_141`, charging flag `Boolean_142`)
                    let right_charging = mind.vars.get(142).is_some_and(Value::truthy)
                        || mind.vars.get(141).is_some_and(|v| v.int() > 0);
                    if right_charging {
                        if let Some(v) = mind.vars.get_mut(141) {
                            *v = Value::Int(2000);
                        }
                    }
                }
            }
        }
    }

    fn apply_cheats_after_minds(&mut self) {
        if !self.cheats.any_active() {
            return;
        }
        self.refresh_infinite_suit_and_god_hp();
        if self.cheats.instant_charge_fist {
            let vortex = self.active_suit() == Some(4);
            let min_dmg = if vortex { 24.0 } else { 12.0 };
            for act in &mut self.actors {
                if !act.active || act.template || act.model.as_deref() != Some("YAM_Poing") {
                    continue;
                }
                let Some(mind) = act.mind.as_mut() else { continue };
                // Skip guided Shock Rockets (`Boolean_3 == true`).
                if mind.vars.get(3).is_some_and(Value::truthy) {
                    continue;
                }
                if mind.turns <= 1 {
                    if let Some(v) = mind.vars.get_mut(14) {
                        if v.float() < min_dmg {
                            *v = Value::Float(min_dmg);
                        }
                    }
                    if let Some(v) = mind.vars.get_mut(6) {
                        let cur = v.float();
                        if cur.abs() < 0.95 {
                            *v = Value::Float(if cur < 0.0 { -1.0 } else { 1.0 });
                        }
                    }
                }
            }
        }
    }

    /// Horizontal body-to-body push between solid standing characters whose
    /// primary ZDM spheres overlap (skips projectiles, triggers, ghosts, and
    /// characters without collision + gravity).
    fn separate_bodies(&mut self) {
        use crate::dynamics::mech;
        let mut solid: Vec<(ActorId, Vec3, f32)> = Vec::new();
        for a in 0..self.actors.len() {
            if !self.dynamics_enabled(a) {
                continue;
            }
            let actor = &self.actors[a];
            if !actor.active || actor.motion.ghost {
                continue;
            }
            // Shoe Karts handle bumper collisions & rebound in their own AI
            // scripts at `DistanceToPersoCenter < 0.7f`; generic body separation
            // keeps their ZDM spheres ~0.77u apart and prevents ram hits.
            if actor.model.as_deref().is_some_and(|m| {
                m.eq_ignore_ascii_case("Mic_mRayKart") || m.eq_ignore_ascii_case("Mic_mBadKart")
            }) {
                continue;
            }
            let Some(m) = actor.state.and_then(|s| self.states.get(&s)).and_then(|s| s.mechanics) else { continue };
            let flags = (m.flags | actor.motion.overrides.on) & !actor.motion.overrides.off;
            if flags & mech::COLLISION == 0 || flags & mech::GRAVITY == 0 {
                continue;
            }
            if actor.zones.as_ref().is_some_and(|z| z.is_forced_off(ZoneKind::Zdm, 0)) {
                continue;
            }
            let Some(sphere) = actor.body.as_ref().and_then(|b| b.spheres.first()) else { continue };
            let r = sphere.radius * actor.scale.max_element().max(1e-3);
            if r < 0.25 {
                continue;
            }
            let centre = actor.position() + actor.transform.transform_vector3(sphere.centre * actor.scale);
            solid.push((a, centre, r));
        }

        let n = solid.len();
        if n < 2 {
            return;
        }
        let mut push = vec![Vec3::ZERO; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = solid[i].1 - solid[j].1;
                let rsum = solid[i].2 + solid[j].2;
                if d.z.abs() >= rsum {
                    continue;
                }
                let h = Vec3::new(d.x, d.y, 0.0);
                let dist_sq = h.length_squared();
                if dist_sq >= rsum * rsum || dist_sq < 1e-8 {
                    continue;
                }
                let dist = dist_sq.sqrt();
                let overlap = (rsum - dist).min(0.25) * 0.5;
                let dir = h / dist;
                push[i] += dir * overlap;
                push[j] -= dir * overlap;
                let (ai, aj) = (solid[i].0, solid[j].0);
                self.actors[ai].last_collision_actor = Some(aj);
                self.actors[aj].last_collision_actor = Some(ai);
                self.actors[ai].frame_collision_actor = Some(aj);
                self.actors[aj].frame_collision_actor = Some(ai);
            }
        }
        for (idx, delta) in push.into_iter().enumerate() {
            if delta.length_squared() > 1e-8 {
                let a = solid[idx].0;
                let p = self.actors[a].position() + delta;
                self.actors[a].set_position(p);
            }
        }
    }

    /// [`PadReading::rotation`] for where the main character looks now.
    pub(crate) fn pad_rotation(&self) -> f32 {
        let along = Vec3::new(self.pad.global.x, self.pad.global.y, 0.0);
        match self.main_actor {
            Some(m) if along.length() > 1e-3 => crate::dynamics::turn_to(&self.actors[m].transform, along).to_degrees(),
            _ => 0.0,
        }
    }

    /// Moves an active character by its state's mechanics (or pure velocity integration
    /// for body-less actors like projectiles, Black Lums, and cutscene demonstrators).
    fn move_actor(&mut self, a: ActorId, dt: f32) {
        if self.actors[a].position_fixed {
            // Keep any active moving-ledge platform snapshot synced to the
            // current tick so a script's `FixePositionPerso` adjustment (like
            // `YLT_RaymanModel.rule[28]` catching up after 3 wait frames) is
            // not double-applied on the next frame.
            if let Some((spo, then)) = &mut self.actors[a].motion.platform {
                if let Some(now) = self.collision.mover_delta(*spo) {
                    *then = now;
                }
            }
            // During scripted level-entry walks (`YLT_RaymanModel.rule[61..=67]`,
            // e.g. `Fact_34`'s `OLP_GenArrival_FromF55` whose lower waypoints sit
            // 0.7..1.9u beneath the walkable floor), `FixePositionPersoWithInterpol`
            // suppresses wall push-back so doorways don't block the arrival, but
            // Rayman must still stay on top of solid floors instead of walking
            // underground and falling through the floor when control hands back.
            if Some(a) == self.main_actor {
                let in_arrival = self.actors[a]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|b| !b.reflex && matches!(b.index, 61 | 62 | 63 | 64 | 67));
                if in_arrival {
                    let pos = self.actors[a].position();
                    let prev_pos = self.actors[a].prev_transform.w_axis.truncate();
                    let top_z = prev_pos.z.max(pos.z) + 1.8;
                    if let Some(hit) = self.collision.ray_where(
                        Vec3::new(pos.x, pos.y, top_z),
                        Vec3::new(pos.x, pos.y, pos.z - 0.05),
                        true,
                        |f| f & (r3_data::level::collision::flags::WATER | r3_data::level::collision::flags::NO_COLLISION) == 0,
                    ) {
                        if hit.normal.z > 0.55 && hit.point.z > pos.z && hit.point.z - pos.z <= 2.2 {
                            self.actors[a].set_position(Vec3::new(pos.x, pos.y, hit.point.z));
                            self.actors[a].motion.on_ground = true;
                        }
                    }
                }
            }
            // Clear any individual contact that `FixePositionPerso` just pushed
            // this actor strictly *away from* along its surface normal (e.g.
            // `Mic_mRazorFly.rule[1]`'s `FixePositionPerso(Me, Position + GetNormalCollideVector())`),
            // while preserving tangent/surface-hugging snaps (ladder climbs,
            // snowboard ground snaps) and keeping same-tick `GetNormalCollideVector()`
            // / `GetCollidePoint()` intact during the script turn.
            let moved_delta = self.actors[a].position() - self.actors[a].prev_transform.w_axis.truncate();
            let report = &mut self.actors[a].motion.report;
            if report.wall.is_some_and(|t| moved_delta.dot(t.normal) > 0.25) {
                report.wall = None;
            }
            if report.ceiling.is_some_and(|t| moved_delta.dot(t.normal) > 0.25) {
                report.ceiling = None;
            }
            if report.ground.is_some_and(|t| moved_delta.dot(t.normal) > 0.25) {
                report.ground = None;
            }
            self.actors[a].motion.clear_requests();
            return;
        }
        if self.actors[a].cine_anim.is_some() || !self.dynamics_enabled(a) {
            self.actors[a].motion.clear_requests();
            return;
        }
        let actor = &self.actors[a];
        if !actor.active {
            self.actors[a].motion.clear_requests();
            return;
        }
        let mechanics = actor.state.and_then(|s| self.states.get(&s)).and_then(|s| s.mechanics);
        let has_motion_req = !actor.motion.imposed.is_empty() || !actor.motion.proposed.is_empty() || actor.speed.length_squared() > 1e-8;
        let Some(mechanics) = mechanics.or_else(|| has_motion_req.then(r3_data::level::character::Mechanics::default)) else {
            self.actors[a].motion.clear_requests();
            return;
        };
        let empty_body = Body::default();
        let mut start_transform = actor.transform;
        let prev_father = actor.father;
        // Carried by a platform actor we are standing on (e.g. rolling/floating plum).
        if let Some(p) = prev_father {
            if p != a && self.actors[p].active && self.actors[p].platform_type != 0 {
                let delta = self.actors[p].position() - self.actors[p].prev_transform.w_axis.truncate();
                start_transform.w_axis += delta.extend(0.0);
            }
        }
        let prev_pos = actor.prev_transform.w_axis.truncate();
        let cur_sector = self.update_actor_sector(a, prev_pos);
        let allowed_sectors = self.collision.allowed_sectors(cur_sector);
        let actor = &self.actors[a];
        let body = actor.body.as_ref().unwrap_or(&empty_body);
        let (active_zdm, primary_off) = actor.zones.as_ref().map_or((1, false), |z| (z.active_mask(ZoneKind::Zdm), z.is_forced_off(ZoneKind::Zdm, 0)));
        let mut motion = actor.motion.clone();
        if actor.spo_carried_this_tick {
            if let Some((p_spo, then)) = &mut motion.platform {
                if let Some(now) = self.collision.mover_delta(*p_spo) {
                    *then = now;
                }
            }
        }
        let mut in_speed = actor.speed;
        let mut horiz_speed_scale = 1.0;
        if Some(a) == self.main_actor && !self.is_camera_scripted() {
            if self.cheats.super_speed {
                horiz_speed_scale = 1.55;
            }
            if self.cheats.infinite_helicopter && self.is_player_helicoptering() {
                let target_z = if self.active_suit() == Some(1) { 8.0 } else { 4.5 };
                motion.overrides.gravity = Some(0.0);
                motion.imposed.ask([None, None, Some(in_speed.z.max(target_z))], false);
                in_speed.z = in_speed.z.max(target_z);
            }
        }
        let mv = Move { collision: &self.collision, mechanics, dt, exclude_actor: Some(a), allowed_sectors, horiz_speed_scale };
        let (mut transform, mut speed) = mv.run(start_transform, actor.scale, in_speed, body, active_zdm, primary_off, &mut motion);
        motion.clear_requests();

        // Walkable actor-platform collision (e.g. standing/riding on `NIK_mPlum`
        // when `HierSetPlatformType(1)` is active). Matches `Move::run`'s
        // collision enable condition.
        let eff_flags = (mechanics.flags | motion.overrides.on) & !motion.overrides.off;
        let collides = (eff_flags
            & (crate::dynamics::mech::COLLISION
                | crate::dynamics::mech::GYMNASTICS
                | crate::dynamics::mech::ON_GROUND
                | crate::dynamics::mech::CLIMBING
                | crate::dynamics::mech::SWIM
                | crate::dynamics::mech::SPIDER
                | crate::dynamics::mech::SHOOT)
            != 0)
            && (motion.overrides.off & crate::dynamics::mech::COLLISION == 0);
        let mut landed_on_platform: Option<ActorId> = None;
        if !motion.ghost && !primary_off && collides && body.spheres.first().is_some() && speed.z <= 0.6 {
            let pos = transform.w_axis.truncate();
            let rider_r = body
                .spheres
                .first()
                .map_or(0.45, |s| s.radius * actor.scale.max_element());
            let mut best_z = f32::NEG_INFINITY;
            for (p_id, plat) in self.actors.iter().enumerate() {
                if p_id == a || !plat.active || plat.template || plat.platform_type == 0 {
                    continue;
                }
                let (p_center, p_r) = plat
                    .body
                    .as_ref()
                    .and_then(|b| b.spheres.first())
                    .map(|s| (plat.transform.transform_point3(s.centre * plat.scale), s.radius * plat.scale.max_element()))
                    .unwrap_or_else(|| (plat.position() + Vec3::Z * 0.75, 0.85));
                let horiz = (pos.truncate() - p_center.truncate()).length();
                if horiz > p_r + rider_r * 0.45 {
                    continue;
                }
                let top_z = p_center.z + p_r;
                if pos.z >= top_z - 0.65 && pos.z <= top_z + 0.18 && top_z > best_z {
                    best_z = top_z;
                    landed_on_platform = Some(p_id);
                }
            }
            if landed_on_platform.is_some() {
                transform.w_axis.z = best_z;
                if speed.z < 0.0 {
                    speed.z = 0.0;
                }
                motion.on_ground = true;
                motion.report.ground = Some(crate::dynamics::Touch {
                    point: Vec3::new(pos.x, pos.y, best_z),
                    normal: Vec3::Z,
                    flags: 0,
                    zdm_flags: body.spheres.first().map_or(0, |s| s.flags),
                    ai_type: 0,
                    mover: None,
                    spo: None,
                    actor: landed_on_platform,
                });
            }
        }

        let zdr_actor_hit = motion
            .report
            .ground
            .or(motion.report.wall)
            .or(motion.report.ceiling)
            .and_then(|t| t.actor.map(|other| (other, t.point, t.normal)));

        let actor = &mut self.actors[a];
        actor.transform = transform;
        actor.speed = speed;
        actor.motion = motion;
        if let Some((other, pt, n)) = zdr_actor_hit {
            actor.frame_collision_actor = Some(other);
            actor.last_collision_actor = Some(other);
            actor.frame_collision_point = Some((pt, n));
            actor.last_collision_point = Some((pt, n));
        }
        if let Some(p_id) = landed_on_platform {
            actor.father = Some(p_id);
        } else if let Some(p) = prev_father {
            if self.actors[p].platform_type != 0 {
                self.actors[a].father = None;
            }
        }
        if let Some((other, _, _)) = zdr_actor_hit {
            if let Some(o) = self.actors.get_mut(other) {
                o.frame_collision_actor = Some(a);
                o.last_collision_actor = Some(a);
            }
        }
        let moved_from = start_transform.w_axis.truncate();
        self.update_actor_sector(a, moved_from);
    }

    /// Updates the live viewer camera `(position, forward)` used for screen-frustum
    /// visibility (`NOT_ON_SCREEN`, custom bit 12).
    pub fn set_view_camera(&mut self, position: Vec3, forward: Vec3) {
        self.view_camera = Some((position, forward.normalize_or(Vec3::Y)));
    }

    /// Updates custom bit 12 (`NOT_ON_SCREEN`, `1 << 11`) from the active camera
    /// frustum so off-screen actors with bit 13 (`NO_AI_IF_NOT_ON_SCREEN`,
    /// e.g. `YAM_mPowerz`) wake up as soon as they come on-screen or near the
    /// player, and off-screen projectiles / Black Lums despawn cleanly.
    fn update_screen_visibility(&mut self) {
        let cam = self.view_camera.or_else(|| {
            self.find("StdCamer").map(|c| {
                let a = &self.actors[c];
                (a.position(), a.sighting().normalize_or(Vec3::Y))
            })
        }).or_else(|| {
            self.camera.updated.then(|| {
                let fwd = (self.camera.target - self.camera.position).normalize_or(Vec3::Y);
                (self.camera.position, fwd)
            })
        });
        let Some((cam_pos, cam_fwd)) = cam else { return };
        let player_pos = self.main_actor.map(|m| self.actors[m].position());
        for a in &mut self.actors {
            if !a.active || a.template {
                continue;
            }
            // Keep actors that freeze AI off-screen (bit 13, `NO_AI_IF_NOT_ON_SCREEN`,
            // e.g. `YAM_mPowerz` powerup cans) awake when close to the player even if
            // Rayman stands right inside or behind the camera; actors that query
            // `NOT_ON_SCREEN` directly (like `NIK_mTribelle` flying past `StdCamer` to
            // despawn) must see the true camera frustum even within 10u of Rayman.
            let freezes_offscreen = (a.custom_bits & (1u64 << 12)) != 0;
            let near_player = freezes_offscreen
                && player_pos.is_some_and(|p| a.position().distance_squared(p) <= 10.0 * 10.0);
            let d = a.position() - cam_pos;
            let dist = d.length();
            let off_screen = if near_player {
                false
            } else if dist < 0.45 {
                true
            } else if dist > 180.0 {
                true
            } else {
                let cos = (d / dist).dot(cam_fwd);
                cos < 0.12
            };
            if off_screen {
                a.custom_bits |= custom_bits::NOT_ON_SCREEN;
            } else {
                a.custom_bits &= !custom_bits::NOT_ON_SCREEN;
            }
        }
    }

    /// Animation displacement velocity for `GetSpeedAnim()` in the character's
    /// local axes (units/sec).
    pub(crate) fn anim_speed(&self, a: ActorId) -> Vec3 {
        let actor = &self.actors[a];
        if let Some(v) = actor.motion.animated {
            return v;
        }
        let Some(state) = actor.state else { return Vec3::ZERO };
        let Some(info) = self.states.get(&state) else { return Vec3::ZERO };
        let Some((bank_idx, anim_idx)) = info.animation else { return Vec3::ZERO };
        let Some(bank) = self.banks.get(bank_idx) else { return Vec3::ZERO };
        let Some(step) = bank.step(anim_idx as usize, actor.frame.max(0.0) as u32) else { return Vec3::ZERO };
        Vec3::from(step) * actor.scale * (info.speed * actor.anim_rate)
    }

    /// Whether an actor currently participates in ZDM actor-to-actor collision
    /// (`CollideWithPerso` / `CollideWithThisPerso`). Excludes templates,
    /// inactive actors, ghosts, actors frozen with `NO_MECHANICS` (such as
    /// hidden `Rayman` riding `BEN_TonyHawk` on `sk8_00`), and forced-off ZDM.
    pub(crate) fn can_collide_actor(&self, id: ActorId) -> bool {
        let act = &self.actors[id];
        act.active
            && !act.template
            && !act.motion.ghost
            && act.custom_bits & custom_bits::NO_MECHANICS == 0
            && !act.zones.as_ref().is_some_and(|z| z.is_forced_off(ZoneKind::Zdm, 0))
    }

    /// Whether two active actors' ZDM bodies currently overlap.
    pub(crate) fn actors_touching(&self, a: ActorId, b: ActorId) -> bool {
        if a == b || !self.can_collide_actor(a) || !self.can_collide_actor(b) {
            return false;
        }
        if self.actors[a].frame_collision_actor == Some(b) || self.actors[b].frame_collision_actor == Some(a) {
            return true;
        }
        let sphere_of = |id: ActorId| -> Option<(Vec3, f32)> {
            let act = &self.actors[id];
            let s = act.body.as_ref()?.spheres.first()?;
            let r = s.radius * act.scale.max_element().max(1e-3);
            let c = act.position() + act.transform.transform_vector3(s.centre * act.scale);
            Some((c, r))
        };
        if let (Some((ca, ra)), Some((cb, rb))) = (sphere_of(a), sphere_of(b)) {
            let sum = ra + rb + 0.12;
            if ca.distance_squared(cb) <= sum * sum {
                return true;
            }
        }
        false
    }

    /// Where and how an actor is drawn `extra` seconds after the last tick,
    /// between its last two places.
    pub fn display_transform(&self, a: ActorId, extra: f32, step: f32) -> Mat4 {
        let actor = &self.actors[a];
        let t = (extra / step.max(1e-6)).clamp(0.0, 1.0);
        let mut m = actor.render_transform();
        let from = actor.prev_transform.w_axis.truncate();
        let to = actor.transform.w_axis.truncate();
        // a jump (teleport, generation) isn't smoothed
        if from.distance(to) < 5.0 {
            m.w_axis = from.lerp(to, t).extend(1.0);
        }
        m
    }

    fn advance_animation(&mut self, a: ActorId, dt: f32) {
        self.actors[a].user_events = 0;
        self.advance_sub_animations(a, dt);
        let actor = &mut self.actors[a];
        if let Some(b) = actor.blend.as_mut() {
            b.elapsed += dt;
            if b.weight(0.0) >= 1.0 {
                actor.blend = None;
            }
        }
        let Some(state) = actor.state else {
            actor.action_ended = false;
            actor.ended_state_custom_bits = 0;
            return;
        };
        let Some(info) = self.states.get(&state).copied() else {
            actor.action_ended = false;
            actor.ended_state_custom_bits = 0;
            return;
        };
        if info.frames <= 0.0 || actor.anim_frozen {
            return;
        }
        // One-shot terminal state (`info.next == None`, e.g. `Teensy.state1`
        // cage shatter or `rayman.state49` death): once completed, hold at the
        // final frame with persistent `action_ended = true` without wrapping or
        // re-firing frame-0 sound events.
        if info.next.is_none() && actor.action_ended {
            return;
        }
        actor.action_ended = false;
        actor.ended_state_custom_bits = 0;
        let before = actor.frame;
        actor.frame += dt * info.speed * actor.anim_rate;
        // how fast the frames it passed move and turn it (states with the animation flag)
        if let Some(bank) = info.animation.filter(|_| dt > 0.0).and_then(|(b, n)| Some((self.banks.get(b)?, n))) {
            let step_to = if info.next.is_none() { actor.frame.min(info.frames) } else { actor.frame };
            actor.motion.animated = Some(animation_step(bank.0, bank.1 as usize, before, step_to) * actor.scale / dt);
            if info.mechanics.is_none_or(|m| m.flags & crate::dynamics::mech::ANIMATION != 0) {
                let rot_q = animation_rotation(bank.0, bank.1 as usize, before, step_to);
                if rot_q.w.abs() < 0.999_999 {
                    let cur = crate::spatial::rot_of(&actor.transform);
                    actor.transform = crate::spatial::compose(cur * Mat3::from_quat(rot_q), actor.position());
                }
            }
        }
        // the events of the frames it passed: from where it was up to where it is
        let mut anim_sounds: Vec<(u32, i16)> = Vec::new();
        let cycle = actor.anim_cycle;
        if let Some(events) = self.state_events.get(&state) {
            let (from, to) = (before, actor.frame);
            // Only true self-looping states (`next == Some(state)`) wrap around
            // to frame 0 and re-fire events on wrap.
            let wrapped = to >= info.frames && info.next == Some(state);
            for e in events.iter() {
                let f = e.frame as f32;
                let passed = (from <= f && f < to.min(info.frames)) || (wrapped && f < to - info.frames);
                if passed {
                    if let Some(n) = e.user_event() {
                        actor.user_events |= 1 << n;
                        actor.user_event_channels[n as usize] = e.channel;
                    }
                    // State-enter (`0xFF......`) and state-exit (`0x..FF....`) sound
                    // events fire on state transitions, not per-frame / on wrap.
                    if !e.is_on_exit() && !e.is_on_enter() {
                        if let Some(code) = e.sound_event() {
                            let interval = e.repeat_interval();
                            if interval <= 1 || cycle % interval == 0 {
                                anim_sounds.push((code, e.channel));
                            }
                        }
                    }
                }
            }
        }
        let mut chained_to: Option<Ptr> = None;
        if actor.frame >= info.frames {
            match info.next {
                // Chaining into a different follow-up state starts that state
                // at frame 0 (preserving `actor.action_root` for multi-state idle
                // chains like `Mic_mGlobox` and Rayman's `197->199->196->201->200->198`).
                // Flag `action_ended` when the follow-up state is a self-looping
                // rest/idle state (`next.next == Some(next)`), signaling that a
                // one-shot action chain finished (`kart.state5 -> state7`,
                // `TeensyGhost.state12 -> state2`, `rayman.state198 -> state0`),
                // while leaving mid-chain transitions unflagged.
                Some(next) if next != state => {
                    let lands_on_loop = self.states.get(&next).is_none_or(|ni| ni.next == Some(next));
                    actor.action_ended = lands_on_loop;
                    if lands_on_loop {
                        actor.ended_state_custom_bits = info.custom_bits;
                    }
                    actor.state = Some(next);
                    actor.frame = 0.0;
                    actor.anim_cycle = 0;
                    self.enter_zones(a, next);
                    chained_to = Some(next);
                }
                Some(next) => {
                    actor.action_ended = true;
                    actor.state = Some(next);
                    actor.frame %= info.frames;
                    actor.anim_cycle = actor.anim_cycle.wrapping_add(1);
                    self.enter_zones(a, next);
                }
                None => {
                    actor.action_ended = true;
                    actor.frame = (info.frames - 1e-3).max(0.0);
                }
            }
        }
        for (event_id, channel) in anim_sounds {
            self.emit_anim_sound(a, event_id, channel);
        }
        if let Some(next) = chained_to {
            self.emit_state_exit_sounds(a, state);
            self.emit_state_enter_sounds(a, next);
        }
    }

    /// Non-virtual sector containing `p` (highest priority, smallest volume tie-break).
    /// Ignores zero-volume 2D visual-mask sectors (such as `Flash_30` Sector 121
    /// `lo.y == hi.y == -474.6`) that are excluded from neighboring `collision_sectors`.
    pub fn sector_at(&self, p: Vec3) -> Option<NodeId> {
        let pt = [p.x, p.y, p.z];
        self.sectors
            .iter()
            .filter(|s| !s.is_virtual && s.volume() > 0.0 && s.contains(pt))
            .max_by(|a, b| {
                a.priority
                    .cmp(&b.priority)
                    .then_with(|| b.volume().total_cmp(&a.volume()))
            })
            .map(|s| s.node)
    }

    /// Updates `actor.current_sector` continuously across overlapping sector
    /// AABBs: while the actor stays inside its current sector without teleporting,
    /// it only transitions to a strictly higher-priority sector or a smaller
    /// sector listed in its `collision_sectors` (so overlapping non-adjacent
    /// rooms like `Tower_10`'s Sector 212 and Sector 237 never cross-collide).
    pub(crate) fn update_actor_sector(&mut self, a: ActorId, prev_pos: Vec3) -> Option<NodeId> {
        if self.sectors.is_empty() {
            return None;
        }
        let pos = self.actors[a].position();
        let pt = [pos.x, pos.y, pos.z];
        let continuous = pos.distance_squared(prev_pos) <= 16.0;
        let next = if continuous {
            if let Some(cur_id) = self.actors[a].current_sector {
                if let Some(cur) = self.sectors.iter().find(|s| s.node == cur_id) {
                    if cur.contains(pt) {
                        self.sectors
                            .iter()
                            .filter(|s| {
                                !s.is_virtual
                                    && s.volume() > 0.0
                                    && s.node != cur_id
                                    && s.contains(pt)
                                    && (s.priority > cur.priority
                                        || (s.priority == cur.priority
                                            && cur.collision_sectors.contains(&s.node)
                                            && s.volume() < cur.volume()))
                            })
                            .max_by(|x, y| x.priority.cmp(&y.priority).then_with(|| y.volume().total_cmp(&x.volume())))
                            .map(|s| s.node)
                            .or(Some(cur_id))
                    } else {
                        // Exited `cur`: prefer an adjacent sector containing `pt`.
                        self.sectors
                            .iter()
                            .filter(|s| {
                                !s.is_virtual
                                    && s.volume() > 0.0
                                    && s.contains(pt)
                                    && (cur.collision_sectors.contains(&s.node) || cur.graphic_sectors.contains(&s.node))
                            })
                            .max_by(|x, y| x.priority.cmp(&y.priority).then_with(|| y.volume().total_cmp(&x.volume())))
                            .map(|s| s.node)
                            .or_else(|| self.sector_at(pos))
                    }
                } else {
                    self.sector_at(pos)
                }
            } else {
                self.sector_at(pos)
            }
        } else {
            self.sector_at(pos)
        };
        self.actors[a].current_sector = next;
        next
    }

    fn rebuild_active_sectors(&mut self) {
        self.active_sectors.clear();
        let Some(cur) = self.current_sector else { return };
        self.active_sectors.insert(cur);
        if let Some(sec) = self.sectors.iter().find(|s| s.node == cur) {
            for &other in &sec.activity_sectors {
                self.active_sectors.insert(other);
            }
        }
    }

    fn refresh_active_sectors(&mut self) {
        if self.sectors.is_empty() {
            return;
        }
        let Some(main) = self.main_actor else { return };
        let prev_pos = self.actors[main].prev_transform.w_axis.truncate();
        self.update_actor_sector(main, prev_pos);
        self.update_sector_audio();
        self.rebuild_active_sectors();
    }

    fn update_sector_audio(&mut self) {
        let Some(main) = self.main_actor else { return };
        let Some(cur) = self.actors[main].current_sector.or_else(|| self.sector_at(self.actors[main].position())) else { return };
        let prev = self.current_sector;
        if prev == Some(cur) {
            return;
        }
        self.current_sector = Some(cur);
        self.rebuild_active_sectors();
        let Some(prev_node) = prev else { return };
        let events: Vec<u32> = self
            .sectors
            .iter()
            .find(|s| s.node == cur)
            .map(|s| {
                s.sound_transitions
                    .iter()
                    .filter(|&&(from, _)| from == Some(prev_node) || from.is_none())
                    .map(|&(_, ev)| ev)
                    .collect()
            })
            .unwrap_or_default();
        for ev in events {
            self.sound.emit_theme_event(ev);
        }
    }

    /// Giant bosses and arena-scale boss attacks whose actor origin sits 35–160
    /// units away from the player and therefore require [`crate::sound::BOSS_ROLLOFF`]
    /// (and crisp 2D playback during `cinemascope` cutscenes).
    pub(crate) fn is_boss_audio_actor(&self, a: ActorId) -> bool {
        self.actors.get(a).and_then(|act| act.model.as_deref()).is_some_and(|m| {
            m.eq_ignore_ascii_case("YAM_mRefluxTow40")
                || m.eq_ignore_ascii_case("YAM_mRefBlob")
                || m.eq_ignore_ascii_case("YAM_mRefluxProj")
                || m.eq_ignore_ascii_case("YAM_mMineTow40")
                || m.eq_ignore_ascii_case("YAM_mRay_Cine")
                || m.eq_ignore_ascii_case("YAM_mRflyCine")
                || m.eq_ignore_ascii_case("NIN_m_RefluxLept15")
                || m.eq_ignore_ascii_case("NIN_m_RefLept15_Shield")
                || m.eq_ignore_ascii_case("NIN_m_Mine_Lept15")
                || m.eq_ignore_ascii_case("NIN_m_Bomb_Lept15")
                || m.eq_ignore_ascii_case("LAU_mRefluxPremier")
                || m.eq_ignore_ascii_case("LAU_mMastercagSnipe")
                || m.eq_ignore_ascii_case("SET_mCeloche")
                || m.eq_ignore_ascii_case("NIN_m_Hrolk")
        })
    }

    pub(crate) fn emit_anim_sound(&mut self, a: ActorId, event_id: u32, channel: i16) {
        let boss_audio = self.is_boss_audio_actor(a);
        let pos = if self.cinemascope && boss_audio {
            None
        } else {
            let p = if channel >= 0 {
                self.channel_transform(a, channel).map(|m| m.w_axis.truncate())
            } else {
                None
            }
            .unwrap_or_else(|| self.actors[a].position());
            Some(p)
        };
        let rolloff = boss_audio.then_some(crate::sound::BOSS_ROLLOFF);
        self.sound
            .emit_play_with_rolloff(crate::SoundCategory::Sound, event_id, Some(a), pos, rolloff);
    }

    fn emit_state_exit_sounds(&mut self, a: ActorId, state: Ptr) {
        let Some(events) = self.state_events.get(&state) else { return };
        let sounds: Vec<(u32, i16)> = events
            .iter()
            .filter(|e| e.is_on_exit())
            .filter_map(|e| Some((e.sound_event()?, e.channel)))
            .collect();
        for (ev, ch) in sounds {
            self.emit_anim_sound(a, ev, ch);
        }
    }

    fn emit_state_enter_sounds(&mut self, a: ActorId, state: Ptr) {
        let Some(events) = self.state_events.get(&state) else { return };
        let sounds: Vec<(u32, i16)> = events
            .iter()
            .filter(|e| e.is_on_enter())
            .filter_map(|e| Some((e.sound_event()?, e.channel)))
            .collect();
        for (ev, ch) in sounds {
            self.emit_anim_sound(a, ev, ch);
        }
    }

    /// Where a channel (bone) of an actor's animation is now, in the world.
    pub fn channel_transform(&self, a: ActorId, channel: i16) -> Option<Mat4> {
        let actor = &self.actors[a];
        let pose = if let Some(ov) = actor.cine_anim {
            self.banks.get(ov.bank)?.pose(ov.a3d as usize, ov.frame).ok()?
        } else {
            let (bank, animation) = self.states.get(&actor.state?)?.animation?;
            let overlays: Vec<_> = self.display_sub_animations(a, 0.0).into_iter().map(|(n, f, w)| (n as usize, f, w)).collect();
            let from = self.display_blend(a, 0.0).map(|(n, f, w)| (n as usize, f, w));
            self.banks.get(bank)?.pose_with(animation as usize, actor.frame, &overlays, from).ok()?
        };
        let idx = pose.channels.iter().position(|c| c.id == channel)?;
        let worlds = apply_channel_overrides(actor.render_transform(), &pose, Some(&actor.channel_overrides));
        Some(worlds[idx])
    }

    /// World-space rest position of animation channel `channel` without
    /// per-tick `SetModuleAbsolutePosition` recoil translation overrides.
    pub fn channel_base_position(&self, a: ActorId, channel: i16) -> Option<Vec3> {
        let actor = &self.actors[a];
        let pose = if let Some(ov) = actor.cine_anim {
            self.banks.get(ov.bank)?.pose(ov.a3d as usize, ov.frame).ok()?
        } else {
            let (bank, animation) = self.states.get(&actor.state?)?.animation?;
            let overlays: Vec<_> = self.display_sub_animations(a, 0.0).into_iter().map(|(n, f, w)| (n as usize, f, w)).collect();
            let from = self.display_blend(a, 0.0).map(|(n, f, w)| (n as usize, f, w));
            self.banks.get(bank)?.pose_with(animation as usize, actor.frame, &overlays, from).ok()?
        };
        let idx = pose.channels.iter().position(|c| c.id == channel)?;
        let worlds = apply_channel_overrides(actor.render_transform(), &pose, None);
        Some(worlds[idx].w_axis.truncate())
    }

    /// Interpolated cutscene animation override `(bank, a3d, frame)` for display
    /// `ahead` seconds past the last simulation tick.
    pub fn display_cine_anim(&self, a: ActorId, ahead: f32) -> Option<(usize, u16, f32)> {
        let ov = self.actors[a].cine_anim?;
        Some((ov.bank, ov.a3d, ov.frame + ahead * ov.fps))
    }

    /// Puts an actor in a state, at the start of its animation.
    pub fn change_action(&mut self, a: ActorId, state: Option<Ptr>) {
        self.change_action_from(a, state, false, 0.0, false);
    }

    /// Puts an actor in a state, through the state the current one names
    /// for the way there, if any (a transition: from falling to standing
    /// goes through landing, whose next state is standing). Non-`force`
    /// calls are a no-op when the actor is already in the resolved target
    /// state (matching `Rayman3.exe` `0x4c9f80`, preventing scripts like
    /// `Mic_mGlobox` from restarting their idle loop from frame 0 every
    /// ~1 second). The animation starts as far through as the old one was
    /// when `proportional`, or when the transition links the two (its
    /// linking 1, as between the walking and running cycles, which keeps
    /// the feet in step), else at its start. With `smooth` frames
    /// (`ChangeActionSmooth`) the old animation, held where it was, gives
    /// way to the new one over that many of the new one's frames.
    pub(crate) fn change_action_from(&mut self, a: ActorId, state: Option<Ptr>, proportional: bool, smooth: f32, force: bool) {
        let Some(target) = state else { return };
        if !self.states.contains_key(&target) {
            return;
        }
        let current = self.actors[a].state;
        // `Rayman3.exe` `0x456e34` compares `3DData->0x08` (`action_root`, the
        // requested logical action) against `target` and ignores non-`force`
        // calls when they match — preserving multi-state idle chains (Globox)
        // and intro->loop actions (`Murfy.state10 -> state11`) as well as
        // in-flight `via` transitions without restarting from frame 0.
        if !force && self.actors[a].action_root == Some(target) {
            return;
        }
        let way = current.and_then(|s| self.transitions.get(&s)).and_then(|ts| ts.iter().find(|t| t.target == target));
        let to = way.map(|t| t.via).filter(|v| self.states.contains_key(v)).unwrap_or(target);
        let linked = proportional || way.is_some_and(|t| t.linking == 1);
        let progress = match current.and_then(|s| self.states.get(&s)) {
            Some(info) if linked && info.frames > 0.0 => (self.actors[a].frame / info.frames).clamp(0.0, 1.0),
            _ => 0.0,
        };
        let new = self.states[&to];
        let frames = new.frames;
        let old = current.and_then(|s| self.states.get(&s)).and_then(|i| i.animation);
        let actor = &mut self.actors[a];
        actor.blend = match (old, new.animation) {
            (Some((bank, animation)), Some((new_bank, _))) if smooth > 0.0 && bank == new_bank && current != Some(to) => {
                Some(BlendFrom { animation, frame: actor.frame, frames: smooth, speed: new.speed * actor.anim_rate, elapsed: 0.0 })
            }
            _ => None,
        };
        actor.state = Some(to);
        // `Rayman3.exe` `0x4571cc` records `target` (not `via`) in `3DData->0x08`.
        actor.action_root = Some(target);
        actor.frame = if frames > 0.0 { (progress * frames).min(frames - 1e-3).max(0.0) } else { 0.0 };
        actor.action_ended = false;
        actor.motion.overrides = Default::default();
        if current != Some(to) {
            actor.channel_overrides.clear();
            actor.anim_cycle = 0;
        }
        self.enter_zones(a, to);
        if current != Some(to) {
            if let Some(old_state) = current {
                self.emit_state_exit_sounds(a, old_state);
            }
            self.emit_state_enter_sounds(a, to);
        }
    }

    /// Switches on the zones a state lists for each kind (0x45bb10), unless
    /// the state leaves them as they are.
    fn enter_zones(&mut self, a: ActorId, state: Ptr) {
        let Some(&(place, keeps)) = self.state_places.get(&state) else { return };
        if let (Some(zones), false) = (self.actors[a].zones.as_mut(), keeps) {
            zones.enter_state(place);
        }
    }

    pub(crate) fn random(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// Notes something a script used that is not done yet.
    pub(crate) fn missing(&mut self, kind: &'static str, name: &'static str) {
        let n = self.unimplemented.entry((kind, name)).or_insert(0);
        *n += 1;
        if *n == 1 {
            log::debug!("not simulated yet: {kind} {name}");
        }
    }

    /// Resolves a waypoint's current world-space position, transforming local
    /// coordinates through its parent actor or moving SPO (`WayPoint+0x10`)
    /// when attached (e.g. `Wood_10`'s `BEN_Diricanyon` boarding waypoint).
    pub fn wp_position(&self, wp: Ptr) -> Option<Vec3> {
        let w = self.waypoints.get(&wp)?;
        let Some(parent) = w.parent else { return Some(w.position) };
        if let Some(&a) = self.by_data.get(&parent) {
            return Some(self.actors[a].transform.transform_point3(w.position));
        }
        if let Some(&s) = self.spo_by_at.get(&parent) {
            return Some(self.spos[s].world.transform_point3(w.position));
        }
        Some(w.position)
    }

    /// What a mind runs, with the names of the behaviours, for a debug view.
    pub fn describe(&self, a: ActorId) -> String {
        let actor = &self.actors[a];
        let Some(m) = &actor.mind else { return format!("{}: no mind", actor.name) };
        let name = |p: Option<Ptr>| p.and_then(|p| self.ai.behavior_ref(p)).map_or("none".to_string(), |r| format!("{}[{}]", if r.reflex { "reflex" } else { "rule" }, r.index));
        format!("{}: rule {}, reflex {}", actor.name, name(m.rule), name(m.reflex))
    }
}

/// What is at the places of waypoints: a position, radius, and optional parent
/// `SuperObject` pointer (`+0x10`) for waypoints attached to moving actors/SPOs.
fn read_waypoints(level: &Level, at: std::collections::HashSet<Ptr>) -> HashMap<Ptr, Waypoint> {
    at.into_iter()
        .filter_map(|p| {
            let mut c = level.memory.cursor(p);
            let position = Vec3::new(c.f32().ok()?, c.f32().ok()?, c.f32().ok()?);
            let radius = c.f32().ok()?;
            let parent = c.ptr().ok().flatten();
            (position.is_finite() && radius.is_finite()).then_some((p, Waypoint { position, radius, parent }))
        })
        .collect()
}

/// How far an animation moves its character from frame `from` to frame `to`
/// (counting on past its end), in its own axes: each frame's step, a frame
/// passed in part counting in part.
fn animation_step(bank: &AnimBank, animation: usize, from: f32, to: f32) -> Vec3 {
    let mut step = Vec3::ZERO;
    let mut f = from.max(0.0);
    // a tick passes a frame or two; the bound keeps a long pause cheap
    for _ in 0..256 {
        if f >= to {
            break;
        }
        let whole = f.floor();
        let end = (whole + 1.0).min(to);
        if let Some(s) = bank.step(animation, whole as u32) {
            step += Vec3::from(s) * (end - f);
        }
        f = end;
    }
    step
}

/// Cumulative root rotation delta of an animation from frame `from` to `to`
/// (applying CPA's conjugate quaternion convention per `OnlyFrame`, e.g.
/// `Razoff.state35`'s 360° turn on the wrecking ball in `Swamp_51`).
fn animation_rotation(bank: &AnimBank, animation: usize, from: f32, to: f32) -> glam::Quat {
    let mut total = glam::Quat::IDENTITY;
    let mut f = from.max(0.0);
    for _ in 0..256 {
        if f >= to {
            break;
        }
        let whole = f.floor();
        let end = (whole + 1.0).min(to);
        if let Some(q) = bank.rotation(animation, whole as u32) {
            let dq = glam::Quat::from_xyzw(-q[0], -q[1], -q[2], q[3]).normalize();
            if dq.w.abs() < 0.999_999 {
                let frac = (end - f).clamp(0.0, 1.0);
                let partial = if (frac - 1.0).abs() < 1e-5 {
                    dq
                } else {
                    glam::Quat::IDENTITY.slerp(dq, frac)
                };
                total = (total * partial).normalize();
            }
        }
        f = end;
    }
    total
}
