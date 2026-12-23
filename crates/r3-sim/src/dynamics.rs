//! How characters move: the speeds scripts propose and impose, the state's
//! mechanics (gravity, inertia, limits) and the collision response against
//! the level, which leaves a report scripts read (`CollideWithGround`...).
//!
//! A character has a body when its collision set has movement zones (ZDM);
//! the first zone's sphere is what touches the level (Rayman's is 0.8 units
//! around a point 0.8 above his feet). It moves by itself only in states
//! with a mechanics card.
//!
//! What the card's fields do is read from how the game's data uses them
//! (raymap names the flags) and, where noted, from the engine's code; not
//! all of the original's formulas are known:
//! - with the animation flag the animation moves the character: each frame
//!   of it carries a step in the character's own axes (Rayman's walk 0.1
//!   forward, his run 0.225, his climbing up and sideways), which becomes
//!   its speed as if proposed. Gravity keeps the vertical speed unless the
//!   step has one; without gravity the step's is the speed;
//! - scripts ask for speeds along some axes, the character's own
//!   (`ProposeSpeedY`) or the world's (`ProposeAbsoluteSpeedZ`). As the
//!   engine does it (0x5185a0 and 0x518150): the tick's own move (the
//!   animation's step, or nothing) is turned into those axes, the asked
//!   axes replace its own, and it is turned back; the other axes keep the
//!   move's, not the speed left over from the tick before ([`Request`]);
//! - a proposed speed is where the horizontal speed goes; with the inertia
//!   flag the speed keeps `inertia` of its difference from it per 1/60 s
//!   (1 ignores proposals, as in the air after a jump), without it the
//!   speed is the proposal;
//! - with no proposal and no inertia nothing carries the speed over: the
//!   character stops, on the ground or in the air, and without gravity
//!   stops going up or down too;
//! - an imposed speed replaces the speed along its axes, last of all (after
//!   gravity);
//! - gravity pulls down by the card's value; the speed limit flag caps each
//!   axis at the maximum inertia;
//! - ground (surfaces flatter than [`crate::collide::GROUND_COS`]) holds
//!   the body up; walls and slopes steeper than that push it out across,
//!   never up, and take away only the speed into them, so a character
//!   walking into a steep slope stops and one standing on it slides down.
//!
//! Characters don't turn by themselves to face where they go: scripts turn
//! them, and Rayman turns towards the stick through `ReadAnalogJoystick`.

use glam::{Mat3, Mat4, Vec3};
use r3_data::level::character::Mechanics;
use r3_data::level::collision::flags as surface;
use r3_data::level::memory::Ptr;

use crate::collide::{CollisionWorld, Contact, Kind, GROUND_COS};

/// Bits of a mechanics card's flags (names from raymap).
pub mod mech {
    pub const ANIMATION: u32 = 1 << 0;
    pub const COLLISION: u32 = 1 << 1;
    pub const GRAVITY: u32 = 1 << 2;
    pub const TILT: u32 = 1 << 3;
    pub const GYMNASTICS: u32 = 1 << 4;
    pub const ON_GROUND: u32 = 1 << 5;
    pub const CLIMBING: u32 = 1 << 6;
    pub const SPIDER: u32 = 1 << 7;
    pub const SHOOT: u32 = 1 << 8;
    pub const COLLISION_CONTROL: u32 = 1 << 9;
    pub const KEEP_Z_SPEED: u32 = 1 << 10;
    pub const SPEED_LIMIT: u32 = 1 << 11;
    pub const INERTIA: u32 = 1 << 12;
    pub const STREAM: u32 = 1 << 13;
    pub const STICK_ON_PLATFORM: u32 = 1 << 14;
    pub const SCALE: u32 = 1 << 15;
    pub const SWIM: u32 = 1 << 17;
    /// Extended dynamics flag (exe 0x4c045f, [dyn+0xc] bit 0x200000): stop at
    /// ledges instead of walking off into air.
    pub const NEVER_FALL: u32 = 1 << 21;
}

/// A sphere of a character's body, in its own axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySphere {
    pub centre: Vec3,
    pub radius: f32,
    /// Bits of the ZDM sphere's own collide material (e.g. 0x0008 on
    /// Rayman's ledge-grab hand spheres, tested by `ZDMCollideWithGround`).
    pub flags: u16,
}

/// The movement zones of a character: what touches the level.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Body {
    pub spheres: Vec<BodySphere>,
}

/// One surface a body touched.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Touch {
    pub point: Vec3,
    pub normal: Vec3,
    pub flags: u16,
    /// Collide material bits of the character's own ZDM sphere that touched.
    pub zdm_flags: u16,
    pub ai_type: u32,
    /// The object scripts move that the surface belongs to.
    pub mover: Option<usize>,
    /// Scene SuperObject pointer of the surface's owner (static or moving).
    pub spo: Option<Ptr>,
    /// Owning actor when the surface came from an actor-backed `ZDR` (`actor_movers`).
    pub actor: Option<usize>,
}

impl Touch {
    fn of(c: &Contact, zdm_flags: u16) -> Touch {
        Touch { point: c.point, normal: c.face, flags: c.flags, zdm_flags, ai_type: c.ai_type, mover: c.mover, spo: c.spo, actor: c.actor }
    }
}

/// What a body touched in its last move.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CollisionReport {
    pub ground: Option<Touch>,
    pub wall: Option<Touch>,
    pub ceiling: Option<Touch>,
    pub water: Option<Touch>,
}

impl CollisionReport {
    pub fn nothing(&self) -> bool {
        self.ground.is_none() && self.wall.is_none() && self.ceiling.is_none()
    }

    /// The surface touched first in order of what matters for standing.
    pub fn any(&self) -> Option<Touch> {
        self.ground.or(self.wall).or(self.ceiling)
    }
}

/// Changes scripts make to the mechanics of the current state
/// (`SetMechanicGravity(1)`, `SetMechanicInertiaXYZ`...). A new state clears them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MechanicsOverride {
    /// Flags switched on and off.
    pub on: u32,
    pub off: u32,
    /// The gravity in place of the card's (`SetMechanicGravityFactor`: the
    /// card's value is where this "factor" starts, and scripts set it to
    /// 40 for Rayman's fall where his card has 25).
    pub gravity: Option<f32>,
    pub inertia: [Option<f32>; 3],
    pub speed_max: Option<Vec3>,
    /// Slippery slope slide strength (`SetMechanicSlide`).
    pub slide: Option<f32>,
    /// Per-axis slide damping (`MecSetSlideFactorXYZ`).
    pub slide_factor: [Option<f32>; 3],
    /// Steepest walkable slope cosine override (`SetMechanicSlopeLimit`).
    pub slope_limit: Option<f32>,
}

impl MechanicsOverride {
    pub fn set_flag(&mut self, flag: u32, on: bool) {
        if on {
            self.on |= flag;
            self.off &= !flag;
        } else {
            self.off |= flag;
            self.on &= !flag;
        }
    }
}

/// Speeds a script asks for this tick along some axes: the character's own
/// (`ProposeSpeedY`, `ImposeSpeed`) or the world's (`…AbsoluteSpeed…`).
/// As the engine keeps them: each call sets its axes, and the last call
/// says whose axes they all are.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Request {
    pub axes: [Option<f32>; 3],
    /// Along the character's own axes.
    pub own: bool,
}

impl Request {
    /// All three world axes.
    pub fn world(speed: Vec3) -> Request {
        Request { axes: speed.to_array().map(Some), own: false }
    }

    pub fn is_empty(&self) -> bool {
        self.axes.iter().all(Option::is_none)
    }

    pub(crate) fn ask(&mut self, axes: [Option<f32>; 3], own: bool) {
        for (mine, asked) in self.axes.iter_mut().zip(axes) {
            if asked.is_some() {
                *mine = asked;
            }
        }
        self.own = own;
    }

    /// `base` (world axes) with the asked axes replaced; in the
    /// character's own axes (`rotation`) the other axes keep what `base`
    /// has along them.
    pub fn apply(&self, base: Vec3, rotation: Mat3) -> Vec3 {
        let set = |v: Vec3| Vec3::from_array(std::array::from_fn(|k| self.axes[k].unwrap_or(v[k])));
        if self.own {
            rotation * set(rotation.transpose() * base)
        } else {
            set(base)
        }
    }
}

/// A character's movement between ticks.
#[derive(Debug, Clone, Default)]
pub struct Motion {
    /// Asked for this tick, cleared after each move.
    pub proposed: Request,
    pub imposed: Request,
    /// How fast its animation moves it this tick, in its own axes (units
    /// a second); used in states with the animation flag.
    pub animated: Option<Vec3>,
    pub overrides: MechanicsOverride,
    pub on_ground: bool,
    pub report: CollisionReport,
    /// The moving object stood on, and where it was then.
    pub(crate) platform: Option<(usize, Mat4)>,
    /// Goes through the level (debug noclip).
    pub ghost: bool,
}

impl Motion {
    pub(crate) fn clear_requests(&mut self) {
        self.proposed = Request::default();
        self.imposed = Request::default();
        self.animated = None;
    }
}

/// How far a body is kept off surfaces it touches, and how far a contact
/// counts as touching.
const SKIN: f32 = 0.02;
/// How far below its feet a walking body looks for ground to stay on: a
/// small step (e.g. rocking wooden bridge planks), or as much as a steep
/// slope drops over the distance walked.
const STEP_DOWN: f32 = 0.24;
const STEP_DOWN_SLOPE: f32 = 1.25;
/// Maximum vertical lip a grounded walking body can automatically step up onto
/// (e.g. raised wooden bridge planks in `Wood_10` at +0.43..+0.56u above turf).
const STEP_UP: f32 = 0.65;

/// One move of one body: new speed and position from the requests and the
/// mechanics, then out of the level's surfaces.
pub(crate) struct Move<'a> {
    pub collision: &'a CollisionWorld,
    pub mechanics: Mechanics,
    pub dt: f32,
    pub exclude_actor: Option<usize>,
    pub allowed_sectors: Option<&'a [usize]>,
    /// Horizontal displacement multiplier (`1.0` normally, `1.55` for Super Speed).
    /// Applied strictly to step displacement without mutating stored `actor.speed`
    /// so scripts reading `GetSpeed` and calling `ImposeAbsoluteSpeed` every tick
    /// (e.g. helicopter hair) never compound exponentially.
    pub horiz_speed_scale: f32,
}

impl Move<'_> {
    /// Returns the new transform and speed. `active_zdm` lists which ZDM
    /// spheres are on this tick (from `actor.zones`); `primary_off` is true
    /// when zone 0 was explicitly forced off (`ForceDesactivationZDM(1)`).
    pub fn run(&self, transform: Mat4, scale: Vec3, speed: Vec3, body: &Body, active_zdm: u32, primary_off: bool, motion: &mut Motion) -> (Mat4, Vec3) {
        let m = &self.mechanics;
        let o = motion.overrides;
        let flags = (m.flags | o.on) & !o.off;
        let flag = |f: u32| flags & f != 0;
        let mut transform = transform;
        let prev_slide_ground = motion.report.ground.filter(|g| g.flags & surface::SLIDE != 0);

        // Carried by the moving SPO platform stood on. Carry position and yaw
        // around world Z, without pitching or rolling upright characters when a
        // wooden bridge plank (`NIK_mSpoPont`) rocks around X/Y (which would
        // otherwise tilt their local walk vector into bogus vertical `v.z` and
        // detach them from the bridge).
        if let Some((spo, then)) = motion.platform {
            if let Some(now) = self.collision.mover_delta(spo) {
                let step = now * then.inverse();
                // Ignore wrap-around teleports (e.g. `Fact_55` conveyor platforms
                // resetting 66u back to the start of the loop).
                if step.w_axis.truncate().length_squared() < 64.0 {
                    if transform.z_axis.z > 0.90 && prev_slide_ground.is_none() {
                        let carried_pos = step.transform_point3(transform.w_axis.truncate());
                        let carried_fwd = step.transform_vector3(transform.y_axis.truncate());
                        let flat_fwd = Vec3::new(carried_fwd.x, carried_fwd.y, 0.0).normalize_or(
                            Vec3::new(transform.y_axis.x, transform.y_axis.y, 0.0).normalize_or(Vec3::Y),
                        );
                        let right = flat_fwd.cross(Vec3::Z).normalize_or(Vec3::X);
                        transform = Mat4::from_cols(
                            right.extend(0.0),
                            flat_fwd.extend(0.0),
                            Vec3::Z.extend(0.0),
                            carried_pos.extend(1.0),
                        );
                    } else {
                        transform = step * transform;
                    }
                }
            }
        }

        let ticks = self.dt * 60.0;
        let inertia = |k: usize| o.inertia[k].unwrap_or(m.inertia[k]).clamp(0.0, 1.0);
        let rotation = Mat3::from_cols(
            transform.x_axis.truncate().normalize_or(Vec3::X),
            transform.y_axis.truncate().normalize_or(Vec3::Y),
            transform.z_axis.truncate().normalize_or(Vec3::Z),
        );
        let mut v = speed;
        // the move of its own this tick: the animation's step, turned into
        // the world, with a script's proposal along the axes it gives
        let animated = motion.animated.filter(|_| flag(mech::ANIMATION)).map(|a| transform.transform_vector3(a));
        let proposal = if motion.proposed.is_empty() { animated } else { Some(motion.proposed.apply(animated.unwrap_or(Vec3::ZERO), rotation)) };
        match proposal {
            Some(p) => {
                let vertical = p.z != 0.0 || (animated.is_some() && !flag(mech::GRAVITY));
                if !vertical && rotation.z_axis.z < 0.999 {
                    // Actor is pitched/banked (e.g. Teensie Highway `BEN_TonyHawk`
                    // riding a sloped rail): replace local XY velocity while keeping
                    // local Z (`z_axis`) velocity, so the previous tick's slope
                    // tangent `v.z` does not leak into `local_z` and compound into
                    // an upward launch when `ImposeSpeedY` runs next.
                    let mut v_loc = rotation.transpose() * v;
                    let p_loc = rotation.transpose() * p;
                    for k in 0..2 {
                        v_loc[k] = if flag(mech::INERTIA) {
                            p_loc[k] + (v_loc[k] - p_loc[k]) * inertia(k).powf(ticks)
                        } else {
                            p_loc[k]
                        };
                    }
                    v = rotation * v_loc;
                } else {
                    for k in 0..2 {
                        v[k] = if flag(mech::INERTIA) { p[k] + (v[k] - p[k]) * inertia(k).powf(ticks) } else { p[k] };
                    }
                    if vertical && !flag(mech::KEEP_Z_SPEED) {
                        v.z = if flag(mech::INERTIA) { p.z + (v.z - p.z) * inertia(2).powf(ticks) } else { p.z };
                    }
                }
            }
            None if prev_slide_ground.is_some() => {
                // On slippery `SLIDE` chutes, keep accumulated downhill speed
                // instead of zeroing `v.xy` every tick (even when `INERTIA` is
                // cleared or small during falling/cooldown rules).
                let drag = if flag(mech::INERTIA) { inertia(0).max(0.97) } else { 0.985 };
                let keep = drag.powf(ticks);
                v.x *= keep;
                v.y *= keep;
            }
            None if flag(mech::INERTIA) => {
                for k in 0..2 {
                    v[k] *= inertia(k).powf(ticks);
                }
            }
            // nothing carries the speed over (except ballistic SHOOT projectiles)
            None if flag(mech::SHOOT) => {}
            None => {
                if motion.imposed.own {
                    // For local-axis imposed motion on pitched actors (e.g. Teensie
                    // Highway `BEN_TonyHawk` riding an upward rail with `ImposeSpeedY`
                    // and no `INERTIA`), zero local XY while preserving local Z so
                    // rail tangent `v.z` does not feed back into `local_z`.
                    let z_axis = rotation.z_axis;
                    v = z_axis * v.dot(z_axis);
                } else {
                    // For world-axis motion (e.g. `Mic_mBadKart` driving via
                    // `ImposeAbsoluteSpeedXY` while banked to floor slopes), preserve
                    // strictly world `v.z`; projecting horizontal speed onto a tilted
                    // `z_axis` would pump horizontal speed into upward `v.z` every tick.
                    v.x = 0.0;
                    v.y = 0.0;
                }
            }
        }
        // without gravity, inertia or ballistic SHOOT nothing carries vertical speed either
        if !flag(mech::GRAVITY) && !flag(mech::INERTIA) && !flag(mech::KEEP_Z_SPEED) && !flag(mech::SHOOT) && prev_slide_ground.is_none() {
            v.z = proposal.map_or(0.0, |p| p.z);
        }
        if flag(mech::GRAVITY) {
            v.z -= o.gravity.unwrap_or(m.gravity) * self.dt;
        }
        // last, as the engine does: an imposed speed is the speed along its axes
        if !motion.imposed.is_empty() {
            // When a banked/tilted grounded actor (e.g. `Mic_mSnowSurf` or
            // `Mic_mIceGlob` aligned to a steep uphill ramp via
            // `SetFullPersoOrientation(ground_normal, ...)`) calls `ImposeSpeedY`
            // without imposing local Z, remove the inward normal component that
            // gravity just added into `v` before transforming into local axes;
            // otherwise `Request::apply` preserves negative `v_loc.z` and rotates
            // it into phantom horizontal uphill speed (`1/cos²(θ)` overshoot past
            // `mount_4x`'s breakable ice slab).
            if motion.on_ground && motion.imposed.own && motion.imposed.axes[2].is_none() && rotation.z_axis.z < 0.995 {
                let into = v.dot(rotation.z_axis);
                if into < 0.0 {
                    v -= rotation.z_axis * into;
                }
            }
            v = motion.imposed.apply(v, rotation);
            // `YLT_RaymanModel.rule[29]` imposes a strictly horizontal downhill
            // speed (`Vector_21 * min(20, Int_25 * 0.04)`, `z == 0`) while
            // sliding on a `SLIDE` chute. Project that speed down onto the
            // chute's tangent plane with a slight inward bias so Rayman hugs
            // steep 65° chutes instead of launching horizontally into mid-air
            // and immediately exiting `rule[29]` on `!CollideWithGround()`.
            if let Some(g) = prev_slide_ground {
                let n = g.normal.normalize_or(Vec3::Z);
                if n.z > 0.15 && n.z < 0.99 && v.z >= -0.05 {
                    let horiz = Vec3::new(v.x, v.y, 0.0);
                    let h_len = horiz.length();
                    if h_len > 1e-3 && horiz.dot(n) > 0.0 {
                        let slope_z = -(v.x * n.x + v.y * n.y) / n.z;
                        let tangent = Vec3::new(v.x, v.y, slope_z).normalize_or(horiz / h_len);
                        v = tangent * h_len - n * 1.5;
                    } else if h_len <= 1e-3 {
                        v -= n * 1.5;
                    }
                }
            }
        }
        if flag(mech::SPEED_LIMIT) {
            for k in 0..3 {
                let limit = o.speed_max.map_or(m.max_inertia[k], |s| s[k]);
                if limit > 0.0 {
                    v[k] = v[k].clamp(-limit, limit);
                }
            }
        }

        let position = transform.w_axis.truncate();
        // Matches `Rayman3.exe` `0x50a309..0x50a3c5`: world collision only runs
        // when at least one collision-enabled mechanics mode flag is active
        // (`GYMNASTICS | CLIMBING | ON_GROUND | COLLISION | SWIM | SPIDER | SHOOT`)
        // and `SetMechanicCollide(0)` has not disabled it. States with only
        // `ANIMATION` (e.g. `Hrolk.state12` waypoint spawn walk-in, `flags = 0x1`)
        // advance along their path without level-sphere push-out.
        let collides = (flags & (mech::COLLISION | mech::GYMNASTICS | mech::ON_GROUND | mech::CLIMBING | mech::SWIM | mech::SPIDER | mech::SHOOT) != 0)
            && (o.off & mech::COLLISION == 0);
        let Some(sphere) = body.spheres.first().filter(|_| !motion.ghost && !primary_off && collides) else {
            motion.report = CollisionReport::default();
            motion.on_ground = false;
            // Keep carrying an actor hanging on a moving SPO ledge while
            // `SetMechanicCollide(0)` and zero-gravity hang/climb are active
            // (`YLT_RaymanModel.rule[28]` -> `rule[23]`), refreshing the SPO
            // snapshot each tick until gravity resumes or `HierFreeFather`.
            motion.platform = if !motion.ghost && !flag(mech::GRAVITY) {
                motion.platform.and_then(|(spo, _)| self.collision.mover_delta(spo).map(|d| (spo, d)))
            } else {
                None
            };
            let step_v = Vec3::new(v.x * self.horiz_speed_scale, v.y * self.horiz_speed_scale, v.z);
            transform.w_axis = (position + step_v * self.dt).extend(1.0);
            return (transform, v);
        };
        let pass_grate = flag(mech::SPIDER) || flag(mech::SHOOT);
        // Zero-gravity climbing (`YLT_RaymanModel.rule[48]`/`rule[69]`) glides along
        // angled/overhanging climbable meshes in full 3D; flattening `Kind::Wall`
        // normals to horizontal strips inward tangent velocity and pulls Rayman
        // straight up into thin air off slanted ropes/nets (`mount_50`, `wood_19`,
        // `sea_10`, `tower_10`, `knaar_30`, `flash_10`, `moor_30`).
        let no_gravity = !flag(mech::GRAVITY);
        let on_climb_wall = no_gravity && (flag(mech::CLIMBING) || motion.report.wall.is_some_and(|w| w.flags & surface::CLIMBABLE_WALL != 0));
        let radius = sphere.radius * scale.max_element().max(1e-3);
        let offset = transform.transform_vector3(sphere.centre * scale);
        let prev_centre = position + offset;
        let mut centre = prev_centre;
        let v_before_col = v;
        let step_v = Vec3::new(v.x * self.horiz_speed_scale, v.y * self.horiz_speed_scale, v.z);
        let delta = step_v * self.dt;
        let banked = rotation.z_axis.z < 0.995;
        let steps = ((delta.length() / (radius * 0.5)).ceil() as usize).clamp(1, 32);
        let mut report = CollisionReport::default();
        for _ in 0..steps {
            let step_prev = centre;
            centre += delta / steps as f32;
            resolve(self.collision, self.exclude_actor, self.allowed_sectors, step_prev, &mut centre, radius, sphere.flags, pass_grate, no_gravity, on_climb_wall, banked, &mut v, &mut report);
        }
        // Low step-up for grounded walking (e.g. stepping from grass onto raised
        // wooden bridge planks in `Wood_10`): when a horizontal step hits a low
        // lip (`<= STEP_UP`), sweep UP -> ACROSS -> DOWN and accept the stepped
        // pose only if it makes strictly more horizontal progress onto genuinely
        // walkable, non-slide, non-water ground without clipping a ceiling.
        if motion.on_ground
            && prev_slide_ground.is_none()
            && v_before_col.z <= 0.5
            && report.wall.is_some_and(|w| w.actor.is_none() && w.normal.z >= 0.70)
            && !flag(mech::CLIMBING)
            && !flag(mech::SWIM)
            && !flag(mech::GYMNASTICS)
            && !flag(mech::SHOOT)
        {
            let delta_xy = Vec3::new(delta.x, delta.y, 0.0);
            let want_sq = delta_xy.length_squared();
            let blocked_prog = (centre - prev_centre).truncate().dot(delta_xy.truncate());
            if want_sq > 1e-6 && blocked_prog < want_sq * 0.85 {
                let mut sc = prev_centre;
                let mut sv = Vec3::new(0.0, 0.0, 1.0);
                let mut srep = CollisionReport::default();
                let up_steps = 2;
                for _ in 0..up_steps {
                    let prev_s = sc;
                    sc.z += STEP_UP / up_steps as f32;
                    resolve(self.collision, self.exclude_actor, self.allowed_sectors, prev_s, &mut sc, radius, sphere.flags, pass_grate, false, false, false, &mut sv, &mut srep);
                }
                let lifted = sc.z - prev_centre.z;
                if lifted > 0.06 {
                    sv = Vec3::new(v_before_col.x, v_before_col.y, 0.0);
                    let mut across_rep = CollisionReport::default();
                    for _ in 0..steps {
                        let prev_s = sc;
                        sc += delta_xy / steps as f32;
                        resolve(self.collision, self.exclude_actor, self.allowed_sectors, prev_s, &mut sc, radius, sphere.flags, pass_grate, false, false, false, &mut sv, &mut across_rep);
                    }
                    let down_steps = 3;
                    let mut down_rep = CollisionReport::default();
                    let mut down_v = Vec3::new(0.0, 0.0, -1.0);
                    for _ in 0..down_steps {
                        let prev_s = sc;
                        sc.z -= lifted / down_steps as f32;
                        resolve(self.collision, self.exclude_actor, self.allowed_sectors, prev_s, &mut sc, radius, sphere.flags, pass_grate, false, false, false, &mut down_v, &mut down_rep);
                        if down_rep.ground.is_some() {
                            break;
                        }
                    }
                    let step_prog = (sc - prev_centre).truncate().dot(delta_xy.truncate());
                    let stepped_dz = sc.z - prev_centre.z;
                    let walkable_step = down_rep.ground.is_some_and(|g| {
                        g.actor.is_none()
                            && g.flags & (surface::WATER | surface::SLIDE) == 0
                            && g.normal.z >= 0.85
                    });
                    if walkable_step
                        && stepped_dz > 0.02
                        && stepped_dz <= STEP_UP + 0.02
                        && step_prog > blocked_prog + 1e-4
                    {
                        centre = sc;
                        v.x = sv.x;
                        v.y = sv.y;
                        v.z = v.z.max(0.0);
                        report.ground = down_rep.ground;
                        report.wall = across_rep.wall;
                        report.ceiling = report.ceiling.or(srep.ceiling).or(across_rep.ceiling);
                    }
                }
            }
        }
        // walking down a slope or off a small step: stay on the ground.
        // On `SLIDE` chutes, also probe along the previous slope normal `-n` so
        // `SetFullPersoOrientation(n, ...)` tilting Rayman's ZDM sphere outward
        // on tick 1 of `rule[29]` never detaches him from a steep 65° chute.
        if let Some(prev_g) = prev_slide_ground.filter(|_| report.ground.is_none() && v.z <= 0.5) {
            let n = prev_g.normal.normalize_or(Vec3::Z);
            let probe = self
                .collision
                .ray_in_sectors_excluding(self.exclude_actor, self.allowed_sectors, centre, centre - n * (radius + 1.05), true)
                .or_else(|| {
                    let reach = 0.65 + Vec3::new(delta.x, delta.y, 0.0).length() * 3.5;
                    self.collision.ray_in_sectors_excluding(self.exclude_actor, self.allowed_sectors, centre, centre - Vec3::Z * (radius + reach), true)
                });
            if let Some(hit) = probe {
                if Kind::of_surface(hit.normal, hit.flags) == Kind::Ground && !ignored_surface(hit.flags, pass_grate) && hit.flags & surface::WATER == 0 {
                    centre = hit.point + hit.normal.normalize_or(Vec3::Z) * radius;
                    report.ground = Some(Touch { point: hit.point, normal: hit.normal, flags: hit.flags, zdm_flags: sphere.flags, ai_type: hit.ai_type, mover: None, spo: hit.spo, actor: hit.actor });
                    resolve(self.collision, self.exclude_actor, self.allowed_sectors, centre, &mut centre, radius, sphere.flags, pass_grate, no_gravity, on_climb_wall, banked, &mut v, &mut report);
                }
            }
        } else if (motion.on_ground || (flag(mech::ON_GROUND) && !flag(mech::GRAVITY)))
            && report.ground.is_none()
            && (v.z <= 0.15 || (motion.on_ground && flag(mech::ON_GROUND) && v.dot(rotation.z_axis) <= 0.15))
        {
            let prev_n = motion.report.ground.map_or(Vec3::Z, |g| g.normal.normalize_or(Vec3::Z));
            let reach = STEP_DOWN + Vec3::new(delta.x, delta.y, 0.0).length() * STEP_DOWN_SLOPE;
            let probe_ground = |p: Vec3| {
                self.collision
                    .ray_in_sectors_excluding(self.exclude_actor, self.allowed_sectors, p, p - Vec3::Z * (radius + reach), true)
                    .filter(|hit| {
                        let drop = (centre.z - radius) - hit.point.z;
                        // On flat horizontal dynamic actors (e.g. `Mic_mFallingPlank` in
                        // `sk8_10`/`sk8_20` plummeting at `-0.52u/tick`), cap snap-down at
                        // `STEP_DOWN` (0.24u) instead of `STEP_DOWN_SLOPE` so a falling rail
                        // never glues and drags Rayman downward before he can jump.
                        let flat_drop_ok = hit.actor.is_none() || prev_n.z < 0.96 || hit.normal.z < 0.96 || drop <= STEP_DOWN;
                        Kind::of_surface(hit.normal, hit.flags) == Kind::Ground
                            && !ignored_surface(hit.flags, pass_grate)
                            && hit.flags & surface::WATER == 0
                            && hit.point.z + radius <= centre.z + 0.05
                            && flat_drop_ok
                    })
            };
            // Probe center first; if a zero-radius ray slips through a narrow
            // seam between rocking wooden bridge planks (`NIK_mSpoPont`), check
            // a tight foot-ring around the sphere center and take the highest plank.
            let hit = probe_ground(centre).or_else(|| {
                let r_off = radius * 0.35;
                let mut best: Option<crate::collide::RayHit> = None;
                for off in [Vec3::new(r_off, 0.0, 0.0), Vec3::new(-r_off, 0.0, 0.0), Vec3::new(0.0, r_off, 0.0), Vec3::new(0.0, -r_off, 0.0)] {
                    if let Some(h) = probe_ground(centre + off) {
                        if best.as_ref().is_none_or(|b| h.point.z > b.point.z) {
                            best = Some(h);
                        }
                    }
                }
                best
            });
            if let Some(hit) = hit {
                centre.z = hit.point.z + radius;
                report.ground = Some(Touch { point: hit.point, normal: hit.normal, flags: hit.flags, zdm_flags: sphere.flags, ai_type: hit.ai_type, mover: hit.mover, spo: hit.spo, actor: hit.actor });
                resolve(self.collision, self.exclude_actor, self.allowed_sectors, centre, &mut centre, radius, sphere.flags, pass_grate, no_gravity, on_climb_wall, banked, &mut v, &mut report);
            }
        }
        // NeverFall (exe 0x515a42): if the character was on the ground and this
        // horizontal move puts its centre past the edge with no ground below,
        // hold it back on the edge
        if flag(mech::NEVER_FALL) && motion.on_ground && v.z <= 0.0 {
            let reach = STEP_DOWN + Vec3::new(delta.x, delta.y, 0.0).length() * STEP_DOWN_SLOPE;
            let ground_under = |p: Vec3| {
                self.collision
                    .ray_in_sectors_excluding(self.exclude_actor, self.allowed_sectors, p, p - Vec3::Z * (radius + reach), true)
                    .filter(|h| Kind::of(h.normal) == Kind::Ground && h.flags & surface::NO_COLLISION == 0 && h.flags & surface::WATER == 0)
            };
            if ground_under(centre).is_none() {
                centre.x = prev_centre.x;
                centre.y = prev_centre.y;
                v.x = 0.0;
                v.y = 0.0;
                if let Some(hit) = ground_under(centre) {
                    centre.z = hit.point.z + radius;
                    report.ground = Some(Touch { point: hit.point, normal: hit.normal, flags: hit.flags, zdm_flags: sphere.flags, ai_type: hit.ai_type, mover: None, spo: hit.spo, actor: hit.actor });
                }
            }
        }
        // Slippery surfaces (surface::SLIDE, steep slope past card.slope_limit,
        // or script SetMechanicSlide): accelerate downhill along the slope.
        if let Some(ground) = report.ground {
            let is_slide_mat = ground.flags & surface::SLIDE != 0;
            let past_limit = m.slope_limit > 0.0 && ground.normal.z < m.slope_limit;
            let forced_slide = o.slide.is_some_and(|s| s > 0.0);
            if (is_slide_mat || past_limit || forced_slide) && ground.normal.z < 0.999 {
                let n = ground.normal.normalize_or(Vec3::Z);
                let down = Vec3::NEG_Z - n * Vec3::NEG_Z.dot(n);
                let strength = o.slide.unwrap_or(if is_slide_mat { 1.0 } else { 0.55 }).clamp(0.0, 2.0);
                let g = o.gravity.unwrap_or(m.gravity);
                v += down * (g * strength * self.dt);
                for k in 0..3 {
                    if let Some(sf) = o.slide_factor[k] {
                        v[k] *= sf.clamp(0.0, 1.0).powf(ticks);
                    }
                }
            }
        }
        if let Some(ground) = report.ground {
            if banked || ground.flags & surface::SLIDE != 0 || ground.normal.z < GROUND_COS {
                // On `SLIDE` chutes or slope-aligned banked actors (e.g.
                // `Mic_mSnowSurf` / `Mic_mIceGlob` / `BEN_TonyHawk`), project
                // out only the inward slope-normal velocity so downhill slides
                // stay smooth and uphill ramps never accumulate inward gravity.
                let n = ground.normal.normalize_or(Vec3::Z);
                let into = v.dot(n);
                if into < 0.0 {
                    v -= n * into;
                }
            } else if v.z < 0.0 {
                v.z = 0.0;
            }
        }
        let stood = report.ground.is_some();
        let mut new_pos = centre - offset;
        // Ceiling vine / gymnastics traversal (`mech::GYMNASTICS` without `GRAVITY`,
        // e.g. `rayman.state7`/`state8` in `intro_20`): follow sloped and stepped
        // `HANGABLE_CEILING` undersides at the actual hand sensor XY (`sphere[1]`,
        // which `YLT rule[22]` offsets 1u forward in the climb direction) so Rayman's
        // hand sphere stays continuously in contact with rising ceilings.
        if flag(mech::GYMNASTICS) && !flag(mech::GRAVITY) {
            let (hand_world, hand_top) = match body.spheres.get(1) {
                Some(s) => (
                    new_pos + transform.transform_vector3(Vec3::new(s.centre.x * scale.x, s.centre.y * scale.y, 0.0)),
                    (s.centre.z + s.radius) * scale.z,
                ),
                None => (new_pos, 2.7),
            };
            let cast_up = |xy: Vec3| {
                self.collision.ray_where_in_sectors(
                    self.allowed_sectors,
                    xy + Vec3::Z * 1.2,
                    xy + Vec3::Z * (hand_top + 2.5),
                    true,
                    |f| f & surface::HANGABLE_CEILING != 0 && f & surface::NO_COLLISION == 0,
                )
            };
            let hit = cast_up(hand_world).or_else(|| cast_up(new_pos));
            if let Some(hit) = hit {
                if hit.normal.z < -0.2 {
                    let target_z = hit.point.z - hand_top + 0.14;
                    let max_step = 14.0 * self.dt;
                    new_pos.z += (target_z - new_pos.z).clamp(-max_step, max_step);
                }
            }
        }
        transform.w_axis = new_pos.extend(1.0);
        // secondary active ZDM spheres (head/ceiling sensor, hand ledge-grab
        // sensors, climbable wall sensor, swimming depth sensor): report
        // contacts without pushing the body
        if active_zdm & !1 != 0 && body.spheres.len() > 1 {
            let mut contacts = Vec::new();
            let s_scale = scale.max_element().max(1e-3);
            for (i, s) in body.spheres.iter().enumerate().skip(1) {
                if i >= 32 || active_zdm & (1 << i) == 0 || s.radius <= 0.0 {
                    continue;
                }
                let sc = new_pos + transform.transform_vector3(s.centre * scale);
                let sr = s.radius * s_scale;
                contacts.clear();
                self.collision.contacts_in_sectors(self.exclude_actor, self.allowed_sectors, sc, sr, SKIN, &mut contacts);
                for c in &contacts {
                    if ignored_surface(c.flags, pass_grate) {
                        continue;
                    }
                    if c.is_water() {
                        if report.water.is_none() || (s.flags & surface::WATER != 0 && c.flags & 0x2000 != 0) {
                            report.water = Some(Touch::of(c, s.flags));
                        }
                        continue;
                    }
                    match contact_kind(c, sc, sr) {
                        Kind::Ground => {
                            if report.ground.is_none() && (c.flags & (surface::GRABBABLE_LEDGE | surface::TRAMPOLINE) != 0 || s.flags & 0x0008 != 0) {
                                report.ground = Some(Touch::of(c, s.flags));
                            }
                        }
                        Kind::Wall => {
                            merge_wall_touch(&mut report.wall, c, s.flags);
                        }
                        Kind::Ceiling => {
                            // Horizontal proximity/radar spheres (`flags & 0x0008`, 2u out around
                            // Rayman) probe nearby ledges/walls and must not report plain solid
                            // overhead ceilings — otherwise `YLT_RaymanModel.rule[17]` aborts
                            // ladder-top vaults on tick 1 when the forward sphere reaches beneath
                            // the upper platform overhang. Still allow `HANGABLE_CEILING` (`0x0020`,
                            // e.g. `intro_20` overhead ceiling vines) on hand spheres!
                            if (s.flags & 0x0008 == 0 || c.flags & surface::HANGABLE_CEILING != 0)
                                && (report.ceiling.is_none()
                                    || (c.flags & surface::HANGABLE_CEILING != 0
                                        && report.ceiling.is_some_and(|t| t.flags & surface::HANGABLE_CEILING == 0)))
                            {
                                report.ceiling = Some(Touch::of(c, s.flags));
                            }
                        }
                    }
                }
            }
        }
        // Track moving SPO platforms from standing ground, hand ledge-grab
        // spheres, climbable walls, and hangable ceilings. Preserve carry
        // through zero-gravity hang/climb frames (like `rayman.state12`/`state16`,
        // where `ON_GROUND` is off and `report.ground` is `None`), without
        // clinging to an old plank after stepping onto static ground or running.
        let platform_spo = report
            .ground
            .and_then(|g| g.mover)
            .or_else(|| report.wall.filter(|w| w.flags & surface::CLIMBABLE_WALL != 0).and_then(|w| w.mover))
            .or_else(|| report.ceiling.filter(|c| c.flags & surface::HANGABLE_CEILING != 0).and_then(|c| c.mover))
            .or_else(|| {
                (report.ground.is_none() && !flag(mech::ON_GROUND) && !flag(mech::GRAVITY) && report.water.is_none())
                    .then(|| motion.platform.map(|(spo, _)| spo))
                    .flatten()
            });
        let platform = platform_spo.and_then(|spo| self.collision.mover_delta(spo).map(|d| (spo, d)));
        motion.on_ground = stood;
        motion.platform = platform;
        motion.report = report;
        (transform, v)
    }
}

/// Invisible barriers/grates (0x0018 = WALL | PASS_PROJECTILE) block characters
/// but let projectiles/fists (which enable `mech::SPIDER` / `mech::SHOOT`) pass
/// straight through (exe `0x50f53e..0x50f57a`).
const GRATE_WALL: u16 = surface::WALL | surface::PASS_PROJECTILE;

fn ignored_surface(flags: u16, pass_grate: bool) -> bool {
    flags & surface::NO_COLLISION != 0 || (pass_grate && flags & GRATE_WALL == GRATE_WALL)
}

const WALL_SPECIAL_MASK: u16 = surface::CLIMBABLE_WALL | surface::WALL | surface::ELECTRIC;

/// Merges a wall contact into `slot`, keeping climbable/ladder bits (`0x48` / `0xc0`)
/// from being masked by an adjacent plain wall contact on the same tick.
fn merge_wall_touch(slot: &mut Option<Touch>, c: &Contact, zdm_flags: u16) {
    match slot {
        None => *slot = Some(Touch::of(c, zdm_flags)),
        Some(existing) => {
            let new_climb = c.flags & surface::CLIMBABLE_WALL != 0;
            let old_climb = existing.flags & surface::CLIMBABLE_WALL != 0;
            let new_bits = (c.flags & WALL_SPECIAL_MASK).count_ones();
            let old_bits = (existing.flags & WALL_SPECIAL_MASK).count_ones();
            if (new_climb && !old_climb)
                || (new_climb == old_climb && (new_bits > old_bits || (c.flags != 0 && existing.flags == 0)))
            {
                let mut merged = Touch::of(c, zdm_flags);
                if existing.normal.dot(c.face) > 0.7 {
                    merged.flags |= existing.flags & WALL_SPECIAL_MASK;
                }
                *existing = merged;
            } else if existing.normal.dot(c.face) > 0.7 {
                existing.flags |= c.flags & WALL_SPECIAL_MASK;
            }
        }
    }
}

/// Classifies a sphere-triangle contact as Ground, Wall, or Ceiling.
/// When a sphere rolls over a convex ramp crest or curved stair seam between
/// walkable floor triangles (`c.face` is Ground), the closest point lies on the
/// shared triangle edge beneath the sphere's equator, tilting `c.push` below
/// `GROUND_COS`. Classifying those foot-level floor-edge contacts as Ground
/// stops small-radius vehicles like `Mic_mRayKart` (`radius = 0.30`) from
/// triggering false wall bounces/crashes on ramps and stairs while keeping
/// genuine raised step lips (`point.z > foot_z + radius * 0.50`, e.g. `Wood_10`
/// wooden bridge planks) routed through `STEP_UP`.
///
/// Symmetrically, when climbing or jumping up past a vertical/climbable wall
/// seam (`c.face` is Wall, not Ceiling), grazing the bottom edge of the upper
/// wall triangle points `c.push` downward (`< -CEILING_COS`). Keeping those
/// contacts classified as Wall stops Rayman from bonking his head and aborting
/// ladder-top jumps (`rule[17]` / `rule[3]` `CollideWithCeiling()`) on flat
/// vertical walls (such as `Fact_22`'s rising-lava climb panels).
fn contact_kind(c: &Contact, centre: Vec3, radius: f32) -> Kind {
    let by_push = Kind::of_surface(c.push, c.flags);
    if by_push == Kind::Ground {
        return Kind::Ground;
    }
    let by_face = Kind::of_surface(c.face, c.flags);
    if by_push == Kind::Ceiling && by_face == Kind::Wall && c.flags & surface::HANGABLE_CEILING == 0 {
        return Kind::Wall;
    }
    if by_face == Kind::Ground && c.push.z > 0.15 {
        let foot_z = centre.z - radius;
        if c.point.z <= foot_z + radius * 0.50 {
            return Kind::Ground;
        }
    }
    by_push
}

/// Pushes a sphere out of what it is in, takes away the speed into those
/// surfaces and notes what it touches.
fn resolve(
    collision: &CollisionWorld,
    exclude_actor: Option<usize>,
    allowed_sectors: Option<&[usize]>,
    prev_centre: Vec3,
    centre: &mut Vec3,
    radius: f32,
    zdm_flags: u16,
    pass_grate: bool,
    no_gravity: bool,
    on_climb_wall: bool,
    banked: bool,
    v: &mut Vec3,
    report: &mut CollisionReport,
) {
    let mut contacts = Vec::new();
    for _ in 0..4 {
        contacts.clear();
        collision.contacts_in_sectors(exclude_actor, allowed_sectors, *centre, radius, SKIN, &mut contacts);
        let mut deepest: Option<Contact> = None;
        for c in &contacts {
            if ignored_surface(c.flags, pass_grate) {
                continue;
            }
            if c.is_water() {
                if report.water.is_none() || c.flags & 0x2000 != 0 {
                    report.water = Some(Touch::of(c, zdm_flags));
                }
                continue;
            }
            // One-way collision surfaces only block bodies approaching from
            // their front side. When a sphere starts behind the triangle plane
            // or is emerging straight out the front face after passing through
            // from behind (e.g. a Shock Rocket entering `Knaar_10`'s gong
            // alcove past `node[281]`'s `-X`-facing backface), let it pass.
            let prev_side = (prev_centre - c.point).dot(c.face);
            let moving_out = (*centre - prev_centre).dot(c.face) > 1e-4;
            if prev_side < -0.02 || (prev_side < radius * 0.75 && moving_out) {
                continue;
            }
            match contact_kind(c, *centre, radius) {
                Kind::Ground => {
                    if report.ground.is_none()
                        || (c.flags & surface::SLIDE != 0 && report.ground.is_some_and(|t| t.flags & surface::SLIDE == 0))
                        || (c.flags != 0 && report.ground.is_some_and(|t| t.flags == 0))
                    {
                        report.ground = Some(Touch::of(c, zdm_flags));
                    }
                }
                Kind::Wall => merge_wall_touch(&mut report.wall, c, zdm_flags),
                Kind::Ceiling => {
                    if report.ceiling.is_none() || (c.flags != 0 && report.ceiling.is_some_and(|t| t.flags == 0)) {
                        report.ceiling = Some(Touch::of(c, zdm_flags));
                    }
                }
            }
            if c.depth > 0.0 && deepest.as_ref().is_none_or(|d| c.depth > d.depth) {
                deepest = Some(*c);
            }
        }
        let Some(c) = deepest else { break };
        match contact_kind(&c, *centre, radius) {
            Kind::Ground => {
                if banked || c.flags & surface::SLIDE != 0 || c.push.z < GROUND_COS {
                    // `SLIDE` chute, banked/slope-aligned actor, or convex floor/ramp
                    // seam: push along the contact push vector so we never divide by
                    // `push.z` and inflate uphill slope speed by `1/cos(θ)`.
                    *centre += c.push * c.depth;
                    if banked || c.flags & surface::SLIDE != 0 || c.face.z < GROUND_COS {
                        // Preserve tangent velocity along the slope without letting
                        // inward gravity accumulate across ticks.
                        let into = v.dot(c.push);
                        if into < 0.0 {
                            *v -= c.push * into;
                        }
                    } else if v.z < 0.0 {
                        // Walkable floor/ramp convex edge: keep horizontal drive speed.
                        v.z = 0.0;
                    }
                } else {
                    // ground holds the body up without letting it slide down a slope
                    centre.z += c.depth / c.push.z;
                    if v.z < 0.0 {
                        v.z = 0.0;
                    }
                }
            }
            Kind::Ceiling => {
                *centre += c.push * c.depth;
                let into = v.dot(c.push);
                if into < 0.0 {
                    *v -= c.push * into;
                }
            }
            Kind::Wall => {
                if on_climb_wall || (no_gravity && c.flags & surface::CLIMBABLE_WALL != 0) {
                    // Climbing an angled or overhanging wall (`CLIMBABLE_WALL` or flush
                    // cliff backing behind a climbable net): resolve along the true 3D
                    // contact normal so tangent velocity glides cleanly up/down the slant
                    // instead of stripping horizontal motion and pushing Rayman vertically
                    // off the surface.
                    *centre += c.push * c.depth;
                    let into = v.dot(c.push);
                    if into < 0.0 {
                        *v -= c.push * into;
                    }
                    continue;
                }
                // a wall (or a slope too steep to stand on) stops the body
                // across, never lifts it: out along the level, and only the
                // speed into it goes, so gravity slides it down a steep slope
                // instead of the walk carrying it up. If `c.push` is steeply
                // downward from grazing the bottom edge of a vertical wall,
                // push cleanly out along `c.face`'s horizontal normal instead
                // of bonking downward.
                let mut across = Vec3::new(c.push.x, c.push.y, 0.0);
                let out = across.length();
                if c.push.z < -0.5 && out < 0.45 {
                    let face_xy = Vec3::new(c.face.x, c.face.y, 0.0);
                    let face_len = face_xy.length();
                    if face_len > 1e-4 {
                        let dir = face_xy / face_len;
                        *centre += dir * c.depth;
                        let into = v.dot(dir);
                        if into < 0.0 {
                            *v -= dir * into;
                        }
                        continue;
                    }
                }
                if out < 1e-4 {
                    *centre += c.push * c.depth;
                    continue;
                }
                across /= out;
                *centre += across * (c.depth / out).min(c.depth * 4.0);
                let into = v.dot(across);
                if into < 0.0 {
                    *v -= across * into;
                }
            }
        }
    }
}

/// How far a transform has to turn about the vertical, the short way, to look
/// along a horizontal direction (radians, counter-clockwise positive).
/// Characters look along their −Y axis.
pub fn turn_to(m: &Mat4, direction: Vec3) -> f32 {
    let raw_look = -m.y_axis.truncate();
    let look = if raw_look.x * raw_look.x + raw_look.y * raw_look.y > 1e-6 {
        raw_look
    } else {
        m.z_axis.truncate()
    };
    let now = look.y.atan2(look.x);
    let want = direction.y.atan2(direction.x);
    let mut d = want - now;
    while d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    }
    while d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d
}

/// Turns a transform about the vertical towards a horizontal direction, at
/// most `max` radians.
pub fn turn_toward(m: Mat4, direction: Vec3, max: f32) -> Mat4 {
    let angle = turn_to(&m, direction).clamp(-max, max);
    if angle.abs() < 1e-6 {
        return m;
    }
    let position = m.w_axis;
    let mut out = Mat4::from_rotation_z(angle) * Mat4::from_cols(m.x_axis, m.y_axis, m.z_axis, glam::Vec4::W);
    out.w_axis = position;
    out
}

/// The speed that throws something from `from` to `to` so that it rises
/// `height` above the higher of the two (`JumpImpulsion`). An estimate: the
/// original's formula is not known.
pub fn jump_impulse(from: Vec3, to: Vec3, height: f32, gravity: f32) -> Vec3 {
    let g = gravity.max(0.1);
    let apex = from.z.max(to.z) + height.max(0.0);
    let up = (2.0 * g * (apex - from.z)).max(0.0).sqrt();
    let time = up / g + (2.0 * (apex - to.z).max(0.0) / g).sqrt();
    let flat = Vec3::new(to.x - from.x, to.y - from.y, 0.0);
    let across = if time > 1e-4 { flat / time } else { Vec3::ZERO };
    Vec3::new(across.x, across.y, up)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collide::Surface;

    fn card(flags: u32, gravity: f32, inertia: [f32; 3]) -> Mechanics {
        Mechanics { kind: 1, flags, gravity, max_rebound: 0.0, slope_limit: 1.0, inertia, tilt_intensity: 0.0, tilt_inertia: 0.0, tilt_origin: 0.0, max_inertia: [40.0; 3] }
    }

    fn floor() -> CollisionWorld {
        let mut w = CollisionWorld::default();
        let (a, b, c, d) = (Vec3::new(-50.0, -50.0, 0.0), Vec3::new(50.0, -50.0, 0.0), Vec3::new(50.0, 50.0, 0.0), Vec3::new(-50.0, 50.0, 0.0));
        w.add(Surface { a, b, c, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        w.add(Surface { a, b: c, c: d, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        // a wall at x = 5 facing −X
        let (e, f, g, h) = (Vec3::new(5.0, -50.0, 0.0), Vec3::new(5.0, 50.0, 0.0), Vec3::new(5.0, 50.0, 10.0), Vec3::new(5.0, -50.0, 10.0));
        w.add(Surface { a: e, b: g, c: f, normal: -Vec3::X, flags: 0, ai_type: 0, spo: None });
        w.add(Surface { a: e, b: h, c: g, normal: -Vec3::X, flags: 0, ai_type: 0, spo: None });
        w
    }

    fn rayman() -> Body {
        Body { spheres: vec![BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0x4001 }] }
    }

    #[test]
    fn a_body_falls_lands_and_walks_into_a_wall() {
        let world = floor();
        let mv = Move { collision: &world, mechanics: card(mech::GRAVITY | mech::COLLISION, 25.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion::default();
        let (mut t, mut v) = (Mat4::from_translation(Vec3::new(0.0, 0.0, 3.0)), Vec3::ZERO);
        for _ in 0..120 {
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        assert!(motion.on_ground);
        assert!(t.w_axis.z.abs() < 0.05, "standing at {}", t.w_axis.z);
        assert!(v.z.abs() < 1e-4);
        // walk along +X for two seconds: stops at the wall, still on the ground
        for _ in 0..120 {
            motion.proposed = Request::world(Vec3::new(6.0, 0.0, 0.0));
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        assert!((t.w_axis.x - 4.2).abs() < 0.05, "stopped at {}", t.w_axis.x);
        assert!(motion.report.wall.is_some() && motion.on_ground);
        // it didn't turn by itself
        assert!((-t.y_axis.truncate()).dot(-Vec3::Y) > 0.99);
    }

    /// The floor with a slope of `degrees` rising along +X from x = 2.
    fn ramp(degrees: f32) -> CollisionWorld {
        let mut w = CollisionWorld::default();
        let (a, b, c, d) = (Vec3::new(-50.0, -50.0, 0.0), Vec3::new(2.0, -50.0, 0.0), Vec3::new(2.0, 50.0, 0.0), Vec3::new(-50.0, 50.0, 0.0));
        w.add(Surface { a, b, c, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        w.add(Surface { a, b: c, c: d, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        let (t, rise) = (degrees.to_radians().tan(), 20.0);
        let (e, f) = (Vec3::new(2.0 + rise / t, -50.0, rise), Vec3::new(2.0 + rise / t, 50.0, rise));
        let normal = (f - c).cross(e - c).normalize();
        let normal = if normal.z < 0.0 { -normal } else { normal };
        w.add(Surface { a: b, b: e, c: f, normal, flags: 0, ai_type: 0, spo: None });
        w.add(Surface { a: b, b: f, c, normal, flags: 0, ai_type: 0, spo: None });
        w
    }

    /// Walks along +X for `seconds`; returns where it ended up.
    fn walk_up(world: &CollisionWorld, from: Vec3, seconds: f32) -> (Mat4, Motion) {
        let mv = Move { collision: world, mechanics: card(mech::GRAVITY | mech::ON_GROUND, 25.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion::default();
        let (mut t, mut v) = (Mat4::from_translation(from), Vec3::ZERO);
        for _ in 0..(seconds * 60.0) as usize {
            motion.proposed = Request::world(Vec3::new(6.0, 0.0, 0.0));
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        (t, motion)
    }

    #[test]
    fn walking_goes_up_gentle_slopes_but_not_steep_ones() {
        // 30°: walked up, standing on it
        let (t, motion) = walk_up(&ramp(30.0), Vec3::ZERO, 2.0);
        assert!(t.w_axis.z > 3.0, "climbed to {}", t.w_axis.z);
        assert!(motion.on_ground);
        // 60°: stopped at its foot, however long it walks into it
        let (t, motion) = walk_up(&ramp(60.0), Vec3::ZERO, 3.0);
        assert!(t.w_axis.z < 0.3, "glided up to {}", t.w_axis.z);
        assert!(motion.report.wall.is_some());
        // put on the steep slope, it slides down it
        let (t, _) = walk_up(&ramp(60.0), Vec3::new(4.0, 0.0, 3.0), 0.0);
        let mv = Move { collision: &ramp(60.0), mechanics: card(mech::GRAVITY | mech::ON_GROUND, 25.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let (mut t, mut v, mut motion) = (t, Vec3::ZERO, Motion::default());
        for _ in 0..180 {
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        assert!(t.w_axis.z < 0.3 && t.w_axis.x < 2.5, "still on the slope at {}", t.w_axis);
    }

    #[test]
    fn an_animation_moves_its_character_along_where_it_looks() {
        let world = floor();
        // Rayman's walking card: animation, gravity, on ground...
        let mv = Move { collision: &world, mechanics: card(0x2825, 9.81, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion { on_ground: true, ..Default::default() };
        // looking along +X (its −Y axis turned there)
        let mut t = turn_toward(Mat4::IDENTITY, Vec3::X, 4.0);
        let mut v = Vec3::ZERO;
        for _ in 0..60 {
            // the run animation: 0.225 a frame at 60 frames a second
            motion.animated = Some(Vec3::new(0.0, -0.225 * 60.0, 0.0));
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        // ran up to the wall at x = 5 (body radius 0.8), on the ground
        assert!((t.w_axis.x - 4.2).abs() < 0.05, "at {}", t.w_axis.x);
        assert!(t.w_axis.y.abs() < 1e-3 && motion.on_ground);
        // a script's proposal wins over the animation
        motion.animated = Some(Vec3::new(0.0, -13.5, 0.0));
        motion.proposed = Request::world(Vec3::new(-3.0, 0.0, 0.0));
        (_, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
        assert!((v.x + 3.0).abs() < 1e-4);
        // without the flag the animation doesn't move it
        let still = Move { mechanics: card(mech::GRAVITY | mech::ON_GROUND, 9.81, [0.0; 3]), ..mv };
        let mut motion = Motion { on_ground: true, animated: Some(Vec3::new(0.0, -13.5, 0.0)), ..Default::default() };
        let (_, v) = still.run(Mat4::IDENTITY, Vec3::ONE, Vec3::ZERO, &rayman(), 1, false, &mut motion);
        assert!(v.length() < 1e-4);
    }

    #[test]
    fn inertia_one_keeps_an_imposed_jump() {
        let world = floor();
        let mv = Move { collision: &world, mechanics: card(mech::GRAVITY | mech::INERTIA | mech::COLLISION, 25.0, [1.0, 1.0, 1.0]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion { on_ground: true, ..Default::default() };
        let (mut t, mut v) = (Mat4::IDENTITY, Vec3::ZERO);
        motion.imposed = Request::world(Vec3::new(-3.0, 0.0, 10.0));
        (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
        motion.clear_requests();
        let mut top: f32 = 0.0;
        for _ in 0..30 {
            motion.proposed = Request::world(Vec3::ZERO);
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
            top = top.max(t.w_axis.z);
        }
        // 10 up against 25 down rises 2 units; the proposal didn't stop it
        assert!((top - 2.0).abs() < 0.2, "rose {top}");
        assert!((v.x + 3.0).abs() < 1e-4);
    }

    #[test]
    fn jump_impulse_reaches_its_target() {
        let (from, to) = (Vec3::ZERO, Vec3::new(6.0, 0.0, 1.0));
        let v = jump_impulse(from, to, 2.0, 25.0);
        // fly it
        let (mut p, mut s, dt) = (from, v, 1.0 / 600.0);
        let mut best = f32::MAX;
        for _ in 0..6000 {
            s.z -= 25.0 * dt;
            p += s * dt;
            best = best.min(p.distance(to));
        }
        assert!(best < 0.05, "missed by {best}");
    }

    #[test]
    fn turning_takes_the_short_way() {
        let m = Mat4::IDENTITY; // looks along −Y
        let t = turn_toward(m, Vec3::X, 0.1);
        let look = -t.y_axis.truncate();
        // from −Y towards +X is a left turn (counter-clockwise)
        assert!(look.x > 0.0 && look.y < 0.0);
    }

    #[test]
    fn never_fall_stops_at_the_edge_of_a_platform() {
        let mut world = CollisionWorld::default();
        // small platform: x in [-2, 2], y in [-2, 2], z = 0
        let (a, b, c, d) = (Vec3::new(-2.0, -2.0, 0.0), Vec3::new(2.0, -2.0, 0.0), Vec3::new(2.0, 2.0, 0.0), Vec3::new(-2.0, 2.0, 0.0));
        world.add(Surface { a, b, c, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        world.add(Surface { a, b: c, c: d, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        let mv = Move { collision: &world, mechanics: card(mech::GRAVITY | mech::ON_GROUND | mech::NEVER_FALL, 25.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion { on_ground: true, ..Default::default() };
        let (mut t, mut v) = (Mat4::IDENTITY, Vec3::ZERO);
        for _ in 0..90 {
            motion.proposed = Request::world(Vec3::new(6.0, 0.0, 0.0));
            (t, v) = mv.run(t, Vec3::ONE, v, &rayman(), 1, false, &mut motion);
            motion.clear_requests();
        }
        assert!(motion.on_ground, "stayed on the platform");
        assert!(t.w_axis.z.abs() < 0.05 && t.w_axis.x <= 2.9, "held at edge: {:?}", t.w_axis);
    }

    #[test]
    fn secondary_zdm_spheres_report_climbable_wall_hangable_ceiling_and_grabbable_ledge() {
        let mut world = CollisionWorld::default();
        // climbable wall at x = 2 facing -X
        let (e, f, g, h) = (Vec3::new(2.0, -5.0, 0.0), Vec3::new(2.0, 5.0, 0.0), Vec3::new(2.0, 5.0, 5.0), Vec3::new(2.0, -5.0, 5.0));
        world.add(Surface { a: e, b: g, c: f, normal: -Vec3::X, flags: surface::CLIMBABLE_WALL, ai_type: 0, spo: None });
        world.add(Surface { a: e, b: h, c: g, normal: -Vec3::X, flags: surface::CLIMBABLE_WALL, ai_type: 0, spo: None });
        // hangable ceiling at z = 2.5 facing -Z
        let (a, b, c, d) = (Vec3::new(-5.0, -5.0, 2.5), Vec3::new(5.0, -5.0, 2.5), Vec3::new(5.0, 5.0, 2.5), Vec3::new(-5.0, 5.0, 2.5));
        world.add(Surface { a, b: c, c: b, normal: -Vec3::Z, flags: surface::HANGABLE_CEILING, ai_type: 0, spo: None });
        world.add(Surface { a, b: d, c, normal: -Vec3::Z, flags: surface::HANGABLE_CEILING, ai_type: 0, spo: None });
        // grabbable ledge in front (-Y = 2) at z = 1.9
        let (la, lb, lc, ld) = (Vec3::new(-2.0, -3.0, 1.9), Vec3::new(2.0, -3.0, 1.9), Vec3::new(2.0, -1.5, 1.9), Vec3::new(-2.0, -1.5, 1.9));
        world.add(Surface { a: la, b: lb, c: lc, normal: Vec3::Z, flags: surface::GRABBABLE_LEDGE, ai_type: 0, spo: None });
        world.add(Surface { a: la, b: lc, c: ld, normal: Vec3::Z, flags: surface::GRABBABLE_LEDGE, ai_type: 0, spo: None });
        let body = Body {
            spheres: vec![
                BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0x4001 },
                BodySphere { centre: Vec3::new(0.0, 0.0, 2.2), radius: 0.5, flags: 0x0000 },
                BodySphere { centre: Vec3::new(0.0, -2.0, 1.9), radius: 1.0, flags: 0x0008 },
                BodySphere { centre: Vec3::new(0.0, 0.0, 1.6), radius: 2.2, flags: 0x0000 },
            ],
        };
        let mv = Move { collision: &world, mechanics: card(mech::COLLISION, 0.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion::default();
        mv.run(Mat4::IDENTITY, Vec3::ONE, Vec3::ZERO, &body, 0b1111, false, &mut motion);
        assert!(motion.report.wall.is_some_and(|w| w.flags & surface::CLIMBABLE_WALL != 0));
        assert!(motion.report.ceiling.is_some_and(|t| t.flags & surface::HANGABLE_CEILING != 0));
        assert!(motion.report.ground.is_some_and(|g| g.flags & surface::GRABBABLE_LEDGE != 0 && g.zdm_flags == 0x0008));
        assert!(!motion.on_ground, "ledge grab sensor does not count as standing on ground");
    }

    #[test]
    fn projectile_passes_through_grate_wall_that_blocks_characters() {
        let mut world = CollisionWorld::default();
        // Grate wall at x = 2 facing -X with flags = 0x0018 (WALL | PASS_PROJECTILE)
        let flags = surface::WALL | surface::PASS_PROJECTILE;
        let (e, f, g, h) = (Vec3::new(2.0, -5.0, 0.0), Vec3::new(2.0, 5.0, 0.0), Vec3::new(2.0, 5.0, 5.0), Vec3::new(2.0, -5.0, 5.0));
        world.add(Surface { a: e, b: g, c: f, normal: -Vec3::X, flags, ai_type: 0, spo: None });
        world.add(Surface { a: e, b: h, c: g, normal: -Vec3::X, flags, ai_type: 0, spo: None });

        // Regular character (without SPIDER/SHOOT) is stopped at the barrier
        let mv_char = Move { collision: &world, mechanics: card(mech::COLLISION, 0.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut m_char = Motion::default();
        let (mut t_char, mut v_char) = (Mat4::IDENTITY, Vec3::ZERO);
        for _ in 0..40 {
            m_char.proposed = Request::world(Vec3::new(10.0, 0.0, 0.0));
            (t_char, v_char) = mv_char.run(t_char, Vec3::ONE, v_char, &rayman(), 1, false, &mut m_char);
            m_char.clear_requests();
        }
        assert!(t_char.w_axis.x < 1.3, "character should be blocked by 0x0018 barrier: x={}", t_char.w_axis.x);
        assert!(m_char.report.wall.is_some(), "character should report wall contact");

        // Projectile/fist (with SPIDER enabled, as YAM_Poing does via SetMechanicSpider) flies straight through
        let mv_proj = Move { collision: &world, mechanics: card(mech::SPIDER, 0.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut m_proj = Motion::default();
        let (mut t_proj, mut v_proj) = (Mat4::IDENTITY, Vec3::ZERO);
        for _ in 0..40 {
            m_proj.proposed = Request::world(Vec3::new(10.0, 0.0, 0.0));
            (t_proj, v_proj) = mv_proj.run(t_proj, Vec3::ONE, v_proj, &rayman(), 1, false, &mut m_proj);
            m_proj.clear_requests();
        }
        assert!(t_proj.w_axis.x > 5.0, "projectile should pass through 0x0018 barrier: x={}", t_proj.w_axis.x);
        assert!(m_proj.report.wall.is_none(), "projectile should not report wall contact on 0x0018 grate");
    }

    #[test]
    fn hanging_on_moving_ledge_carries_character_with_platform() {
        let spo_id = 7usize;
        let spo_ptr = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x1234);
        let make_world = |offset: Vec3| {
            let mut world = CollisionWorld::default();
            let (la, lb, lc, ld) = (
                Vec3::new(-2.0, -3.0, 1.9),
                Vec3::new(2.0, -3.0, 1.9),
                Vec3::new(2.0, -1.5, 1.9),
                Vec3::new(-2.0, -1.5, 1.9),
            );
            world.add_mover(
                spo_id,
                vec![
                    Surface { a: la, b: lb, c: lc, normal: Vec3::Z, flags: surface::GRABBABLE_LEDGE, ai_type: 0, spo: Some(spo_ptr) },
                    Surface { a: la, b: lc, c: ld, normal: Vec3::Z, flags: surface::GRABBABLE_LEDGE, ai_type: 0, spo: Some(spo_ptr) },
                ],
                Mat4::from_translation(offset),
            );
            world
        };
        let body = Body {
            spheres: vec![
                BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0x4001 },
                BodySphere { centre: Vec3::new(0.0, -2.0, 1.9), radius: 1.0, flags: 0x0008 },
            ],
        };
        // Step 1: grab the moving ledge with secondary ledge sensor while gravity is off.
        let w0 = make_world(Vec3::ZERO);
        let mv0 = Move { collision: &w0, mechanics: card(mech::COLLISION, 0.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        let mut motion = Motion::default();
        let (mut t, mut v) = mv0.run(Mat4::IDENTITY, Vec3::ONE, Vec3::ZERO, &body, 0b11, false, &mut motion);
        assert!(motion.platform.is_some_and(|(p, _)| p == spo_id), "grabbing a moving ledge must latch platform carry");

        // Step 2: move the ledge SPO vertically and horizontally while Rayman hangs
        // (`SetMechanicCollide(0)` -> `collide = false`, `mech::GRAVITY = 0`).
        let shift = Vec3::new(0.4, 0.0, 0.6);
        let w1 = make_world(shift);
        motion.overrides.set_flag(mech::COLLISION, false);
        let mv1 = Move { collision: &w1, mechanics: card(mech::COLLISION, 0.0, [0.0; 3]), dt: 1.0 / 60.0, exclude_actor: None, allowed_sectors: None, horiz_speed_scale: 1.0 };
        (t, v) = mv1.run(t, Vec3::ONE, v, &body, 0b11, false, &mut motion);
        let _ = v;
        assert!(
            (t.w_axis.truncate() - shift).length() < 1e-4,
            "hanging character must move rigidly with the moving ledge SPO instead of floating (got {:?}, want {shift:?})",
            t.w_axis.truncate()
        );
    }
}
